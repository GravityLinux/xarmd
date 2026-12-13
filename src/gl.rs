// SPDX-License-Identifier: GPL-2.0-or-later
//! Crash-safe Gigalocker (.gl) 170-slot Copy-on-Write store and boot repair.
//!
//! Implements the exact invariants specified in SEP_Gigalocker_Specification.md:
//! - 170 fixed 0x9000-byte slots with 34-byte header + CRC-32/ISO-HDLC + u64 generation.
//! - Pre-handshake boot repair (wipe invalid/bad-CRC torn slots; deduplicate by max generation).
//! - Reserved spare slot invariant (new (kind, uuid) keys require >= 2 free slots and skip first).
//! - Copy-on-write slot update: write full 0x9000 new slot + flush + read-back verify,
//!   then zero first 4 KiB (0x1000) of old slot + flush.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;

use crate::apfs::PhysicalExtent;
use crate::crc::crc32_iso_hdlc;

pub const GL_NUM_SLOTS: usize = 170;
pub const GL_SLOT_SIZE: usize = 0x9000;
pub const GL_HEADER_SIZE: usize = 34;
pub const GL_MAX_PAYLOAD: usize = 0x8000;
pub const GL_ERASE_BLOCK_SIZE: usize = 0x1000;

pub const KIND_BANK0_ROOT: u8 = 1;
pub const KIND_BANK1_ROOT: u8 = 2;
pub const KIND_BANK0_LEAF: u8 = 3;
pub const KIND_BANK1_LEAF: u8 = 4;

pub const ZERO_UUID: [u8; 16] = [0u8; 16];

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RecordKey {
    pub kind: u8,
    pub uuid: [u8; 16],
}

#[derive(Debug, Clone)]
pub struct RecordEntry {
    pub slot: usize,
    pub generation: u64,
    pub payload: Vec<u8>,
}

#[derive(Debug)]
pub enum StoreError {
    ReadOnly,
    NoFreeSlot,
    PayloadTooLarge,
    ForeignRecordProtected(RecordKey),
    VerifyMismatch { slot: usize },
    MissingRoots { has_bank0: bool, has_bank1: bool },
    Io(io::Error),
}

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StoreError::ReadOnly => write!(f, "gigalocker store is mounted read-only"),
            StoreError::NoFreeSlot => write!(f, "no free gigalocker slot available"),
            StoreError::PayloadTooLarge => write!(f, "gigalocker payload exceeds slot capacity"),
            StoreError::ForeignRecordProtected(k) => write!(
                f,
                "refusing to modify foreign leaf kind={} uuid={:02x?}",
                k.kind, k.uuid
            ),
            StoreError::VerifyMismatch { slot } => {
                write!(f, "read-back verification mismatch on slot {}", slot)
            }
            StoreError::MissingRoots {
                has_bank0,
                has_bank1,
            } => write!(
                f,
                "missing required root record(s): bank0={} bank1={}",
                has_bank0, has_bank1
            ),
            StoreError::Io(e) => write!(f, "gigalocker I/O error: {}", e),
        }
    }
}

impl From<io::Error> for StoreError {
    fn from(e: io::Error) -> Self {
        StoreError::Io(e)
    }
}

/// Abstract durable block backend (real NVMe extents or mock crash-injection backend).
pub trait BlockBackend {
    fn read_exact_at(&self, logical_off: u64, buf: &mut [u8]) -> io::Result<()>;
    fn write_all_and_flush(&mut self, logical_off: u64, data: &[u8]) -> io::Result<()>;
}

/// Extent-mapped raw block file backend (supports 1 or N APFS physical extents).
pub struct ExtentFileBackend {
    file: File,
    extents: Vec<PhysicalExtent>,
    file_size: u64,
}

impl ExtentFileBackend {
    pub fn new(file: File, extents: Vec<PhysicalExtent>, file_size: u64) -> Self {
        Self {
            file,
            extents,
            file_size,
        }
    }

    fn map_chunks(&self, logical_off: u64, len: usize) -> io::Result<Vec<(u64, usize, usize)>> {
        let end = logical_off
            .checked_add(len as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "offset overflow"))?;
        if end > self.file_size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("access {logical_off:#x}..{end:#x} exceeds .gl size {:#x}", self.file_size),
            ));
        }

        let mut chunks = Vec::new();
        let mut cur = logical_off;
        let mut buf_off = 0usize;
        let mut rem = len;

        for ext in &self.extents {
            let ext_end = ext.logical_off + ext.len;
            if cur >= ext_end {
                continue;
            }
            if cur < ext.logical_off {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "unmapped logical offset in extent map",
                ));
            }
            let in_ext = cur - ext.logical_off;
            let avail = (ext.len - in_ext) as usize;
            let take = rem.min(avail);
            chunks.push((ext.phys_byte_off + in_ext, buf_off, take));
            cur += take as u64;
            buf_off += take;
            rem -= take;
            if rem == 0 {
                break;
            }
        }
        if rem != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "incomplete extent coverage",
            ));
        }
        Ok(chunks)
    }
}

impl BlockBackend for ExtentFileBackend {
    fn read_exact_at(&self, logical_off: u64, buf: &mut [u8]) -> io::Result<()> {
        for (phys_off, buf_off, take) in self.map_chunks(logical_off, buf.len())? {
            self.file
                .read_exact_at(&mut buf[buf_off..buf_off + take], phys_off)?;
        }
        Ok(())
    }

    fn write_all_and_flush(&mut self, logical_off: u64, data: &[u8]) -> io::Result<()> {
        for (phys_off, buf_off, take) in self.map_chunks(logical_off, data.len())? {
            self.file
                .write_all_at(&data[buf_off..buf_off + take], phys_off)?;
        }
        self.file.sync_data()?;
        Ok(())
    }
}

#[derive(Debug, Default)]
pub struct BootRepairReport {
    pub valid_slots: usize,
    pub wiped_corrupt: Vec<usize>,
    pub wiped_duplicates: Vec<usize>,
    pub max_generation: u64,
}

pub struct GlStore<B: BlockBackend> {
    backend: B,
    read_only: bool,
    protect_foreign_leaves: bool,
    records: BTreeMap<RecordKey, RecordEntry>,
    occupied_slots: [bool; GL_NUM_SLOTS],
    foreign_leaves: BTreeSet<RecordKey>,
    max_generation: u64,
}

impl<B: BlockBackend> GlStore<B> {
    /// Open the `.gl` store, scan all 170 slots, and perform pre-handshake boot repair.
    ///
    /// In `read_only` mode, corrupt/duplicate slots are logged and ignored in memory
    /// without issuing any disk writes.
    pub fn open_and_repair(
        mut backend: B,
        read_only: bool,
        protect_foreign_leaves: bool,
        require_both_roots: bool,
    ) -> Result<(Self, BootRepairReport), StoreError> {
        let mut report = BootRepairReport::default();
        let mut records: BTreeMap<RecordKey, RecordEntry> = BTreeMap::new();
        let mut occupied = [false; GL_NUM_SLOTS];
        let mut max_gen = 0u64;
        let mut slot_buf = vec![0u8; GL_SLOT_SIZE];

        for idx in 0..GL_NUM_SLOTS {
            let off = (idx * GL_SLOT_SIZE) as u64;
            backend.read_exact_at(off, &mut slot_buf)?;

            let flag = slot_buf[0];
            let kind = slot_buf[1];
            let mut uuid = [0u8; 16];
            uuid.copy_from_slice(&slot_buf[2..18]);
            let length = u32::from_le_bytes(slot_buf[18..22].try_into().unwrap()) as usize;
            let stored_crc = u32::from_le_bytes(slot_buf[22..26].try_into().unwrap());
            let generation = u64::from_le_bytes(slot_buf[26..34].try_into().unwrap());

            // Completely empty header?
            if flag == 0 && kind == 0 && uuid == ZERO_UUID && length == 0 && stored_crc == 0 && generation == 0 {
                continue;
            }

            // Validate header + payload CRC-32/ISO-HDLC per spec §2.2.
            let valid_kind = (KIND_BANK0_ROOT..=KIND_BANK1_LEAF).contains(&kind);
            let valid_uuid = match kind {
                KIND_BANK0_ROOT | KIND_BANK1_ROOT => uuid == ZERO_UUID,
                KIND_BANK0_LEAF | KIND_BANK1_LEAF => uuid != ZERO_UUID,
                _ => false,
            };
            let valid_len = length >= 1 && length <= GL_MAX_PAYLOAD;
            let crc_ok = valid_len
                && crc32_iso_hdlc(&slot_buf[GL_HEADER_SIZE..GL_HEADER_SIZE + length]) == stored_crc;

            if flag != 0 || !valid_kind || !valid_uuid || !valid_len || !crc_ok {
                report.wiped_corrupt.push(idx);
                if !read_only {
                    let zeros = [0u8; GL_ERASE_BLOCK_SIZE];
                    backend.write_all_and_flush(off, &zeros)?;
                }
                continue;
            }

            let key = RecordKey { kind, uuid };
            let payload = slot_buf[GL_HEADER_SIZE..GL_HEADER_SIZE + length].to_vec();
            max_gen = max_gen.max(generation);

            if let Some(existing) = records.get(&key) {
                // Keep higher generation; tie-break by later physical slot index (spec §2.2).
                let new_wins = generation > existing.generation
                    || (generation == existing.generation && idx > existing.slot);
                let loser_slot = if new_wins { existing.slot } else { idx };
                report.wiped_duplicates.push(loser_slot);
                if !read_only {
                    let zeros = [0u8; GL_ERASE_BLOCK_SIZE];
                    backend.write_all_and_flush((loser_slot * GL_SLOT_SIZE) as u64, &zeros)?;
                }
                if new_wins {
                    occupied[existing.slot] = false;
                    occupied[idx] = true;
                    records.insert(
                        key,
                        RecordEntry {
                            slot: idx,
                            generation,
                            payload,
                        },
                    );
                }
            } else {
                occupied[idx] = true;
                records.insert(
                    key,
                    RecordEntry {
                        slot: idx,
                        generation,
                        payload,
                    },
                );
            }
        }

        let has_bank0 = records.contains_key(&RecordKey {
            kind: KIND_BANK0_ROOT,
            uuid: ZERO_UUID,
        });
        let has_bank1 = records.contains_key(&RecordKey {
            kind: KIND_BANK1_ROOT,
            uuid: ZERO_UUID,
        });
        if require_both_roots && (!has_bank0 || !has_bank1) {
            return Err(StoreError::MissingRoots {
                has_bank0,
                has_bank1,
            });
        }

        // Snapshot pre-existing kind=3/4 leaf keys so dual-boot protection can guard foreign OS records.
        let foreign_leaves: BTreeSet<RecordKey> = records
            .keys()
            .copied()
            .filter(|k| k.kind == KIND_BANK0_LEAF || k.kind == KIND_BANK1_LEAF)
            .collect();

        report.valid_slots = records.len();
        report.max_generation = max_gen;

        Ok((
            Self {
                backend,
                read_only,
                protect_foreign_leaves,
                records,
                occupied_slots: occupied,
                foreign_leaves,
                max_generation: max_gen,
            },
            report,
        ))
    }

    pub fn is_read_only(&self) -> bool {
        self.read_only
    }

    pub fn max_generation(&self) -> u64 {
        self.max_generation
    }

    pub fn record_count(&self) -> usize {
        self.records.len()
    }

    pub fn get(&self, key: RecordKey) -> Option<&[u8]> {
        self.records.get(&key).map(|e| e.payload.as_slice())
    }

    pub fn get_entry(&self, key: RecordKey) -> Option<&RecordEntry> {
        self.records.get(&key)
    }

    /// Allocate a free slot respecting the reserved spare-slot invariant (spec §2.2):
    /// - Updating an existing key: pick the first free slot (always != old_slot since old is occupied).
    /// - Creating a brand-new key: require >= 2 free slots and skip the first free slot so at least
    ///   one spare slot always remains available for root CoW updates.
    fn allocate_slot(&self, is_new_key: bool) -> Result<usize, StoreError> {
        let mut free_iter = self
            .occupied_slots
            .iter()
            .enumerate()
            .filter_map(|(i, &occ)| if !occ { Some(i) } else { None });

        let first = free_iter.next().ok_or(StoreError::NoFreeSlot)?;
        if is_new_key {
            let second = free_iter.next().ok_or(StoreError::NoFreeSlot)?;
            Ok(second)
        } else {
            Ok(first)
        }
    }

    /// Durably persist `payload` for `key` using full Copy-on-Write slot ordering.
    /// Returns `(new_slot, old_slot, new_generation)`.
    pub fn put(
        &mut self,
        key: RecordKey,
        payload: &[u8],
    ) -> Result<(usize, Option<usize>, u64), StoreError> {
        if self.read_only {
            return Err(StoreError::ReadOnly);
        }
        if payload.is_empty() || payload.len() > GL_MAX_PAYLOAD {
            return Err(StoreError::PayloadTooLarge);
        }
        if self.protect_foreign_leaves && self.foreign_leaves.contains(&key) {
            return Err(StoreError::ForeignRecordProtected(key));
        }

        let old_slot = self.records.get(&key).map(|e| e.slot);
        let new_slot = self.allocate_slot(old_slot.is_none())?;
        let new_gen = self.max_generation.checked_add(1).ok_or_else(|| {
            io::Error::new(io::ErrorKind::Other, "generation counter overflow")
        })?;

        let mut slot_buf = vec![0u8; GL_SLOT_SIZE];
        slot_buf[0] = 0; // flag
        slot_buf[1] = key.kind;
        slot_buf[2..18].copy_from_slice(&key.uuid);
        slot_buf[18..22].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        slot_buf[22..26].copy_from_slice(&crc32_iso_hdlc(payload).to_le_bytes());
        slot_buf[26..34].copy_from_slice(&new_gen.to_le_bytes());
        slot_buf[GL_HEADER_SIZE..GL_HEADER_SIZE + payload.len()].copy_from_slice(payload);

        let new_off = (new_slot * GL_SLOT_SIZE) as u64;
        // Step 1: Write complete 0x9000-byte new slot and flush durably.
        self.backend.write_all_and_flush(new_off, &slot_buf)?;

        // Step 2: Read-back verify the flushed new slot before touching the old slot.
        let mut verify_buf = vec![0u8; GL_SLOT_SIZE];
        self.backend.read_exact_at(new_off, &mut verify_buf)?;
        if verify_buf != slot_buf {
            return Err(StoreError::VerifyMismatch { slot: new_slot });
        }

        // Step 3: Erase first 4 KiB (0x1000) of the old slot and flush durably.
        if let Some(old) = old_slot {
            let zeros = [0u8; GL_ERASE_BLOCK_SIZE];
            self.backend
                .write_all_and_flush((old * GL_SLOT_SIZE) as u64, &zeros)?;
            self.occupied_slots[old] = false;
        }

        self.occupied_slots[new_slot] = true;
        self.max_generation = new_gen;
        self.records.insert(
            key,
            RecordEntry {
                slot: new_slot,
                generation: new_gen,
                payload: payload.to_vec(),
            },
        );

        Ok((new_slot, old_slot, new_gen))
    }

    /// Durably erase `key` if present. Deleting an absent key is a zero-write no-op
    /// that succeeds cleanly even in `--read-only` mode (spec §1.3).
    pub fn delete(&mut self, key: RecordKey) -> Result<Option<usize>, StoreError> {
        let Some(existing) = self.records.get(&key) else {
            return Ok(None);
        };
        if self.read_only {
            return Err(StoreError::ReadOnly);
        }
        if self.protect_foreign_leaves && self.foreign_leaves.contains(&key) {
            return Err(StoreError::ForeignRecordProtected(key));
        }

        let slot = existing.slot;
        let zeros = [0u8; GL_ERASE_BLOCK_SIZE];
        self.backend
            .write_all_and_flush((slot * GL_SLOT_SIZE) as u64, &zeros)?;

        self.occupied_slots[slot] = false;
        self.records.remove(&key);
        Ok(Some(slot))
    }

    #[cfg(test)]
    pub fn into_backend(self) -> B {
        self.backend
    }
}
