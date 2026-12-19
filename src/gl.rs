// SPDX-License-Identifier: GPL-2.0-or-later
//! Crash-safe Gigalocker (.gl) 170-slot Copy-on-Write store and boot repair.
//!
//! Implements the exact invariants specified in SEP_Gigalocker_Specification.md:
//! - 170 fixed 0x9000-byte slots with 34-byte header + CRC-32/ISO-HDLC + u64 generation.
//! - Pre-handshake boot repair (wipe invalid/bad-CRC torn slots; deduplicate by max generation).
//! - Reserved spare slot invariant (new (kind, uuid) keys require >= 2 free slots and skip first).
//! - Copy-on-write slot update: write full 0x9000 new slot + flush + read-back verify,
//!   then zero first 4 KiB (0x1000) of old slot + flush.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::FileExt;
#[cfg(target_os = "linux")]
use std::os::unix::fs::OpenOptionsExt;
#[cfg(target_os = "linux")]
use std::os::unix::io::AsRawFd;
use std::path::Path;

use crate::apfs::PhysicalExtent;
use crate::crc::crc32_iso_hdlc;

pub const IO_ALIGN: usize = 4096;

/// 4 KiB-aligned single page for `O_DIRECT` block I/O.
#[repr(C, align(4096))]
#[derive(Clone, Copy)]
pub struct AlignedPage(pub [u8; IO_ALIGN]);

const _: () = assert!(
    std::mem::size_of::<AlignedPage>() == IO_ALIGN
        && std::mem::align_of::<AlignedPage>() == IO_ALIGN
);

/// Contiguous heap buffer guaranteed to be 4 KiB-aligned in both pointer and length
/// for Linux `O_DIRECT` NVMe transfers.
pub struct AlignedBuf(Vec<AlignedPage>);

impl AlignedBuf {
    pub fn new_zeroed(byte_len: usize) -> io::Result<Self> {
        if byte_len == 0 || byte_len % IO_ALIGN != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("O_DIRECT buffer length {byte_len:#x} is not {IO_ALIGN}-byte aligned"),
            ));
        }
        Ok(Self(vec![AlignedPage([0u8; IO_ALIGN]); byte_len / IO_ALIGN]))
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: AlignedPage is #[repr(C, align(4096))] wrapping [u8; 4096] with no padding.
        unsafe {
            std::slice::from_raw_parts(self.0.as_ptr() as *const u8, self.0.len() * IO_ALIGN)
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: AlignedPage is #[repr(C, align(4096))] wrapping [u8; 4096] with no padding.
        unsafe {
            std::slice::from_raw_parts_mut(
                self.0.as_mut_ptr() as *mut u8,
                self.0.len() * IO_ALIGN,
            )
        }
    }
}

/// Open a block device with `O_DIRECT` on Linux so reads/writes bypass the kernel
/// page cache and read-back verification genuinely reads back from NVMe media.
pub fn open_block_direct(path: &Path, write: bool) -> io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.read(true).write(write);
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        const O_DIRECT: i32 = 0o200000;
        opts.custom_flags(O_DIRECT);
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        const O_DIRECT: i32 = 0o40000;
        opts.custom_flags(O_DIRECT);
    }
    opts.open(path)
}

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
    ReadOnlyPut {
        old_slot: Option<usize>,
        new_slot: usize,
        new_gen: u64,
        crc32: u32,
        logical_off: u64,
    },
    ReadOnlyDelete {
        slot: usize,
        logical_off: u64,
    },
    NoFreeSlot,
    PayloadTooLarge,
    VerifyMismatch { slot: usize },
    MissingRoots { has_bank0: bool, has_bank1: bool },
    UnknownValidRecord { slot: usize, flag: u8, kind: u8 },
    DirtyDiskState { corrupt: usize, duplicates: usize },
    Io(io::Error),
}

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StoreError::ReadOnlyPut {
                old_slot,
                new_slot,
                new_gen,
                crc32,
                logical_off,
            } => write!(
                f,
                "DRY-RUN blocked before write (would write slot {old_slot:?} -> {new_slot}, gen={new_gen}, crc32={crc32:#010x}, off={logical_off:#x})"
            ),
            StoreError::ReadOnlyDelete { slot, logical_off } => write!(
                f,
                "DRY-RUN blocked before erase (would zero 4 KiB at slot {slot}, off={logical_off:#x})"
            ),
            StoreError::NoFreeSlot => write!(f, "no free gigalocker slot available"),
            StoreError::PayloadTooLarge => write!(f, "gigalocker payload exceeds slot capacity"),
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
            StoreError::UnknownValidRecord { slot, flag, kind } => write!(
                f,
                "refusing to touch unrecognized valid-CRC record at slot {slot} (flag={flag:#x} kind={kind:#x})"
            ),
            StoreError::DirtyDiskState { corrupt, duplicates } => write!(
                f,
                "refusing mutation: live .gl scan found {corrupt} corrupt and {duplicates} duplicate slot(s)"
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

/// Linux `drivers/nvme/host/apple.c` defers `REQ_OP_FLUSH` (`fdatasync`/`fsync`)
/// for `flush_interval` (default 1000 ms) and immediately reports `BLK_STS_OK`.
/// Issue a direct `NVME_IOCTL_IO_CMD` passthrough `nvme_cmd_flush` (opcode 0x00),
/// which submits `REQ_OP_DRV_OUT` and bypasses the deferred-flush throttle so
/// the ANS2 controller commits volatile write cache before we ACK the SEP.
///
/// On non-NVMe files (e.g. regular disk images in tests), `NVME_IOCTL_ID`
/// returns `ENOTTY` and we rely on `sync_data()`.
#[cfg(target_os = "linux")]
fn nvme_hard_flush(file: &File) -> io::Result<()> {
    #[repr(C)]
    struct NvmePassthruCmd {
        opcode: u8,
        flags: u8,
        rsvd1: u16,
        nsid: u32,
        cdw2: u32,
        cdw3: u32,
        metadata: u64,
        addr: u64,
        metadata_len: u32,
        data_len: u32,
        cdw10: u32,
        cdw11: u32,
        cdw12: u32,
        cdw13: u32,
        cdw14: u32,
        cdw15: u32,
        timeout_ms: u32,
        result: u32,
    }
    const _: () = assert!(std::mem::size_of::<NvmePassthruCmd>() == 72);

    // _IO('N', 0x40) and _IOWR('N', 0x43, struct nvme_passthru_cmd)
    const NVME_IOCTL_ID: std::ffi::c_ulong = 0x0000_4e40;
    const NVME_IOCTL_IO_CMD: std::ffi::c_ulong = 0xc048_4e43;
    const NVME_CMD_FLUSH: u8 = 0x00;
    const ENOTTY: i32 = 25;

    extern "C" {
        fn ioctl(fd: i32, request: std::ffi::c_ulong, ...) -> i32;
    }

    let fd = file.as_raw_fd();
    let nsid = unsafe { ioctl(fd, NVME_IOCTL_ID) };
    if nsid < 0 {
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(ENOTTY) {
            return Ok(());
        }
        return Err(err);
    }

    let mut cmd = NvmePassthruCmd {
        opcode: NVME_CMD_FLUSH,
        flags: 0,
        rsvd1: 0,
        nsid: nsid as u32,
        cdw2: 0,
        cdw3: 0,
        metadata: 0,
        addr: 0,
        metadata_len: 0,
        data_len: 0,
        cdw10: 0,
        cdw11: 0,
        cdw12: 0,
        cdw13: 0,
        cdw14: 0,
        cdw15: 0,
        timeout_ms: 30_000,
        result: 0,
    };

    let ret = unsafe { ioctl(fd, NVME_IOCTL_IO_CMD, &mut cmd as *mut NvmePassthruCmd) };
    if ret < 0 {
        return Err(io::Error::last_os_error());
    }
    if ret > 0 {
        return Err(io::Error::new(
            io::ErrorKind::Other,
            format!("NVMe hardware FLUSH failed with controller status {ret:#x}"),
        ));
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn nvme_hard_flush(_file: &File) -> io::Result<()> {
    Ok(())
}

impl BlockBackend for ExtentFileBackend {
    fn read_exact_at(&self, logical_off: u64, buf: &mut [u8]) -> io::Result<()> {
        for (phys_off, buf_off, take) in self.map_chunks(logical_off, buf.len())? {
            if phys_off % IO_ALIGN as u64 != 0 || take % IO_ALIGN != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "unaligned O_DIRECT read: phys_off={phys_off:#x} len={take:#x}"
                    ),
                ));
            }
            let mut aligned = AlignedBuf::new_zeroed(take)?;
            self.file.read_exact_at(aligned.as_mut_slice(), phys_off)?;
            buf[buf_off..buf_off + take].copy_from_slice(aligned.as_slice());
        }
        Ok(())
    }

    fn write_all_and_flush(&mut self, logical_off: u64, data: &[u8]) -> io::Result<()> {
        for (phys_off, buf_off, take) in self.map_chunks(logical_off, data.len())? {
            if phys_off % IO_ALIGN as u64 != 0 || take % IO_ALIGN != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "unaligned O_DIRECT write: phys_off={phys_off:#x} len={take:#x}"
                    ),
                ));
            }
            let mut aligned = AlignedBuf::new_zeroed(take)?;
            aligned
                .as_mut_slice()
                .copy_from_slice(&data[buf_off..buf_off + take]);
            self.file.write_all_at(aligned.as_slice(), phys_off)?;
        }
        self.file.sync_data()?;
        nvme_hard_flush(&self.file)?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreflightReport {
    pub free_slots: usize,
    pub next_update_slot: usize,
    pub next_append_slot: usize,
    pub next_generation: u64,
    pub bank0_root_slot: usize,
    pub bank1_root_slot: usize,
}

#[derive(Debug, Default)]
pub struct BootRepairReport {
    pub valid_slots: usize,
    pub wiped_corrupt: Vec<usize>,
    pub wiped_duplicates: Vec<usize>,
    pub max_generation: u64,
}

/// Transient view of all 170 `.gl` slots freshly scanned from disk.
struct GlSnapshot {
    records: BTreeMap<RecordKey, RecordEntry>,
    /// True for any non-empty slot (valid, corrupt, or duplicate) so allocator only picks
    /// genuinely all-zero slots on disk.
    occupied_slots: [bool; GL_NUM_SLOTS],
    max_generation: u64,
    corrupt_slots: Vec<usize>,
    duplicate_slots: Vec<usize>,
    unknown_valid_slots: Vec<(usize, u8, u8)>,
}

impl GlSnapshot {
    /// Allocate a free slot from this fresh disk snapshot respecting the reserved
    /// spare-slot invariant (spec §2.2):
    /// - Updating an existing key: pick the first free slot (always != old_slot).
    /// - Creating a brand-new key: require >= 2 free slots and skip the first free slot.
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
}

/// Read and validate all 170 slots fresh from `backend` (strictly read-only).
fn scan_disk<B: BlockBackend>(backend: &B) -> Result<GlSnapshot, StoreError> {
    let mut records: BTreeMap<RecordKey, RecordEntry> = BTreeMap::new();
    let mut occupied = [false; GL_NUM_SLOTS];
    let mut max_gen = 0u64;
    let mut corrupt_slots = Vec::new();
    let mut duplicate_slots = Vec::new();
    let mut unknown_valid_slots = Vec::new();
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
        if flag == 0
            && kind == 0
            && uuid == ZERO_UUID
            && length == 0
            && stored_crc == 0
            && generation == 0
        {
            continue;
        }

        // Any non-empty slot is marked occupied so we never blindly overwrite an unrepaired slot.
        occupied[idx] = true;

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

        if !valid_len || !crc_ok {
            corrupt_slots.push(idx);
            continue;
        }
        if flag != 0 || !valid_kind || !valid_uuid {
            unknown_valid_slots.push((idx, flag, kind));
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
            duplicate_slots.push(loser_slot);
            if new_wins {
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

    Ok(GlSnapshot {
        records,
        occupied_slots: occupied,
        max_generation: max_gen,
        corrupt_slots,
        duplicate_slots,
        unknown_valid_slots,
    })
}

/// Stateless Gigalocker store: holds NO cached records, slot bitmaps, or generation counters.
/// Every read, write, delete, and preflight scans all 170 slots fresh from NVMe (`O_DIRECT`).
pub struct GlStore<B: BlockBackend> {
    backend: B,
    read_only: bool,
}

impl<B: BlockBackend> GlStore<B> {
    /// Open the `.gl` store, scan all 170 slots, and perform pre-handshake boot repair.
    ///
    /// In `read_only` mode, corrupt/duplicate slots are reported without issuing disk writes.
    pub fn open_and_repair(
        mut backend: B,
        read_only: bool,
        require_both_roots: bool,
    ) -> Result<(Self, BootRepairReport), StoreError> {
        let snap = scan_disk(&backend)?;

        let has_bank0 = snap.records.contains_key(&RecordKey {
            kind: KIND_BANK0_ROOT,
            uuid: ZERO_UUID,
        });
        let has_bank1 = snap.records.contains_key(&RecordKey {
            kind: KIND_BANK1_ROOT,
            uuid: ZERO_UUID,
        });
        if require_both_roots && (!has_bank0 || !has_bank1) {
            return Err(StoreError::MissingRoots {
                has_bank0,
                has_bank1,
            });
        }

        if let Some(&(slot, flag, kind)) = snap.unknown_valid_slots.first() {
            return Err(StoreError::UnknownValidRecord { slot, flag, kind });
        }

        if !read_only {
            let zeros = [0u8; GL_ERASE_BLOCK_SIZE];
            for &slot in snap.corrupt_slots.iter().chain(snap.duplicate_slots.iter()) {
                backend.write_all_and_flush((slot * GL_SLOT_SIZE) as u64, &zeros)?;
            }
        }

        let report = BootRepairReport {
            valid_slots: snap.records.len(),
            wiped_corrupt: snap.corrupt_slots,
            wiped_duplicates: snap.duplicate_slots,
            max_generation: snap.max_generation,
        };

        Ok((Self { backend, read_only }, report))
    }

    pub fn is_read_only(&self) -> bool {
        self.read_only
    }

    #[cfg(test)]
    pub fn max_generation(&self) -> u64 {
        scan_disk(&self.backend).unwrap().max_generation
    }

    #[cfg(test)]
    pub fn record_count(&self) -> usize {
        scan_disk(&self.backend).unwrap().records.len()
    }

    /// Read a record fresh from NVMe (stateless; zero cached state).
    pub fn get(&self, key: RecordKey) -> Result<Option<Vec<u8>>, StoreError> {
        let mut snap = scan_disk(&self.backend)?;
        Ok(snap.records.remove(&key).map(|e| e.payload))
    }

    #[cfg(test)]
    pub fn get_entry(&self, key: RecordKey) -> Option<RecordEntry> {
        scan_disk(&self.backend).unwrap().records.remove(&key)
    }

    /// Startup dry-run preflight (zero disk writes):
    /// - Scans all 170 slots fresh from disk.
    /// - Confirms both Bank 0 and Bank 1 roots are present with valid payloads.
    /// - Identifies the next free slot for an existing-key CoW update and for a
    ///   new-leaf append (enforcing the >= 2 free-slot reserved-spare invariant).
    /// - Verifies generation counter headroom (`max_generation + 1`).
    /// - Exercises an `O_DIRECT` read of both prospective target slots.
    pub fn preflight_dry_run(&self) -> Result<PreflightReport, StoreError> {
        let snap = scan_disk(&self.backend)?;
        let bank0 = snap.records.get(&RecordKey {
            kind: KIND_BANK0_ROOT,
            uuid: ZERO_UUID,
        });
        let bank1 = snap.records.get(&RecordKey {
            kind: KIND_BANK1_ROOT,
            uuid: ZERO_UUID,
        });
        let (Some(b0), Some(b1)) = (bank0, bank1) else {
            return Err(StoreError::MissingRoots {
                has_bank0: bank0.is_some(),
                has_bank1: bank1.is_some(),
            });
        };
        if b0.payload.is_empty()
            || b0.payload.len() > GL_MAX_PAYLOAD
            || b1.payload.is_empty()
            || b1.payload.len() > GL_MAX_PAYLOAD
        {
            return Err(StoreError::PayloadTooLarge);
        }

        let free_slots = snap.occupied_slots.iter().filter(|&&occ| !occ).count();
        let next_update_slot = snap.allocate_slot(false)?;
        let next_append_slot = snap.allocate_slot(true)?;
        if next_update_slot == b0.slot
            || next_update_slot == b1.slot
            || next_append_slot == next_update_slot
            || snap.occupied_slots[next_update_slot]
            || snap.occupied_slots[next_append_slot]
        {
            return Err(StoreError::Io(io::Error::new(
                io::ErrorKind::InvalidData,
                "preflight slot-allocation invariant violation",
            )));
        }

        let next_generation = snap.max_generation.checked_add(1).ok_or_else(|| {
            io::Error::new(io::ErrorKind::Other, "generation counter overflow")
        })?;

        // Dry-run O_DIRECT read of both prospective target slots.
        let mut probe = vec![0u8; GL_SLOT_SIZE];
        self.backend
            .read_exact_at((next_update_slot * GL_SLOT_SIZE) as u64, &mut probe)?;
        self.backend
            .read_exact_at((next_append_slot * GL_SLOT_SIZE) as u64, &mut probe)?;

        Ok(PreflightReport {
            free_slots,
            next_update_slot,
            next_append_slot,
            next_generation,
            bank0_root_slot: b0.slot,
            bank1_root_slot: b1.slot,
        })
    }

    /// Durably persist `payload` for `key` using full Copy-on-Write slot ordering.
    /// Re-scans all 170 slots fresh from disk on every call (completely stateless).
    /// Returns `(new_slot, old_slot, new_generation)`.
    pub fn put(
        &mut self,
        key: RecordKey,
        payload: &[u8],
    ) -> Result<(usize, Option<usize>, u64), StoreError> {
        if payload.is_empty() || payload.len() > GL_MAX_PAYLOAD {
            return Err(StoreError::PayloadTooLarge);
        }

        // Fresh stateless scan of all 170 slots directly from NVMe.
        let snap = scan_disk(&self.backend)?;
        if !self.read_only {
            if let Some(&(slot, flag, kind)) = snap.unknown_valid_slots.first() {
                self.read_only = true;
                return Err(StoreError::UnknownValidRecord { slot, flag, kind });
            }
            if !snap.corrupt_slots.is_empty() || !snap.duplicate_slots.is_empty() {
                self.read_only = true;
                return Err(StoreError::DirtyDiskState {
                    corrupt: snap.corrupt_slots.len(),
                    duplicates: snap.duplicate_slots.len(),
                });
            }
        }

        let old_slot = snap.records.get(&key).map(|e| e.slot);
        let new_slot = snap.allocate_slot(old_slot.is_none())?;
        let new_gen = snap.max_generation.checked_add(1).ok_or_else(|| {
            io::Error::new(io::ErrorKind::Other, "generation counter overflow")
        })?;
        let crc32 = crc32_iso_hdlc(payload);

        let mut slot_buf = vec![0u8; GL_SLOT_SIZE];
        slot_buf[0] = 0; // flag
        slot_buf[1] = key.kind;
        slot_buf[2..18].copy_from_slice(&key.uuid);
        slot_buf[18..22].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        slot_buf[22..26].copy_from_slice(&crc32.to_le_bytes());
        slot_buf[26..34].copy_from_slice(&new_gen.to_le_bytes());
        slot_buf[GL_HEADER_SIZE..GL_HEADER_SIZE + payload.len()].copy_from_slice(payload);

        let new_off = (new_slot * GL_SLOT_SIZE) as u64;

        // Read-only dry-run gate: placed immediately before any disk/state mutation.
        // Exercises an O_DIRECT read of the exact target slot to prove extent mapping
        // and sector reachability would succeed if --allow-writes were enabled.
        if self.read_only {
            let mut probe = vec![0u8; GL_SLOT_SIZE];
            self.backend.read_exact_at(new_off, &mut probe)?;
            return Err(StoreError::ReadOnlyPut {
                old_slot,
                new_slot,
                new_gen,
                crc32,
                logical_off: new_off,
            });
        }

        // Step 1: Write complete 0x9000-byte new slot and flush durably.
        if let Err(err) = self.backend.write_all_and_flush(new_off, &slot_buf) {
            // Best-effort rollback of new_slot and latch fail-closed for the rest of this boot.
            let zeros = [0u8; GL_ERASE_BLOCK_SIZE];
            let _ = self.backend.write_all_and_flush(new_off, &zeros);
            self.read_only = true;
            return Err(StoreError::Io(err));
        }

        // Step 2: Read-back verify the flushed new slot before touching the old slot.
        let mut verify_buf = vec![0u8; GL_SLOT_SIZE];
        if let Err(err) = self.backend.read_exact_at(new_off, &mut verify_buf) {
            let zeros = [0u8; GL_ERASE_BLOCK_SIZE];
            let _ = self.backend.write_all_and_flush(new_off, &zeros);
            self.read_only = true;
            return Err(StoreError::Io(err));
        }
        if verify_buf != slot_buf {
            // Roll back new_slot so stale/corrupt/higher-gen data cannot linger on disk,
            // and latch fail-closed because O_DIRECT read-back disagreed with flushed data.
            let zeros = [0u8; GL_ERASE_BLOCK_SIZE];
            let _ = self.backend.write_all_and_flush(new_off, &zeros);
            self.read_only = true;
            return Err(StoreError::VerifyMismatch { slot: new_slot });
        }

        // Step 3: Erase first 4 KiB (0x1000) of the old slot and flush durably.
        if let Some(old) = old_slot {
            let zeros = [0u8; GL_ERASE_BLOCK_SIZE];
            if let Err(err) = self
                .backend
                .write_all_and_flush((old * GL_SLOT_SIZE) as u64, &zeros)
            {
                // new_slot is already durable & verified on disk (gen = new_gen).
                // Latch fail-closed; next boot's repair keeps new_slot and wipes old_slot.
                self.read_only = true;
                return Err(StoreError::Io(err));
            }
        }

        Ok((new_slot, old_slot, new_gen))
    }

    /// Durably erase `key` if present, scanning fresh from disk (completely stateless).
    /// Deleting an absent key is a zero-write no-op even in read-only mode (spec §1.3).
    pub fn delete(&mut self, key: RecordKey) -> Result<Option<usize>, StoreError> {
        let snap = scan_disk(&self.backend)?;
        let Some(existing) = snap.records.get(&key) else {
            return Ok(None);
        };
        if !self.read_only {
            if let Some(&(slot, flag, kind)) = snap.unknown_valid_slots.first() {
                self.read_only = true;
                return Err(StoreError::UnknownValidRecord { slot, flag, kind });
            }
            if !snap.corrupt_slots.is_empty() || !snap.duplicate_slots.is_empty() {
                self.read_only = true;
                return Err(StoreError::DirtyDiskState {
                    corrupt: snap.corrupt_slots.len(),
                    duplicates: snap.duplicate_slots.len(),
                });
            }
        }

        let slot = existing.slot;
        let off = (slot * GL_SLOT_SIZE) as u64;
        if self.read_only {
            let mut probe = vec![0u8; GL_ERASE_BLOCK_SIZE];
            self.backend.read_exact_at(off, &mut probe)?;
            return Err(StoreError::ReadOnlyDelete {
                slot,
                logical_off: off,
            });
        }

        let zeros = [0u8; GL_ERASE_BLOCK_SIZE];
        if let Err(err) = self.backend.write_all_and_flush(off, &zeros) {
            self.read_only = true;
            return Err(StoreError::Io(err));
        }
        Ok(Some(slot))
    }

    #[cfg(test)]
    pub fn into_backend(self) -> B {
        self.backend
    }
}
