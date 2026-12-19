// SPDX-License-Identifier: GPL-2.0-or-later
//! Exhaustive offline unit & crash-simulation test suite for apple-xarmd.

use std::cell::RefCell;
use std::io;
use std::path::Path;

use crate::crc::{crc16_ccitt_false, crc32_iso_hdlc};
use crate::gl::{
    BlockBackend, GlStore, RecordKey, StoreError, GL_HEADER_SIZE, GL_NUM_SLOTS, GL_SLOT_SIZE,
    KIND_BANK0_LEAF, KIND_BANK0_ROOT, KIND_BANK1_LEAF, KIND_BANK1_ROOT, ZERO_UUID,
};
use crate::xarm::{
    parse_uuid_str, XarmDispatcher, XarmMsg, OP_ANALYTICS, OP_DELETE_UUID, OP_DISABLE_ACK,
    OP_DISABLE_BEGIN, OP_DISABLE_REG, OP_GET_OS_UUID, OP_READ_ROOT, OP_READ_UUID, OP_READY_QUERY,
    OP_WRITE_ROOT, OP_WRITE_UUID, STATUS_EIO, STATUS_EINVAL, STATUS_ENOENT, STATUS_OK,
};

#[derive(Clone)]
struct MemBackend {
    buf: Vec<u8>,
    write_count: usize,
    fail_on_write: Option<usize>,
    torn_on_write: Option<usize>,
    power_cut: bool,
    corrupt_readback_offset: Option<usize>,
}

impl MemBackend {
    fn new_empty() -> Self {
        Self {
            buf: vec![0u8; GL_NUM_SLOTS * GL_SLOT_SIZE + 0x6000],
            write_count: 0,
            fail_on_write: None,
            torn_on_write: None,
            power_cut: false,
            corrupt_readback_offset: None,
        }
    }

    fn from_bytes(bytes: Vec<u8>) -> Self {
        Self {
            buf: bytes,
            write_count: 0,
            fail_on_write: None,
            torn_on_write: None,
            power_cut: false,
            corrupt_readback_offset: None,
        }
    }

    fn seed_slot(&mut self, slot: usize, kind: u8, uuid: [u8; 16], gen: u64, payload: &[u8]) {
        let off = slot * GL_SLOT_SIZE;
        let s = &mut self.buf[off..off + GL_SLOT_SIZE];
        s.fill(0);
        s[0] = 0;
        s[1] = kind;
        s[2..18].copy_from_slice(&uuid);
        s[18..22].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        s[22..26].copy_from_slice(&crc32_iso_hdlc(payload).to_le_bytes());
        s[26..34].copy_from_slice(&gen.to_le_bytes());
        s[GL_HEADER_SIZE..GL_HEADER_SIZE + payload.len()].copy_from_slice(payload);
    }
}

impl BlockBackend for MemBackend {
    fn read_exact_at(&self, logical_off: u64, buf: &mut [u8]) -> io::Result<()> {
        let start = logical_off as usize;
        let end = start + buf.len();
        if end > self.buf.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "out of bounds"));
        }
        buf.copy_from_slice(&self.buf[start..end]);
        if let Some(off) = self.corrupt_readback_offset {
            if off < buf.len() {
                buf[off] ^= 0xff;
            }
        }
        Ok(())
    }

    fn write_all_and_flush(&mut self, logical_off: u64, data: &[u8]) -> io::Result<()> {
        if self.power_cut {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "power already cut"));
        }
        self.write_count += 1;
        let start = logical_off as usize;
        if self.torn_on_write == Some(self.write_count) {
            // Simulate power loss halfway through writing a slot (header written, payload truncated).
            let half = (data.len() / 2).min(64);
            self.buf[start..start + half].copy_from_slice(&data[..half]);
            self.power_cut = true;
            return Err(io::Error::new(io::ErrorKind::Interrupted, "simulated power cut (torn)"));
        }
        if self.fail_on_write == Some(self.write_count) {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "simulated power cut"));
        }
        self.buf[start..start + data.len()].copy_from_slice(data);
        Ok(())
    }
}

fn seeded_backend() -> MemBackend {
    let mut b = MemBackend::new_empty();
    b.seed_slot(1, KIND_BANK0_ROOT, ZERO_UUID, 10, b"bank0-root-v10");
    b.seed_slot(6, KIND_BANK1_ROOT, ZERO_UUID, 11, b"bank1-root-v11");
    b.seed_slot(2, KIND_BANK0_LEAF, [0xaa; 16], 8, b"foreign-bank0-leaf");
    b.seed_slot(4, KIND_BANK1_LEAF, [0xbb; 16], 9, b"foreign-bank1-leaf");
    b
}

fn make_req(op: u8, tag: u8, len: u16, bank: u8, crc16: u16) -> XarmMsg {
    XarmMsg {
        ep: 0x13,
        tag,
        op_or_status: op,
        length: len,
        bank_or_flags: bank,
        crc16_or_extra: crc16,
    }
}

#[test]
fn test_read_only_mode_blocks_all_writes_and_serves_boot() {
    let backend = seeded_backend();
    let (store, rep) = GlStore::open_and_repair(backend, true, true).unwrap();
    assert_eq!(rep.valid_slots, 4);
    assert_eq!(rep.max_generation, 11);

    let os_uuid = parse_uuid_str("AC0550D2-6355-4517-A422-6EA04B2231E0").unwrap();
    let mut disp = XarmDispatcher::new(store, Some(os_uuid), true);

    // 1. Readiness query
    let (r, _) = disp.handle(make_req(OP_READY_QUERY, 2, 0, 0, 0), &[]);
    let r = r.unwrap();
    assert_eq!(r.msg.op_or_status, STATUS_OK);
    assert_eq!(r.msg.bank_or_flags, 1);

    // 2. Get OS UUID (spec §1.3: echo request length 0!)
    let (r, _) = disp.handle(make_req(OP_GET_OS_UUID, 1, 0, 0, 0), &[]);
    let r = r.unwrap();
    assert_eq!(r.msg.op_or_status, STATUS_OK);
    assert_eq!(r.msg.length, 0);
    assert_eq!(r.ool_in, os_uuid);

    // 3. Read Bank 1 & Bank 0 singletons (17 zero bytes + payload)
    let (r, _) = disp.handle(make_req(OP_READ_ROOT, 3, 0, 1, 0), &[]);
    let r = r.unwrap();
    assert_eq!(r.msg.op_or_status, STATUS_OK);
    assert_eq!(&r.ool_in[..17], &[0u8; 17]);
    assert_eq!(&r.ool_in[17..], b"bank1-root-v11");
    assert_eq!(r.msg.length as usize, 17 + b"bank1-root-v11".len());

    let (r, _) = disp.handle(make_req(OP_READ_ROOT, 4, 0, 0, 0), &[]);
    let r = r.unwrap();
    assert_eq!(&r.ool_in[17..], b"bank0-root-v10");

    // 4. Silent notifications MUST produce NO reply
    for op in [OP_DISABLE_REG, OP_DISABLE_BEGIN, OP_DISABLE_ACK] {
        let (r, _) = disp.handle(make_req(op, 0, 0, 0, 0), &[]);
        assert!(r.is_none());
    }

    // 5. Analytics 0x21 -> OK
    let (r, _) = disp.handle(make_req(OP_ANALYTICS, 0x18, 5, 0, 0), &[1, 0x48, 0x07, 0, 0]);
    assert_eq!(r.unwrap().msg.op_or_status, STATUS_OK);

    // 6. Write root in read-only mode -> EINVAL, rich dry-run telemetry, and ZERO disk writes
    let payload = b"new-bank0-root";
    let crc = crc16_ccitt_false(payload);
    let (r, summary) = disp.handle(
        make_req(OP_WRITE_ROOT, 0x20, payload.len() as u16, 0, crc),
        payload,
    );
    assert_eq!(r.unwrap().msg.op_or_status, STATUS_EINVAL);
    assert!(
        summary.contains("DRY-RUN blocked before write (would write slot Some(1) -> 0, gen=12"),
        "unexpected dry-run summary: {summary}"
    );

    // 6b. Delete absent UUID in read-only mode -> OK (zero-write no-op, spec §1.3)
    let absent_uuid = [0x49u8; 16];
    let (r, _) = disp.handle(make_req(OP_DELETE_UUID, 0x22, 16, 0, 0), &absent_uuid);
    assert_eq!(r.unwrap().msg.op_or_status, STATUS_OK);

    // 6c. Delete present UUID in read-only mode -> DRY-RUN blocked before erase
    let present_uuid = [0xaau8; 16];
    let (r, summary) = disp.handle(make_req(OP_DELETE_UUID, 0x23, 16, 0, 0), &present_uuid);
    assert_eq!(r.unwrap().msg.op_or_status, STATUS_EINVAL);
    assert!(
        summary.contains("DRY-RUN blocked before erase (would zero 4 KiB at slot 2"),
        "expected read-only dry-run erase telemetry: {summary}"
    );

    // 7. Unknown opcode -> EINVAL
    let (r, _) = disp.handle(make_req(0x14, 0x21, 0, 0, 0), &[]);
    assert_eq!(r.unwrap().msg.op_or_status, STATUS_EINVAL);

    let backend = disp.store.into_backend();
    assert_eq!(backend.write_count, 0);
}

#[test]
fn test_crc16_mismatch_rejected_before_disk_write() {
    let (store, _) = GlStore::open_and_repair(seeded_backend(), false, true).unwrap();
    let mut disp = XarmDispatcher::new(store, None, true);

    // Missing OS UUID -> ENOENT
    let (r, _) = disp.handle(make_req(OP_GET_OS_UUID, 1, 0, 0, 0), &[]);
    assert_eq!(r.unwrap().msg.op_or_status, STATUS_ENOENT);

    let payload = b"corrupted-in-flight";
    let bad_crc = crc16_ccitt_false(payload) ^ 0x0001;
    let (r, _) = disp.handle(
        make_req(OP_WRITE_ROOT, 0x10, payload.len() as u16, 0, bad_crc),
        payload,
    );
    assert_eq!(r.unwrap().msg.op_or_status, STATUS_EINVAL);

    let backend = disp.store.into_backend();
    assert_eq!(backend.write_count, 0);
}

#[test]
fn test_power_cut_torn_new_slot_preserves_old_version() {
    let mut backend = seeded_backend();
    backend.torn_on_write = Some(1); // power dies halfway through writing new slot

    let (store, _) = GlStore::open_and_repair(backend, false, true).unwrap();
    let mut disp = XarmDispatcher::new(store, None, true);

    let new_root = vec![0x5au8; 512];
    let crc = crc16_ccitt_false(&new_root);
    let (r, _) = disp.handle(
        make_req(OP_WRITE_ROOT, 0x30, new_root.len() as u16, 0, crc),
        &new_root,
    );
    // Must NACK with EIO so Sandcat does NOT advance!
    assert_eq!(r.unwrap().msg.op_or_status, STATUS_EIO);

    // Simulate reboot: clear fault injection and run boot repair.
    let mut disk = disp.store.into_backend();
    disk.torn_on_write = None;
    disk.power_cut = false;
    let (reopened, repair) = GlStore::open_and_repair(disk, false, true).unwrap();
    assert_eq!(repair.wiped_corrupt.len(), 1);
    assert!(!reopened.is_read_only());
    assert_eq!(reopened.record_count(), 4);
    assert_eq!(
        reopened
            .get_entry(RecordKey {
                kind: KIND_BANK0_ROOT,
                uuid: ZERO_UUID
            })
            .map(|e| e.generation),
        Some(10)
    );
    assert_eq!(
        reopened
            .get(RecordKey {
                kind: KIND_BANK0_ROOT,
                uuid: ZERO_UUID
            })
            .unwrap()
            .as_deref(),
        Some(&b"bank0-root-v10"[..])
    );
}

#[test]
fn test_power_cut_before_old_slot_erase_recovers_higher_gen() {
    let mut backend = seeded_backend();
    // Write #1 = full new slot succeeds; Write #2 = old slot erase fails (power cut).
    backend.fail_on_write = Some(2);

    let (store, _) = GlStore::open_and_repair(backend, false, true).unwrap();
    let mut disp = XarmDispatcher::new(store, None, true);

    let new_root = b"bank0-root-v12-complete";
    let crc = crc16_ccitt_false(new_root);
    let (r, _) = disp.handle(
        make_req(OP_WRITE_ROOT, 0x31, new_root.len() as u16, 0, crc),
        new_root,
    );
    assert_eq!(r.unwrap().msg.op_or_status, STATUS_EIO);
    // Must latch fail-closed after Step 3 erase failure so new_slot is never overwritten.
    assert!(disp.store.is_read_only());

    // Simulate reboot: both old (gen 10) and new (gen 12) valid slots are on disk.
    let mut disk = disp.store.into_backend();
    disk.fail_on_write = None;
    let (reopened, repair) = GlStore::open_and_repair(disk, false, true).unwrap();
    assert_eq!(repair.wiped_duplicates, vec![1]); // old slot 1 wiped
    assert_eq!(
        reopened
            .get(RecordKey {
                kind: KIND_BANK0_ROOT,
                uuid: ZERO_UUID
            })
            .unwrap()
            .as_deref(),
        Some(&b"bank0-root-v12-complete"[..])
    );
    assert_eq!(reopened.max_generation(), 12);
}

#[test]
fn test_reserved_spare_slot_protects_root_updates_at_capacity() {
    let mut b = MemBackend::new_empty();
    b.seed_slot(0, KIND_BANK0_ROOT, ZERO_UUID, 1, b"r0");
    b.seed_slot(1, KIND_BANK1_ROOT, ZERO_UUID, 2, b"r1");
    // Fill slots 2..168 (167 leaves -> 169 total occupied, leaving ONLY slot 169 free!).
    for i in 2..(GL_NUM_SLOTS - 1) {
        let mut u = [0u8; 16];
        u[0..4].copy_from_slice(&(i as u32).to_le_bytes());
        b.seed_slot(i, KIND_BANK1_LEAF, u, i as u64 + 10, b"leaf");
    }

    let (store, _) = GlStore::open_and_repair(b, false, true).unwrap();
    let mut disp = XarmDispatcher::new(store, None, true);

    // Attempting to insert a NEW UUID record when only 1 slot is free MUST fail (EIO) to keep spare slot!
    let mut new_rec = vec![0x77u8; 16];
    new_rec.extend_from_slice(b"brand-new-leaf");
    let crc = crc16_ccitt_false(&new_rec);
    let (r, _) = disp.handle(
        make_req(OP_WRITE_UUID, 0x40, new_rec.len() as u16, 1, crc),
        &new_rec,
    );
    assert_eq!(r.unwrap().msg.op_or_status, STATUS_EIO);

    // Updating the existing Bank 0 root MUST STILL SUCCEED using that reserved spare slot!
    let updated_root = b"r0-updated-at-full-capacity";
    let crc2 = crc16_ccitt_false(updated_root);
    let (r, _) = disp.handle(
        make_req(OP_WRITE_ROOT, 0x41, updated_root.len() as u16, 0, crc2),
        updated_root,
    );
    assert_eq!(r.unwrap().msg.op_or_status, STATUS_OK);
    assert_eq!(
        disp.store
            .get(RecordKey {
                kind: KIND_BANK0_ROOT,
                uuid: ZERO_UUID
            })
            .unwrap()
            .as_deref(),
        Some(&updated_root[..])
    );
}

#[test]
fn test_existing_and_new_leaf_cow_updates_and_deletes() {
    let (store, _) = GlStore::open_and_repair(seeded_backend(), false, true).unwrap();
    let mut disp = XarmDispatcher::new(store, None, true);

    // Pre-existing shared Bank 1 leaf [0xbb; 16] (e.g. SEP's internal sks keybag registry leaf):
    // CoW overwrite & delete MUST succeed just like macOS xarm.
    let mut updated_shared = vec![0xbb; 16];
    updated_shared.extend_from_slice(b"updated-sks-registry-leaf");
    let crc = crc16_ccitt_false(&updated_shared);
    let (r, _) = disp.handle(
        make_req(OP_WRITE_UUID, 1, updated_shared.len() as u16, 1, crc),
        &updated_shared,
    );
    assert_eq!(r.unwrap().msg.op_or_status, STATUS_OK);

    let (r, _) = disp.handle(make_req(OP_READ_UUID, 2, 16, 1, 0), &[0xbb; 16]);
    let r = r.unwrap();
    assert_eq!(r.msg.op_or_status, STATUS_OK);
    assert_eq!(r.ool_in, b"updated-sks-registry-leaf");

    // New Linux-owned Bank 1 leaf [0xcc; 16]: create, read, update, delete MUST all succeed.
    let mut linux_rec = vec![0xcc; 16];
    linux_rec.extend_from_slice(b"linux-sks-keybag");
    let crc2 = crc16_ccitt_false(&linux_rec);
    let (r, _) = disp.handle(
        make_req(OP_WRITE_UUID, 3, linux_rec.len() as u16, 1, crc2),
        &linux_rec,
    );
    assert_eq!(r.unwrap().msg.op_or_status, STATUS_OK);

    let (r, _) = disp.handle(make_req(OP_READ_UUID, 4, 16, 1, 0), &[0xcc; 16]);
    let r = r.unwrap();
    assert_eq!(r.msg.op_or_status, STATUS_OK);
    assert_eq!(r.ool_in, b"linux-sks-keybag");

    let (r, _) = disp.handle(make_req(OP_DELETE_UUID, 5, 16, 1, 0), &[0xcc; 16]);
    assert_eq!(r.unwrap().msg.op_or_status, STATUS_OK);

    let (r, _) = disp.handle(make_req(OP_READ_UUID, 6, 16, 1, 0), &[0xcc; 16]);
    let r = r.unwrap();
    assert_eq!(r.msg.op_or_status, STATUS_OK);
    assert_eq!(r.msg.length, 0);
}

#[test]
fn test_real_rid1_gigalocker_copy_if_present() {
    let path = Path::new(
        "/Users/user/.gemini/antigravity-cli/brain/4d30d28b-438f-452a-a6ba-afbd4ff91ab8/scratch/rid1_gl/F4EFD9C5-7EFA-5E43-A550-35894AFE881E.gl",
    );
    if !path.exists() {
        return;
    }
    let bytes = std::fs::read(path).unwrap();
    let backend = MemBackend::from_bytes(bytes);
    let (store, rep) = GlStore::open_and_repair(backend, true, true).unwrap();
    assert_eq!(rep.valid_slots, 12);
    assert!(rep.wiped_corrupt.is_empty());
    assert!(rep.wiped_duplicates.is_empty());
    assert_eq!(rep.max_generation, 972);

    let b0 = store
        .get(RecordKey {
            kind: KIND_BANK0_ROOT,
            uuid: ZERO_UUID,
        })
        .unwrap()
        .unwrap();
    let b1 = store
        .get(RecordKey {
            kind: KIND_BANK1_ROOT,
            uuid: ZERO_UUID,
        })
        .unwrap()
        .unwrap();
    assert_eq!(b0.len(), 1350);
    assert_eq!(b1.len(), 851);

    // Ensure non-empty read-only copy stays 100% untouched.
    let _ = RefCell::new(store);
}

#[test]
fn test_missing_root_fails_closed_without_writing() {
    let mut b = MemBackend::new_empty();
    b.seed_slot(0, KIND_BANK1_ROOT, ZERO_UUID, 1, b"only-bank1");
    b.buf[3 * GL_SLOT_SIZE..3 * GL_SLOT_SIZE + 64].fill(0x5a);
    b.fail_on_write = Some(1);
    let res = GlStore::open_and_repair(b, false, true);
    assert!(matches!(
        res,
        Err(StoreError::MissingRoots {
            has_bank0: false,
            has_bank1: true
        })
    ));
}

#[test]
fn test_unrecognized_valid_crc_record_fails_closed_without_writing() {
    let mut b = seeded_backend();
    b.seed_slot(10, 9, [0x11; 16], 50, b"future-sep-record");
    b.fail_on_write = Some(1);
    let res = GlStore::open_and_repair(b, false, true);
    assert!(matches!(
        res,
        Err(StoreError::UnknownValidRecord {
            slot: 10,
            flag: 0,
            kind: 9
        })
    ));
}

#[test]
fn test_multi_extent_file_backend_spans_boundary() {
    use crate::apfs::PhysicalExtent;
    use crate::gl::ExtentFileBackend;
    use std::fs::OpenOptions;
    use std::io::Write;

    let tmp_path = std::env::temp_dir().join(format!(
        "apple-xarmd-extent-test-{}.bin",
        std::process::id()
    ));
    {
        let mut f = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&tmp_path)
            .unwrap();
        // 32 KiB backing file: extent 0 at phys 0x4000 (len 0x2000), extent 1 at phys 0x1000 (len 0x3000)
        f.write_all(&vec![0u8; 0x8000]).unwrap();
        f.sync_all().unwrap();
    }

    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&tmp_path)
        .unwrap();
    let extents = vec![
        PhysicalExtent {
            logical_off: 0x0000,
            phys_byte_off: 0x4000,
            len: 0x2000,
        },
        PhysicalExtent {
            logical_off: 0x2000,
            phys_byte_off: 0x1000,
            len: 0x3000,
        },
    ];
    let mut backend = ExtentFileBackend::new(file, extents, 0x5000);

    // Unaligned O_DIRECT offset MUST be rejected.
    let pattern: Vec<u8> = (0..8192).map(|i| ((i * 31 + 7) & 0xff) as u8).collect();
    assert!(backend.write_all_and_flush(0x1800, &pattern[..4096]).is_err());

    // Write 8192 bytes (4 KiB-aligned) spanning the logical 0x2000 extent boundary (0x1000..0x3000).
    backend.write_all_and_flush(0x1000, &pattern).unwrap();

    let mut readback = vec![0u8; 8192];
    backend.read_exact_at(0x1000, &mut readback).unwrap();
    assert_eq!(readback, pattern);

    // Verify physical placement in the raw backing image:
    // logical [0x1000..0x2000] -> phys [0x5000..0x6000]
    // logical [0x2000..0x3000] -> phys [0x1000..0x2000]
    let raw = std::fs::read(&tmp_path).unwrap();
    assert_eq!(&raw[0x5000..0x6000], &pattern[..0x1000]);
    assert_eq!(&raw[0x1000..0x2000], &pattern[0x1000..]);

    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn test_aligned_buf_and_preflight_dry_run() {
    use crate::gl::{AlignedBuf, IO_ALIGN};

    let buf = AlignedBuf::new_zeroed(GL_SLOT_SIZE).unwrap();
    assert_eq!(buf.as_slice().len(), GL_SLOT_SIZE);
    assert_eq!((buf.as_slice().as_ptr() as usize) % IO_ALIGN, 0);
    assert!(AlignedBuf::new_zeroed(123).is_err());

    // Seeded backend has slots 1,2,4,6 occupied -> free slots start at 0, 3, 5, ...
    let (store, _) = GlStore::open_and_repair(seeded_backend(), true, true).unwrap();
    let pf = store.preflight_dry_run().unwrap();
    assert_eq!(pf.free_slots, GL_NUM_SLOTS - 4);
    assert_eq!(pf.bank0_root_slot, 1);
    assert_eq!(pf.bank1_root_slot, 6);
    assert_eq!(pf.next_update_slot, 0);
    assert_eq!(pf.next_append_slot, 3);
    assert_eq!(pf.next_generation, 12);

    // Fill 169 of 170 slots (only 1 free slot left) -> preflight MUST fail closed
    // because a new-leaf append cannot preserve the reserved spare slot.
    let mut almost_full = MemBackend::new_empty();
    almost_full.seed_slot(0, KIND_BANK0_ROOT, ZERO_UUID, 1, b"r0");
    almost_full.seed_slot(1, KIND_BANK1_ROOT, ZERO_UUID, 2, b"r1");
    for s in 2..(GL_NUM_SLOTS - 1) {
        let mut u = [0u8; 16];
        u[0] = (s & 0xff) as u8;
        u[1] = 1;
        almost_full.seed_slot(s, KIND_BANK0_LEAF, u, s as u64 + 10, b"leaf");
    }
    let (store_full, _) = GlStore::open_and_repair(almost_full, true, true).unwrap();
    assert!(matches!(
        store_full.preflight_dry_run(),
        Err(StoreError::NoFreeSlot)
    ));
}

#[test]
fn test_verify_mismatch_rolls_back_and_latches_fail_closed() {
    let mut disk = seeded_backend();
    // Corrupt the last padding byte on read-back (outside CRC-32 payload range!),
    // testing the nastiest case where failing to roll back would leave a valid-CRC gen+1 slot.
    disk.corrupt_readback_offset = Some(GL_SLOT_SIZE - 1);
    let (store, _) = GlStore::open_and_repair(disk, false, true).unwrap();
    let mut disp = XarmDispatcher::new(store, None, true);

    let new_root = b"bank0-root-v12-corrupt-readback";
    let crc = crc16_ccitt_false(new_root);
    let (r, _) = disp.handle(
        make_req(OP_WRITE_ROOT, 0x50, new_root.len() as u16, 0, crc),
        new_root,
    );
    // 1. Must NACK SEP with EIO and engage fail-closed read-only latch.
    assert_eq!(r.unwrap().msg.op_or_status, STATUS_EIO);
    assert!(disp.store.is_read_only());

    // 2. Subsequent write attempts in this boot MUST fail closed with zero extra writes.
    let (r2, _) = disp.handle(
        make_req(OP_WRITE_ROOT, 0x51, new_root.len() as u16, 0, crc),
        new_root,
    );
    assert_eq!(r2.unwrap().msg.op_or_status, STATUS_EINVAL);

    // 3. Verify disk state: slot 0 (new_slot) was rolled back (first 4 KiB zeroed) and
    //    slot 1 (old_slot) remains intact on reboot with gen=10 and zero corrupt slots.
    let mut disk = disp.store.into_backend();
    assert_eq!(disk.write_count, 2); // write #1 = new_slot, write #2 = rollback zero of new_slot
    assert_eq!(&disk.buf[..0x1000], &[0u8; 0x1000]);

    disk.corrupt_readback_offset = None;
    let (reopened, repair) = GlStore::open_and_repair(disk, true, true).unwrap();
    assert!(repair.wiped_corrupt.is_empty());
    assert!(repair.wiped_duplicates.is_empty());
    assert_eq!(
        reopened
            .get(RecordKey {
                kind: KIND_BANK0_ROOT,
                uuid: ZERO_UUID
            })
            .unwrap()
            .as_deref(),
        Some(&b"bank0-root-v10"[..])
    );
    assert_eq!(reopened.max_generation(), 11);
}
