// SPDX-License-Identifier: GPL-2.0-or-later
//! Strictly read-only GPT + APFS extent resolver for the SEP Gigalocker (*.gl) file.
//!
//! Resolves the live physical byte extents of the single `*.gl` file inside
//! Apple_APFS_ISC's `xART` volume (`role == 0x100`) on every boot, verifying
//! pre-flight safety invariants (valid Fletcher-64 metadata checksums, zero
//! snapshots, unencrypted volume, uncompressed/uncloned file, exact single
//! `*.gl` file, contiguous logical coverage).

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use crate::crc::{apfs_fletcher64, crc32_iso_hdlc};
use crate::gl::{open_block_direct, AlignedPage};

const SECTOR_SIZE: u64 = 4096;
const APFS_BLOCK_SIZE: usize = 4096;

/// GPT Type GUID for Apple_APFS_ISC (`69646961-6700-11aa-aa11-00306543ecac`) in mixed-endian GPT layout.
const APPLE_APFS_ISC_GUID: [u8; 16] = [
    0x61, 0x69, 0x64, 0x69, // 69646961 (LE)
    0x00, 0x67, // 6700 (LE)
    0xaa, 0x11, // 11aa (LE)
    0xaa, 0x11, // aa11 (BE)
    0x00, 0x30, 0x65, 0x43, 0xec, 0xac, // 00306543ecac (BE)
];

const NX_MAGIC: &[u8; 4] = b"NXSB";
const APSB_MAGIC: &[u8; 4] = b"APSB";
const VOL_ROLE_XART: u16 = 0x0100;
const APFS_FS_UNENCRYPTED: u64 = 0x1;

const OBJ_TYPE_SHIFT: u32 = 60;
const APFS_TYPE_INODE: u64 = 3;
const APFS_TYPE_FILE_EXTENT: u64 = 8;
const APFS_TYPE_DIR_REC: u64 = 9;
const ROOT_DIR_INO_NUM: u64 = 2;

const BTNODE_ROOT: u16 = 0x1;
const BTNODE_FIXED_KV_SIZE: u16 = 0x4;
const BTREE_NODE_PHYS_SIZE: usize = 56;
const BTREE_INFO_SIZE: usize = 40;

const UF_COMPRESSED: u32 = 0x20;
const INODE_WAS_CLONED: u64 = 0x0000_0010;
const INODE_IS_SPARSE: u64 = 0x0000_0200;
const INODE_WAS_EVER_CLONED: u64 = 0x0000_0400;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhysicalExtent {
    pub logical_off: u64,
    pub phys_byte_off: u64,
    pub len: u64,
}

#[derive(Debug, Clone)]
pub struct ResolvedGigalocker {
    pub filename: String,
    pub file_size: u64,
    pub extents: Vec<PhysicalExtent>,
    pub container_xid: u64,
}

fn le16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}
fn le32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
fn le64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

fn read_block(file: &File, base_byte_off: u64, blk: u64) -> io::Result<[u8; APFS_BLOCK_SIZE]> {
    let mut page = AlignedPage([0u8; APFS_BLOCK_SIZE]);
    let byte_off = base_byte_off
        .checked_add(blk.checked_mul(APFS_BLOCK_SIZE as u64).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "APFS block offset overflow")
        })?)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "partition offset overflow"))?;
    file.read_exact_at(&mut page.0, byte_off)?;
    Ok(page.0)
}

fn verify_apfs_block(buf: &[u8; APFS_BLOCK_SIZE], ctx: &str) -> io::Result<()> {
    let stored = le64(buf, 0);
    let calc = apfs_fletcher64(buf);
    if stored != calc {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("APFS checksum mismatch ({ctx}): stored={stored:#018x} calc={calc:#018x}"),
        ));
    }
    Ok(())
}

/// Find the byte offset of the unique `Apple_APFS_ISC` partition inside a GPT disk.
/// Verifies both the GPT header CRC-32 and the partition entry array CRC-32.
fn find_isc_gpt_partition_offset(file: &File) -> io::Result<u64> {
    // Check GPT header at LBA 1 (4 KiB sectors on Apple NVMe).
    let hdr = read_block(file, 0, 1)?;
    if &hdr[0..8] != b"EFI PART" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "GPT EFI PART signature not found at LBA 1",
        ));
    }

    let hdr_size = le32(&hdr, 12) as usize;
    if hdr_size < 92 || hdr_size > APFS_BLOCK_SIZE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid GPT header size",
        ));
    }
    let stored_hdr_crc = le32(&hdr, 16);
    let mut hdr_for_crc = hdr[..hdr_size].to_vec();
    hdr_for_crc[16..20].fill(0);
    if crc32_iso_hdlc(&hdr_for_crc) != stored_hdr_crc {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "GPT header CRC-32 mismatch",
        ));
    }

    let part_lba = le64(&hdr, 72);
    let num_parts = le32(&hdr, 80) as usize;
    let part_sz = le32(&hdr, 84) as usize;
    let stored_arr_crc = le32(&hdr, 88);
    if part_sz < 128 || num_parts == 0 || num_parts > 1024 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid GPT partition array geometry",
        ));
    }

    let table_bytes = num_parts * part_sz;
    let nblks = table_bytes.div_ceil(APFS_BLOCK_SIZE);
    let mut table = vec![0u8; nblks * APFS_BLOCK_SIZE];
    for i in 0..nblks {
        let b = read_block(file, 0, part_lba + i as u64)?;
        table[i * APFS_BLOCK_SIZE..(i + 1) * APFS_BLOCK_SIZE].copy_from_slice(&b);
    }
    if crc32_iso_hdlc(&table[..table_bytes]) != stored_arr_crc {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "GPT partition array CRC-32 mismatch",
        ));
    }

    let mut found = None;
    for i in 0..num_parts {
        let ent = &table[i * part_sz..(i + 1) * part_sz];
        if ent[0..16] == APPLE_APFS_ISC_GUID {
            let first_lba = le64(ent, 32);
            if found.is_some() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "multiple Apple_APFS_ISC partitions found",
                ));
            }
            found = Some(first_lba * SECTOR_SIZE);
        }
    }

    found.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::NotFound,
            "Apple_APFS_ISC partition not found in GPT",
        )
    })
}

/// Auto-discover the unique whole-disk block device under `/sys/block` whose GPT
/// contains an `Apple_APFS_ISC` partition (`69646961-6700-11aa-aa11-00306543ecac`).
/// Fails closed if zero or more than one matching disk is found.
pub fn discover_isc_block_device() -> io::Result<PathBuf> {
    let mut matches = Vec::new();
    for entry in fs::read_dir("/sys/block")? {
        let entry = entry?;
        // Only inspect hardware-backed block devices (skip loop/ram/zram/dm).
        if !entry.path().join("device").exists() {
            continue;
        }
        let dev_path = Path::new("/dev").join(entry.file_name());
        let Ok(f) = open_block_direct(&dev_path, false) else {
            continue;
        };
        if find_isc_gpt_partition_offset(&f).is_ok() {
            matches.push(dev_path);
        }
    }

    match matches.len() {
        1 => Ok(matches.pop().unwrap()),
        0 => Err(io::Error::new(
            io::ErrorKind::NotFound,
            "no block device with Apple_APFS_ISC GPT partition found",
        )),
        n => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("ambiguous: {n} block devices contain Apple_APFS_ISC: {matches:?}"),
        )),
    }
}

/// Detect whether `file` begins with an APFS NXSB directly or a GPT disk
/// containing `Apple_APFS_ISC`.
fn find_isc_partition_offset(file: &File) -> io::Result<u64> {
    let blk0 = read_block(file, 0, 0)?;
    if &blk0[32..36] == NX_MAGIC && le64(&blk0, 0) == apfs_fletcher64(&blk0) {
        return Ok(0);
    }
    find_isc_gpt_partition_offset(file)
}

fn walk_omap(
    file: &File,
    part_off: u64,
    omap_blk_oid: u64,
    target_oid: u64,
) -> io::Result<Option<(u64, u32)>> {
    let om = read_block(file, part_off, omap_blk_oid)?;
    verify_apfs_block(&om, "omap_phys")?;
    let mut cur_blk = le64(&om, 48); // om_tree_oid

    for _depth in 0..16 {
        let node = read_block(file, part_off, cur_blk)?;
        verify_apfs_block(&node, "omap_btree")?;
        let flags = le16(&node, 32);
        let level = le16(&node, 34);
        let nkeys = le32(&node, 36) as usize;
        if (flags & BTNODE_FIXED_KV_SIZE) == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unexpected variable-size omap B-tree node",
            ));
        }

        let toc_off = BTREE_NODE_PHYS_SIZE + le16(&node, 40) as usize;
        let toc_len = le16(&node, 42) as usize;
        let key_start = toc_off + toc_len;
        let val_end = APFS_BLOCK_SIZE - if (flags & BTNODE_ROOT) != 0 { BTREE_INFO_SIZE } else { 0 };

        let mut best: Option<(u64, u64, u32)> = None;
        for i in 0..nkeys {
            let k_off = le16(&node, toc_off + i * 4) as usize;
            let v_off = le16(&node, toc_off + i * 4 + 2) as usize;
            let k_oid = le64(&node, key_start + k_off);
            let k_xid = le64(&node, key_start + k_off + 8);
            if level == 0 {
                if k_oid == target_oid {
                    let v_pos = val_end - v_off;
                    let sz = le32(&node, v_pos + 4);
                    let paddr = le64(&node, v_pos + 8);
                    if best.map_or(true, |(bx, _, _)| k_xid > bx) {
                        best = Some((k_xid, paddr, sz));
                    }
                }
            } else if k_oid <= target_oid {
                let child_oid = le64(&node, val_end - v_off);
                best = Some((k_oid, child_oid, 0));
            }
        }

        if level == 0 {
            return Ok(best.map(|(_, paddr, sz)| (paddr, sz)));
        }
        match best {
            Some((_, child_blk, _)) => cur_blk = child_blk,
            None => return Ok(None),
        }
    }

    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        "omap B-tree exceeded max depth",
    ))
}

fn collect_fs_leaves(
    file: &File,
    part_off: u64,
    vol_omap_oid: u64,
    paddr: u64,
    depth: u32,
    out: &mut Vec<[u8; APFS_BLOCK_SIZE]>,
) -> io::Result<()> {
    if depth > 16 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "FS B-tree exceeded max depth",
        ));
    }
    let node = read_block(file, part_off, paddr)?;
    verify_apfs_block(&node, "fs_btree")?;
    let flags = le16(&node, 32);
    let level = le16(&node, 34);
    let nkeys = le32(&node, 36) as usize;

    if level == 0 {
        out.push(node);
        return Ok(());
    }

    let toc_off = BTREE_NODE_PHYS_SIZE + le16(&node, 40) as usize;
    let val_end = APFS_BLOCK_SIZE - if (flags & BTNODE_ROOT) != 0 { BTREE_INFO_SIZE } else { 0 };
    for i in 0..nkeys {
        let v_off = if (flags & BTNODE_FIXED_KV_SIZE) != 0 {
            le16(&node, toc_off + i * 4 + 2) as usize
        } else {
            le16(&node, toc_off + i * 8 + 4) as usize
        };
        let child_oid = le64(&node, val_end - v_off);
        let (child_paddr, _) = walk_omap(file, part_off, vol_omap_oid, child_oid)?.ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "missing FS B-tree child in omap")
        })?;
        collect_fs_leaves(file, part_off, vol_omap_oid, child_paddr, depth + 1, out)?;
    }
    Ok(())
}

/// Resolve the live physical extents of the single `*.gl` file in `Apple_APFS_ISC` / `xART`.
pub fn resolve_gigalocker_extents(file: &File) -> io::Result<ResolvedGigalocker> {
    let part_off = find_isc_partition_offset(file)?;

    // 1. Read NXSB at block 0 and scan checkpoint descriptor area for newest valid NXSB.
    let sb0 = read_block(file, part_off, 0)?;
    verify_apfs_block(&sb0, "nxsb0")?;
    if &sb0[32..36] != NX_MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad NXSB magic"));
    }
    let blk_size = le32(&sb0, 36) as usize;
    if blk_size != APFS_BLOCK_SIZE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported APFS block size {blk_size}"),
        ));
    }
    let xp_desc_blocks = le32(&sb0, 104) as u64;
    let xp_desc_base = le64(&sb0, 112);

    let mut best_sb = sb0;
    let mut best_xid = le64(&sb0, 16);
    for i in 0..xp_desc_blocks {
        let b = read_block(file, part_off, xp_desc_base + i)?;
        if &b[32..36] == NX_MAGIC && le64(&b, 0) == apfs_fletcher64(&b) {
            let xid = le64(&b, 16);
            if xid >= best_xid {
                best_xid = xid;
                best_sb = b;
            }
        }
    }

    let omap_oid = le64(&best_sb, 160);

    // 2. Find the single xART volume (role == 0x100).
    let mut xart_asb: Option<[u8; APFS_BLOCK_SIZE]> = None;
    for i in 0..100 {
        let foid = le64(&best_sb, 184 + i * 8);
        if foid == 0 {
            continue;
        }
        let Some((asb_paddr, _)) = walk_omap(file, part_off, omap_oid, foid)? else {
            continue;
        };
        let asb = read_block(file, part_off, asb_paddr)?;
        verify_apfs_block(&asb, "apsb")?;
        if &asb[32..36] != APSB_MAGIC {
            continue;
        }
        let role = le16(&asb, 964);
        if role == VOL_ROLE_XART {
            if xart_asb.is_some() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "multiple xART volumes found",
                ));
            }
            xart_asb = Some(asb);
        }
    }

    let asb = xart_asb.ok_or_else(|| {
        io::Error::new(io::ErrorKind::NotFound, "xART volume (role=0x100) not found")
    })?;

    // 3. Volume-level pre-flight safety assertions (fail closed!).
    let num_snapshots = le64(&asb, 216);
    if num_snapshots != 0 {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("refusing raw-extent access: xART volume has {num_snapshots} snapshot(s)"),
        ));
    }
    let fs_flags = le64(&asb, 264);
    if (fs_flags & APFS_FS_UNENCRYPTED) == 0 {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("refusing raw-extent access: xART volume is encrypted (fs_flags={fs_flags:#x})"),
        ));
    }

    // 4. Walk xART FS root B-tree.
    let vol_omap_oid = le64(&asb, 128);
    let root_tree_oid = le64(&asb, 136);
    let (root_paddr, _) = walk_omap(file, part_off, vol_omap_oid, root_tree_oid)?.ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, "xART root tree missing in omap")
    })?;

    let mut leaves = Vec::new();
    collect_fs_leaves(file, part_off, vol_omap_oid, root_paddr, 0, &mut leaves)?;

    let mut gl_candidates: Vec<(u64, String)> = Vec::new();
    let mut inodes: BTreeMap<u64, (u64, u64, u32)> = BTreeMap::new(); // ino -> (private_id, internal_flags, bsd_flags)
    let mut extents_by_ino: BTreeMap<u64, Vec<PhysicalExtent>> = BTreeMap::new();

    for node in &leaves {
        let flags = le16(node, 32);
        let nkeys = le32(node, 36) as usize;
        if (flags & BTNODE_FIXED_KV_SIZE) != 0 {
            continue;
        }
        let toc_off = BTREE_NODE_PHYS_SIZE + le16(node, 40) as usize;
        let toc_len = le16(node, 42) as usize;
        let key_start = toc_off + toc_len;
        let val_end = APFS_BLOCK_SIZE - if (flags & BTNODE_ROOT) != 0 { BTREE_INFO_SIZE } else { 0 };

        for i in 0..nkeys {
            let k_off = le16(node, toc_off + i * 8) as usize;
            let k_len = le16(node, toc_off + i * 8 + 2) as usize;
            let v_off = le16(node, toc_off + i * 8 + 4) as usize;
            let v_len = le16(node, toc_off + i * 8 + 6) as usize;
            let k = &node[key_start + k_off..key_start + k_off + k_len];
            let v = &node[val_end - v_off..val_end - v_off + v_len];
            if k.len() < 8 {
                continue;
            }
            let oid_type = le64(k, 0);
            let otype = oid_type >> OBJ_TYPE_SHIFT;
            let oid = oid_type & ((1u64 << OBJ_TYPE_SHIFT) - 1);

            match otype {
                APFS_TYPE_DIR_REC if oid == ROOT_DIR_INO_NUM && k.len() >= 12 && v.len() >= 8 => {
                    let nlen = (le32(k, 8) & 0x3ff) as usize;
                    if nlen > 1 && 12 + nlen <= k.len() {
                        let name = String::from_utf8_lossy(&k[12..12 + nlen - 1]).into_owned();
                        let file_id = le64(v, 0);
                        if name.ends_with(".gl") {
                            gl_candidates.push((file_id, name));
                        }
                    }
                }
                APFS_TYPE_INODE if v.len() >= 72 => {
                    let private_id = le64(v, 8);
                    let internal_flags = le64(v, 48);
                    let bsd_flags = le32(v, 68);
                    inodes.insert(oid, (private_id, internal_flags, bsd_flags));
                }
                APFS_TYPE_FILE_EXTENT if k.len() >= 16 && v.len() >= 16 => {
                    let logical_off = le64(k, 8);
                    let len_and_flags = le64(v, 0);
                    let len = len_and_flags & ((1u64 << 56) - 1);
                    let phys_blk = le64(v, 8);
                    let phys_byte_off = part_off
                        .checked_add(phys_blk * APFS_BLOCK_SIZE as u64)
                        .ok_or_else(|| {
                            io::Error::new(io::ErrorKind::InvalidData, "extent offset overflow")
                        })?;
                    extents_by_ino.entry(oid).or_default().push(PhysicalExtent {
                        logical_off,
                        phys_byte_off,
                        len,
                    });
                }
                _ => {}
            }
        }
    }

    // 5. Require EXACTLY ONE *.gl file and validate its inode & extent map.
    if gl_candidates.len() != 1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "expected exactly 1 *.gl file in xART root, found {}",
                gl_candidates.len()
            ),
        ));
    }
    let (gl_ino, filename) = gl_candidates.remove(0);

    let &(private_id, internal_flags, bsd_flags) = inodes.get(&gl_ino).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("missing APFS inode record for .gl file '{filename}' (ino={gl_ino})"),
        )
    })?;
    if (bsd_flags & UF_COMPRESSED) != 0 {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "refusing raw-extent access: .gl file is APFS-compressed",
        ));
    }
    if (internal_flags & (INODE_WAS_CLONED | INODE_WAS_EVER_CLONED)) != 0 {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "refusing raw-extent access: .gl file has clone flag set (internal_flags={internal_flags:#x})"
            ),
        ));
    }
    if (internal_flags & INODE_IS_SPARSE) != 0 {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "refusing raw-extent access: .gl file has INODE_IS_SPARSE set (internal_flags={internal_flags:#x})"
            ),
        ));
    }

    let mut extents = extents_by_ino.remove(&private_id).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, ".gl file has no physical extents")
    })?;
    extents.sort_by_key(|e| e.logical_off);

    // Verify contiguous logical coverage starting at 0, 4 KiB aligned, no gaps or overlaps.
    let mut cursor = 0u64;
    for ext in &extents {
        if ext.logical_off != cursor {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    ".gl extent gap/overlap: expected logical_off={cursor:#x}, got {:#x}",
                    ext.logical_off
                ),
            ));
        }
        if ext.len == 0
            || (ext.len % APFS_BLOCK_SIZE as u64) != 0
            || (ext.phys_byte_off % APFS_BLOCK_SIZE as u64) != 0
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(".gl extent misaligned: {ext:?}"),
            ));
        }
        cursor += ext.len;
    }

    let min_size = (crate::gl::GL_NUM_SLOTS * crate::gl::GL_SLOT_SIZE) as u64;
    if cursor < min_size {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(".gl file too small: {cursor} < {min_size}"),
        ));
    }

    Ok(ResolvedGigalocker {
        filename,
        file_size: cursor,
        extents,
        container_xid: best_xid,
    })
}
