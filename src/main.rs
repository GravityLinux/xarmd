// SPDX-License-Identifier: GPL-2.0-or-later
//! apple-xarmd: Clean-room Apple SEP Gigalocker (xarm) userspace storage daemon.
//!
//! Auto-discovers the unique NVMe disk containing `Apple_APFS_ISC` by GPT type
//! GUID, the `apple-sep-xarm` RPMSG endpoint, and `/chosen/apple,apfs-preboot-uuid`.

mod apfs;
mod crc;
mod gl;
mod xarm;

use std::env;
use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::apfs::{discover_isc_block_device, resolve_gigalocker_extents};
use crate::gl::{lock_exclusive_nonblocking, open_block_direct, ExtentFileBackend, GlStore};
use crate::xarm::{parse_uuid_str, XarmDispatcher, XarmMsg, MAX_OOL_FRAME};

const OS_UUID_DT_PATH: &str = "/sys/firmware/devicetree/base/chosen/apple,apfs-preboot-uuid";
const RPMSG_CLASS_DIR: &str = "/sys/class/rpmsg";

fn parse_args() -> Result<(), String> {
    for arg in env::args().skip(1) {
        match arg.as_str() {
            "--help" | "-h" => {
                return Err("Usage: apple-xarmd".to_string());
            }
            other => return Err(format!("unknown argument: {other}\nUsage: apple-xarmd")),
        }
    }
    Ok(())
}

fn discover_xarm_rpmsg() -> io::Result<PathBuf> {
    for entry in fs::read_dir(RPMSG_CLASS_DIR)? {
        let entry = entry?;
        let name_path = entry.path().join("name");
        if let Ok(name) = fs::read_to_string(&name_path) {
            if name.trim() == "apple-sep-xarm" {
                return Ok(Path::new("/dev").join(entry.file_name()));
            }
        }
    }
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        "no /sys/class/rpmsg/rpmsg* device with name 'apple-sep-xarm' found",
    ))
}

fn load_os_uuid(path: &Path) -> Option<[u8; 16]> {
    let raw = fs::read(path).ok()?;
    if raw.len() == 16 {
        let mut u = [0u8; 16];
        u.copy_from_slice(&raw);
        return Some(u);
    }
    parse_uuid_str(&String::from_utf8_lossy(&raw))
}

fn log_line(line: &str) {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    eprintln!("[xarmd {ts:.3}] {line}");
}

fn main() {
    if let Err(msg) = parse_args() {
        eprintln!("{msg}");
        std::process::exit(2);
    }

    // 1. Discover apple-sep-xarm RPMSG endpoint (do not open until .gl preflight passes).
    let rpmsg_path = discover_xarm_rpmsg().unwrap_or_else(|e| {
        eprintln!("failed to find apple-sep-xarm rpmsg device (failing closed): {e}");
        std::process::exit(1);
    });

    // 2. Discover unique NVMe disk containing Apple_APFS_ISC by GPT type GUID.
    let nvme_path = discover_isc_block_device().unwrap_or_else(|e| {
        eprintln!("failed to auto-discover Apple_APFS_ISC block device (failing closed): {e}");
        std::process::exit(1);
    });

    log_line(&format!(
        "starting (o_direct=true, nvme={}, rpmsg={})",
        nvme_path.display(),
        rpmsg_path.display()
    ));

    let nvme_file = open_block_direct(&nvme_path, true).unwrap_or_else(|e| {
        eprintln!("failed to open {} with O_DIRECT: {e}", nvme_path.display());
        std::process::exit(1);
    });
    lock_exclusive_nonblocking(&nvme_file).unwrap_or_else(|e| {
        eprintln!(
            "failed to acquire exclusive flock on {} (another apple-xarmd instance running?): {e}",
            nvme_path.display()
        );
        std::process::exit(1);
    });

    // 3. Resolve .gl physical extents via read-only APFS parsing.
    let resolved = resolve_gigalocker_extents(&nvme_file).unwrap_or_else(|e| {
        eprintln!("APFS .gl pre-flight failed (failing closed): {e}");
        std::process::exit(1);
    });
    log_line(&format!(
        "resolved .gl '{}' size={}B xid={} extents={:?}",
        resolved.filename, resolved.file_size, resolved.container_xid, resolved.extents
    ));

    // 4. Parse all 170 .gl slots, verify CRC-32s, and require both roots before any repair.
    let backend = ExtentFileBackend::new(nvme_file, resolved.extents, resolved.file_size);
    let (store, repair) = GlStore::open_and_repair(backend, true).unwrap_or_else(|e| {
        eprintln!(".gl boot repair / root check failed (failing closed): {e:?}");
        std::process::exit(1);
    });
    log_line(&format!("boot repair complete: {repair:?}"));

    // 5. Startup dry-run preflight: identify next update/append slots and verify O_DIRECT reachability.
    let preflight = store.preflight_dry_run().unwrap_or_else(|e| {
        eprintln!(".gl startup preflight dry-run failed (failing closed): {e}");
        std::process::exit(1);
    });
    log_line(&format!("preflight dry-run OK: {preflight:?}"));

    let os_uuid = load_os_uuid(Path::new(OS_UUID_DT_PATH));
    log_line(&format!(
        "os_uuid={} (from {OS_UUID_DT_PATH})",
        os_uuid
            .map(|u| xarm::format_hex(&u))
            .unwrap_or_else(|| "NONE".to_string())
    ));

    // 6. All preflight checks passed; open RPMSG and start servicing xarm.
    log_line(&format!("opening {}", rpmsg_path.display()));

    let mut rpmsg = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&rpmsg_path)
        .unwrap_or_else(|e| {
            eprintln!("failed to open {}: {e}", rpmsg_path.display());
            std::process::exit(1);
        });

    let mut disp = XarmDispatcher::new(store, os_uuid, true);
    let mut rx_buf = vec![0u8; 8 + MAX_OOL_FRAME];

    loop {
        let n = match rpmsg.read(&mut rx_buf) {
            Ok(0) => {
                log_line("EOF on rpmsg device; exiting cleanly");
                break;
            }
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => {
                log_line(&format!("rpmsg read error: {e}; exiting"));
                std::process::exit(1);
            }
        };

        if n < 8 {
            log_line(&format!("ignoring short rpmsg frame ({n} B)"));
            continue;
        }

        let raw = u64::from_le_bytes(rx_buf[..8].try_into().unwrap());
        let req = XarmMsg::from_u64(raw);
        let ool_out = &rx_buf[8..n];

        let (reply_opt, summary) = disp.handle(req, ool_out);
        log_line(&format!(
            "RX tag={:#04x} op={:#04x} len={} bank={} | {summary}",
            req.tag,
            req.op_or_status,
            req.length,
            req.bank_or_flags & 1
        ));

        if let Some(reply) = reply_opt {
            let frame = reply.to_rpmsg_frame();
            if let Err(e) = rpmsg.write_all(&frame) {
                log_line(&format!("rpmsg write error: {e}; exiting"));
                std::process::exit(1);
            }
            if let Some(old_slot) = reply.post_ack_erase_slot {
                if let Err(e) = disp.store.erase_superseded_slot(old_slot) {
                    log_line(&format!(
                        "post-ACK erase of superseded slot {old_slot} failed (latched fail-closed): {e}"
                    ));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
