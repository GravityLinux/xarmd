// SPDX-License-Identifier: GPL-2.0-or-later
//! apple-xarmd: Clean-room Apple SEP Gigalocker (xarm) userspace storage daemon.
//!
//! Default mode is `--read-only` unless `--allow-writes` is explicitly passed.

mod apfs;
mod crc;
mod gl;
mod xarm;

use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::apfs::{resolve_gigalocker_extents, PhysicalExtent};
use crate::gl::{ExtentFileBackend, GlStore};
use crate::xarm::{parse_uuid_str, XarmDispatcher, XarmMsg, MAX_OOL_FRAME};

const DEFAULT_UUID_PATH: &str = "/sys/firmware/devicetree/base/chosen/apple,apfs-preboot-uuid";
const DEFAULT_NVME_PATH: &str = "/dev/nvme0n1";
const RPMSG_CLASS_DIR: &str = "/sys/class/rpmsg";

struct Config {
    rpmsg_dev: Option<PathBuf>,
    nvme_path: PathBuf,
    gl_file: Option<PathBuf>,
    uuid_path: PathBuf,
    audit_log: Option<PathBuf>,
    read_only: bool,
    protect_foreign_leaves: bool,
}

fn parse_args() -> Result<Config, String> {
    let mut cfg = Config {
        rpmsg_dev: None,
        nvme_path: PathBuf::from(DEFAULT_NVME_PATH),
        gl_file: None,
        uuid_path: PathBuf::from(DEFAULT_UUID_PATH),
        audit_log: None,
        read_only: true,
        protect_foreign_leaves: true,
    };

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--rpmsg" => {
                cfg.rpmsg_dev = Some(PathBuf::from(
                    args.next().ok_or("--rpmsg requires a path")?,
                ));
            }
            "--nvme" => {
                cfg.nvme_path = PathBuf::from(args.next().ok_or("--nvme requires a path")?);
            }
            "--gl-file" => {
                cfg.gl_file = Some(PathBuf::from(
                    args.next().ok_or("--gl-file requires a path")?,
                ));
            }
            "--uuid-file" => {
                cfg.uuid_path = PathBuf::from(args.next().ok_or("--uuid-file requires a path")?);
            }
            "--audit-log" => {
                cfg.audit_log = Some(PathBuf::from(
                    args.next().ok_or("--audit-log requires a path")?,
                ));
            }
            "--read-only" => cfg.read_only = true,
            "--allow-writes" => cfg.read_only = false,
            "--allow-foreign-leaf-writes" => cfg.protect_foreign_leaves = false,
            "--help" | "-h" => {
                return Err(
                    "Usage: apple-xarmd [--rpmsg /dev/rpmsgN] [--nvme /dev/nvme0n1 | --gl-file PATH] \
                     [--uuid-file PATH] [--audit-log PATH] [--read-only | --allow-writes] \
                     [--allow-foreign-leaf-writes]"
                        .to_string(),
                );
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    if cfg.gl_file.is_some() && !cfg.read_only {
        return Err("--gl-file is only permitted with --read-only".to_string());
    }

    Ok(cfg)
}

fn discover_xarm_rpmsg() -> io::Result<PathBuf> {
    for entry in fs::read_dir(RPMSG_CLASS_DIR)? {
        let entry = entry?;
        let name_path = entry.path().join("name");
        if let Ok(name) = fs::read_to_string(&name_path) {
            if name.trim() == "apple-sep-xarm" {
                let dev_name = entry.file_name();
                return Ok(Path::new("/dev").join(dev_name));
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
    let s = String::from_utf8_lossy(&raw);
    parse_uuid_str(&s)
}

fn log_audit(audit: &mut Option<File>, line: &str) {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    eprintln!("[xarmd {ts:.3}] {line}");
    if let Some(f) = audit.as_mut() {
        let _ = writeln!(f, "{{\"ts\":{ts:.6},\"msg\":{line:?}}}");
        let _ = f.sync_data();
    }
}

fn main() {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(2);
        }
    };

    let mut audit = cfg.audit_log.as_ref().map(|p| {
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(p)
            .expect("failed to open audit log")
    });

    log_audit(
        &mut audit,
        &format!(
            "starting (mode={}, protect_foreign_leaves={}, nvme={})",
            if cfg.read_only { "READ-ONLY" } else { "READ-WRITE" },
            cfg.protect_foreign_leaves,
            cfg.nvme_path.display()
        ),
    );

    let backend = if let Some(ref gl_path) = cfg.gl_file {
        let gl_file = OpenOptions::new()
            .read(true)
            .open(gl_path)
            .unwrap_or_else(|e| {
                eprintln!("failed to open {}: {e}", gl_path.display());
                std::process::exit(1);
            });
        let file_size = gl_file
            .metadata()
            .unwrap_or_else(|e| {
                eprintln!("failed to stat {}: {e}", gl_path.display());
                std::process::exit(1);
            })
            .len();
        log_audit(
            &mut audit,
            &format!(
                "using direct read-only .gl file '{}' ({file_size} B)",
                gl_path.display()
            ),
        );
        ExtentFileBackend::new(
            gl_file,
            vec![PhysicalExtent {
                logical_off: 0,
                phys_byte_off: 0,
                len: file_size,
            }],
            file_size,
        )
    } else {
        let nvme_file = OpenOptions::new()
            .read(true)
            .write(!cfg.read_only)
            .open(&cfg.nvme_path)
            .unwrap_or_else(|e| {
                eprintln!("failed to open {}: {e}", cfg.nvme_path.display());
                std::process::exit(1);
            });

        let resolved = resolve_gigalocker_extents(&nvme_file).unwrap_or_else(|e| {
            eprintln!("APFS .gl pre-flight failed (failing closed): {e}");
            std::process::exit(1);
        });
        log_audit(
            &mut audit,
            &format!(
                "resolved .gl '{}' size={}B xid={} extents={:?}",
                resolved.filename, resolved.file_size, resolved.container_xid, resolved.extents
            ),
        );

        ExtentFileBackend::new(nvme_file, resolved.extents, resolved.file_size)
    };
    let (store, repair) =
        GlStore::open_and_repair(backend, cfg.read_only, cfg.protect_foreign_leaves, true)
            .unwrap_or_else(|e| {
                eprintln!(".gl boot repair / root check failed (failing closed): {e:?}");
                std::process::exit(1);
            });
    log_audit(&mut audit, &format!("boot repair complete: {repair:?}"));

    let os_uuid = load_os_uuid(&cfg.uuid_path);
    log_audit(
        &mut audit,
        &format!(
            "os_uuid={} (from {})",
            os_uuid
                .map(|u| xarm::format_hex(&u))
                .unwrap_or_else(|| "NONE".to_string()),
            cfg.uuid_path.display()
        ),
    );

    let rpmsg_path = cfg.rpmsg_dev.unwrap_or_else(|| {
        discover_xarm_rpmsg().unwrap_or_else(|e| {
            eprintln!("failed to find apple-sep-xarm rpmsg device: {e}");
            std::process::exit(1);
        })
    });
    log_audit(&mut audit, &format!("opening {}", rpmsg_path.display()));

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
                log_audit(&mut audit, "EOF on rpmsg device; exiting cleanly");
                break;
            }
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => {
                log_audit(&mut audit, &format!("rpmsg read error: {e}; exiting"));
                std::process::exit(1);
            }
        };

        if n < 8 {
            log_audit(&mut audit, &format!("ignoring short rpmsg frame ({n} B)"));
            continue;
        }

        let raw = u64::from_le_bytes(rx_buf[..8].try_into().unwrap());
        let req = XarmMsg::from_u64(raw);
        let ool_out = &rx_buf[8..n];

        let (reply_opt, summary) = disp.handle(req, ool_out);
        log_audit(
            &mut audit,
            &format!(
                "RX tag={:#04x} op={:#04x} len={} bank={} | {summary}",
                req.tag,
                req.op_or_status,
                req.length,
                req.bank_or_flags & 1
            ),
        );

        if let Some(reply) = reply_opt {
            let frame = reply.to_rpmsg_frame();
            if let Err(e) = rpmsg.write_all(&frame) {
                log_audit(&mut audit, &format!("rpmsg write error: {e}; exiting"));
                std::process::exit(1);
            }
        }
    }
}

#[cfg(test)]
mod tests;
