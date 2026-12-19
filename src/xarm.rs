// SPDX-License-Identifier: GPL-2.0-or-later
//! Apple SEP `xarm` 11-opcode protocol dispatcher (per SEP_Gigalocker_Specification.md).
//!
//! Wire frame (little-endian 64-bit msg0):
//!   byte  0    [7:0]   : endpoint ID
//!   byte  1    [15:8]  : transaction tag (echoed verbatim in reply)
//!   byte  2    [23:16] : request opcode / reply POSIX errno (0x00 = success)
//!   bytes 3..4 [39:24] : LE u16 OOL payload length
//!   byte  5    [47:40] : bank (bit 0: 0=Bank 0 USER, 1=Bank 1 SEP) / flags
//!   bytes 6..7 [63:48] : LE u16 CRC-16/CCITT-FALSE (on 0x01/0x06 writes)

use std::fmt::Write as _;

use crate::crc::crc16_ccitt_false;
use crate::gl::{
    BlockBackend, GlStore, RecordKey, StoreError, KIND_BANK0_LEAF, KIND_BANK0_ROOT,
    KIND_BANK1_LEAF, KIND_BANK1_ROOT, ZERO_UUID,
};

pub const OP_READ_ROOT: u8 = 0x00;
pub const OP_WRITE_ROOT: u8 = 0x01;
pub const OP_READ_UUID: u8 = 0x05;
pub const OP_WRITE_UUID: u8 = 0x06;
pub const OP_DELETE_UUID: u8 = 0x07;
pub const OP_READY_QUERY: u8 = 0x0e;
pub const OP_GET_OS_UUID: u8 = 0x13;
pub const OP_DISABLE_REG: u8 = 0x1d;
pub const OP_DISABLE_BEGIN: u8 = 0x1e;
pub const OP_DISABLE_ACK: u8 = 0x1f;
pub const OP_ANALYTICS: u8 = 0x21;

pub const STATUS_OK: u8 = 0x00;
pub const STATUS_ENOENT: u8 = 0x02;
pub const STATUS_EIO: u8 = 0x05;
pub const STATUS_EINVAL: u8 = 0x16;

pub const ROOT_PREFIX_LEN: usize = 17;
pub const MAX_ROOT_PAYLOAD: usize = 0x7fef;
pub const MAX_LEAF_PAYLOAD: usize = 0x7ff0;
pub const MAX_OOL_FRAME: usize = 0x8000;

#[derive(Debug, Clone, Copy)]
pub struct XarmMsg {
    pub ep: u8,
    pub tag: u8,
    pub op_or_status: u8,
    pub length: u16,
    pub bank_or_flags: u8,
    pub crc16_or_extra: u16,
}

impl XarmMsg {
    pub fn from_u64(raw: u64) -> Self {
        let b = raw.to_le_bytes();
        Self {
            ep: b[0],
            tag: b[1],
            op_or_status: b[2],
            length: u16::from_le_bytes([b[3], b[4]]),
            bank_or_flags: b[5],
            crc16_or_extra: u16::from_le_bytes([b[6], b[7]]),
        }
    }

    pub fn to_u64(self) -> u64 {
        let len = self.length.to_le_bytes();
        let ex = self.crc16_or_extra.to_le_bytes();
        u64::from_le_bytes([
            self.ep,
            self.tag,
            self.op_or_status,
            len[0],
            len[1],
            self.bank_or_flags,
            ex[0],
            ex[1],
        ])
    }

    pub fn reply(self, status: u8, length: u16, bank_or_flags: u8) -> Self {
        Self {
            ep: self.ep,
            tag: self.tag,
            op_or_status: status,
            length,
            bank_or_flags,
            crc16_or_extra: 0,
        }
    }
}

#[derive(Debug)]
pub struct XarmReply {
    pub msg: XarmMsg,
    pub ool_in: Vec<u8>,
}

impl XarmReply {
    pub fn to_rpmsg_frame(&self) -> Vec<u8> {
        let mut frame = Vec::with_capacity(8 + self.ool_in.len());
        frame.extend_from_slice(&self.msg.to_u64().to_le_bytes());
        frame.extend_from_slice(&self.ool_in);
        frame
    }
}

pub struct XarmDispatcher<B: BlockBackend> {
    pub store: GlStore<B>,
    os_uuid: Option<[u8; 16]>,
    protected_data_access: bool,
}

impl<B: BlockBackend> XarmDispatcher<B> {
    pub fn new(store: GlStore<B>, os_uuid: Option<[u8; 16]>, protected_data_access: bool) -> Self {
        Self {
            store,
            os_uuid,
            protected_data_access,
        }
    }

    /// Process one incoming `xarm` request `(msg0, ool_out)`.
    /// Returns `(Option<XarmReply>, audit_summary)`.
    /// Silent notification opcodes (`0x1d`, `0x1e`, `0x1f`) return `None` (send NO reply).
    pub fn handle(&mut self, req: XarmMsg, ool_out: &[u8]) -> (Option<XarmReply>, String) {
        let bank = req.bank_or_flags & 1;
        let len = req.length as usize;

        match req.op_or_status {
            OP_READY_QUERY => {
                let flag = if self.protected_data_access && !self.store.is_fault_latched() {
                    1
                } else {
                    0
                };
                let reply = XarmReply {
                    msg: req.reply(STATUS_OK, 0, flag),
                    ool_in: Vec::new(),
                };
                (
                    Some(reply),
                    format!("READY_QUERY -> OK (protected_data_access={flag})"),
                )
            }

            OP_GET_OS_UUID => match self.os_uuid {
                Some(u) if u != ZERO_UUID => {
                    // Per spec §1.3: echo request length (0) in bytes 3..4; do NOT set length=16.
                    let reply = XarmReply {
                        msg: req.reply(STATUS_OK, req.length, 0),
                        ool_in: u.to_vec(),
                    };
                    (
                        Some(reply),
                        format!("GET_OS_UUID -> OK ({})", format_hex(&u)),
                    )
                }
                _ => {
                    let reply = XarmReply {
                        msg: req.reply(STATUS_ENOENT, 0, 0),
                        ool_in: Vec::new(),
                    };
                    (Some(reply), "GET_OS_UUID -> ENOENT".to_string())
                }
            },

            OP_READ_ROOT => {
                let kind = if bank == 0 {
                    KIND_BANK0_ROOT
                } else {
                    KIND_BANK1_ROOT
                };
                let key = RecordKey {
                    kind,
                    uuid: ZERO_UUID,
                };
                let mut ool_in = vec![0u8; ROOT_PREFIX_LEN];
                match self.store.get(key) {
                    Ok(Some(payload)) => {
                        if payload.len() > MAX_ROOT_PAYLOAD {
                            return (
                                Some(XarmReply {
                                    msg: req.reply(STATUS_EIO, 0, bank),
                                    ool_in: Vec::new(),
                                }),
                                format!(
                                    "READ_ROOT bank={bank} -> EIO (oversized {})",
                                    payload.len()
                                ),
                            );
                        }
                        ool_in.extend_from_slice(&payload);
                        let total = ool_in.len() as u16;
                        (
                            Some(XarmReply {
                                msg: req.reply(STATUS_OK, total, bank),
                                ool_in,
                            }),
                            format!(
                                "READ_ROOT bank={bank} -> HIT ({total} B = 17 + {} B)",
                                payload.len()
                            ),
                        )
                    }
                    Ok(None) => {
                        // Per spec §1.3: on miss return status=0, length=17 with 17 zero bytes.
                        (
                            Some(XarmReply {
                                msg: req.reply(STATUS_OK, ROOT_PREFIX_LEN as u16, bank),
                                ool_in,
                            }),
                            format!("READ_ROOT bank={bank} -> MISS (17 zero bytes)"),
                        )
                    }
                    Err(err) => {
                        let st = map_store_error(&err);
                        (
                            Some(XarmReply {
                                msg: req.reply(st, 0, bank),
                                ool_in: Vec::new(),
                            }),
                            format!("READ_ROOT bank={bank} -> ERR {st:#04x} ({err})"),
                        )
                    }
                }
            }

            OP_WRITE_ROOT => {
                if len == 0 || len > MAX_ROOT_PAYLOAD || (len >> 4) >= 0x7ff || len > ool_out.len() {
                    return (
                        Some(XarmReply {
                            msg: req.reply(STATUS_EINVAL, 0, bank),
                            ool_in: Vec::new(),
                        }),
                        format!("WRITE_ROOT bank={bank} len={len} -> EINVAL (bad length)"),
                    );
                }
                let payload = &ool_out[..len];
                let calc_crc = crc16_ccitt_false(payload);
                if calc_crc != req.crc16_or_extra {
                    return (
                        Some(XarmReply {
                            msg: req.reply(STATUS_EINVAL, 0, bank),
                            ool_in: Vec::new(),
                        }),
                        format!(
                            "WRITE_ROOT bank={bank} len={len} -> EINVAL (CRC16 mismatch wire={:#06x} calc={:#06x})",
                            req.crc16_or_extra, calc_crc
                        ),
                    );
                }
                let kind = if bank == 0 {
                    KIND_BANK0_ROOT
                } else {
                    KIND_BANK1_ROOT
                };
                let key = RecordKey {
                    kind,
                    uuid: ZERO_UUID,
                };
                match self.store.put(key, payload) {
                    Ok((new_slot, old_slot, gen)) => (
                        Some(XarmReply {
                            msg: req.reply(STATUS_OK, 0, bank),
                            ool_in: Vec::new(),
                        }),
                        format!(
                            "WRITE_ROOT bank={bank} len={len} -> OK (slot {old_slot:?} -> {new_slot}, gen={gen})"
                        ),
                    ),
                    Err(err) => {
                        let st = map_store_error(&err);
                        (
                            Some(XarmReply {
                                msg: req.reply(st, 0, bank),
                                ool_in: Vec::new(),
                            }),
                            format!("WRITE_ROOT bank={bank} len={len} -> ERR {st:#04x} ({err})"),
                        )
                    }
                }
            }

            OP_READ_UUID => {
                if len != 16 || ool_out.len() < 16 {
                    return (
                        Some(XarmReply {
                            msg: req.reply(STATUS_EINVAL, 0, bank),
                            ool_in: Vec::new(),
                        }),
                        format!("READ_UUID bank={bank} len={len} -> EINVAL"),
                    );
                }
                let mut uuid = [0u8; 16];
                uuid.copy_from_slice(&ool_out[..16]);
                let kind = if bank == 0 {
                    KIND_BANK0_LEAF
                } else {
                    KIND_BANK1_LEAF
                };
                let key = RecordKey { kind, uuid };
                match self.store.get(key) {
                    Ok(Some(payload)) => {
                        if payload.len() > MAX_LEAF_PAYLOAD {
                            return (
                                Some(XarmReply {
                                    msg: req.reply(STATUS_EIO, 0, bank),
                                    ool_in: Vec::new(),
                                }),
                                format!(
                                    "READ_UUID bank={bank} {} -> EIO (oversized)",
                                    format_hex(&uuid)
                                ),
                            );
                        }
                        let plen = payload.len() as u16;
                        (
                            Some(XarmReply {
                                msg: req.reply(STATUS_OK, plen, bank),
                                ool_in: payload,
                            }),
                            format!(
                                "READ_UUID bank={bank} {} -> HIT ({plen} B)",
                                format_hex(&uuid)
                            ),
                        )
                    }
                    Ok(None) => (
                        Some(XarmReply {
                            msg: req.reply(STATUS_OK, 0, bank),
                            ool_in: Vec::new(),
                        }),
                        format!("READ_UUID bank={bank} {} -> MISS (0 B)", format_hex(&uuid)),
                    ),
                    Err(err) => {
                        let st = map_store_error(&err);
                        (
                            Some(XarmReply {
                                msg: req.reply(st, 0, bank),
                                ool_in: Vec::new(),
                            }),
                            format!(
                                "READ_UUID bank={bank} {} -> ERR {st:#04x} ({err})",
                                format_hex(&uuid)
                            ),
                        )
                    }
                }
            }

            OP_WRITE_UUID => {
                if len <= 16 || len > MAX_OOL_FRAME || len > ool_out.len() {
                    return (
                        Some(XarmReply {
                            msg: req.reply(STATUS_EINVAL, 0, bank),
                            ool_in: Vec::new(),
                        }),
                        format!("WRITE_UUID bank={bank} len={len} -> EINVAL (bad length)"),
                    );
                }
                let wire_slice = &ool_out[..len];
                let calc_crc = crc16_ccitt_false(wire_slice);
                if calc_crc != req.crc16_or_extra {
                    return (
                        Some(XarmReply {
                            msg: req.reply(STATUS_EINVAL, 0, bank),
                            ool_in: Vec::new(),
                        }),
                        format!(
                            "WRITE_UUID bank={bank} len={len} -> EINVAL (CRC16 mismatch wire={:#06x} calc={:#06x})",
                            req.crc16_or_extra, calc_crc
                        ),
                    );
                }
                let mut uuid = [0u8; 16];
                uuid.copy_from_slice(&wire_slice[..16]);
                if uuid == ZERO_UUID {
                    return (
                        Some(XarmReply {
                            msg: req.reply(STATUS_EINVAL, 0, bank),
                            ool_in: Vec::new(),
                        }),
                        format!("WRITE_UUID bank={bank} -> EINVAL (zero UUID)"),
                    );
                }
                let payload = &wire_slice[16..];
                let kind = if bank == 0 {
                    KIND_BANK0_LEAF
                } else {
                    KIND_BANK1_LEAF
                };
                let key = RecordKey { kind, uuid };
                match self.store.put(key, payload) {
                    Ok((new_slot, old_slot, gen)) => (
                        Some(XarmReply {
                            msg: req.reply(STATUS_OK, 0, bank),
                            ool_in: Vec::new(),
                        }),
                        format!(
                            "WRITE_UUID bank={bank} {} payload={} B -> OK (slot {old_slot:?} -> {new_slot}, gen={gen})",
                            format_hex(&uuid),
                            payload.len()
                        ),
                    ),
                    Err(err) => {
                        let st = map_store_error(&err);
                        (
                            Some(XarmReply {
                                msg: req.reply(st, 0, bank),
                                ool_in: Vec::new(),
                            }),
                            format!(
                                "WRITE_UUID bank={bank} {} -> ERR {st:#04x} ({err})",
                                format_hex(&uuid)
                            ),
                        )
                    }
                }
            }

            OP_DELETE_UUID => {
                if len < 16 || len > MAX_OOL_FRAME || ool_out.len() < 16 {
                    return (
                        Some(XarmReply {
                            msg: req.reply(STATUS_EINVAL, 0, bank),
                            ool_in: Vec::new(),
                        }),
                        format!("DELETE_UUID bank={bank} len={len} -> EINVAL"),
                    );
                }
                let mut uuid = [0u8; 16];
                uuid.copy_from_slice(&ool_out[..16]);
                let kind = if bank == 0 {
                    KIND_BANK0_LEAF
                } else {
                    KIND_BANK1_LEAF
                };
                let key = RecordKey { kind, uuid };
                match self.store.delete(key) {
                    Ok(erased_slot) => (
                        Some(XarmReply {
                            msg: req.reply(STATUS_OK, 0, bank),
                            ool_in: Vec::new(),
                        }),
                        format!(
                            "DELETE_UUID bank={bank} {} -> OK (erased={erased_slot:?})",
                            format_hex(&uuid)
                        ),
                    ),
                    Err(err) => {
                        let st = map_store_error(&err);
                        (
                            Some(XarmReply {
                                msg: req.reply(st, 0, bank),
                                ool_in: Vec::new(),
                            }),
                            format!(
                                "DELETE_UUID bank={bank} {} -> ERR {st:#04x} ({err})",
                                format_hex(&uuid)
                            ),
                        )
                    }
                }
            }

            // One-way silent notifications: MUST NOT send any reply (spec §1.3 & §1.5).
            OP_DISABLE_REG | OP_DISABLE_BEGIN | OP_DISABLE_ACK => {
                let raw = req.to_u64().to_le_bytes();
                let client = String::from_utf8_lossy(&[raw[6], raw[5], raw[4], raw[3]]).into_owned();
                let op_name = match req.op_or_status {
                    OP_DISABLE_REG => "DISABLE_REG",
                    OP_DISABLE_BEGIN => "DISABLE_BEGIN",
                    _ => "DISABLE_ACK",
                };
                (None, format!("{op_name} client='{client}' (silent, no reply)"))
            }

            OP_ANALYTICS => {
                let note = if len == 5 && ool_out.len() >= 5 && ool_out[0] == 1 {
                    let pwn = u32::from_le_bytes([ool_out[1], ool_out[2], ool_out[3], ool_out[4]]);
                    format!("ANALYTICS ver=1 pwn={pwn} -> OK")
                } else {
                    format!("ANALYTICS len={len} (ignored version) -> OK")
                };
                (
                    Some(XarmReply {
                        msg: req.reply(STATUS_OK, 0, 0),
                        ool_in: Vec::new(),
                    }),
                    note,
                )
            }

            unknown => (
                Some(XarmReply {
                    msg: req.reply(STATUS_EINVAL, 0, 0),
                    ool_in: Vec::new(),
                }),
                format!("UNKNOWN_OP {unknown:#04x} -> EINVAL (fail closed)"),
            ),
        }
    }
}

fn map_store_error(err: &StoreError) -> u8 {
    match err {
        StoreError::FaultLatched
        | StoreError::Io(_)
        | StoreError::NoFreeSlot
        | StoreError::VerifyMismatch { .. }
        | StoreError::UnknownValidRecord { .. }
        | StoreError::DirtyDiskState { .. } => STATUS_EIO,
        StoreError::PayloadTooLarge | StoreError::MissingRoots { .. } => STATUS_EINVAL,
    }
}

pub fn format_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// Parse a canonical hyphenated UUID string (e.g. `AC0550D2-6355-4517-A422-6EA04B2231E0`)
/// into 16 big-endian binary bytes.
pub fn parse_uuid_str(s: &str) -> Option<[u8; 16]> {
    let hex: String = s
        .trim_matches(|c: char| c.is_whitespace() || c == '\0')
        .chars()
        .filter(|&c| c != '-')
        .collect();
    if hex.len() != 32 {
        return None;
    }
    let mut out = [0u8; 16];
    for i in 0..16 {
        out[i] = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(out)
}
