// SPDX-License-Identifier: GPL-2.0-or-later
//! CRC-16/CCITT-FALSE (xarm write validation) and CRC-32/ISO-HDLC (.gl slot checksum).

/// CRC-16/CCITT-FALSE: poly=0x1021, init=0xffff, refin=false, refout=false, xorout=0x0000.
pub fn crc16_ccitt_false(data: &[u8]) -> u16 {
    let mut crc: u16 = 0xffff;
    for &b in data {
        crc ^= (b as u16) << 8;
        for _ in 0..8 {
            if (crc & 0x8000) != 0 {
                crc = (crc << 1) ^ 0x1021;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

/// Standard CRC-32/ISO-HDLC (IEEE 802.3 / zlib): poly=0xedb88320 (reflected), init=0xffffffff, xorout=0xffffffff.
pub fn crc32_iso_hdlc(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xffff_ffff;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

/// APFS Fletcher-64 block checksum over bytes [8..block.len()].
/// Returns the expected u64 checksum stored at bytes [0..8].
pub fn apfs_fletcher64(block: &[u8]) -> u64 {
    const MOD: u64 = 0xffff_ffff;
    let mut sum1: u64 = 0;
    let mut sum2: u64 = 0;
    for chunk in block[8..].chunks_exact(4) {
        let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as u64;
        sum1 = (sum1 + word) % MOD;
        sum2 = (sum2 + sum1) % MOD;
    }
    let check1 = MOD - ((sum1 + sum2) % MOD);
    let check2 = MOD - ((sum1 + check1) % MOD);
    (check2 << 32) | check1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_crc16_standard_vector() {
        assert_eq!(crc16_ccitt_false(b"123456789"), 0x29b1);
    }

    #[test]
    fn test_crc32_standard_vector() {
        assert_eq!(crc32_iso_hdlc(b"123456789"), 0xcbf4_3926);
    }
}
