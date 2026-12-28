//! Unified executable branch/call/jump filter (x86 E8/E9 and ARM64 BL).
//!
//! This module is a thin, safe front door. The actual filters live in
//! [`crate::repr::biject_v2`], so the standalone filter and the `biject_v2` representation
//! always use the exact same code and can never drift apart.

use crate::repr::biject_v2::{bcj_arm64_inverse_inplace, bcj_x86_inverse_inplace};
#[cfg(feature = "encode")]
use crate::repr::biject_v2::{self, Mode, bcj_arm64_forward_inplace, bcj_x86_forward_inplace};

/// Executable architecture mode for BCJ filtering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BcjKind {
    X86,
    Arm64,
}

impl BcjKind {
    /// Stable one-byte identifier (never zero) for storing the choice in a header.
    pub const fn id(self) -> u8 {
        match self {
            BcjKind::X86 => 1,
            BcjKind::Arm64 => 2,
        }
    }

    /// Inverse of [`BcjKind::id`]. Returns `None` for unknown identifiers.
    pub const fn from_id(id: u8) -> Option<Self> {
        match id {
            1 => Some(BcjKind::X86),
            2 => Some(BcjKind::Arm64),
            _ => None,
        }
    }
}

/// Converts relative branch targets to absolute ones, in place.
#[cfg(feature = "encode")]
pub fn encode_inplace(kind: BcjKind, buf: &mut [u8]) {
    match kind {
        BcjKind::X86 => bcj_x86_forward_inplace(buf),
        BcjKind::Arm64 => bcj_arm64_forward_inplace(buf),
    }
}

/// Exact inverse of [`encode_inplace`] for the same `kind`.
pub fn decode_inplace(kind: BcjKind, buf: &mut [u8]) {
    match kind {
        BcjKind::X86 => bcj_x86_inverse_inplace(buf),
        BcjKind::Arm64 => bcj_arm64_inverse_inplace(buf),
    }
}

/// Guesses the executable architecture from branch density in the first 256 KiB.
/// Returns `None` for non-executable data and for inputs shorter than 16 KiB.
#[cfg(feature = "encode")]
pub fn detect(input: &[u8]) -> Option<BcjKind> {
    match biject_v2::detect_exec_mode(input)? {
        Mode::BcjX86 => Some(BcjKind::X86),
        Mode::BcjArm64 => Some(BcjKind::Arm64),
        _ => None,
    }
}

/// Detects the architecture and, when one is found, filters `buf` in place and reports which.
#[cfg(feature = "encode")]
pub fn auto_encode_inplace(buf: &mut [u8]) -> Option<BcjKind> {
    let kind = detect(buf)?;
    encode_inplace(kind, buf);
    Some(kind)
}

#[cfg(all(test, feature = "encode"))]
pub(crate) mod test_data {
    fn lcg(seed: &mut u32) -> u32 {
        *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *seed >> 8
    }

    /// Fake x86 stream: skewed filler bytes plus frequent `E8`/`E9` with small rel32 operands.
    pub(crate) fn fake_x86(len: usize) -> Vec<u8> {
        let mut seed = 7u32;
        let mut v = Vec::with_capacity(len + 8);
        while v.len() < len {
            let r = lcg(&mut seed);
            if r.is_multiple_of(5) {
                let rel = (lcg(&mut seed) % 4000) as i32 - 2000;
                v.push(if r.is_multiple_of(2) { 0xE8 } else { 0xE9 });
                v.extend_from_slice(&rel.to_le_bytes());
            } else {
                let b = [0x55u8, 0x89, 0x8B, 0x48, 0x83, 0xC3, 0x90, 0x0F, 0x1F, 0x40][(r % 10) as usize];
                v.push(b);
            }
        }
        v.truncate(len);
        v
    }

    /// Fake ARM64 stream: a third of the words are `BL` with small offsets.
    pub(crate) fn fake_arm64(len: usize) -> Vec<u8> {
        let mut seed = 11u32;
        let mut v = Vec::with_capacity(len + 4);
        while v.len() < len {
            let r = lcg(&mut seed);
            let word: u32 = if r.is_multiple_of(3) {
                0x9400_0000 | (lcg(&mut seed) % 20_000)
            } else {
                [0xD503_201Fu32, 0xA9BF_7BFD, 0x9100_03FD, 0xF940_03E0][(r % 4) as usize]
            };
            v.extend_from_slice(&word.to_le_bytes());
        }
        v.truncate(len);
        v
    }
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::test_data::{fake_arm64, fake_x86};
    use super::*;

    #[test]
    fn x86_roundtrip_and_changes_bytes() {
        let orig = fake_x86(40_000);
        let mut buf = orig.clone();
        encode_inplace(BcjKind::X86, &mut buf);
        assert_ne!(buf, orig, "filter should change call operands");
        decode_inplace(BcjKind::X86, &mut buf);
        assert_eq!(buf, orig);
    }

    #[test]
    fn arm64_roundtrip_and_changes_bytes() {
        let orig = fake_arm64(40_000);
        let mut buf = orig.clone();
        encode_inplace(BcjKind::Arm64, &mut buf);
        assert_ne!(buf, orig);
        decode_inplace(BcjKind::Arm64, &mut buf);
        assert_eq!(buf, orig);
    }

    #[test]
    fn adversarial_overlapping_opcodes_roundtrip() {
        // Dense E8 runs where a rewritten operand byte can itself look like an opcode.
        for len in [0usize, 1, 4, 5, 6, 9, 64, 1000] {
            let mut orig = vec![0xE8u8; len];
            for (i, b) in orig.iter_mut().enumerate() {
                if i % 7 == 4 || i % 11 == 0 {
                    *b = 0xFF;
                }
                if i % 13 == 3 {
                    *b = 0x00;
                }
            }
            let mut buf = orig.clone();
            encode_inplace(BcjKind::X86, &mut buf);
            decode_inplace(BcjKind::X86, &mut buf);
            assert_eq!(buf, orig, "len {len}");
        }
    }

    #[test]
    fn detects_architecture() {
        assert_eq!(detect(&fake_x86(40_000)), Some(BcjKind::X86));
        assert_eq!(detect(&fake_arm64(40_000)), Some(BcjKind::Arm64));
        assert_eq!(detect(&vec![b'a'; 40_000]), None);
        assert_eq!(detect(&fake_x86(1000)), None, "too short to judge");
    }

    #[test]
    fn auto_encode_reports_kind_and_ids_roundtrip() {
        let orig = fake_x86(30_000);
        let mut buf = orig.clone();
        let kind = auto_encode_inplace(&mut buf).expect("x86 detected");
        assert_eq!(BcjKind::from_id(kind.id()), Some(kind));
        decode_inplace(kind, &mut buf);
        assert_eq!(buf, orig);
        assert_eq!(BcjKind::from_id(0), None);
        let mut text = b"plain text".repeat(5000);
        assert_eq!(auto_encode_inplace(&mut text), None);
    }
}
