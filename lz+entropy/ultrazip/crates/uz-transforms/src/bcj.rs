//! Unified executable branch/call/jump filter (x86 E8/E9 and ARM64 BL).
//! Inspired by Igor Pavlov's 7-Zip / LZMA SDK BCJ and PAQ8 E8/E9 filters (simpler bijective
//! Rust implementation; not a port of `Bra86.c`).
//!
//! This module is a thin, safe front door. The actual filters live in
//! [`crate::repr::biject_v2`], so the standalone filter and the `biject_v2` representation
//! always use the exact same code and can never drift apart.

use crate::repr::biject_v2::{bcj_arm64_inverse_inplace, bcj_x86_inverse_inplace};
#[cfg(feature = "encode")]
use crate::repr::biject_v2::{bcj_arm64_forward_inplace, bcj_x86_forward_inplace};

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

/// Slots of a [`Repeats`] table. Few enough to stay in the L1 cache, and enough to hold the
/// functions that a segment calls often.
#[cfg(feature = "encode")]
const SLOTS_LOG2: u32 = 12;

/// Order-0 cost of branch operands, as stored and as a filter would convert them.
///
/// An operand seen before costs a match or a short symbol, a new one costs its bytes: about 2.5
/// bytes more, measured from Turbo L1 to High on 750 segments. So the difference between the
/// repeats after and before the conversion predicts the bytes that the filter saves. Calls to the
/// same function repeat once converted; the zero operands of relocatable code (`.o`, `.a`, `.ko`)
/// repeat only before.
#[cfg(feature = "encode")]
struct Repeats {
    /// Last operand of each slot: as stored, then converted.
    /// Inline, so that a score takes no heap: the fast Turbo levels score every segment.
    slots: [[u32; 2]; 1 << SLOTS_LOG2],
    gain: i64,
}

#[cfg(feature = "encode")]
impl Default for Repeats {
    fn default() -> Self {
        // No operand has more than 26 bits.
        Self { slots: [[u32::MAX; 2]; 1 << SLOTS_LOG2], gain: 0 }
    }
}

#[cfg(feature = "encode")]
impl Repeats {
    /// Counts one branch, given its operand before and after the conversion.
    #[inline(always)]
    fn add(&mut self, stored: u32, converted: u32) {
        let mut seen = |form: usize, v: u32| {
            let slot = &mut self.slots[(v.wrapping_mul(0x9E37_79B1) >> (32 - SLOTS_LOG2)) as usize][form];
            i64::from(std::mem::replace(slot, v) == v)
        };
        self.gain += seen(1, converted) - seen(0, stored);
    }

    /// Repeats won by the conversion of `len` bytes, when they are past the margin: 2.5 KB for
    /// each 4 MiB, and never less than 64 repeats.
    fn worth(&self, len: usize) -> Option<i64> {
        (self.gain > 64 + (len >> 12) as i64).then_some(self.gain)
    }
}

/// Scores no filter, x86 and ARM64 on the parts of one buffer.
#[cfg(feature = "encode")]
#[derive(Default)]
pub struct BranchScore {
    x86: Repeats,
    arm64: Repeats,
    /// `E8`/`E9` bytes, and those of them that the x86 filter converts.
    x86_opcodes: usize,
    x86_branches: usize,
    len: usize,
}

#[cfg(feature = "encode")]
impl BranchScore {
    /// Adds the bytes that the filter would meet at `pos`.
    pub fn add(&mut self, pos: usize, part: &[u8]) {
        self.len += part.len();
        self.add_x86(pos, part);
        let skip = (pos.wrapping_neg() & 3).min(part.len());
        self.add_arm64((pos + skip) / 4, &part[skip..]);
    }

    fn add_x86(&mut self, pos: usize, part: &[u8]) {
        const BLOCK: usize = 32;
        for (b, block) in part.chunks(BLOCK).enumerate() {
            // Opcodes are rare outside code, and this loop is vectorized.
            if block.iter().fold(0, |any, &c| any | u8::from(c & 0xFE == 0xE8)) == 0 {
                continue;
            }
            for (i, _) in block.iter().enumerate().filter(|&(_, &c)| c & 0xFE == 0xE8) {
                self.x86_opcodes += 1;
                let at = b * BLOCK + i;
                if let Some(&[_, r0, r1, r2, 0x00 | 0xFF]) = part[at..].first_chunk() {
                    let rel = u32::from_le_bytes([r0, r1, r2, 0]);
                    self.x86_branches += 1;
                    self.x86.add(rel, rel.wrapping_add((pos + at) as u32) & 0xFF_FFFF);
                }
            }
        }
    }

    fn add_arm64(&mut self, pos: usize, words: &[u8]) {
        for (i, &word) in words.as_chunks().0.iter().enumerate() {
            let inst = u32::from_le_bytes(word);
            if inst & 0x7C00_0000 == 0x1400_0000 {
                let rel = inst & 0x03FF_FFFF;
                self.arm64.add(rel, rel.wrapping_add((pos + i) as u32) & 0x03FF_FFFF);
            }
        }
    }

    /// Net repeated ARM64 branch targets won by the conversion.
    pub fn arm64_gain(&self) -> i64 {
        self.arm64.gain
    }

    /// The filter that saves most, or `None` when neither clears its margin.
    pub fn best(&self) -> Option<BcjKind> {
        match (self.x86.worth(self.len), self.arm64.worth(self.len)) {
            (None, None) => None,
            (x86, arm64) if arm64 > x86 => Some(BcjKind::Arm64),
            _ => Some(BcjKind::X86),
        }
    }

    /// True for executable code. It includes x86 code that no filter helps, like relocatable
    /// objects, which is dense in branches.
    pub fn is_code(&self) -> bool {
        let dense = self.x86_branches >= 64.max(self.len / 1200) && self.x86_branches * 4 >= self.x86_opcodes;
        dense || self.best().is_some()
    }
}

/// Picks the branch filter of a whole segment, or `None` when none pays.
#[cfg(feature = "encode")]
pub fn detect(input: &[u8]) -> Option<BcjKind> {
    let mut score = BranchScore::default();
    score.add(0, input);
    score.best()
}

/// Score of 256 KiB spread over the segment, for the scanner and the fast Turbo levels. Its
/// choice is the one of [`detect`] on all the segments the margin was measured on.
#[cfg(feature = "encode")]
#[inline(always)] // Out of line, the 64 KiB score is copied to the caller.
pub fn sample(input: &[u8]) -> BranchScore {
    const WINDOWS: usize = 16;
    const WINDOW: usize = 16 << 10;
    let mut score = BranchScore::default();
    if input.len() <= WINDOWS * WINDOW {
        score.add(0, input);
    } else {
        for w in 0..WINDOWS {
            let start = (input.len() - WINDOW) / (WINDOWS - 1) * w;
            score.add(start, &input[start..start + WINDOW]);
        }
    }
    score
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

    /// Fake x86 stream: skewed filler bytes plus frequent `E8`/`E9` to 256 functions.
    pub(crate) fn fake_x86(len: usize) -> Vec<u8> {
        let mut seed = 7u32;
        let mut v = Vec::with_capacity(len + 8);
        while v.len() < len {
            let r = lcg(&mut seed);
            if r.is_multiple_of(5) {
                let rel = (lcg(&mut seed) % 256 * 64) as i32 - v.len() as i32;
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

    /// Fake ARM64 stream: a third of the words are `BL` to 256 functions.
    pub(crate) fn fake_arm64(len: usize) -> Vec<u8> {
        let mut seed = 11u32;
        let mut v = Vec::with_capacity(len + 4);
        while v.len() < len {
            let r = lcg(&mut seed);
            let word: u32 = if r.is_multiple_of(3) {
                0x9400_0000 | ((lcg(&mut seed) % 256 * 16).wrapping_sub(v.len() as u32 / 4) & 0x03FF_FFFF)
            } else {
                [0xD503_201Fu32, 0xA9BF_7BFD, 0x9100_03FD, 0xF940_03E0][(r % 4) as usize]
            };
            v.extend_from_slice(&word.to_le_bytes());
        }
        v.truncate(len);
        v
    }

    /// Relocatable x86 code, as in a `.ko` or an `.a`: every call operand waits for the linker.
    pub(crate) fn unlinked_x86(len: usize) -> Vec<u8> {
        let mut v = fake_x86(len);
        let mut i = 0;
        while i + 5 <= len {
            if v[i] & 0xFE == 0xE8 {
                v[i + 1..i + 5].fill(0);
                i += 4;
            }
            i += 1;
        }
        v
    }

    /// Big-endian glyph deltas: one word in eight looks like an ARM64 `B` with a short offset.
    pub(crate) fn fake_glyphs(len: usize) -> Vec<u8> {
        let mut seed = 23u32;
        let mut v = Vec::with_capacity(len + 4);
        while v.len() < len {
            let r = lcg(&mut seed);
            v.extend_from_slice(&[(r >> 3) as u8 % 12, (r >> 9) as u8 % 6, 0, if r % 8 == 0 { 0x14 } else { r as u8 % 9 }]);
        }
        v.truncate(len);
        v
    }
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::test_data::{fake_arm64, fake_glyphs, fake_x86, unlinked_x86};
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
    fn unlinked_code_is_code_without_a_filter() {
        let object = unlinked_x86(300_000);
        assert_eq!(detect(&object), None);
        let score = sample(&object);
        assert_eq!(score.best(), None);
        assert!(score.is_code());
        assert!(score.x86.gain < -1000, "the filter breaks the zero operands: {}", score.x86.gain);
    }

    #[test]
    fn each_architecture_beats_the_other() {
        let (x86, arm64) = (fake_x86(200_000), fake_arm64(200_000));
        // The larger part of a mixed segment wins, whichever comes first.
        for (parts, want) in [
            ([&x86[..], &arm64[..40_000]], BcjKind::X86),
            ([&arm64[..40_000], &x86[..]], BcjKind::X86),
            ([&arm64[..], &x86[..20_000]], BcjKind::Arm64),
            ([&x86[..20_000], &arm64[..]], BcjKind::Arm64),
        ] {
            let mixed = parts.concat();
            assert_eq!(detect(&mixed), Some(want));
            assert_eq!(sample(&mixed).best(), Some(want));
        }
    }

    #[test]
    fn fonts_are_not_arm64_code() {
        let glyphs = fake_glyphs(1 << 20);
        assert_eq!(detect(&glyphs), None);
        assert!(!sample(&glyphs).is_code());
        let alike = glyphs.as_chunks::<4>().0.iter().filter(|w| w[3] & 0x7C == 0x14).count();
        assert!(alike > 1000, "too few words look like branches: {alike}");
    }

    #[test]
    fn code_late_in_a_segment_is_scored() {
        for (code, kind) in [(fake_x86(1 << 20), BcjKind::X86), (fake_arm64(1 << 20), BcjKind::Arm64)] {
            let mut elf = b"\x7fELF".to_vec();
            elf.extend(b"_ZN4llvm5Value7getTypeEv\0".repeat(1 << 17));
            elf.resize(3 << 20, 0);
            elf.extend(&code);
            assert_eq!(detect(&elf), Some(kind));
            assert_eq!(sample(&elf).best(), Some(kind));
        }
    }

    /// `calls` calls to one function, spaced so that every stored operand is new.
    fn calls_to_one_function(len: usize, calls: usize) -> Vec<u8> {
        let mut v = vec![0x90u8; len];
        for i in (0..calls).map(|c| c * 16) {
            v[i] = 0xE8;
            v[i + 1..i + 5].copy_from_slice(&(0x1000 - i as i32).to_le_bytes());
        }
        v
    }

    #[test]
    fn a_filter_needs_more_repeats_than_the_margin() {
        for len in [64 << 10, 1 << 20, 4 << 20] {
            // The first call to a function is not a repeat.
            let margin = 64 + len / 4096;
            assert_eq!(detect(&calls_to_one_function(len, margin + 1)), None, "{len} bytes");
            assert_eq!(detect(&calls_to_one_function(len, margin + 2)), Some(BcjKind::X86), "{len} bytes");
        }
    }

    /// `tar_repr` scores a group in parts: they count as the whole does, but for the branches
    /// that cross from one part to the next.
    #[test]
    fn parts_score_like_the_whole() {
        for code in [fake_x86(200_000), fake_arm64(200_000)] {
            let mut whole = BranchScore::default();
            whole.add(0, &code);
            let mut parts = BranchScore::default();
            let mut pos = 0;
            for part in code.chunks(33_333) {
                parts.add(pos, part);
                pos += part.len();
            }
            assert_eq!(parts.best(), whole.best());
            assert_eq!(parts.len, whole.len);
            let gain = |s: &BranchScore| s.x86.gain.max(s.arm64.gain);
            assert!(gain(&whole).abs_diff(gain(&parts)) <= 16, "{} {}", gain(&whole), gain(&parts));
        }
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
