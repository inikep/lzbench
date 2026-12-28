//! CRC-32 on 64-bit ARM, with the CRC32 instructions and by folding with PMULL
//!
//! Folding moves a chunk of 16 bytes onto another one of the message, and the CRC stays the same: that's two products
//! with the keys of the distance, and XORs. In the end, all chunks are on the last one, which goes through the CRC32
//! instructions. Chunks that start before the message are made zero there, and the state goes onto its first four
//! bytes.
//!
//! ARM's own cores take eight bytes per cycle with a chain of CRC32X, and fold as many in other units. So long inputs go
//! through both at once: of each 128 or 160 bytes, the last 64 are folded, and the CRC of those before them is the state
//! there. For short ones, the chain alone is best, and cores without PMULL, such as the Cortex-A72, have nothing else.
//!
//! Apple's cores start four PMULLs per cycle, but a CRC32X takes them three cycles. So with Apple's systems, everything
//! from 17 bytes on is folded, except for one of five blocks of long inputs, for which the CRC32 unit has time.
use super::keys;
use crate::common::{load16, load32, load64};
use crate::cpu::{Crc, Features, Pmull};
use crate::mem::{Fixed128, load128};
#[cfg(not(target_vendor = "apple"))]
use crate::{cpu::Sha3, mem::fetch_ahead};
use core::arch::aarch64::*;

/// Everything that comes from memory, so that a function needs one address for all
struct Tables {
    /// The keys that move the first three chunks of a block onto the fourth
    chunks: [Fixed128; 3],
    /// Those that move a block by 128 and by 160 bytes
    #[cfg(not(target_vendor = "apple"))]
    rounds: [Fixed128; 2],
    /// Those that move the second and the third onto the first
    #[cfg(target_vendor = "apple")]
    back: [Fixed128; 2],
    /// Those that move a block by 64 bytes for each entry from here to the end
    #[cfg(target_vendor = "apple")]
    blocks: [Fixed128; 7],
    /// Ones in 64 bytes, and zeros in 64 more. From `64 - r` on, they keep the first `r` bytes.
    #[cfg(target_vendor = "apple")]
    masks: [u8; 128],
    /// x^(8 d - 33) mod P. The entries `d + 8` and `d` are the keys that move a chunk by `d` bytes, up to 64.
    #[cfg(target_vendor = "apple")]
    powers: [u32; 73],
}

static T: Tables = {
    const fn by(bytes: i64) -> Fixed128 {
        Fixed128(keys::fold64(8 * bytes))
    }
    Tables {
        chunks: [by(48), by(32), by(16)],
        #[cfg(not(target_vendor = "apple"))]
        rounds: [by(128), by(160)],
        #[cfg(target_vendor = "apple")]
        back: [by(-16), by(-32)],
        #[cfg(target_vendor = "apple")]
        blocks: [by(448), by(384), by(320), by(256), by(192), by(128), by(64)],
        #[cfg(target_vendor = "apple")]
        masks: {
            let mut t = [0; 128];
            let mut i = 0;
            while i < 64 {
                t[i] = 0xff;
                i += 1;
            }
            t
        },
        #[cfg(target_vendor = "apple")]
        powers: {
            let mut t = [0; 73];
            let mut d = 0;
            while d < 73 {
                t[d] = keys::xpow(8 * d as i64 - 33);
                d += 1;
            }
            t
        },
    }
};

#[target_feature(enable = "neon")]
#[inline]
fn load(c: &[u8; 16]) -> uint64x2_t {
    vreinterpretq_u64_u8(load128(c))
}

/// A state on the first four bytes of a chunk of zeros. As a float, it goes over with one instruction.
#[target_feature(enable = "neon")]
#[inline]
fn low(s: u32) -> uint64x2_t {
    vreinterpretq_u64_f64(vcombine_f64(vcreate_f64(s as u64), vcreate_f64(0)))
}

/// Moves the chunk `x` onto `y`, by the distance of the keys `k`. Where the CPU has EOR3, this takes three instructions.
#[target_feature(enable = "neon,aes")]
#[inline]
fn onto(x: uint64x2_t, k: uint64x2_t, y: uint64x2_t) -> uint64x2_t {
    let lo = vmull_p64(vgetq_lane_u64::<0>(x), vgetq_lane_u64::<0>(k));
    let hi = vmull_high_p64(vreinterpretq_p64_u64(x), vreinterpretq_p64_u64(k));
    let y = veorq_u8(vreinterpretq_u8_u64(y), vreinterpretq_u8_p128(lo));
    veorq_u64(vreinterpretq_u64_u8(y), vreinterpretq_u64_p128(hi))
}

/// The four chunks of a block
type Four = [uint64x2_t; 4];

#[target_feature(enable = "neon")]
#[inline]
fn four(b: &[u8; 64]) -> Four {
    let c = b.as_chunks::<16>().0;
    [load(&c[0]), load(&c[1]), load(&c[2]), load(&c[3])]
}

/// The CRC of a message of which this is the last block, with all that came before it
#[target_feature(enable = "neon,aes,crc")]
#[inline]
fn end([x, y, z, last]: Four) -> u32 {
    let [k3, k2, k1] = &T.chunks;
    last_chunk(onto(x, k3.load(), onto(y, k2.load(), onto(z, k1.load(), last))))
}

/// The same for the last chunk
#[target_feature(enable = "neon,crc")]
#[inline]
fn last_chunk(x: uint64x2_t) -> u32 {
    !__crc32d(__crc32d(0, vgetq_lane_u64::<0>(x)), vgetq_lane_u64::<1>(x))
}

/// Continues the state `s` with some words.
#[target_feature(enable = "crc")]
#[inline]
fn go_on(mut s: u32, words: &[u8]) -> u32 {
    for w in words.as_chunks::<8>().0 {
        s = __crc32d(s, u64::from_le_bytes(*w));
    }
    s
}

/// Continues a CRC with up to 16 bytes. From four on, they go at the end of one or two words, with the state on the first
/// four, so that no branch depends on their number.
#[target_feature(enable = "crc")]
#[inline]
fn tiny(crc: u32, data: &[u8]) -> u32 {
    let n = data.len();
    let mut s = !crc;
    let bits = 8 * n as u32;
    let up = bits.wrapping_neg();
    if n > 8 {
        // What is left of the state if the first word has fewer than four bytes. Two shifts, since one by 64 would be none.
        let more = ((s >> 1) as u64).wrapping_shr(bits - 1) as u32;
        let w = (load64(data, 0) ^ s as u64).wrapping_shl(up);
        return !__crc32d(__crc32d(0, w) ^ more, load64(data, n - 8));
    }
    if n >= 4 {
        let w = (load32(data, 0) as u64).wrapping_shl(up) | (load32(data, n - 4) as u64) << 32;
        return !__crc32d(0, w ^ (s as u64).wrapping_shl(up));
    }
    if n >= 2 {
        s = __crc32h(s, load16(data, 0) as u16);
    }
    if !n.is_multiple_of(2) {
        s = __crc32b(s, data[n - 1]);
    }
    !s
}

/// Continues a CRC on a core without PMULL. The Cortex-A72 fetches too little data by itself, so this asks for some of it early, but
/// for nothing behind the end.
#[cfg(not(target_vendor = "apple"))]
#[target_feature(enable = "crc")]
#[inline(never)]
fn ahead(crc: u32, data: &[u8]) -> u32 {
    let (mut s, mut rest) = (!crc, data);
    while let Some((b, more)) = rest.split_first_chunk::<32>()
        && fetch_ahead(b, more)
    {
        s = go_on(s, b);
        rest = more;
    }
    crate::checksum::crc32(!s, rest)
}

simd_fn! { Crc = "crc";
/// Continues a CRC in the best way for its length. A taken jump costs a Cortex-A76 up to four instructions, so whole blocks go
/// straight through, and what happens less often is out of their way.
#[cfg(not(target_vendor = "apple"))]
fn crc_all(crc: u32, data: &[u8], f: Features) -> u32 {
    if data.len() <= 16 {
        core::hint::cold_path();
        return tiny(crc, data);
    }
    if data.len() >= both::MIN {
        core::hint::cold_path();
        match (Pmull::of(f), Sha3::of(f)) {
            (Some(cpu), new) if new.is_some() || data.len() >= both::MIN_A76 => {
                return both::blocks(cpu, crc, data, new.is_some());
            }
            (None, _) if data.len() >= 1024 => return ahead(crc, data),
            _ => {}
        }
    }
    let mut s = !crc;
    let (mut blocks, odd) = data.as_chunks::<64>();
    if odd.is_empty() {
        while let Some((b, more)) = blocks.split_first() {
            s = go_on(s, b);
            blocks = more;
        }
        return !s;
    }
    core::hint::cold_path();
    // First what is more than whole words, at the end of a word of its own, so that no branch depends on the number of bytes
    let (odd, data8) = data.as_rchunks::<8>();
    if !odd.is_empty() {
        let bits = 8 * odd.len() as u32;
        let w = (load64(data, 0) ^ s as u64).wrapping_shl(bits.wrapping_neg());
        s = __crc32d(0, w) ^ (s as u64 >> bits) as u32;
    }
    let (blocks, rest) = data8.as_flattened().as_chunks::<32>();
    for b in blocks {
        s = go_on(s, b);
    }
    let (pair, word) = rest.as_chunks::<16>();
    if let [w] = pair {
        s = go_on(s, w);
    }
    if let Some(w) = word.first_chunk::<8>() {
        s = go_on(s, w);
    }
    !s
} }

simd_fn! { Crc = "crc";
/// Continues a CRC with up to 16 bytes.
#[cfg(target_vendor = "apple")]
fn crc_tiny(crc: u32, data: &[u8]) -> u32 {
    tiny(crc, data)
} }

/// Continues a CRC in the best way for its length.
#[inline(always)]
pub(super) fn crc_any(cpu: Crc, crc: u32, data: &[u8], f: Features) -> u32 {
    #[cfg(target_vendor = "apple")]
    return match Pmull::of(f) {
        Some(cpu) if !data.is_empty() => folding::crc_pmull(cpu, crc, data),
        // All CPUs of Apple with CRC32 have PMULL, so only empty data comes here.
        _ => data.chunks(16).fold(crc, |crc, c| crc_tiny(cpu, crc, c)),
    };
    #[cfg(not(target_vendor = "apple"))]
    crc_all(cpu, crc, data, f)
}

/// Both units at once
#[cfg(not(target_vendor = "apple"))]
mod both {
    use super::*;
    use crate::common::no_unrolling;
    use crate::cpu::hidden;
    use crate::mem::{short_loop, through_memory};

    /// The shortest input for both: with fewer bytes, the chain alone is as fast on a Neoverse N2.
    pub(super) const MIN: usize = 225;
    /// The same for a Cortex-A76 and other cores without SHA-3, which start one PMULL per cycle and run at most four instructions
    pub(super) const MIN_A76: usize = 480;
    /// With so many bytes behind the first block, rounds have 160 bytes, of which the CRC32 instructions take 96. That is best on a
    /// Neoverse V3, which starts two PMULLs per cycle, and as fast as the others on an N2, but not for shorter inputs.
    const LONG: usize = (16 << 10) - MIN;

    /// Continues the state `s` with a chain of CRC32X for eight bytes or more, two words at a time. The first bytes, up to a
    /// multiple of eight, go at the end of a word, with the state on its first four; what is left of the state if they are
    /// fewer goes on after them.
    #[target_feature(enable = "crc")]
    #[inline]
    fn chain(s: u32, data: &[u8]) -> u32 {
        let mut s = s;
        let (head, words) = data.as_rchunks::<8>();
        if !head.is_empty() {
            let bits = 8 * head.len() as u32;
            let w = (load64(data, 0) ^ s as u64).wrapping_shl(bits.wrapping_neg());
            s = __crc32d(0, w) ^ (s as u64 >> bits) as u32;
        }
        let (single, pairs) = words.as_rchunks::<2>();
        if let [w] = single {
            s = __crc32d(s, u64::from_le_bytes(*w));
        }
        if pairs.is_empty() {
            return s;
        }
        short_loop(pairs);
        for [v, w] in pairs {
            s = __crc32d(__crc32d(s, u64::from_le_bytes(*v)), u64::from_le_bytes(*w));
        }
        s
    }

    simd_fn! { Pmull = "neon,aes,crc";
    /// Continues a CRC with rounds of 128 bytes, of which the last 64 are folded. If the CPU is a `new` one, longer inputs begin with
    /// rounds of 160 bytes.
    pub(super) fn blocks(crc: u32, data: &[u8], new: bool) -> u32 {
        // Here, before the chain, the compiler loads them with one instruction and not into other registers first.
        let k = T.rounds[0].load();
        // The chain takes what is more than whole rounds, and overlaps with the first of them.
        let (first, more) = data.split_at(data.len().wrapping_sub(MIN) % 128 + MIN - 192);
        let s = chain(!crc, first);
        let Some((b, mut rest)) = more.split_first_chunk() else { return !s };
        let mut x = four(b);
        x[0] = veorq_u64(x[0], low(s));
        if new && rest.len() >= LONG {
            core::hint::cold_path();
            let k = vreinterpretq_u64_u8(hidden(vreinterpretq_u8_u64(T.rounds[1].load())));
            // Four of these rounds are as long as five of the others.
            while let Some((group, more)) = rest.split_first_chunk::<640>() {
                for round in group.as_chunks::<160>().0 {
                    no_unrolling();
                    let Some((words, b)) = round.split_last_chunk() else { break };
                    let s = go_on(0, words);
                    for (x, c) in x.iter_mut().zip(four(b)) {
                        *x = onto(*x, k, c);
                    }
                    // A move between the registers takes a unit that a V3 needs for the others.
                    x[0] = veorq_u64(x[0], vreinterpretq_u64_u32(through_memory(s)));
                }
                rest = more;
            }
        }
        while let Some((round, more)) = rest.split_first_chunk::<128>() {
            let Some((words, b)) = round.split_last_chunk::<64>() else { break };
            let s = go_on(0, words);
            // On a Neoverse N2, this takes 3 to 5% longer if all four are loaded first.
            for (x, c) in x.iter_mut().zip(b.as_chunks::<16>().0) {
                *x = onto(*x, k, load(c));
            }
            x[0] = veorq_u64(x[0], low(s));
            rest = more;
        }
        end(x)
    } }
}

/// Folding, with the CRC32 instructions for one of five blocks in the loop
#[cfg(target_vendor = "apple")]
mod folding {
    use super::*;

    #[target_feature(enable = "neon")]
    #[inline]
    fn keys_for(d: usize) -> uint64x2_t {
        let one = |k: u32| vreinterpretq_u64_u32(vsetq_lane_u32::<0>(k, vdupq_n_u32(0)));
        vzip1q_u64(one(T.powers[d + 8]), one(T.powers[d]))
    }

    /// Moves a block onto another one.
    #[target_feature(enable = "neon,aes")]
    #[inline]
    fn all_onto([x0, x1, x2, x3]: Four, k: uint64x2_t, [y0, y1, y2, y3]: Four) -> Four {
        [onto(x0, k, y0), onto(x1, k, y1), onto(x2, k, y2), onto(x3, k, y3)]
    }

    /// The same for the loop, where the four vector units are the limit: they run a PMULL and an EOR as one instruction if
    /// the EOR follows at once and writes the same register.
    #[target_feature(enable = "neon,aes")]
    #[inline]
    fn in_pairs([x0, x1, x2, x3]: Four, k: uint64x2_t, [y0, y1, y2, y3]: Four) -> Four {
        let one = |x, y| {
            let lo = vmull_p64(vgetq_lane_u64::<0>(x), vgetq_lane_u64::<0>(k));
            let hi = vmull_high_p64(vreinterpretq_p64_u64(x), vreinterpretq_p64_u64(k));
            veorq_u64(y, vreinterpretq_u64_u8(veorq_u8(vreinterpretq_u8_p128(lo), vreinterpretq_u8_p128(hi))))
        };
        [one(x0, y0), one(x1, y1), one(x2, y2), one(x3, y3)]
    }

    /// 17 to 63 bytes. The chunks at 0, 16 and 32 are zero from the last one on. The first of them takes the other two, and
    /// moves onto the last one.
    #[target_feature(enable = "neon,aes,crc")]
    #[inline]
    fn short(crc: u32, data: &[u8]) -> Option<u32> {
        let (front, last) = data.split_last_chunk()?;
        let r = front.len();
        let masks = T.masks.get(64 - r..)?.first_chunk::<48>()?.as_chunks::<16>().0;
        let at = |i: usize| {
            let c = data.get((16 * i).min(r)..).and_then(|d| d.first_chunk()).unwrap_or(last);
            vandq_u64(load(c), load(&masks[i]))
        };
        let x = onto(at(2), T.back[1].load(), onto(at(1), T.back[0].load(), at(0)));
        // The state moves by itself, so that a call that waits for it doesn't wait for all of this.
        let k = keys_for(r);
        let s = vreinterpretq_u64_p128(vmull_p64(!crc as u64, vgetq_lane_u64::<0>(k)));
        Some(last_chunk(onto(x, k, veorq_u64(load(last), s))))
    }

    /// 64 bytes or more. What is more than whole blocks moves onto the first one, so that only blocks are left.
    #[target_feature(enable = "neon,aes,crc")]
    #[inline]
    fn long(crc: u32, data: &[u8]) -> Option<u32> {
        let (head, blocks) = data.as_rchunks::<64>();
        let (b, mut blocks) = blocks.split_first()?;
        let mut x = four(b);
        let r = head.len();
        if data.len() == 64 {
            x[0] = veorq_u64(x[0], low(!crc));
            return Some(end(x));
        }
        if r == 0 {
            x[0] = veorq_u64(x[0], low(!crc));
        } else {
            let ([x0, x1, x2, x3], [m0, m1, m2, m3]) =
                (four(data.first_chunk()?), four(T.masks.get(64 - r..)?.first_chunk()?));
            let and = |x, m| vandq_u64(x, m);
            let first = [veorq_u64(and(x0, m0), low(!crc)), and(x1, m1), and(x2, m2), and(x3, m3)];
            x = all_onto(first, keys_for(r), x);
        }
        if blocks.len() >= 8
            && let Some(([p, q, r], rest)) = blocks.split_first_chunk()
        {
            let (mut y, mut z, mut w) = (four(p), four(q), four(r));
            let k = vreinterpretq_u64_u8(load128(const { &keys::fold64(8 * 5 * 64) }));
            let (rounds, rest) = rest.as_chunks();
            for [a, p, q, r, t] in rounds {
                let s = go_on(0, a);
                let mut p = four(p);
                p[0] = veorq_u64(p[0], low(s));
                x = in_pairs(x, k, p);
                y = in_pairs(y, k, four(q));
                z = in_pairs(z, k, four(r));
                w = in_pairs(w, k, four(t));
            }
            let [.., k3, k2, k1] = &T.blocks;
            x = all_onto(x, k3.load(), all_onto(y, k2.load(), all_onto(z, k1.load(), w)));
            blocks = rest;
        }
        // Each of the blocks that are left, up to seven, moves onto the last one at once, so that none waits for another.
        // From the back, their keys always start at the same place.
        if let Some((last, others)) = blocks.split_last() {
            let mut sum = four(last);
            for (b, k) in others.iter().rev().zip(T.blocks.iter().rev()) {
                sum = all_onto(four(b), k.load(), sum);
            }
            x = all_onto(x, T.blocks.get(T.blocks.len() - blocks.len())?.load(), sum);
        }
        Some(end(x))
    }

    simd_fn! { Pmull = "neon,aes,crc";
    /// Continues a CRC.
    pub(super) fn crc_pmull(crc: u32, data: &[u8]) -> u32 {
        let new = if data.len() > 16 {
            if data.len() >= 64 { long(crc, data) } else { short(crc, data) }
        } else {
            return tiny(crc, data);
        };
        new.unwrap_or_else(|| {
            core::hint::cold_path(); // It never comes here.
            crc
        })
    } }
}
