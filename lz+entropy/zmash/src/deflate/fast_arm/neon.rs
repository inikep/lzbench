//! The passes with NEON. See `plain.rs` for what they do. In WebAssembly, wasm.rs has the same instructions.
use super::super::table::Constants;
#[cfg(target_arch = "wasm32")]
use super::wasm::*;
use super::*;
use crate::cpu::hidden;
use crate::mem::*;
#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;
use core::hint::cold_path;

/// `N` numbers from a place in a list. The place has to be below the largest power of two that fits in the list, so
/// taking only the bits below it changes nothing, and nothing has to be checked.
#[inline(always)]
fn part_mut<T, const N: usize, const LEN: usize>(list: &mut [T; LEN], at: usize) -> &mut [T; N] {
    debug_assert!(at <= LEN - N);
    list[at & (LEN.next_power_of_two() / 2 - 1)..].first_chunk_mut().unwrap()
}

/// The same for the group of 8 with a number
#[inline(always)]
fn eight<T, const LEN: usize>(list: &[T; LEN], group: usize) -> &[T; 8] {
    debug_assert!(group < LEN / 8);
    &list.as_chunks().0[group & ((LEN / 8).next_power_of_two() / 2 - 1)]
}
#[inline(always)]
fn eight_mut<T, const LEN: usize>(list: &mut [T; LEN], group: usize) -> &mut [T; 8] {
    debug_assert!(group < LEN / 8);
    &mut list.as_chunks_mut().0[group & ((LEN / 8).next_power_of_two() / 2 - 1)]
}

#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
#[inline]
fn halves(v: uint32x4_t) -> uint16x8_t {
    vreinterpretq_u16_u32(v)
}
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
#[inline]
fn bytes(v: uint16x8_t) -> uint8x16_t {
    vreinterpretq_u8_u16(v)
}
/// The bits of those that are all ones, and in the upper byte, how many there are
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
fn bits(v: uint16x8_t) -> usize {
    vaddlvq_u16(vandq_u16(v, load128_16(&[0x101u16, 0x102, 0x104, 0x108, 0x110, 0x120, 0x140, 0x180]))) as usize
}
/// The numbers from 0 to 15. They are the order of all that stay where they are.
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
#[inline]
fn numbers(b: &Batch) -> uint8x16_t {
    load128(&b.constants.orders[0xff])
}
/// Moves some of the numbers to the front.
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
#[inline]
fn pack(v: uint16x8_t, order: uint8x16_t) -> uint16x8_t {
    vreinterpretq_u16_u8(vqtbl1q_u8(bytes(v), order))
}

simd_fn! { Neon = "neon";
pub(super) fn find(
    step: usize,
    b: &Batch,
    base: u32,
    to: usize,
    table: &mut Table,
    work: &mut Work,
) -> usize {
    let orders = &b.constants.orders;
    let Work { hits, slots: all, .. } = work;
    // Each round goes through 8 slots at once. What it does with them has five parts, each of them for another round than the next
    // one, so that a CPU has something to do while it waits for a long chain of results. The last part comes first.
    // The later parts begin with rounds that don't exist. With this, all their offsets are 0, like the one before the first, or
    // too large. When there is nothing to look up, the last of these slots empty an entry of the table. So most of the loop is one
    // piece without branches, and a CPU with short queues always has something of all parts to choose from.
    *all = [Slots { hash: [NONE as u64 * ((1 << 32) + 1); 2], new: [[NONE; 4]; 2], old: [[NONE; 4]; 2] }; 2 * DELAY + 1];
    all[2 * DELAY].new = [[0; 4]; 2];
    let size = 8 * step;
    // From this, the numbers for all lanes come. The compiler would make a constant of each, and those take more room.
    let (all_16, slot) = (numbers(b), vdupq_n_u8(step as u8));
    let pairs = hidden(vzip1q_u8(all_16, all_16));
    let slots = vmull_u8(vget_low_u8(all_16), vget_low_u8(slot));
    let start = vdupq_n_u32(base.wrapping_add(b.from as u32).wrapping_sub(size as u32));
    let (mut p, mut q) = (vaddw_u16(start, vget_low_u16(slots)), vaddw_high_u16(start, slots));
    // The first place of each slot, less `BACK`, for the part that needs it
    let back = BACK + (b.strings >> 31) as usize + (2 * DELAY + 3) * size;
    let mut here = vaddq_u16(slots, vdupq_n_u16(b.from.wrapping_sub(back) as u16));

    // Where the 4 bytes are that begin at the first position of each slot, and the last two of them, for each position
    let fours = [vzip1q_u8(pairs, pairs), vzip2q_u8(pairs, pairs)];
    let places = vreinterpretq_u8_u32(vdupq_n_u32(0x0302_0100 ^ b.strings));
    let four = fours.map(|lanes| vmlaq_u8(places, lanes, slot));
    let first = vmlaq_u8(vreinterpretq_u8_u16(vdupq_n_u16(hidden(0x0302u32) as u16)), pairs, slot);
    let (second, third) = (vaddq_u8(first, vdupq_n_u8(1)), vaddq_u8(first, vdupq_n_u8(2)));
    // 4 copies of the first byte of each number
    let copies = fours.map(|lanes| vaddq_u8(lanes, lanes));
    // If the compiler knows this number, it takes four instructions to subtract it from some places, instead of two.
    let two = vdupq_n_u16(hidden(!1u32) as u16);

    let (mut n, mut set, mut at, mut round) = (0, 0, b.from, 0usize);
    let zero = vdupq_n_u8(0);
    let (mut before, mut distance, mut bytes) = (vreinterpretq_u16_u8(zero), vreinterpretq_u16_u8(zero), uint8x16x2_t(zero, zero));
    let mut places = four;
    // What the round before the last one has found out
    let (mut old_set, mut old_offset) = (0, before);
    while at < to + (2 * DELAY + 3) * size {
        // Puts the hits into the list.
        let shuffle = load128(&orders[old_set & 0xff]);
        store128_16(part_mut::<_, 8, _>(&mut hits.here, n), pack(here, shuffle));
        store128_16(part_mut::<_, 8, _>(&mut hits.there, n), pack(vsubq_u16(here, old_offset), shuffle));
        n += old_set >> 8;
        (old_set, old_offset) = (set, before);
        here = vaddq_u16(here, vdupq_n_u16(size as u16));

        // Which slots have a hit with another offset than the one before. From 1 to 32768, less by 1, isn't negative. What wasn't
        // found is too far away, or an entry of the same place from 4 MB before.
        let slots = &mut all[round.wrapping_sub(1) % (2 * DELAY)];
        let (x, y) = (
            vsubq_u32(load128_32(&slots.new[0]), load128_32(&slots.old[0])),
            vsubq_u32(load128_32(&slots.new[1]), load128_32(&slots.old[1])),
        );
        let offset = vqmovn_high_u32(vqmovn_u32(x), y);
        let same = vceqq_u16(offset, vextq_u16::<7>(before, offset));
        before = offset;
        set = bits(vbicq_u16(vcgezq_s16(vreinterpretq_s16_u16(vsubq_u16(offset, vdupq_n_u16(1)))), same));

        // The hash of the 4 bytes at the position that was picked
        let g = vreinterpretq_u32_u8(vqtbl1q_u8(bytes.0, places[0]));
        let h = vreinterpretq_u32_u8(vqtbl2q_u8(bytes, places[1]));
        let factor = vdupq_n_u32(FACTOR);
        let (g, h) = (vmulq_u32(g, factor), vmulq_u32(h, factor));
        const SHIFT: i32 = POSITION_BITS as i32;
        let wide = vreinterpretq_s16_u16(distance);
        let new = vreinterpretq_u32_s32(vsubw_s16(vreinterpretq_s32_u32(p), vget_low_s16(wide)));
        let other = vreinterpretq_u32_s32(vsubw_high_s16(vreinterpretq_s32_u32(q), wide));
        store128_32(&mut slots.new[0], vsliq_n_u32::<SHIFT>(new, g));
        store128_32(&mut slots.new[1], vsliq_n_u32::<SHIFT>(other, h));
        store128_16(&mut slots.hash, vandq_u16(vuzp2q_u16(halves(g), halves(h)), vdupq_n_u16((b.hash >> 16) as u16)));
        let more = vdupq_n_u32(size as u32);
        (p, q) = (vaddq_u32(p, more), vaddq_u32(q, more));

        // Each slot takes the position with the largest last two bytes. This is minus its distance from the slot's start, and where
        // its 4 bytes are.
        let next: &[[u8; 16]; 2] = w_at(b.window, at);
        // Not every CPU asks for the input early enough by itself. A Cortex-A72 would spend an eighth of level 1's time waiting for it.
        #[cfg(all(target_arch = "aarch64", not(target_vendor = "apple")))]
        fetch_ahead(next.as_flattened().first_chunk().unwrap(), b.window);
        bytes = uint8x16x2_t(load128(&next[0]), load128(&next[1]));
        if step != 1 {
            let key = |places| vreinterpretq_u16_u8(vqtbl2q_u8(bytes, places));
            let (x, y) = (key(first), key(second));
            distance = vcgtq_u16(y, x);
            if step == 3 {
                distance = vbslq_u16(vcgtq_u16(key(third), vmaxq_u16(x, y)), two, distance);
            }
            let place = |i: usize| vsubq_u8(four[i], vqtbl1q_u8(vreinterpretq_u8_u16(distance), copies[i]));
            places = [place(0), place(1)];
        }
        // Looks up what was there and replaces it.
        let is_there = at.wrapping_sub(b.from + (1 + DELAY) * size) < to - b.from;
        let Slots { hash, new, old } =
            &mut all[if is_there { round.wrapping_sub(1 + DELAY) % (2 * DELAY) } else { 2 * DELAY }];
        macro_rules! swap {
            ($($i:literal)*) => { $(
                let index = hash[$i / 4] >> (16 * ($i % 4) + 16 - HASH_BITS) & ((1 << HASH_BITS) - 1);
                old[$i / 4][$i % 4] = core::mem::replace(&mut table[index as usize], new[$i / 4][$i % 4]);
            )* };
        }
        swap!(0 1 2 3 4 5 6 7);
        (at, round) = (at + size, round + 1);
    }
    n
}
}

/// 32 bytes of the window, from a place that has 16 bits, or else only the lowest 16 of them count
#[inline(always)]
fn w_at(w: &Window, at: usize) -> &[[u8; 16]; 2] {
    w[at as u16 as usize..].as_chunks().0.first_chunk().unwrap()
}
/// These numbers for the bytes that differ, and 255 for the others
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
#[inline]
fn differences(x: &[[u8; 16]; 2], y: &[[u8; 16]; 2], reach: [uint8x16_t; 2]) -> [uint8x16_t; 2] {
    [
        vorrq_u8(vceqq_u8(load128(&x[0]), load128(&y[0])), reach[0]),
        vorrq_u8(vceqq_u8(load128(&x[1]), load128(&y[1])), reach[1]),
    ]
}
/// For each `step`: multiplying one of its multiples by this divides that by `step`, and moves the result up by 4 bits. Everything
/// above 16 bits gets lost.
static ONE_SLOT: [u16; 4] = [0, 0x10, 0x8, 0xaab0];

simd_fn! { Neon = "neon";
pub(super) fn compare(b: &Batch, n: usize, hits: &mut Hits) {
    let (w, step) = (b.window, b.step as usize);
    // The bytes that get compared are numbers here, from 255 down and from 127 up by 8, and the smallest one says how far the match
    // reaches. In the first half, its lowest 4 bits are the number of bytes behind the last one that isn't in the match, and in the
    // second half, its highest 5 bits are the last one that is.
    let bytes = numbers(b);
    let ends = [vsubq_u8(vdupq_n_u8(255), bytes), vaddq_u8(vshlq_n_u8::<3>(bytes), vdupq_n_u8(127))];
    let one_slot = vdup_n_u16(ONE_SLOT[step % 4]);
    let (far, mask) = (vdup_n_u16((FAR * step) as u16), vreinterpret_u8_u16(vdup_n_u16(0xf80f)));
    let mut last = vdup_n_u16(hits.here[0]);
    let list = hits.here.as_chunks::<4>().0.iter().zip(hits.there.as_chunks::<4>().0);
    for (to, (here, there)) in hits.reach.as_chunks_mut::<4>().0.iter_mut().zip(list).take(n / 4 + 1) {
        // One load for four places is faster than four loads. It has to be hidden from the compiler that these are parts of it.
        #[cfg(target_pointer_width = "64")]
        let places = |&[a, b, c, d]: &[u16; 4]| {
            hidden(a as usize | (b as usize) << 16 | (c as usize) << 32 | (d as usize) << 48)
        };
        #[cfg(target_pointer_width = "64")]
        let (x, y) = (places(here), places(there));
        let one = |shift: u32| {
            #[cfg(target_pointer_width = "64")]
            let (x, y) = (x >> shift, y >> shift);
            #[cfg(not(target_pointer_width = "64"))]
            let (x, y) = (here[shift as usize / 16] as usize, there[shift as usize / 16] as usize);
            let [x, y] = differences(w_at(w, x), w_at(w, y), ends);
            vpminq_u8(x, y)
        };
        // For each hit, two bytes: the smallest number of each half
        let all = vpminq_u8(vpminq_u8(one(0), one(16)), vpminq_u8(one(32), one(48)));
        let all = vpmin_u8(vget_low_u8(all), vget_high_u8(all));
        let (here, there) = (load64_16(here), load64_16(there));
        let distance = vsub_u16(here, vext_u16::<3>(last, here));
        last = here;
        // Only the upper byte of each number counts here, and in the lower one, these are less than 16.
        let zeros = vclz_u8(vreinterpret_u8_u16(vsub_u16(here, there)));
        let cheaper = vshr_n_u8::<4>(vmul_u8(zeros, vdup_n_u8(CHEAPER)));
        let others = vmla_u16(vreinterpret_u16_u8(cheaper), vmin_u16(distance, far), one_slot);
        store64(to, vbsl_u8(mask, all, vreinterpret_u8_u16(others)));
    }
}
}

/// The three ways that each of 16 lanes remembers
#[derive(Clone, Copy)]
struct Ways {
    reach: [uint8x16_t; 3],
    /// Of the second one and the third one
    more: [uint8x16_t; 2],
}

/// The next hit of 16 lanes, 8 of them in each vector. Returns also whether it was worth it, and after which way.
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
#[inline]
fn next(
    ways: Ways,
    x: uint8x16_t,
    y: uint8x16_t,
    slots: uint8x16_t,
    cost: uint8x16_t,
) -> (Ways, uint8x16_t, uint8x16_t) {
    let (near, far) = (vuzp1q_u8(x, y), vuzp2q_u8(x, y));
    let distance = vqtbl1q_u8(slots, vshrq_n_u8::<4>(near));
    let from = vbicq_u8(vdupq_n_u8(8 * 15), vshlq_n_u8::<3>(near));
    let to = vandq_u8(far, vdupq_n_u8(!7));
    let Ways { reach: [a, b, c], more: [d, e] } = ways;
    let (a, b, c) = (vqsubq_u8(a, distance), vqsubq_u8(b, distance), vqsubq_u8(c, distance));
    let first = vmaxq_u8(a, from);
    let second = vqaddq_u8(vmaxq_u8(b, from), d);
    let third = vqaddq_u8(vmaxq_u8(c, from), e);
    let way = vcgtq_u8(first, second);
    let least = vminq_u8(first, second);
    let way = vbslq_u8(vcgtq_u8(least, third), vdupq_n_u8(-2i8 as u8), way);
    let least = vminq_u8(least, third);
    let value = vqsubq_u8(far, cost);
    let (gain, better) = (vqsubq_u8(value, least), vcgtq_u8(value, least));
    let ways = Ways {
        reach: [vbslq_u8(better, to, a), vbslq_u8(better, a, b), vbslq_u8(better, b, c)],
        more: [vbslq_u8(better, gain, d), vqaddq_u8(vbslq_u8(better, d, e), gain)],
    };
    (ways, better, way)
}

/// The vectors of a row
#[inline(always)]
fn vectors(row: &mut Row) -> &mut [[u8; 16]; 4] {
    row.as_flattened_mut().as_chunks_mut().0.first_chunk_mut().unwrap()
}

simd_fn! { Neon = "neon";
pub(super) fn choose(b: &Batch, hits: &Hits, n: usize, rows: &mut Rows) {
    // The list has one lane after the other. Each row first gets the pairs of its lanes.
    for at in 0..n / 8 {
        let rows = eight_mut(&mut rows.both, at);
        for k in 0..LANES / 4 {
            let lane = |i: usize| load128_16(eight(&hits.reach, at + (4 * k + i) * (n / 8)));
            let lanes = uint16x8x4_t(lane(0), lane(1), lane(2), lane(3));
            macro_rules! put {
                ($($i:literal)*) => { $(store_row::<$i>(&mut rows[$i].as_flattened_mut().as_chunks_mut().0[k], lanes);)* };
            }
            put!(0 1 2 3 4 5 6 7);
        }
    }
    // How many eighths of a literal the distance between two hits is, for each number of slots, with 255 for all from `FAR` on
    let numbers = vsetq_lane_u8::<{ FAR as i32 }>(255, numbers(b));
    let slots = vqshlq_n_u8::<3>(vmulq_u8(numbers, vdupq_n_u8(b.step as u8)));
    let cost = vdupq_n_u8(b.cost as u8);
    let ways = Ways { reach: [vdupq_n_u8(0); 3], more: [vdupq_n_u8(!0); 2] };
    let (mut a, mut b) = (ways, ways);
    for i in 0..n {
        let row = vectors(&mut rows.both[i % (HITS / LANES)]);
        let (better, others, way, other);
        (a, better, way) = next(a, load128(&row[0]), load128(&row[1]), slots, cost);
        (b, others, other) = next(b, load128(&row[2]), load128(&row[3]), slots, cost);
        store128(&mut row[0], better);
        store128(&mut row[1], others);
        store128(&mut row[2], way);
        store128(&mut row[3], other);
    }
}
}

simd_fn! { Neon = "neon";
pub(super) fn trace(n: usize, rows: &mut Rows) {
    let zero = vdupq_n_u8(0);
    let (mut way, mut taken, mut ways, mut others) = (zero, zero, zero, zero);
    // Whether the hit of a row is on the way, and the way before it. After 8 rows, the bits are those of all of them.
    let step = |way: &mut uint8x16_t, taken: &mut uint8x16_t, better: &[u8; 16], next: &[u8; 16], to: &mut [u8; 16]| {
        let better = load128(better);
        let set = vcgtq_s8(vreinterpretq_s8_u8(*way), vreinterpretq_s8_u8(better));
        *way = vbslq_u8(set, load128(next), vsubq_u8(*way, better));
        *taken = vsliq_n_u8::<1>(set, *taken);
        store128(to, *taken);
    };
    for i in (0..n).rev() {
        no_unrolling();
        let row = vectors(&mut rows.both[i % (HITS / LANES)]);
        let ([to, other], []) = rows.taken[i / 8 % (HITS / LANES / 8)].as_chunks_mut() else { unreachable!() };
        step(&mut way, &mut taken, &row[0], &row[2], to);
        step(&mut ways, &mut others, &row[1], &row[3], other);
    }
}
}

simd_fn! { Neon = "neon";
pub(super) fn collect(b: &Batch, to: usize, n: usize, count: usize, work: &mut Work, found: &mut Found) {
    let (Work { hits, rows, chosen, .. }, Constants { orders, ones, .. }) = (work, b.constants);
    let Chosen { here, there, reach, end, long } = chosen;
    // Copy what was chosen, 8 hits at a time.
    let (mut m, mut at, taken) = (0, 0, rows.taken.as_flattened());
    for from in 0..count.div_ceil(8) {
        let set = taken[at % (HITS / 8)] as usize;
        let shuffle = load128(&orders[set]);
        store128_16(part_mut::<_, 8, _>(here, m), pack(load128_16(eight(&hits.here, from)), shuffle));
        store128_16(part_mut::<_, 8, _>(there, m), pack(load128_16(eight(&hits.there, from)), shuffle));
        store128_16(part_mut::<_, 8, _>(reach, m), pack(load128_16(eight(&hits.reach, from)), shuffle));
        m += ones[set] as usize;
        // The next row, or the first one of the next lane
        at += LANES;
        if at >= n / 8 * LANES {
            at -= n / 8 * LANES - 1;
        }
    }
    // What fills the last vector ends where it starts, so it gets left out.
    *part_mut::<_, 8, _>(reach, m) = [[15, 0]; 8];

    // Where they end, and which ones go on
    let number = |i: u16| i as usize & (CHOSEN.next_power_of_two() / 2 - 1);
    let mut count = 0;
    let bytes = numbers(b);
    let mut numbers = vmovl_u8(vget_low_u8(bytes));
    for i in 0..m / 8 + 1 {
        let to = vshrq_n_u16::<11>(load128_16(eight(reach, i)));
        store128_16(eight_mut(end, i), vaddq_u16(load128_16(eight(here, i)), to));
        let set = bits(vceqq_u16(to, vdupq_n_u16(31)));
        store128_16(part_mut::<_, 8, _>(long, count), pack(numbers, load128(&orders[set & 0xff])));
        count += set >> 8;
        numbers = vaddq_u16(numbers, vdupq_n_u16(8));
    }
    // See where those really end. A long match often has others in it. Only the last one of them can go on behind it: the others
    // had a new offset behind them.
    // Which one of the next 32 bytes is the first that isn't the same
    let (next, mut done, mut k) = ([bytes, vaddq_u8(bytes, vdupq_n_u8(16))], 0, 0);
    while k < count {
        let i = number(long[number(k as u16)]);
        k = hidden(k + 1);
        let mut at = end[i] as usize;
        // This has to be a branch: then hardly any match waits for the end of the one before.
        if at <= done {
            cold_path();
            if k < count && end[number(long[number(k as u16)])] as usize <= done {
                continue;
            }
            at = done;
        }
        let far = here[i].wrapping_sub(there[i]) as usize;
        // Whether 32 bytes are the same is a branch, too. So the next ones don't have to wait for that, either.
        while at + 1 < to {
            let [x, y] = differences(w_at(b.window, at + 1), w_at(b.window, at + 1 - far), next);
            let same = vminvq_u8(vminq_u8(x, y));
            if same != 255 {
                at += same as usize;
                break;
            }
            at = hidden(at + 32);
        }
        end[i] = at as u16;
        done = at;
    }

    // Each match starts where all before it have ended, if that is later, and has to have 3 bytes then. These places are the
    // last ones that aren't in the match, or that are in it, so less by 1 than its start and end.
    let (mut most, zero) = (vdupq_n_u16((b.from - 1) as u16), vdupq_n_u16(0));
    let limit = vdupq_n_u16((b.limit - 1) as u16);
    // What makes them places from `floor` on
    let plus = 1u32.wrapping_sub(b.floor as u32);
    let mut next = 1;
    let [found_start, found_end, found_offset] = found.parts::<ROOM>();
    for i in 0..m / 8 + 1 {
        let load = |list: &[u16; CHOSEN]| load128_16(eight(list, i));
        let (place, to, distance) = (load(here), vminq_u16(load(end), limit), vsubq_u16(load(here), load(there)));
        let from = vaddq_u16(place, vbicq_u16(vdupq_n_u16(15), load128_16(eight(reach, i))));
        // The largest end up to each one
        let ends = vmaxq_u16(to, vextq_u16::<7>(zero, to));
        let ends = vmaxq_u16(ends, vextq_u16::<6>(zero, ends));
        let ends = vmaxq_u16(ends, vextq_u16::<4>(zero, ends));
        let ends = vmaxq_u16(ends, vdupq_laneq_u16::<7>(most));
        let from = vmaxq_u16(from, vextq_u16::<7>(most, ends));
        let from = vmaxq_u16(from, vsubq_u16(distance, vdupq_n_u16(plus as u16)));
        most = ends;
        let set = bits(vcgtq_u16(vqsubq_u16(to, from), vdupq_n_u16(2)));
        let shuffle = load128(&orders[set & 0xff]);
        widen(part_mut(found_start, next), pack(from, shuffle), plus);
        widen(part_mut(found_end, next), pack(to, shuffle), plus);
        widen(part_mut(found_offset, next), pack(distance, shuffle), 0);
        next += set >> 8;
    }
    found.count = next - 1;
}
}

/// Puts 8 numbers into a list, with `add` added to each.
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
#[inline]
fn widen(to: &mut [u32; 8], v: uint16x8_t, add: u32) {
    let ([x, y], []) = to.as_chunks_mut::<4>() else { unreachable!() };
    store128_32(x, vaddw_u16(vdupq_n_u32(add), vget_low_u16(v)));
    store128_32(y, vaddw_high_u16(vdupq_n_u32(add), v));
}
