//! Writes the codewords of a list of tokens.
use super::bits::{BitWriter, Tail, join};
use super::table::Table;
use super::tokens::*;
use crate::common::*;
use crate::cpu::hidden;

/// Appends all tokens of a list, and the literals of the input that belong to it.
#[inline(never)]
pub(crate) fn write(table: &Table, words: &[[u8; 4]], input: &[u8], out: &mut BitWriter) {
    for mut part in parts(words, input) {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if let Some(cpu) = crate::cpu::Avx2::of(crate::cpu::Features::so_far()) {
            write_avx2(cpu, table, &part, out);
            continue;
        }
        if cfg!(any(target_arch = "x86_64", target_arch = "x86")) {
            // One token after the other: x86 CPUs without AVX2 are rare, and this takes much less code.
            write_each(table, &part.0[HEAD..], out);
            while let Some((group, rest)) = part.1.split_first_chunk::<GROUP>() {
                no_unrolling();
                part.1 = rest;
                let (word, bits) = join(group.map(|byte| table[byte as usize]));
                out.append(word & !63 | bits & 63);
            }
        } else {
            write_part(table, &part, out);
        }
    }
}

/// Appends some tokens one after the other.
#[cold]
#[inline(never)]
fn write_each(table: &Table, mut tokens: &[[u8; 4]], out: &mut BitWriter) {
    loop {
        if let Some(mut tail) = out.tail() {
            while let Some((token, rest)) = tokens.split_first() {
                no_unrolling();
                let entry = whole_entry(table, *token);
                if !tail.append((entry, entry)) {
                    break;
                }
                tokens = rest;
            }
            let state = tail.state();
            out.set(state);
        }
        // The output begins or ends here.
        let Some((token, rest)) = tokens.split_first() else { break };
        out.append(whole_entry(table, *token));
        tokens = rest;
    }
}

/// The words of a part, with the tokens behind its head, and the literals that follow them
type Part<'a> = (&'a [[u8; 4]], &'a [u8]);

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
simd_fn! { Avx2 = "avx2,bmi1,bmi2,lzcnt,popcnt";
fn write_avx2(table: &Table, part: &Part, out: &mut BitWriter) { in_groups(table, part, out) }}
// 64-bit ARM has enough registers for it within its caller, where it takes fewer bytes.
#[cfg_attr(not(target_arch = "aarch64"), inline(never))]
fn write_part(table: &Table, part: &Part, out: &mut BitWriter) {
    in_groups(table, part, out);
}

/// x86 CPUs also need some of the words in front of a group of tokens.
const BEFORE: usize = if cfg!(any(target_arch = "x86_64", target_arch = "x86")) { HEAD } else { 0 };

/// Appends 3 tokens at a time, and then 4 literals at a time.
#[inline(always)]
fn in_groups(table: &Table, part: &Part, out: &mut BitWriter) {
    let not_extra = if BEFORE != 0 { hidden(!0 >> 16) } else { 0 };
    let mut words = crate::common::part(part.0, HEAD - BEFORE..);
    loop {
        let mut left = None;
        if let Some(mut tail) = out.tail() {
            while let Some(group) = words.first_chunk::<{ BEFORE + TRIPLE }>() {
                let tokens: &[_; TRIPLE] = group.last_chunk().unwrap();
                let all = join(if BEFORE != 0 {
                    // The extra bits get into the highest 16 bits without a shift, of which many of these CPUs can do only two per
                    // cycle, by reading what begins 6 bytes before them.
                    let bytes = group.as_flattened();
                    let extra = |i: usize| u64::from_le_bytes(*bytes[4 * HEAD - 6 + 4 * i..].first_chunk().unwrap());
                    core::array::from_fn(|i| table[index(&tokens[i])] | extra(i) & !not_extra)
                } else {
                    tokens.map(|token| whole_entry(table, token))
                });
                if unlikely(!Tail::fits(all.1)) {
                    break;
                }
                words = &words[TRIPLE..];
                if !tail.append(all) {
                    left = Some(all);
                    break;
                }
            }
            let state = tail.state();
            out.set(state);
        }
        // Three tokens where the output begins or ends, and one if three have too many bits, or at the end
        out.append(if let Some((word, bits)) = left {
            word & !63 | bits & 63
        } else if let Some(&[.., token]) = words.first_chunk::<{ BEFORE + 1 }>() {
            words = &words[1..];
            whole_entry(table, token)
        } else {
            break;
        });
    }
    write_literals(table, part.1, out);
}

#[inline(always)]
fn write_literals(table: &Table, mut literals: &[u8], out: &mut BitWriter) {
    const { assert!(GROUP * LITLEN_LIMIT as usize <= Tail::MOST as usize) };
    loop {
        if let Some(mut tail) = out.tail() {
            while let Some(group) = literals.first_chunk::<GROUP>() {
                // Shifts are cheaper than four loads, but many x86 CPUs can do only two per cycle.
                let all = u32::from_le_bytes(*group);
                let byte = |i: usize| if BEFORE != 0 { group[i] } else { (all >> (8 * i)) as u8 };
                if !tail.append(join(core::array::from_fn::<_, GROUP, _>(|i| table[byte(i) as usize]))) {
                    break;
                }
                literals = &literals[GROUP..];
            }
            let state = tail.state();
            out.set(state);
        }
        let Some((&byte, rest)) = literals.split_first() else { break };
        out.append(table[byte as usize]);
        literals = rest;
    }
}

/// The entry of a token with its extra bits
#[inline(always)]
fn whole_entry(table: &Table, token: [u8; 4]) -> u64 {
    let token = u32::from_le_bytes(token);
    table[(token >> ENTRY) as usize % ENTRIES] | (token as u64) << 48
}
