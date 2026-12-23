// SPDX-License-Identifier: MIT
//! Every static-dictionary word that matches at one position.
//!
//! Ports `BrotliFindAllStaticDictionaryMatchesFor` from `c/enc/static_dict.c`,
//! together with the word and bucket tables of `c/enc/static_dict_lut.c`, from
//! the pinned reference (`google/brotli` v1.2.0, commit `028fb5a`). The tables
//! are Google's, distributed under the MIT licence; see
//! `brotli-ffi/vendor/brotli/LICENSE`.
//!
//! The greedy qualities ask the dictionary for one best word. Qualities ten and
//! eleven cannot: their dynamic program prices a copy at every length, so it
//! needs the cheapest word *per length*. That is what this returns: a table
//! indexed by match length, each entry the smallest `(distance << 5) | code`
//! seen at that length, which is the reference's way of preferring the nearest
//! word among equals.
//!
//! The transform cases below are spelled out rather than derived. RFC 7932
//! fixes a hundred and twenty-one transforms, and the reference recognises a
//! chosen subset of them by literal comparison against the bytes that follow
//! the word; reproducing that subset exactly is the only way to reproduce its
//! output.

use super::{
    BUILTIN_OFFSETS_BY_LENGTH, BUILTIN_SIZE_BITS_BY_LENGTH, BUILTIN_WORDS, CUTOFF_TRANSFORMS,
    MAX_STATIC_DICTIONARY_MATCH_LEN, common_prefix_len,
};
use crate::cast::{low_u32, u32_to_usize, u64_low_usize, usize_low_u32};
use crate::shared::constants::HASH_MUL32;
use crate::simd::Simd;
#[cfg(test)]
use crate::simd::u8x32;

mod suffixes;

use suffixes::Hit;

/// Value marking "no word of this length matched" (`kInvalidMatch`).
pub(crate) const INVALID_MATCH: u32 = 0x0FFF_FFFF;

/// Number of buckets in the word lookup (`..._LUT_NUM_BUCKETS`).
const NUM_BUCKETS: usize = 32_768;

/// Number of entries in the word lookup (`..._LUT_NUM_ITEMS`).
const NUM_ITEMS: usize = 31_705;

/// Bucket heads, little-endian (`kStaticDictionaryBuckets`).
///
/// A bucket of zero is empty; otherwise it indexes [`WORD_ITEMS`].
static BUCKETS: &[u8; 2 * NUM_BUCKETS] = include_bytes!("lut_buckets.bin");

/// Word entries, four bytes each (`kStaticDictionaryWords`).
///
/// Byte zero is the word length with the high bit set on the last entry of a
/// bucket, byte one the transform id, bytes two and three the word index.
static WORD_ITEMS: &[u8; 4 * NUM_ITEMS] = include_bytes!("lut_words.bin");

/// Transform id of `BROTLI_TRANSFORM_UPPERCASE_FIRST`.
const TRANSFORM_UPPERCASE_FIRST: u8 = 10;

/// One entry of the word lookup (`DictWord`).
#[derive(Copy, Clone, Debug)]
struct DictWord {
    /// Length of the word.
    len: usize,
    /// Transform applied before matching: identity, uppercase-first or
    /// uppercase-all.
    transform: u8,
    /// Index of the word among those of its length.
    idx: usize,
    /// Whether this is the last entry of its bucket.
    last: bool,
}

/// Reads entry `index` of the word lookup.
#[inline]
fn item(index: usize) -> Option<DictWord> {
    let chunk = WORD_ITEMS
        .get(index.saturating_mul(4)..)
        .and_then(<[u8]>::first_chunk::<4>)?;
    let &[len, transform, idx_low, idx_high] = chunk;
    Some(DictWord {
        len: usize::from(len & 0x1F),
        transform,
        idx: usize::from(u16::from_le_bytes([idx_low, idx_high])),
        last: len & 0x80 != 0,
    })
}

/// Returns the bucket the four bytes at the start of `data` hash into.
///
/// Mirrors `Hash15`; unlike the shallow probe's `Hash14`, this keeps fifteen
/// bits.
#[inline]
fn hash15(data: &[u8]) -> usize {
    let word = match data.first_chunk::<4>() {
        Some(chunk) => u32::from_le_bytes(*chunk),
        None => 0,
    };
    u32_to_usize(word.wrapping_mul(HASH_MUL32) >> (32 - 15))
}

/// Returns the head entry of `data`'s bucket, or `None` when it is empty.
#[inline]
fn bucket_head(data: &[u8]) -> Option<usize> {
    let chunk = BUCKETS
        .get(hash15(data).saturating_mul(2)..)
        .and_then(<[u8]>::first_chunk::<2>)?;
    let offset = usize::from(u16::from_le_bytes(*chunk));
    (offset != 0).then_some(offset)
}

/// Returns where word `idx` among those of length `len` starts.
#[inline]
fn word_offset(len: usize, idx: usize) -> Option<usize> {
    Some(u32_to_usize(*BUILTIN_OFFSETS_BY_LENGTH.get(len)?).saturating_add(len.saturating_mul(idx)))
}

/// Returns the bytes of word `idx` among those of length `len`.
#[inline]
fn word(len: usize, idx: usize) -> Option<&'static [u8]> {
    let offset = word_offset(len, idx)?;
    BUILTIN_WORDS.get(offset..offset.checked_add(len)?)
}

/// How a word's letters are cased before it is compared.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Case {
    Identity,
    UppercaseFirst,
    UppercaseAll,
}

/// Compares the 32 dictionary bytes from `offset` with the first 32 of
/// `data` after casing them, returning one bit per agreeing byte.
///
/// Every word is at most [`MAX_STATIC_DICTIONARY_MATCH_LEN`] bytes, so the
/// agreeing prefix of a whole word is the mask's trailing ones. `None` when
/// either side holds fewer than 32 bytes (the last words of the dictionary,
/// or the end of the input), which the scalar comparison then handles.
#[expect(
    clippy::inline_always,
    reason = "measured at quality 11: plain #[inline] here costs more instructions \
              (+1.3% on text, +1.5% on random data)"
)]
#[inline(always)]
fn agreeing_lanes<S: Simd>(simd: S, offset: usize, data: &[u8], case: Case) -> Option<u32> {
    let _ = simd;
    let word = BUILTIN_WORDS.get(offset..)?.first_chunk::<32>()?;
    let data = data.first_chunk::<32>()?;
    let (words, _) = word.as_chunks::<8>();
    let (data_words, _) = data.as_chunks::<8>();
    // Words are taken last first so each shift is by a constant.
    let mut bits = 0u32;
    for (k, (w, d)) in words.iter().zip(data_words).enumerate().rev() {
        let w = u64::from_le_bytes(*w);
        let flip = match case {
            Case::UppercaseAll => lowercase_bits(w) >> 2,
            Case::UppercaseFirst if k == 0 => (lowercase_bits(w) >> 2) & 0x20,
            Case::Identity | Case::UppercaseFirst => 0,
        };
        bits = (bits << 8) | equal_bytes(w ^ flip, u64::from_le_bytes(*d));
    }
    Some(bits)
}

/// Bit 7 of each byte of the result is set where that byte of `word` is an
/// ASCII lowercase letter (`a..=z`). Exact for every byte value: a byte with
/// bit 7 set is never a letter, and for the others the two additions cannot
/// carry into the next byte.
// Measured with the per-word comparisons that call it: plain #[inline]
// costs about 3% more instructions at quality 11 on text (target/work/t4).
#[inline(always)]
const fn lowercase_bits(word: u64) -> u64 {
    const HIGH: u64 = 0x8080_8080_8080_8080;
    let low7 = word & !HIGH;
    // Bit 7 set where the byte is at least b'a' (0x61), resp. past b'z' (0x7a).
    let at_least_a = low7.wrapping_add(0x1F1F_1F1F_1F1F_1F1F);
    let past_z = low7.wrapping_add(0x0505_0505_0505_0505);
    at_least_a & !past_z & !word & HIGH
}

/// Bit `i` of the result (of 8) is set where byte `i` of `a` equals byte `i`
/// of `b`. Exact: the zero-byte test below has no false positives.
// Measured with the per-word comparisons that call it: plain #[inline]
// costs about 3% more instructions at quality 11 on text (target/work/t4).
#[inline(always)]
const fn equal_bytes(a: u64, b: u64) -> u32 {
    const HIGH: u64 = 0x8080_8080_8080_8080;
    let diff = a ^ b;
    // Bit 7 set exactly where the byte of `diff` is nonzero.
    let nonzero = ((diff & !HIGH).wrapping_add(!HIGH) | diff) & HIGH;
    let differing = nonzero.wrapping_mul(0x0002_0408_1020_4081) >> 56;
    low_u32(!differing & 0xFF)
}

/// Returns how many words of length `len` the dictionary holds.
#[inline]
fn words_of_length(len: usize) -> usize {
    match BUILTIN_SIZE_BITS_BY_LENGTH.get(len) {
        Some(&bits) => 1usize << bits,
        None => 0,
    }
}

/// Records that a word of `len` bytes matched, if it beats what is there.
///
/// Mirrors `AddMatch`. The packed value puts the distance above the length
/// code, so taking the minimum prefers the nearest word and, among equally near
/// ones, the smaller code.
#[inline]
fn add_match(distance: usize, len: usize, len_code: usize, matches: &mut [u32]) {
    // As C's `(uint32_t)distance`; dictionary distances fit u32.
    let packed = (usize_low_u32(distance) << 5).saturating_add(usize_low_u32(len_code));
    if let Some(slot) = matches.get_mut(len) {
        *slot = (*slot).min(packed);
    }
}

/// Returns how many leading bytes of word `(len, id)` agree with `data`.
///
/// Mirrors `DictMatchLength`.
#[inline]
fn dict_match_length<S: Simd>(simd: S, data: &[u8], id: usize, len: usize, maxlen: usize) -> usize {
    let Some(word) = word(len, id) else {
        return 0;
    };
    let limit = len.min(maxlen);
    if let Some(lanes) =
        word_offset(len, id).and_then(|offset| agreeing_lanes(simd, offset, data, Case::Identity))
    {
        return u32_to_usize(lanes.trailing_ones()).min(limit);
    }
    common_prefix_len(word, data, limit)
}

/// Returns whether the transformed word `w` matches the start of `data`.
///
/// Mirrors `IsMatch`. The lookup table only ever carries ASCII-uppercasable
/// words for the two case transforms, so uppercasing is the plain bit flip.
#[expect(
    clippy::inline_always,
    reason = "measured at quality 11: plain #[inline] here costs more instructions \
              (+3.2% on text, +2.2% on random data)"
)]
#[inline(always)]
fn is_match<S: Simd>(simd: S, w: DictWord, data: &[u8], max_length: usize) -> bool {
    if w.len > max_length {
        return false;
    }
    let Some(dict) = word(w.len, w.idx) else {
        return false;
    };
    let case = match w.transform {
        0 => Case::Identity,
        TRANSFORM_UPPERCASE_FIRST => Case::UppercaseFirst,
        _ => Case::UppercaseAll,
    };
    if let Some(lanes) =
        word_offset(w.len, w.idx).and_then(|offset| agreeing_lanes(simd, offset, data, case))
    {
        // The first-letter transform also needs that letter to be lowercase:
        // anything else is left as it is and cannot match its own case flip.
        return u32_to_usize(lanes.trailing_ones()) >= w.len
            && (case != Case::UppercaseFirst || dict.first().is_some_and(u8::is_ascii_lowercase));
    }
    match case {
        Case::Identity => common_prefix_len(dict, data, w.len) == w.len,
        Case::UppercaseFirst => {
            let (Some((&first, dict_rest)), Some((&target, data_rest))) =
                (dict.split_first(), data.split_first())
            else {
                return false;
            };
            let rest_len = w.len.saturating_sub(1);
            first.is_ascii_lowercase()
                && (first ^ 32) == target
                && common_prefix_len(dict_rest, data_rest, rest_len) == rest_len
        }
        Case::UppercaseAll => dict.iter().zip(data).take(w.len).all(|(&left, &right)| {
            if left.is_ascii_lowercase() {
                (left ^ 32) == right
            } else {
                left == right
            }
        }),
    }
}

/// The entries of the bucket the four bytes at the start of `data` hash
/// into, head first, up to and including the one marked last.
#[inline]
fn bucket_words(data: &[u8]) -> impl Iterator<Item = DictWord> {
    let mut next = bucket_head(data);
    core::iter::from_fn(move || {
        let w = item(next?)?;
        next = if w.last {
            None
        } else {
            next.map(|offset| offset.saturating_add(1))
        };
        Some(w)
    })
}

/// Starts recording matches of word `w`.
#[inline]
fn hit(w: DictWord, matches: &mut [u32]) -> Hit<'_> {
    Hit {
        id: w.idx,
        len: w.len,
        count: words_of_length(w.len),
        matches,
    }
}

/// Fills `matches` with the best dictionary word at every length.
///
/// `matches` must be [`MAX_STATIC_DICTIONARY_MATCH_LEN`] + 1 long and filled
/// with [`INVALID_MATCH`]. Returns whether anything matched at all.
///
/// Mirrors `BrotliFindAllStaticDictionaryMatchesFor`. Shared and compound
/// dictionaries are not reachable through this crate's public API, so the
/// second-dictionary merge of `BrotliFindAllStaticDictionaryMatches` has no
/// counterpart here.
pub(crate) fn find_all<S: Simd>(
    simd: S,
    data: &[u8],
    min_length: usize,
    max_length: usize,
    matches: &mut [u32; MAX_STATIC_DICTIONARY_MATCH_LEN + 1],
) -> bool {
    let mut found = false;
    found |= plain_and_uppercase(simd, data, min_length, max_length, matches);
    found |= space_or_dot_prefix(simd, data, max_length, matches);
    found |= two_byte_prefix(simd, data, max_length, matches);
    found |= long_prefix(simd, data, max_length, matches);
    found
}

/// Words matching at the start of `data`, with their suffix transforms.
///
/// Covers the identity, omit-last and uppercase families.
#[inline]
fn plain_and_uppercase<S: Simd>(
    simd: S,
    data: &[u8],
    min_length: usize,
    max_length: usize,
    matches: &mut [u32],
) -> bool {
    let mut found = false;
    for w in bucket_words(data) {
        let mut hit = hit(w, matches);
        found |= if w.transform == 0 {
            plain_word(simd, data, min_length, max_length, &mut hit)
        } else {
            uppercase_word(simd, w, data, max_length, &mut hit)
        };
    }
    found
}

/// One identity entry of [`plain_and_uppercase`]: the word itself, its
/// omit-last cuts, and its suffix transforms.
#[inline]
fn plain_word<S: Simd>(
    simd: S,
    data: &[u8],
    min_length: usize,
    max_length: usize,
    hit: &mut Hit<'_>,
) -> bool {
    let mut found = false;
    let l = hit.len;
    let matchlen = dict_match_length(simd, data, hit.id, l, max_length);

    // "" + IDENTITY + ""
    if matchlen == l {
        hit.add(0, 0);
        found = true;
    }
    // "" + OMIT_LAST_1 + "" and "" + OMIT_LAST_1 + "ing "
    if matchlen.saturating_add(1) >= l {
        hit.add_len(12, l.saturating_sub(1));
        let ing = data
            .get(l.saturating_sub(1)..)
            .is_some_and(|rest| rest.starts_with(b"ing "));
        if l.saturating_add(2) < max_length && ing {
            hit.add(49, 3);
        }
        found = true;
    }
    // "" + OMIT_LAST_# + "" for # from two to nine
    let minlen = min_length.max(l.saturating_sub(9));
    let maxlen = matchlen.min(l.saturating_sub(2));
    for len in minlen..=maxlen {
        let cut = l.saturating_sub(len);
        let packed = CUTOFF_TRANSFORMS.unbounded_shr(usize_low_u32(cut.saturating_mul(6)));
        let transform_id = (cut << 2).saturating_add(u64_low_usize(packed & 0x3F));
        hit.add_len(transform_id, len);
        found = true;
    }

    if matchlen < l || l.saturating_add(6) >= max_length {
        return found;
    }
    // "" + IDENTITY + <suffix>
    let rest = data.get(l..).unwrap_or_default();
    hit.add_suffixes(rest, 0, suffixes::identity(rest));
    found
}

/// One uppercase entry of [`plain_and_uppercase`] and its suffix transforms.
#[inline]
fn uppercase_word<S: Simd>(
    simd: S,
    w: DictWord,
    data: &[u8],
    max_length: usize,
    hit: &mut Hit<'_>,
) -> bool {
    let is_all_caps = w.transform != TRANSFORM_UPPERCASE_FIRST;
    if !is_match(simd, w, data, max_length) {
        return false;
    }
    // "" + kUppercase{First,All} + ""
    hit.add(if is_all_caps { 44 } else { 9 }, 0);
    if w.len.saturating_add(1) >= max_length {
        return true;
    }
    // "" + kUppercase{First,All} + <suffix>
    let rest = data.get(w.len..).unwrap_or_default();
    hit.add_variant_suffixes(rest, 0, suffixes::UPPERCASE, is_all_caps);
    true
}

/// Words matching after a leading `" "` or `"."`.
#[inline]
fn space_or_dot_prefix<S: Simd>(
    simd: S,
    data: &[u8],
    max_length: usize,
    matches: &mut [u32],
) -> bool {
    if max_length < 5 {
        return false;
    }
    let first = data.first().copied().unwrap_or(0);
    if first != b' ' && first != b'.' {
        return false;
    }
    let is_space = first == b' ';
    let tail = data.get(1..).unwrap_or_default();
    let max_tail = max_length.saturating_sub(1);
    let mut found = false;
    for w in bucket_words(tail) {
        let is_all_caps = w.transform != TRANSFORM_UPPERCASE_FIRST;
        let (whole, rules, first_variant) = match (w.transform, is_space) {
            // " " / "." + IDENTITY
            (0, _) => (
                if is_space { 6 } else { 32 },
                suffixes::SPACE_OR_DOT_IDENTITY,
                is_space,
            ),
            // " " + kUppercase{First,All}
            (_, true) => (
                if is_all_caps { 85 } else { 30 },
                suffixes::SPACE_UPPERCASE,
                is_all_caps,
            ),
            (_, false) => continue,
        };
        if !is_match(simd, w, tail, max_tail) {
            continue;
        }
        let mut hit = hit(w, matches);
        hit.add(whole, 1);
        found = true;
        if w.len.saturating_add(2) >= max_length {
            continue;
        }
        // ... + <suffix>
        let rest = data.get(w.len.saturating_add(1)..).unwrap_or_default();
        hit.add_variant_suffixes(rest, 1, rules, first_variant);
    }
    found
}

/// Words matching after a leading `"e "`, `"s "`, `", "` or `"\xC2\xA0"`.
#[inline]
fn two_byte_prefix<S: Simd>(simd: S, data: &[u8], max_length: usize, matches: &mut [u32]) -> bool {
    if max_length < 6 {
        return false;
    }
    let at = |i: usize| data.get(i).copied().unwrap_or(0);
    let ascii = at(1) == b' ' && matches!(at(0), b'e' | b's' | b',');
    let nbsp = at(0) == 0xC2 && at(1) == 0xA0;
    if !ascii && !nbsp {
        return false;
    }
    let tail = data.get(2..).unwrap_or_default();
    let max_tail = max_length.saturating_sub(2);
    let mut found = false;
    for w in bucket_words(tail) {
        if w.transform != 0 || !is_match(simd, w, tail, max_tail) {
            continue;
        }
        let l = w.len;
        let mut hit = hit(w, matches);
        if at(0) == 0xC2 {
            hit.add(102, 2);
            found = true;
        } else if l.saturating_add(2) < max_length && at(l.saturating_add(2)) == b' ' {
            let transform = match at(0) {
                b'e' => 18,
                b's' => 7,
                _ => 13,
            };
            hit.add(transform, 3);
            found = true;
        }
    }
    found
}

/// Words matching after a leading `" the "` or `".com/"`.
#[inline]
fn long_prefix<S: Simd>(simd: S, data: &[u8], max_length: usize, matches: &mut [u32]) -> bool {
    if max_length < 9 {
        return false;
    }
    let the = data.starts_with(b" the ");
    let com = data.starts_with(b".com/");
    if !the && !com {
        return false;
    }
    let tail = data.get(5..).unwrap_or_default();
    let max_tail = max_length.saturating_sub(5);
    let mut found = false;
    for w in bucket_words(tail) {
        if w.transform != 0 || !is_match(simd, w, tail, max_tail) {
            continue;
        }
        let l = w.len;
        let mut hit = hit(w, matches);
        hit.add(if the { 41 } else { 72 }, 5);
        found = true;
        if l.saturating_add(5) >= max_length || !the {
            continue;
        }
        let rest = data.get(l.saturating_add(5)..).unwrap_or_default();
        if l.saturating_add(8) < max_length && rest.starts_with(b" of ") {
            hit.add(62, 9);
            if l.saturating_add(12) < max_length && rest.starts_with(b" of the ") {
                hit.add(73, 13);
            }
        }
    }
    found
}

#[cfg(test)]
mod tests;
