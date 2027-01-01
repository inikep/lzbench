//! Standalone entropy-free block codec based on Format-4 concepts.
//!
//! Fast hash-match lineage: LZ4 / Zstandard; uses Yann Collet's `xxHash64` `PRIME64_1`
//! (`0x9E37_79B1_85EB_CA87`, BSD-2-Clause).
//!
//! The block starts with a four-byte format identifier and a little-endian u64
//! decoded length. Literal headers use CC00LLLL. CC carries the low two bits
//! of the following distance minus one. LLLL stores the literal length, with
//! 15 followed by a variable-length excess. The literal bytes follow.
//!
//! A match header uses its high two bits to select one, two, or three offset
//! bytes. Its low six bits store the match length minus five, with 63 followed
//! by a variable-length excess. Offset bytes are little-endian and contain the
//! remaining distance bits. The three classes carry 9, 15, and 22 bits in total.
//! A final literal run has zero carry and is followed by a CRC-32 of the entire
//! preceding encoded block.

use uz_kernels::{Result, crc32::crc32};

const MAGIC: [u8; 4] = *b"FL4\x01";
const HEADER_LEN: usize = MAGIC.len() + 8;
const CRC_LEN: usize = 4;
const MIN_MATCH: usize = 5;
const MAX_OFFSET: usize = 1 << 22;

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Entry {
    tag: u32,
    position: u32,
}

#[derive(Clone, Default)]
#[repr(C, align(64))]
struct HiBucket([Entry; 8]);

impl AsMut<[Entry]> for HiBucket {
    fn as_mut(&mut self) -> &mut [Entry] {
        &mut self.0
    }
}

/// Compresses one block using a direct hash and a five- or six-byte minimum match.
pub fn compress_default(src: &[u8]) -> Vec<u8> {
    let min_match = if src.len() < 256 * 1024 { 5 } else { 6 };
    compress::<[Entry; 1]>(src, min_match, false)
}

/// Compresses one block using eight-way buckets and one-byte lazy lookahead.
pub fn compress_hi(src: &[u8]) -> Vec<u8> {
    compress::<HiBucket>(src, MIN_MATCH, true)
}

fn compress<B: AsMut<[Entry]> + Clone + Default>(
    src: &[u8],
    min_match: usize,
    lazy: bool,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len().min(64 * 1024) + HEADER_LEN + CRC_LEN + 1);
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&(src.len() as u64).to_le_bytes());
    let mut anchor = 0;
    // Positions are stored in u32. Very large inputs use a single literal run.
    if src.len() >= 8 && u32::try_from(src.len()).is_ok() {
        let bits = src
            .len()
            .div_ceil(4)
            .clamp(16, 1 << 17)
            .next_power_of_two()
            .ilog2();
        let mut table = vec![B::default(); 1 << bits];
        let limit = src.len() - 8;
        let mut pos = 0;
        while pos <= limit {
            let (idx, tag) = hash_key(&src[pos..], min_match, bits);
            let bucket = table[idx].as_mut();
            let (mut len, mut distance) = find_match(src, pos, min_match, tag, bucket);
            insert(bucket, tag, pos);
            if len < min_match {
                // Limit probing on long literal runs while retaining some history.
                pos += 1 + ((pos - anchor) >> 6).min(15);
                continue;
            }

            if lazy && len < 32 && pos < limit {
                let (next_idx, next_tag) = hash_key(&src[pos + 1..], min_match, bits);
                let next_bucket = table[next_idx].as_mut();
                let (next_len, next_distance) =
                    find_match(src, pos + 1, min_match, next_tag, next_bucket);
                if next_len > len + 1 {
                    pos += 1;
                    len = next_len;
                    distance = next_distance;
                    insert(next_bucket, next_tag, pos);
                }
            }

            let end = pos + len;
            while pos > anchor && pos > distance && src[pos - 1] == src[pos - distance - 1] {
                pos -= 1;
                len += 1;
            }
            write_literals(&mut out, &src[anchor..pos], ((distance - 1) & 3) as u8);
            write_match(&mut out, len, distance);
            if end - 2 <= limit {
                let (idx, tag) = hash_key(&src[end - 2..], min_match, bits);
                insert(table[idx].as_mut(), tag, end - 2);
            }
            pos = end;
            anchor = end;
        }
    }

    write_literals(&mut out, &src[anchor..], 0);
    out.extend_from_slice(&crc32(&out).to_le_bytes());
    out
}

#[inline]
fn hash_key(src: &[u8], min_match: usize, bits: u32) -> (usize, u32) {
    let prefix = u64::from_le_bytes(src[..8].try_into().unwrap());
    let key = prefix << (64 - min_match * 8);
    let hash = key.rotate_left(21).wrapping_mul(0x9E37_79B1_85EB_CA87);
    ((hash >> (64 - bits)) as usize, prefix as u32)
}

#[inline]
fn insert(bucket: &mut [Entry], tag: u32, pos: usize) {
    bucket.rotate_right(1);
    bucket[0] = Entry {
        tag,
        position: (pos + 1) as u32,
    };
}

#[inline]
fn find_match(
    src: &[u8],
    pos: usize,
    min_match: usize,
    tag: u32,
    bucket: &[Entry],
) -> (usize, usize) {
    let mut best = (0, 0);
    for &entry in bucket {
        if entry.position == 0 {
            break;
        }
        let candidate = (entry.position - 1) as usize;
        let distance = pos - candidate;
        if distance > MAX_OFFSET {
            break;
        }
        if entry.tag != tag {
            continue;
        }
        let len = 4 + common_prefix(&src[candidate + 4..], &src[pos + 4..]);
        if len >= min_match && len > best.0 {
            best = (len, distance);
            if len >= 48 {
                break;
            }
        }
    }
    best
}

#[inline]
fn common_prefix(a: &[u8], b: &[u8]) -> usize {
    let (words_a, _) = a.as_chunks::<8>();
    let (words_b, _) = b.as_chunks::<8>();
    let mut matched = 0;
    for (x, y) in words_a.iter().zip(words_b.iter()) {
        let different = u64::from_le_bytes(*x) ^ u64::from_le_bytes(*y);
        if different != 0 {
            return matched + (different.trailing_zeros() / 8) as usize;
        }
        matched += 8;
    }
    matched
        + a[matched..]
            .iter()
            .zip(&b[matched..])
            .take_while(|(x, y)| x == y)
            .count()
}

fn write_literals(out: &mut Vec<u8>, literals: &[u8], carry: u8) {
    out.push((carry << 6) | literals.len().min(15) as u8);
    if literals.len() >= 15 {
        write_excess(out, literals.len() - 15);
    }
    out.extend_from_slice(literals);
}

fn write_match(out: &mut Vec<u8>, len: usize, distance: usize) {
    let class = offset_class(distance);
    let excess = len - MIN_MATCH;
    out.push((class as u8) << 6 | excess.min(63) as u8);
    if excess >= 63 {
        write_excess(out, excess - 63);
    }
    let bytes = ((distance - 1) >> 2).to_le_bytes();
    out.extend_from_slice(&bytes[..=class]);
}

fn offset_class(distance: usize) -> usize {
    if distance <= 1 << 9 {
        0
    } else if distance <= 1 << 15 {
        1
    } else {
        2
    }
}

fn write_excess(out: &mut Vec<u8>, mut excess: usize) {
    while excess >= 128 {
        out.push((excess as u8 & 127) | 128);
        excess >>= 7;
    }
    out.push(excess as u8);
}

fn read_length(src: &mut &[u8], base: usize, escape: usize) -> Result<usize> {
    if base != escape {
        return Ok(base);
    }
    let mut value = 0;
    for shift in (0..usize::BITS).step_by(7) {
        let byte = take_byte(src)?;
        let part = usize::from(byte & 127);
        if part > (usize::MAX >> shift) {
            break;
        }
        value |= part << shift;
        if byte < 128 {
            if shift != 0 && part == 0 {
                break;
            }
            return value
                .checked_add(base)
                .ok_or_else(|| "length overflow".into());
        }
    }
    Err("invalid length extension".into())
}

fn take_byte(src: &mut &[u8]) -> Result<u8> {
    let (byte, rest) = src.split_first().ok_or("truncated block")?;
    *src = rest;
    Ok(*byte)
}

fn take<'a>(src: &mut &'a [u8], len: usize) -> Result<&'a [u8]> {
    let (bytes, rest) = src.split_at_checked(len).ok_or("truncated block")?;
    *src = rest;
    Ok(bytes)
}

/// Decompresses one complete block, bounded by the caller's output limit.
///
/// # Errors
/// Returns an error on an invalid header, checksum, record or match distance,
/// an output length above the limit, or a failed output allocation.
pub fn decompress(src: &[u8], max_out: usize) -> Result<Vec<u8>> {
    let body_len = src.len().checked_sub(CRC_LEN).ok_or("truncated block")?;
    let (body, checksum) = src.split_at(body_len);
    let (header, mut records) = body
        .split_at_checked(HEADER_LEN)
        .ok_or("truncated header")?;
    if header[..MAGIC.len()] != MAGIC {
        return Err("invalid fast LZ header".into());
    }
    let len = u64::from_le_bytes(header[MAGIC.len()..].try_into().unwrap());
    let len = usize::try_from(len).map_err(|_| "output length overflow")?;
    if len > max_out {
        return Err("output exceeds limit".into());
    }
    if crc32(body).to_le_bytes() != checksum {
        return Err("fast LZ checksum mismatch".into());
    }

    let mut out = Vec::new();
    loop {
        let literal_header = take_byte(&mut records)?;
        if literal_header & 0x30 != 0 {
            return Err("invalid literal header".into());
        }
        let carry = usize::from(literal_header >> 6);
        let literals = read_length(&mut records, usize::from(literal_header & 15), 15)?;
        if literals > len - out.len() {
            return Err("literal length exceeds output size".into());
        }
        let bytes = take(&mut records, literals)?;
        out.try_reserve(literals)
            .map_err(|_| "cannot allocate output")?;
        out.extend_from_slice(bytes);
        if out.len() == len {
            if carry != 0 || !records.is_empty() {
                return Err("invalid final literal run".into());
            }
            return Ok(out);
        }

        let match_header = take_byte(&mut records)?;
        let class = usize::from(match_header >> 6);
        if class == 3 {
            return Err("invalid offset class".into());
        }
        let excess = read_length(&mut records, usize::from(match_header & 63), 63)?;
        let count = excess
            .checked_add(MIN_MATCH)
            .ok_or("match length overflow")?;
        if count > len - out.len() {
            return Err("match length exceeds output size".into());
        }
        let bytes = take(&mut records, class + 1)?;
        let mut encoded = carry;
        for (i, &byte) in bytes.iter().enumerate() {
            encoded |= usize::from(byte) << (2 + 8 * i);
        }
        let distance = encoded + 1;
        if distance > out.len() || distance > MAX_OFFSET || offset_class(distance) != class {
            return Err("invalid match distance".into());
        }

        out.try_reserve(count)
            .map_err(|_| "cannot allocate output")?;
        let start = out.len() - distance;
        if distance == 1 {
            out.resize(out.len() + count, out[start]);
        } else {
            let end = out.len() + count;
            while out.len() < end {
                // The verified prefix grows geometrically for overlapping matches.
                let copy = (out.len() - start).min(end - out.len());
                out.extend_from_within(start..start + copy);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random(len: usize) -> Vec<u8> {
        let mut state = 0xC0FFEEu32;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as u8
            })
            .collect()
    }

    fn roundtrip(src: &[u8]) {
        for compress in [compress_default, compress_hi] {
            let encoded = compress(src);
            assert_eq!(decompress(&encoded, src.len()).unwrap(), src);
        }
    }

    #[test]
    fn empty_and_short_blocks() {
        let src = random(64);
        for len in 0..=64 {
            roundtrip(&src[..len]);
            roundtrip(&[b'a'; 64][..len]);
        }
    }

    #[test]
    fn rle_and_structured_data() {
        let rle = vec![b'X'; 256 * 1024];
        let records = b"key=1042;value=match;flags=34\n".repeat(12_000);
        roundtrip(&rle);
        roundtrip(&records);
        assert!(compress_default(&rle).len() < 64);
        assert!(compress_hi(&records).len() < 128);
    }

    #[test]
    fn incompressible_blocks_and_output_limit() {
        let data = random(300_000);
        roundtrip(&data);
        for compress in [compress_default, compress_hi] {
            let encoded = compress(&data);
            assert!(decompress(&encoded, data.len() - 1).is_err());
            assert!(encoded.len() <= data.len() + 32);
        }
    }

    fn frame(len: usize, records: &[u8]) -> Vec<u8> {
        let mut encoded = MAGIC.to_vec();
        encoded.extend_from_slice(&(len as u64).to_le_bytes());
        encoded.extend_from_slice(records);
        encoded.extend_from_slice(&crc32(&encoded).to_le_bytes());
        encoded
    }

    #[test]
    fn distance_classes_and_overlapping_copy() {
        for distance in [2, 3, 512, 513, 32_768, 32_769, MAX_OFFSET] {
            let mut records = Vec::new();
            let seed = random(distance);
            let count = distance.min(700) + 71;
            write_literals(&mut records, &seed, ((distance - 1) & 3) as u8);
            write_match(&mut records, count, distance);
            write_literals(&mut records, b"tail", 0);
            let mut expected = seed
                .iter()
                .copied()
                .cycle()
                .take(distance + count)
                .collect::<Vec<_>>();
            expected.extend_from_slice(b"tail");
            let encoded = frame(expected.len(), &records);
            assert_eq!(decompress(&encoded, expected.len()).unwrap(), expected);
        }
    }

    #[test]
    fn bit_flips_and_truncations() {
        for src in [
            vec![],
            random(1024),
            vec![3; 4096],
            b"one two three ".repeat(120),
        ] {
            for compress in [compress_default, compress_hi] {
                let encoded = compress(&src);
                for len in 0..encoded.len() {
                    assert!(decompress(&encoded[..len], src.len()).is_err());
                }
                let mut modified = encoded;
                for i in 0..modified.len() * 8 {
                    modified[i / 8] ^= 1 << (i % 8);
                    assert!(decompress(&modified, src.len()).is_err(), "bit {i}");
                    modified[i / 8] ^= 1 << (i % 8);
                }
            }
        }
    }

    #[test]
    fn malformed_records_with_valid_checksum() {
        for records in [
            &[][..],          // Missing literal header.
            &[0x10],          // Reserved bits.
            &[0x0f, 0x80],    // Truncated length.
            &[0x0f, 0x80, 0], // Noncanonical length.
            &[
                0x0f, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 2,
            ],
            &[1, b'a', 0xC0],       // Reserved offset class.
            &[1, b'a', 0, 1],       // Offset before start.
            &[1, b'a', 0x40, 0, 0], // Noncanonical offset.
            &[1, b'a', 0, 0],       // Missing final literal header.
            &[1, b'a', 0, 0, 0x40], // Carry on final literal header.
            &[1, b'a', 0, 0, 0, 0], // Trailing bytes.
        ] {
            assert!(decompress(&frame(6, records), 6).is_err(), "{records:?}");
        }
    }
}
