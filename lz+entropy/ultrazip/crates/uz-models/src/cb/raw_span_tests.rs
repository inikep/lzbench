//! Balanced segments that keep raw what their transform entropy-coded (`BLOCK_FLAG_RAW_SPAN`): the
//! `MAG` stream of `repr::mp3_repr`.
//!
//! The streams are made by hand. The codec reads their headers only, so they need not be MP3 files;
//! `uz-container/tests/mp3_raw_span.rs` runs real frames through whole archives.

use super::*;
use uz_kernels::{MemoryPlan, StreamDescriptor, StreamKind, Tier};

const RAW: u8 = BLOCK_FLAG_RAW_SPAN;
/// Tier, level, length and checksum of a segment, before its block.
const SEG: usize = 10;
/// Offsets in a segment: block flags, offset and length of the raw part, first coded byte.
const FLAGS: usize = SEG + 8;
const AT: usize = SEG + 9;
const LEN: usize = SEG + 13;
const CODED: usize = SEG + 17;

fn noise(len: usize, mut seed: u64) -> Vec<u8> {
    (0..len)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 24) as u8
        })
        .collect()
}

/// Bytes that every level codes well.
fn letters(len: usize, seed: u64) -> Vec<u8> {
    noise(len, seed).iter().map(|b| b'a' + b % 5).collect()
}

fn varint(out: &mut Vec<u8>, mut v: usize) {
    while v > 0x7F {
        out.push(v as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// A repacked MP3 stream of `layout` (3: `MAG` is range-coded) without items. `before` stands for the
/// four streams in front of `MAG`, `after` for the three behind it.
fn stream(layout: u8, before: &[u8], mag: &[u8], after: &[u8]) -> Vec<u8> {
    let mut out = vec![1, layout, 0, 0, 0];
    for len in [before.len(), 0, 0, 0, mag.len(), after.len(), 0, 0] {
        varint(&mut out, len);
    }
    out.extend_from_slice(before);
    out.extend_from_slice(mag);
    out.extend_from_slice(after);
    out
}

fn typical(mag: usize, others: usize) -> Vec<u8> {
    stream(3, &letters(others / 2, 3), &noise(mag, 5), &letters(others - others / 2, 7))
}

fn plan(len: usize) -> MemoryPlan {
    MemoryPlan::compute(900 << 20, len, StreamKind::Generic, Tier::Balanced)
}

fn desc(repr_id: u8) -> StreamDescriptor {
    let mut d = StreamDescriptor::generic(StreamKind::Generic);
    d.repr_id = repr_id;
    d
}

fn code(data: &[u8], repr_id: u8, level: i32, threads: usize) -> Vec<u8> {
    crate::encode_for_tier(data, &desc(repr_id), &plan(data.len()), level, threads).unwrap()
}

/// The descriptor is not the one of the encoder on purpose: a payload stands alone.
fn decode(seg: &[u8], len: usize, threads: usize) -> Result<Vec<u8>> {
    crate::decode_for_tier(seg, &desc(repr::REPR_NONE), &plan(len), 9, threads)
}

fn u32_at(seg: &[u8], at: usize) -> usize {
    get_u32(&seg[at..]) as usize
}

#[test]
fn every_level_keeps_the_coded_magnitudes_raw() {
    let data = typical(40_000, 24_000);
    let span = repr::coded_span(repr::REPR_MP3, &data).unwrap();
    assert_eq!(span.len(), 40_000);
    let rest = [&data[..span.start], &data[span.end..]].concat();
    for level in 1..=9 {
        let seg = code(&data, repr::REPR_MP3, level, 1);
        assert_eq!(seg[1], level as u8);
        let block = encode_segment_block(&rest, level, &SpareThreads::new(0));
        assert_eq!(seg[FLAGS], block[8] | RAW, "level {level}");
        assert_eq!((u32_at(&seg, SEG), u32_at(&seg, SEG + 4)), (seg.len() - SEG - 9, data.len()));
        assert_eq!((u32_at(&seg, AT), u32_at(&seg, LEN)), (span.start, span.len()));
        assert_eq!(seg[CODED..], [&block[9..], &data[span.clone()]].concat(), "level {level}");
        assert!(seg.len() < code(&data, repr::REPR_NONE, level, 1).len(), "level {level}: larger");
        for threads in [1, 4] {
            assert_eq!(code(&data, repr::REPR_MP3, level, threads), seg, "level {level} {threads}T");
            assert_eq!(decode(&seg, data.len(), threads).unwrap(), data, "level {level} {threads}T");
        }
    }
}

#[test]
fn a_raw_part_combines_with_lzp_and_bands() {
    // The other bytes alone decide on LZP and on the number of bands.
    const MIB: usize = 1 << 20;
    let mut others = letters(2 * MIB + MIB / 2, 11);
    for i in (8..others.len() / 4096).step_by(8) {
        others.copy_within((i - 1) * 4096..i * 4096, i * 4096);
    }
    let data = stream(3, &others[..MIB], &noise(MIB, 13), &others[MIB..]);
    let seg = code(&data, repr::REPR_MP3, 9, 1);
    assert_eq!(seg[FLAGS], RAW | BLOCK_FLAG_BANDS | 4 << 3 | 4);
    assert_eq!(code(&data, repr::REPR_MP3, 9, 16), seg);
    for threads in [1, 16] {
        assert_eq!(decode(&seg, data.len(), threads).unwrap(), data, "{threads}T");
    }
}

#[test]
fn everything_else_is_coded_as_before() {
    let mag = noise(30_000, 17);
    let other = letters(20_000, 19);
    let good = stream(3, &other, &mag, &[]);
    let mut longer = good.clone();
    longer.push(0);
    let cases: [(&str, u8, Vec<u8>); 8] = [
        ("another transform", repr::REPR_WAV, good.clone()),
        ("no transform", repr::REPR_NONE, good.clone()),
        ("magnitudes the transform did not code", repr::REPR_MP3, stream(0, &other, &mag, &[])),
        ("a small part", repr::REPR_MP3, stream(3, &other, &mag[..5_000], &[])),
        ("magnitudes that still shrink", repr::REPR_MP3, stream(3, &other, &letters(30_000, 23), &[])),
        ("no magnitudes", repr::REPR_MP3, stream(3, &other, &[], &[])),
        ("a header and text", repr::REPR_MP3, [&[1, 3, 0][..], &letters(9_000, 29)].concat()),
        ("a byte too many", repr::REPR_MP3, longer),
    ];
    for (name, repr_id, data) in &cases {
        for level in [1, 5, 9] {
            let seg = code(data, *repr_id, level, 1);
            assert_eq!(seg[SEG..], encode_segment_block(data, level, &SpareThreads::new(0)), "{name}, level {level}");
            assert_eq!(seg[FLAGS] & RAW, 0, "{name}, level {level}");
            assert_eq!(decode(&seg, data.len(), 1).unwrap(), *data, "{name}, level {level}");
        }
    }
}

#[test]
fn short_and_incompressible_streams_roundtrip() {
    for (mag, others) in [(0, 0), (1, 0), (1, 1), (9, 3), (40, 40), (300, 200), (3_000, 1_000)] {
        let data = typical(mag, others);
        for level in [1, 5, 9] {
            let seg = code(&data, repr::REPR_MP3, level, 1);
            assert!(seg.len() <= SEG + data.len(), "{mag}+{others}, level {level}: grew");
            assert_eq!(decode(&seg, data.len(), 1).unwrap(), data, "{mag}+{others}, level {level}");
        }
    }
    // Nothing shrinks: the segment is stored, without a block.
    let data = stream(3, &noise(5_000, 31), &noise(20_000, 37), &[]);
    let seg = code(&data, repr::REPR_MP3, 9, 1);
    assert_eq!((seg[1], &seg[SEG..]), (0, &data[..]));
}

#[test]
fn segments_of_the_previous_encoder_still_decode() {
    // It coded all the bytes of the stream in one block.
    let data = typical(50_000, 30_000);
    for level in 1..=9 {
        let mut old = code(&data, repr::REPR_MP3, level, 1);
        old.truncate(SEG);
        old.extend(encode_segment_block(&data, level, &SpareThreads::new(0)));
        assert_eq!(old[FLAGS] & RAW, 0);
        assert_eq!(decode(&old, data.len(), 1).unwrap(), data, "level {level}");
    }
}

#[test]
fn damaged_raw_parts_are_refused() {
    let data = typical(4_000, 6_000);
    let n = data.len();
    for level in [1, 5, 9] {
        let good = code(&data, repr::REPR_MP3, level, 1);
        let (at, len) = (u32_at(&good, AT), u32_at(&good, LEN));
        let reject = |seg: &[u8], what: &str| {
            let r = std::panic::catch_unwind(|| decode(seg, n, 2));
            let r = r.unwrap_or_else(|_| panic!("panic on {what}, level {level}"));
            assert!(matches!(r, Err(Error::CorruptStream(_))), "{what}, level {level}: {:?}", r.map(|d| d.len()));
        };
        let with = |fields: &[(usize, usize)]| {
            let mut seg = good.clone();
            for &(field, value) in fields {
                seg[field..field + 4].copy_from_slice(&(value as u32).to_le_bytes());
            }
            seg
        };
        // Lengths: none, all of the segment, more than the payload, past the segment, overflowing.
        let behind = good.len() - CODED;
        for v in [0, 1, len - 1, len + 1, behind, behind + 1, n - 1, n, n + 1, u32::MAX as usize] {
            reject(&with(&[(LEN, v)]), &format!("length {v}"));
            reject(&with(&[(LEN, v), (AT, 0)]), &format!("length {v} at 0"));
        }
        // Offsets: next to the right one, next to the end, overflowing with the length.
        for v in [at - 1, at + 1, n - len, n - len + 1, n, u32::MAX as usize, u32::MAX as usize - len + 1] {
            reject(&with(&[(AT, v)]), &format!("offset {v}"));
        }
        for cut in (0..good.len()).step_by(97).chain(0..CODED + 40).chain(good.len() - 3..good.len()) {
            let mut seg = good[..cut].to_vec();
            reject(&seg, &format!("{cut} bytes"));
            if cut >= SEG + 9 {
                // With the payload length that belongs to it, so that the raw part is read.
                seg[SEG..SEG + 4].copy_from_slice(&((cut - SEG - 9) as u32).to_le_bytes());
                reject(&seg, &format!("payload of {cut} bytes"));
            }
        }
        // The flag taken from a block that has it, given to one that has not, or left alone.
        let mut seg = good.clone();
        seg[FLAGS] &= !RAW;
        reject(&seg, "a raw part without the flag");
        let mut seg = code(&data, repr::REPR_NONE, level, 1);
        seg[FLAGS] |= RAW;
        reject(&seg, "the flag without a raw part");
        let mut seg = good.clone();
        seg[FLAGS] = RAW;
        reject(&seg, "a raw part beside a stored block");
        // The headers and the raw part: whatever a change there gives, the checksum refuses it.
        for i in (SEG..CODED).chain((good.len() - len..good.len()).step_by(61)) {
            let mut seg = good.clone();
            seg[i] ^= 0x10;
            reject(&seg, &format!("byte {i} changed"));
        }
    }
}

fn build_ustar_archive(files: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let mut archive = Vec::new();
    for (name, body) in files {
        let mut hdr = [0u8; 512];
        let nb = name.as_bytes();
        hdr[..nb.len()].copy_from_slice(nb);
        hdr[100..108].copy_from_slice(b"0000644\0");
        hdr[108..116].copy_from_slice(b"0000000\0");
        hdr[116..124].copy_from_slice(b"0000000\0");
        hdr[124..136].copy_from_slice(format!("{:011o}\0", body.len()).as_bytes());
        hdr[136..148].copy_from_slice(b"00000000000\0");
        hdr[148..156].fill(b' ');
        hdr[156] = b'0';
        hdr[257..263].copy_from_slice(b"ustar\0");
        hdr[263..265].copy_from_slice(b"00");
        let cksum: u64 = hdr.iter().map(|&b| u64::from(b)).sum();
        hdr[148..156].copy_from_slice(format!("{cksum:06o}\0 ").as_bytes());
        archive.extend_from_slice(&hdr);
        archive.extend_from_slice(body);
        let pad = (512 - (body.len() & 511)) & 511;
        archive.resize(archive.len() + pad, 0);
    }
    archive.resize(archive.len() + 1024, 0);
    archive
}

#[test]
fn opaque_tar_group3_uses_raw_span_and_roundtrips_at_every_level() {
    let mut files: Vec<(String, Vec<u8>)> = (0..12)
        .map(|i| (format!("doc/f_{i:02}.txt"), letters(4096, 100 + i as u64)))
        .collect();
    for i in 0..4 {
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        png.extend_from_slice(&noise(24_576, 200 + i as u64));
        files.push((format!("img/p_{i:02}.png"), png));
    }
    let borrowed: Vec<(&str, Vec<u8>)> =
        files.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
    let tar = build_ustar_archive(&borrowed);
    let mut data = Vec::new();
    assert!(repr::tar_repr::encode(&tar, &mut data, 0, 0, false, false));
    let span = repr::coded_span(repr::REPR_TAR, &data).unwrap();
    assert_eq!(span.len(), 4 * (8 + 24_576));
    let rest = [&data[..span.start], &data[span.end..]].concat();

    for level in 1..=9 {
        let seg = code(&data, repr::REPR_TAR, level, 1);
        let block = encode_segment_block(&rest, level, &SpareThreads::new(0));
        assert_eq!(seg[FLAGS], block[8] | RAW, "level {level}");
        assert_eq!((u32_at(&seg, AT), u32_at(&seg, LEN)), (span.start, span.len()));
        assert!(seg.len() < code(&data, repr::REPR_NONE, level, 1).len(), "level {level}: larger");
        for threads in [1, 4] {
            assert_eq!(code(&data, repr::REPR_TAR, level, threads), seg, "level {level} {threads}T");
            let dec = decode(&seg, data.len(), threads).unwrap();
            assert_eq!(dec, data, "level {level} {threads}T");
            assert!(repr::tar_repr::decodes_to(&dec, &tar), "level {level} {threads}T tar decode");
        }
    }
}

#[test]
fn adversarial_tar_group3_never_uses_raw_span() {
    let mut dup_zip = b"PK\x03\x04\x14\x00\x00\x00\x08\x00".to_vec();
    dup_zip.extend_from_slice(&noise(20_000, 999));
    let mut dup_files: Vec<(String, Vec<u8>)> = (0..12)
        .map(|i| (format!("doc/f_{i:02}.txt"), letters(4096, 300 + i as u64)))
        .collect();
    for i in 0..4 {
        dup_files.push((format!("zip/c_{i:02}.zip"), dup_zip.clone()));
    }
    let dup_ref: Vec<(&str, Vec<u8>)> =
        dup_files.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
    let dup_tar = build_ustar_archive(&dup_ref);
    let mut dup_tr = Vec::new();
    assert!(repr::tar_repr::encode(&dup_tar, &mut dup_tr, 0, 0, false, false));
    assert!(repr::coded_span(repr::REPR_TAR, &dup_tr).is_none());

    let mut pdf = b"%PDF-1.7\n".to_vec();
    for k in 1..=20 {
        let body = format!("BT /F1 12 Tf (Compressible page {k}) Tj ET\n").repeat(16);
        pdf.extend_from_slice(
            format!("{k} 0 obj\n<< /Length {} >>\nstream\n{body}endstream\nendobj\n", body.len())
                .as_bytes(),
        );
    }
    let mut pdf_files: Vec<(String, Vec<u8>)> = (0..12)
        .map(|i| (format!("doc/f_{i:02}.txt"), letters(4096, 400 + i as u64)))
        .collect();
    for i in 0..4 {
        pdf_files.push((format!("pdf/d_{i:02}.pdf"), pdf.clone()));
    }
    let pdf_ref: Vec<(&str, Vec<u8>)> =
        pdf_files.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
    let pdf_tar = build_ustar_archive(&pdf_ref);
    let mut pdf_tr = Vec::new();
    assert!(repr::tar_repr::encode(&pdf_tar, &mut pdf_tr, 0, 0, false, false));
    assert!(repr::coded_span(repr::REPR_TAR, &pdf_tr).is_none());

    for (name, stream, orig) in [("duplicated zip", &dup_tr, &dup_tar), ("compressible pdf", &pdf_tr, &pdf_tar)] {
        for level in [5, 9] {
            let seg = code(stream, repr::REPR_TAR, level, 1);
            assert_eq!(seg[FLAGS] & RAW, 0, "{name}, level {level}");
            let dec = decode(&seg, stream.len(), 1).unwrap();
            assert_eq!(dec, *stream, "{name}, level {level}");
            assert!(repr::tar_repr::decodes_to(&dec, orig), "{name}, level {level} tar decode");
        }
    }
}
