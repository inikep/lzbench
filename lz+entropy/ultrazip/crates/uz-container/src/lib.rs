//! Streaming segmented `UZv2` container format, zero-spin K-segment scheduler, and v1
//! compatibility helpers.

#![forbid(unsafe_code)]

pub mod catalog;
pub mod compat;
pub mod format;
mod pipeline;
#[cfg(test)]
mod pipeline_tests;
pub mod reader;
pub mod scheduler;

pub use catalog::{
    CATALOG_EOF_LEN, CATALOG_EOF_MAGIC, CATALOG_MAGIC, CATALOG_VERSION, CatalogEntries,
    CatalogEntry, CatalogEntryIter, CatalogEntryRef, DEFAULT_CATALOG_DECODE_BYTES,
    DEFAULT_LARGE_SPAN_BYTES, DEFAULT_MICRO_SOLID_BYTES, DirCatalog, DirPackOptions, DirPackReport,
    EntrySpan, FileIdentity, MAX_CATALOG_BYTES, PackInput, PackSource, Sha256,
    catalog_decode_budget, collect_directory, encode_catalog_eof, is_valid_relative_path,
    is_windows_safe_entry_path, normalize_lookup_path, pack_directory, pack_inputs,
    sanitize_display_path, sha256, sha256_hex, validate_entry_path, validate_relative_path,
};
pub use compat::{
    ArchiveFormat, OutputFile, decompress_bytes, decompress_file, detect_format, is_legacy_magic,
};
pub use format::{
    ARCHIVE_FLAG_HAS_INDEX, ARCHIVE_FLAG_KNOWN_ORIG_LEN, ARCHIVE_FLAG_SHARED_DICT, ARCHIVE_HEADER_LEN,
    ArchiveHeader, DICT_KIND_PRED_WRT, MAX_SHARED_DICT_BYTES, SEG_FLAG_SHARED_WRT_DICT,
    SHARED_DICT_FLAG_RAW, SHARED_DICT_HEADER_LEN, SharedDictHeader,
    ArchiveInfo, ArchiveOptions, CONTAINER_MAGIC, CONTAINER_VERSION, DEFAULT_MAX_MEM_BYTES,
    DEFAULT_SEGMENT_BYTES, END_TRAILER_LEN, EndTrailer, FooterIndex, INDEX_ENTRY_LEN,
    INDEX_EOF_LEN, INDEX_HEADER_LEN, INDEX_MAGIC, INDEX_VERSION, MAX_SEGMENT_BYTES,
    MIN_MAX_MEM_BYTES, SEG_FLAG_BYPASS_STORE, SEGMENT_HEADER_LEN, SegmentHeader, SegmentSummary,
    decode_footer_index, decode_footer_index_body, decode_stream_descriptor, encode_footer_index,
    encode_stream_descriptor, footer_index_encoded_len, inspect_archive,
    inspect_archive_with_catalog_budget, read_archive_header,
    stream_kind_from_u8, tier_from_u8, write_archive_header,
};
pub use reader::{
    ArchiveReader, DEFAULT_READER_CACHE_BYTES, ExtractOptions, ExtractStats, PositionedRead,
    SeekReadAdapter, SegmentSpan, UnpackReport,
};
pub use scheduler::{
    SegmentWindowPlan, StreamScratch, clamp_workers, compress_stream, compress_stream_reusing,
    decompress_slice, decompress_stream, segment_window_plan, select_high_segment_bytes,
    verify_stream, worker_budget_for_tier,
};

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    #[cfg(all(feature = "cl", feature = "cb", feature = "cc"))]
    use uz_kernels::crc32::crc32;
    use uz_kernels::{Error, PositionedEvent, StreamDescriptor, StreamEvent, StreamKind, Tier};

    use super::*;

    fn sample_xml(pages: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(pages * 220);
        for i in 0..pages {
            out.extend_from_slice(
                format!(
                    "  <page>\n    <title>Article {i}</title>\n    <text>UltraZip v2 segmented container verification text for document {i} with repeated English words and markup tags.</text>\n  </page>\n"
                )
                .as_bytes(),
            );
        }
        out
    }

    fn pseudo_random(len: usize, mut seed: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            out.push((seed >> 56) as u8);
        }
        out
    }

    #[test]
    fn descriptor_wire_roundtrip_preserves_all_fields_and_events() {
        let mut desc = StreamDescriptor {
            kind: StreamKind::Markup,
            repr_id: 7,
            wrt_applied: true,
            derived_doc_events: false,
            record_stride: Some(24),
            image_width: Some(1920),
            image_bpp: Some(3),
            events: Vec::new(),
        };
        desc.push_event(0, StreamEvent::DocReset { doc_id: 0 });
        desc.push_event(128, StreamEvent::ColSwitch { col_id: 2 });
        desc.push_event(128, StreamEvent::RecordStride { stride_bytes: 24 });
        desc.push_event(65_537, StreamEvent::DocReset { doc_id: 42_000 });
        desc.push_event(1 << 22, StreamEvent::ColSwitch { col_id: 255 });

        let encoded = encode_stream_descriptor(&desc).unwrap();
        let decoded = decode_stream_descriptor(&encoded).unwrap();
        assert_eq!(decoded, desc);

        // Unsorted events must be rejected.
        let mut bad = StreamDescriptor::generic(StreamKind::Text);
        bad.push_event(10, StreamEvent::DocReset { doc_id: 1 });
        bad.push_event(5, StreamEvent::DocReset { doc_id: 2 });
        assert!(matches!(
            encode_stream_descriptor(&bad),
            Err(Error::InvalidInput(_))
        ));

        // Truncated or trailing bytes must fail cleanly.
        assert!(matches!(
            decode_stream_descriptor(&encoded[..encoded.len() - 1]),
            Err(Error::CorruptStream(_))
        ));
        let mut trailing = encoded.clone();
        trailing.push(0);
        assert!(matches!(
            decode_stream_descriptor(&trailing),
            Err(Error::CorruptStream(_))
        ));
    }

    #[test]
    fn footer_index_roundtrip_exceeding_4gib_offsets() {
        let gib: u64 = 1u64 << 30;
        // Simulate a 22-segment archive spanning > 5 GiB uncompressed and > 4.2 GiB compressed.
        let mut segments = Vec::new();
        let mut orig_off = 0u64;
        let mut comp_off = ARCHIVE_HEADER_LEN as u64;
        for i in 0..22u32 {
            let orig_len = 256 << 20; // 256 MiB each -> 5.5 GiB total
            let stored_len = 200 << 20; // 200 MiB each -> 4.4 GiB total
            segments.push(SegmentSummary {
                orig_offset: orig_off,
                comp_offset: comp_off,
                orig_len,
                stored_len,
                tier: if i % 2 == 0 { Tier::High } else { Tier::Turbo },
                kind: if i % 3 == 0 {
                    StreamKind::HighEntropyRaw
                } else {
                    StreamKind::Markup
                },
                flags: if i % 3 == 0 { SEG_FLAG_BYPASS_STORE } else { 0 },
            });
            orig_off = orig_off.checked_add(u64::from(orig_len)).unwrap();
            comp_off = comp_off
                .checked_add(u64::from(stored_len) + 64)
                .unwrap();
        }
        assert!(orig_off > 5 * gib);
        assert!(comp_off > 4 * gib);

        let index_offset = comp_off + (1 + END_TRAILER_LEN) as u64;
        let encoded_len = footer_index_encoded_len(segments.len()).unwrap();
        let total_comp_bytes = index_offset + encoded_len;
        assert!(total_comp_bytes > 4 * gib);

        let index = FooterIndex {
            total_orig_bytes: orig_off,
            total_comp_bytes,
            global_crc32: 0xDEAD_BEEF,
            segments,
        };
        let wire = encode_footer_index(&index, index_offset).unwrap();
        assert_eq!(wire.len() as u64, encoded_len);
        let (decoded, decoded_offset) = decode_footer_index(&wire).unwrap();
        assert_eq!(decoded, index);
        assert_eq!(decoded_offset, index_offset);

        // Flipping one byte inside the index body must trigger a CRC mismatch.
        let mut corrupt = wire.clone();
        corrupt[16] ^= 0x01;
        assert!(matches!(
            decode_footer_index(&corrupt),
            Err(Error::CorruptStream(_))
        ));
    }

    #[cfg(all(feature = "cl", feature = "cb", feature = "cc"))]
    #[test]
    fn tiers_1_to_3_roundtrip_inspect_and_verify() {
        let data = sample_xml(220);
        assert!(data.len() > 32_000);

        for (tier, level, write_index) in [
            (Tier::Turbo, 3, true),
            (Tier::Balanced, 3, true),
            (Tier::High, 1, true),
            (Tier::Turbo, 2, false),
        ] {
            let opts = ArchiveOptions {
                tier,
                level,
                max_mem_bytes: 256 << 20,
                segment_bytes: 16 << 10,
                threads: 2,
                write_index,
                bypass_high_entropy: true,
            };
            let mut archive = Vec::new();
            let enc_info = compress_stream(&mut Cursor::new(&data), &mut archive, &opts).unwrap();
            assert_eq!(enc_info.total_orig_bytes, data.len() as u64);
            assert_eq!(enc_info.total_comp_bytes, archive.len() as u64);
            assert_eq!(enc_info.global_crc32, crc32(&data));
            assert_eq!(enc_info.has_index, write_index);
            assert!(enc_info.segments.len() >= 2, "{tier:?} should emit multiple segments");
            assert!(
                archive.len() < data.len(),
                "{tier:?} should compress repetitive XML ({} >= {})",
                archive.len(),
                data.len()
            );

            let inspected = inspect_archive(&mut Cursor::new(&archive)).unwrap();
            assert_eq!(inspected, enc_info);

            let verified = verify_stream(&mut Cursor::new(&archive), 256 << 20, 2).unwrap();
            assert_eq!(verified, enc_info);

            let mut restored = Vec::new();
            let dec_info =
                decompress_stream(&mut Cursor::new(&archive), &mut restored, 256 << 20, 2).unwrap();
            assert_eq!(dec_info, enc_info);
            assert_eq!(restored, data);
        }
    }

    #[cfg(feature = "cl")]
    #[test]
    fn empty_stream_roundtrip_indexed_and_unindexed() {
        for write_index in [true, false] {
            let opts = ArchiveOptions {
                tier: Tier::Turbo,
                level: 1,
                max_mem_bytes: 64 << 20,
                segment_bytes: 64 << 10,
                threads: 2,
                write_index,
                bypass_high_entropy: true,
            };
            let mut archive = Vec::new();
            let enc = compress_stream(&mut Cursor::new(&[][..]), &mut archive, &opts).unwrap();
            assert_eq!(enc.total_orig_bytes, 0);
            assert_eq!(enc.global_crc32, 0);
            assert!(enc.segments.is_empty());

            assert_eq!(inspect_archive(&mut Cursor::new(&archive)).unwrap(), enc);
            assert_eq!(
                verify_stream(&mut Cursor::new(&archive), 64 << 20, 2).unwrap(),
                enc
            );
            let mut out = Vec::new();
            let dec = decompress_stream(&mut Cursor::new(&archive), &mut out, 64 << 20, 2).unwrap();
            assert_eq!(dec, enc);
            assert!(out.is_empty());
        }
    }

    #[cfg(feature = "cl")]
    #[test]
    fn stream_descriptor_events_preserved_inside_archive_segment_header() {
        // Construct XML input so `apply_owned_mt` populates `DocReset` events at every `<title>`.
        let xml = sample_xml(40);
        let opts = ArchiveOptions {
            tier: Tier::Turbo,
            level: 5,
            max_mem_bytes: 128 << 20,
            segment_bytes: 256 << 10,
            threads: 1,
            write_index: true,
            bypass_high_entropy: true,
        };
        let mut archive = Vec::new();
        let info = compress_stream(&mut Cursor::new(&xml), &mut archive, &opts).unwrap();
        assert_eq!(info.segments.len(), 1);

        // Read the stored segment header directly from the archive and verify its StreamDescriptor.
        let mut cur = Cursor::new(&archive);
        let _hdr = read_archive_header(&mut cur).unwrap();
        let mut tag = [0u8; 1];
        std::io::Read::read_exact(&mut cur, &mut tag).unwrap();
        assert_eq!(tag[0], format::RECORD_SEGMENT);
        let (seg_hdr, _) = format::read_segment_header(&mut cur, 1 << 20).unwrap();
        assert_eq!(seg_hdr.desc.kind, StreamKind::Markup);
        // Verify the exact descriptor emitted by `apply_owned_mt_level` matches the archived descriptor.
        let (_transformed, expected_desc) = uz_transforms::dag::apply_owned_mt_level(
            xml.clone(),
            Tier::Turbo,
            StreamKind::Markup,
            1,
            opts.level,
        );
        assert_eq!(seg_hdr.desc, expected_desc);

        // Confirm full decode restores the original bytes.
        let mut restored = Vec::new();
        decompress_stream(&mut Cursor::new(&archive), &mut restored, 128 << 20, 1).unwrap();
        assert_eq!(restored, xml);
    }

    #[cfg(feature = "cl")]
    #[test]
    fn high_entropy_triggers_bypass_store_and_roundtrips() {
        let random = pseudo_random(65_536, 0x1234_5678_9ABC_DEF0);
        let opts = ArchiveOptions {
            tier: Tier::Turbo,
            level: 3,
            max_mem_bytes: 128 << 20,
            segment_bytes: 65_536,
            threads: 2,
            write_index: true,
            bypass_high_entropy: true,
        };
        let mut archive = Vec::new();
        let info = compress_stream(&mut Cursor::new(&random), &mut archive, &opts).unwrap();
        assert_eq!(info.segments.len(), 1);
        let seg = info.segments[0];
        assert_eq!(seg.kind, StreamKind::HighEntropyRaw);
        assert_ne!(seg.flags & SEG_FLAG_BYPASS_STORE, 0);
        assert_eq!(seg.stored_len, random.len() as u32);

        let mut restored = Vec::new();
        decompress_stream(&mut Cursor::new(&archive), &mut restored, 128 << 20, 2).unwrap();
        assert_eq!(restored, random);
    }

    /// Model level recorded in each segment payload (zero for a stored segment).
    #[cfg(feature = "cl")]
    fn segment_levels(archive: &[u8], info: &ArchiveInfo) -> Vec<u8> {
        let ends = info.segments.iter().skip(1).map(|s| s.comp_offset);
        let trailer = info.segments.last().map(|s| {
            let mut cur = Cursor::new(&archive[s.comp_offset as usize + 1..]);
            let (_, hdr_bytes) = format::read_segment_header(&mut cur, usize::MAX).unwrap();
            s.comp_offset + 1 + hdr_bytes + u64::from(s.stored_len)
        });
        info.segments
            .iter()
            .zip(ends.chain(trailer))
            .map(|(s, end)| archive[(end - u64::from(s.stored_len)) as usize + 1])
            .collect()
    }

    #[cfg(feature = "cl")]
    #[test]
    fn turbo_codes_full_segments_at_default_settings() {
        // The plan used to charge 64 scratch bytes per input byte, so a 4 MiB segment did
        // not fit the default 256 MiB ceiling and was stored whatever its contents.
        let data = sample_xml(50_000);
        assert!(data.len() > 2 * DEFAULT_SEGMENT_BYTES);
        let opts = ArchiveOptions {
            tier: Tier::Turbo,
            level: 3,
            threads: 4,
            ..ArchiveOptions::default()
        };
        let mut archive = Vec::new();
        let info = compress_stream(&mut Cursor::new(&data), &mut archive, &opts).unwrap();
        assert_eq!(segment_levels(&archive, &info), [3, 3, 3]);
        assert!(archive.len() < data.len() / 4, "{} bytes", archive.len());

        let mut restored = Vec::new();
        decompress_stream(&mut Cursor::new(&archive), &mut restored, DEFAULT_MAX_MEM_BYTES, 4).unwrap();
        assert_eq!(restored, data);
    }

    #[cfg(feature = "cl")]
    #[test]
    fn turbo_reaches_the_optimal_parser_at_default_settings() {
        // Levels 5..=9 were charged 8192 bytes per input byte and never selected: the
        // segment fell back to level 4.
        let data = sample_xml(2_000);
        for level in [6, 9] {
            let opts = ArchiveOptions {
                tier: Tier::Turbo,
                level,
                threads: 1,
                ..ArchiveOptions::default()
            };
            let mut archive = Vec::new();
            let info = compress_stream(&mut Cursor::new(&data), &mut archive, &opts).unwrap();
            assert_eq!(segment_levels(&archive, &info), [level as u8]);
            let mut restored = Vec::new();
            decompress_stream(&mut Cursor::new(&archive), &mut restored, DEFAULT_MAX_MEM_BYTES, 1)
                .unwrap();
            assert_eq!(restored, data);
        }
    }

    #[cfg(feature = "cl")]
    #[test]
    fn turbo_workers_follow_the_memory_ceiling() {
        // One worker holds a few times its segment, not the whole ceiling: the default
        // settings run several workers, and decoding takes far less than encoding.
        let seg = DEFAULT_SEGMENT_BYTES;
        let max = DEFAULT_MAX_MEM_BYTES;
        let mut last = 0;
        for level in 1..=9 {
            let budget = worker_budget_for_tier(Tier::Turbo, level, max, seg);
            assert!(budget >= last && budget <= max, "level {level}: {budget}");
            last = budget;
        }
        assert!(max / worker_budget_for_tier(Tier::Turbo, 1, max, seg) >= 16);
        assert!(max / worker_budget_for_tier(Tier::Turbo, 4, max, seg) >= 6);
        assert!(max / worker_budget_for_tier(Tier::Turbo, 6, max, seg) >= 3);
        // A ceiling below the need of a level is the budget: the codec then picks a lower
        // level or stores, as before.
        assert_eq!(worker_budget_for_tier(Tier::Turbo, 9, 32 << 20, seg), 32 << 20);
    }

    /// The archive of `data` at a High level, decoded again on one thread and on four.
    #[cfg(feature = "cc")]
    fn high_archive(data: &[u8], level: i32, max_mem_bytes: usize, threads: usize) -> (Vec<u8>, ArchiveInfo) {
        let opts = ArchiveOptions {
            tier: Tier::High,
            level,
            max_mem_bytes,
            segment_bytes: 64 << 10,
            threads,
            write_index: true,
            bypass_high_entropy: true,
        };
        let mut archive = Vec::new();
        let info = compress_stream(&mut Cursor::new(data), &mut archive, &opts).unwrap();
        for threads in [1, 4] {
            let mut back = Vec::new();
            decompress_stream(&mut Cursor::new(&archive), &mut back, max_mem_bytes, threads).unwrap();
            assert!(back == data, "High L{level} at {max_mem_bytes} bytes, {threads} threads");
        }
        (archive, info)
    }

    /// High levels 1 and 2 are level 3, whatever the threads.
    #[cfg(feature = "cc")]
    #[test]
    fn high_starts_at_level_3() {
        let mut data = sample_xml(900);
        data.extend_from_slice(&pseudo_random(20_000, 77));
        let (third, info) = high_archive(&data, 3, 512 << 20, 1);
        assert!(info.segments.len() >= 2);
        for (level, threads) in [(1, 1), (1, 4), (2, 1), (3, 4)] {
            let (archive, same) = high_archive(&data, level, 512 << 20, threads);
            assert!(archive == third, "High L{level}, {threads} threads");
            assert_eq!(same, info);
        }
        let (fourth, _) = high_archive(&data, 4, 512 << 20, 1);
        assert!(fourth != third, "level 4 keeps its own model");

        let empty = high_archive(&[], 1, 512 << 20, 1).0;
        assert!(empty == high_archive(&[], 3, 512 << 20, 1).0);
    }

    /// Without the memory of level 3, they still code with what fits.
    #[cfg(feature = "cc")]
    #[test]
    fn high_level_1_steps_down_with_its_memory() {
        let data = sample_xml(900);
        let roomy = high_archive(&data, 1, 512 << 20, 1).0;
        for mem in [32 << 20, 24 << 20, 20 << 20] {
            let (archive, info) = high_archive(&data, 1, mem, 1);
            assert!(archive.len() < data.len(), "{mem} bytes: {}", archive.len());
            assert!(archive.len() >= roomy.len() && info.segments.len() >= 2);
        }
    }

    #[test]
    fn levels_out_of_range_are_refused_as_asked() {
        for (tier, level) in [(Tier::High, 0), (Tier::High, 10), (Tier::High, -1), (Tier::Turbo, 0)] {
            let opts = ArchiveOptions { tier, level, ..ArchiveOptions::default() };
            let err = compress_stream(&mut Cursor::new(b"abc"), &mut Vec::new(), &opts).unwrap_err();
            assert!(err.to_string().contains(&format!("(got {level})")), "{err}");
        }
    }

    #[cfg(all(feature = "cl", feature = "cb", feature = "cc"))]
    #[test]
    fn single_thread_and_four_thread_archives_are_bit_identical() {
        // Multi-segment mixed XML + random input exercising both coded and bypass segments.
        let mut payload = sample_xml(260);
        payload.extend_from_slice(&pseudo_random(20_000, 77));
        payload.extend_from_slice(&sample_xml(180));

        for (tier, level) in [(Tier::Turbo, 3), (Tier::Balanced, 3), (Tier::High, 1)] {
            let mut opts_1t = ArchiveOptions {
                tier,
                level,
                max_mem_bytes: 256 << 20,
                segment_bytes: 16 << 10,
                threads: 1,
                write_index: true,
                bypass_high_entropy: true,
            };
            let mut arc_1t = Vec::new();
            let info_1t = compress_stream(&mut Cursor::new(&payload), &mut arc_1t, &opts_1t).unwrap();
            assert!(info_1t.segments.len() >= 4);

            opts_1t.threads = 4;
            let mut arc_4t = Vec::new();
            let info_4t = compress_stream(&mut Cursor::new(&payload), &mut arc_4t, &opts_1t).unwrap();

            assert_eq!(arc_1t, arc_4t, "{tier:?} 1T and 4T archives must be byte-identical");
            assert_eq!(info_1t, info_4t);

            let mut dec_1t = Vec::new();
            let mut dec_4t = Vec::new();
            decompress_stream(&mut Cursor::new(&arc_4t), &mut dec_1t, 256 << 20, 1).unwrap();
            decompress_stream(&mut Cursor::new(&arc_4t), &mut dec_4t, 256 << 20, 4).unwrap();
            assert_eq!(dec_1t, payload);
            assert_eq!(dec_4t, payload);
        }
    }

    #[test]
    fn legacy_and_v2_magic_detection() {
        assert_eq!(detect_format(b"UZ2\x00rest"), Some(ArchiveFormat::UzV2));
        assert!(!is_legacy_magic(b"UZ2\x00rest"));

        assert_eq!(detect_format(b"UL\x07\x00"), Some(ArchiveFormat::LegacyUl));
        assert!(is_legacy_magic(b"UL\x07\x00"));

        assert_eq!(detect_format(b"UB\x03\x00"), Some(ArchiveFormat::LegacyUb));
        assert!(is_legacy_magic(b"UB\x03\x00"));

        assert_eq!(detect_format(b"UC\x05\x01"), Some(ArchiveFormat::LegacyUc));
        assert!(is_legacy_magic(b"UC\x05\x01"));

        assert_eq!(detect_format(b"UZ\x1b\x00"), Some(ArchiveFormat::LegacyUz));
        assert!(is_legacy_magic(b"UZ\x1b\x00"));

        // Truncated UZ2 prefix must not be misidentified as legacy UZ.
        assert_eq!(detect_format(b"UZ2"), None);
        assert!(!is_legacy_magic(b"UZ2"));
        assert_eq!(detect_format(b"PK\x03\x04"), None);
        assert_eq!(detect_format(b""), None);
    }

    #[cfg(all(feature = "cl", feature = "cb", feature = "cc"))]
    #[test]
    fn compat_decompress_bytes_supports_legacy_ul_ub_uc_and_uzv2() {
        let sample = sample_xml(30);

        let ul = uz_models::cl::compress(&sample, 1, 1);
        assert_eq!(detect_format(&ul), Some(ArchiveFormat::LegacyUl));
        assert_eq!(decompress_bytes(&ul, 128 << 20, 1).unwrap(), sample);

        let ub = uz_models::cb::compress(&sample, 1, 1);
        assert_eq!(detect_format(&ub), Some(ArchiveFormat::LegacyUb));
        assert_eq!(decompress_bytes(&ub, 128 << 20, 1).unwrap(), sample);

        let uc = uz_models::cc::compress(&sample, 1, 1);
        assert_eq!(detect_format(&uc), Some(ArchiveFormat::LegacyUc));
        assert_eq!(decompress_bytes(&uc, 128 << 20, 1).unwrap(), sample);

        let opts = ArchiveOptions {
            tier: Tier::Turbo,
            level: 1,
            max_mem_bytes: 128 << 20,
            segment_bytes: 16 << 10,
            threads: 2,
            write_index: true,
            bypass_high_entropy: true,
        };
        let mut uz2 = Vec::new();
        compress_stream(&mut Cursor::new(&sample), &mut uz2, &opts).unwrap();
        assert_eq!(detect_format(&uz2), Some(ArchiveFormat::UzV2));
        assert_eq!(decompress_bytes(&uz2, 128 << 20, 2).unwrap(), sample);
    }

    #[cfg(feature = "cl")]
    #[test]
    fn corrupt_and_truncated_archives_fail_cleanly() {
        let data = sample_xml(60);
        let opts = ArchiveOptions {
            tier: Tier::Turbo,
            level: 2,
            max_mem_bytes: 128 << 20,
            segment_bytes: 8 << 10,
            threads: 2,
            write_index: true,
            bypass_high_entropy: true,
        };
        let mut archive = Vec::new();
        compress_stream(&mut Cursor::new(&data), &mut archive, &opts).unwrap();

        // 1. Truncated at various points.
        for cut in [0usize, 3, 12, ARCHIVE_HEADER_LEN, ARCHIVE_HEADER_LEN + 10, archive.len() - 5] {
            assert!(
                verify_stream(&mut Cursor::new(&archive[..cut]), 128 << 20, 2).is_err(),
                "truncated archive (len={cut}) must fail verification"
            );
            assert!(
                inspect_archive(&mut Cursor::new(&archive[..cut])).is_err(),
                "truncated archive (len={cut}) must fail inspect"
            );
        }

        // 2. Bad magic.
        let mut bad_magic = archive.clone();
        bad_magic[0] = b'X';
        assert!(matches!(
            verify_stream(&mut Cursor::new(&bad_magic), 128 << 20, 1),
            Err(Error::CorruptStream(_))
        ));

        // 3. Unsupported version.
        let mut bad_ver = archive.clone();
        bad_ver[4] = 99;
        assert!(matches!(
            verify_stream(&mut Cursor::new(&bad_ver), 128 << 20, 1),
            Err(Error::Unsupported(_))
        ));

        // 4. Flipped byte in segment payload triggers CRC/decode failure.
        let mut bad_payload = archive.clone();
        let mid = ARCHIVE_HEADER_LEN + SEGMENT_HEADER_LEN + 10;
        bad_payload[mid] ^= 0xFF;
        assert!(verify_stream(&mut Cursor::new(&bad_payload), 128 << 20, 2).is_err());

        // 5. Flipped byte in footer index fails both inspect and verify.
        let mut bad_index = archive.clone();
        let idx_pos = bad_index.len() - INDEX_EOF_LEN - 6;
        bad_index[idx_pos] ^= 0x80;
        assert!(matches!(
            inspect_archive(&mut Cursor::new(&bad_index)),
            Err(Error::CorruptStream(_))
        ));
        assert!(matches!(
            verify_stream(&mut Cursor::new(&bad_index), 128 << 20, 2),
            Err(Error::CorruptStream(_))
        ));

        // 6. Forged huge stored_len fails without OOM.
        let mut forged = archive[..ARCHIVE_HEADER_LEN + 1 + SEGMENT_HEADER_LEN].to_vec();
        // stored_len is at offset 1 + 8..12 after archive header.
        let off = ARCHIVE_HEADER_LEN + 1 + 8;
        forged[off..off + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(verify_stream(&mut Cursor::new(&forged), 64 << 20, 1).is_err());

        // 7. Decoder memory ceiling below segment requirements fails cleanly.
        assert!(matches!(
            verify_stream(&mut Cursor::new(&archive), 0, 1),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            verify_stream(&mut Cursor::new(&archive), MIN_MAX_MEM_BYTES, 1),
            Err(Error::InvalidInput(_))
        ));
    }

    #[cfg(not(feature = "cm"))]
    #[test]
    fn disabled_cm_tiers_report_unsupported() {
        let opts = ArchiveOptions {
            tier: Tier::UltraCm,
            ..ArchiveOptions::default()
        };
        let mut out = Vec::new();
        assert!(matches!(
            compress_stream(&mut Cursor::new(b"hello"), &mut out, &opts),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            decompress_bytes(b"UZ\x1b\x00xxxxxxxxxxxxxxxxxxxx", 64 << 20, 1),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn positioned_event_order_in_descriptor_matches_kernels() {
        let mut desc = StreamDescriptor::generic(StreamKind::StructuredTable);
        desc.events.push(PositionedEvent {
            offset: 4,
            event: StreamEvent::RecordStride { stride_bytes: 16 },
        });
        let raw = encode_stream_descriptor(&desc).unwrap();
        let back = decode_stream_descriptor(&raw).unwrap();
        assert_eq!(back.event_cursor().unwrap().len(), 1);
    }
}
