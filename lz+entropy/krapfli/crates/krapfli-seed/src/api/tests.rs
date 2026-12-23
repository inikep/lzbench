// SPDX-License-Identifier: MIT
//! Unit tests for the parent module.

use super::*;

#[test]
fn encoder_failures_carry_the_encoder_message() {
    assert_eq!(
        encoder_error("no room"),
        Error::Encoder("no room".to_owned())
    );
    assert_eq!(encoder_error("x").to_string(), "encoder: x");
}

#[test]
fn each_postfix_count_has_its_own_direct_code_steps() {
    let check = |npostfix: u8, ndirect| {
        Params {
            npostfix: Some(npostfix),
            ndirect: Some(ndirect),
            ..Params::default()
        }
        .validate()
    };
    // RFC 7932 section 4: NDIRECT is 0..=15 shifted left by NPOSTFIX.
    for npostfix in 0..=MAX_NPOSTFIX {
        for msb in 0..=15u32 {
            assert_eq!(check(npostfix, msb << npostfix), Ok(()));
        }
        let ndirect = 16u32 << npostfix;
        assert_eq!(
            check(npostfix, ndirect),
            Err(Error::InvalidNdirect { ndirect, npostfix })
        );
    }
}

/// Runs `test` on a fresh driver for `params`.
fn with_driver(params: &Params, test: impl FnOnce(&mut Driver<'_, '_>)) {
    let mut compressor = Compressor::new(params.config().unwrap());
    let session = compressor.start(StreamConfig::default()).unwrap();
    let mut driver = Driver {
        block: session.block_limit(),
        session,
        out: Vec::new(),
        buffer: vec![0; OUTPUT_CHUNK],
        filled: 0,
        full: false,
        pending: false,
    };
    test(&mut driver);
}

/// Bytes that do not compress.
fn noise(len: usize) -> Vec<u8> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    core::iter::repeat_with(|| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state.to_le_bytes()[3]
    })
    .take(len)
    .collect()
}

#[test]
fn a_block_that_produces_no_output_does_not_hold_up_the_next() {
    let params = Params {
        quality: 10,
        lgblock: 16,
        ..Params::default()
    };
    with_driver(&params, |driver| {
        // Two blocks that stay inside one unfinished meta-block, so encoding
        // them leaves nothing to take.
        let input = vec![b'a'; 2 * driver.block];
        assert_eq!(driver.call(&input).unwrap(), &[] as &[u8]);
        assert!(driver.out.is_empty(), "the fixture produced output");
        // The call therefore goes on to encode the second block as well.
        assert!(!driver.full);
        assert!(!driver.pending);
    });
}

#[test]
fn feeding_collects_output_larger_than_the_buffer() {
    let params = Params {
        quality: 10,
        lgwin: 16,
        lgblock: 16,
        ..Params::default()
    };
    with_driver(&params, |driver| {
        // Enough incompressible blocks to close a meta-block that does not fit
        // the output buffer.
        let block = noise(driver.block);
        let mut largest = 0;
        for _ in 0..8 {
            driver.session.set_eager(true);
            let produced = driver.feed(&block).unwrap();
            driver.session.set_eager(false);
            largest = largest.max(produced);
            // Nothing is left waiting in the session.
            assert_eq!(driver.feed(&[]).unwrap(), 0);
        }
        assert!(largest > OUTPUT_CHUNK, "the fixture produced {largest}");
    });
}

#[test]
fn feeding_without_room_for_output_stalls_instead_of_spinning() {
    let (done, stalled) = std::sync::mpsc::channel();
    // On its own thread, so that a driver that spins fails the test.
    std::thread::spawn(move || {
        let params = Params {
            quality: 10,
            lgwin: 16,
            lgblock: 16,
            ..Params::default()
        };
        with_driver(&params, |driver| {
            driver.buffer.clear();
            driver.session.set_eager(true);
            let block = noise(driver.block);
            // Feed until a block produces output that has nowhere to go, then
            // ask again while it is still waiting.
            let first = (0..16).find_map(|_| driver.feed(&block).err());
            done.send((first, driver.feed(&[]))).unwrap();
        });
    });
    let (first, again) = stalled
        .recv_timeout(std::time::Duration::from_secs(10))
        .expect("the driver spun");
    assert_eq!(first, Some(Error::Stalled));
    assert_eq!(again, Err(Error::Stalled));
}
