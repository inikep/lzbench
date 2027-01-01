//! Output limits of the inverse transforms.
//!
//! A segment announces the size of its original bytes, and a valid stream gives back exactly
//! that many. The `*_bounded` decoders take this size as `max_out` and refuse a stream that asks
//! for more before they build it, so a few hostile bytes cannot fill the memory.

use super::reorder::Sink;

/// Appends to `out` up to `max` bytes in total. What goes beyond is dropped, and `ok` turns
/// false. The caller clears `out` first.
pub struct BoundedSink<'a> {
    pub out: &'a mut Vec<u8>,
    pub max: usize,
    pub ok: bool,
}

impl Sink for BoundedSink<'_> {
    #[inline]
    fn limit(&self) -> usize {
        self.max - self.out.len()
    }
    #[inline]
    fn reserve_hint(&mut self, cap: usize) {
        let left = self.limit();
        self.ok &= self.out.try_reserve(cap.min(left)).is_ok();
    }
    #[inline]
    fn push_byte(&mut self, b: u8) {
        if self.ok && self.out.len() < self.max {
            self.out.push(b);
        } else {
            self.ok = false;
        }
    }
    #[inline]
    fn push_slice(&mut self, s: &[u8]) {
        if self.ok && s.len() <= self.limit() {
            self.out.extend_from_slice(s);
        } else {
            self.ok = false;
        }
    }
}

/// Runs `decode` on an emptied `out` that accepts at most `max_out` bytes.
#[inline]
pub fn decode_to(out: &mut Vec<u8>, max_out: usize, decode: impl FnOnce(&mut BoundedSink) -> bool) -> bool {
    out.clear();
    let mut sink = BoundedSink { out, max: max_out, ok: true };
    decode(&mut sink) && sink.ok
}

/// Limit of the stages between the stream and a segment of `max_out` bytes.
///
/// A stage can be longer than the original: at worst 1.73 times for the page reorder and 1.78
/// times for the shredded page metadata, each on tiny pages. `rambot` adds at most one byte per
/// mark and `wiki_pack` is only kept when it shrinks its input, which leaves the whole chain
/// under 2.3 times.
#[inline]
pub fn stage_limit(max_out: usize) -> usize {
    max_out.saturating_mul(3).saturating_add(1 << 20)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sink_stops_at_its_limit() {
        let mut out = Vec::new();
        let mut sink = BoundedSink { out: &mut out, max: 5, ok: true };
        sink.reserve_hint(usize::MAX);
        assert!(sink.ok && sink.out.capacity() < 64, "a hint reserves the limit at most");
        sink.push_slice(b"abc");
        sink.push_byte(b'd');
        assert_eq!((sink.limit(), sink.ok), (1, true));
        sink.push_slice(b"ef");
        assert!(!sink.ok, "one byte over the limit");
        sink.push_byte(b'g');
        assert_eq!(out, b"abcd", "nothing is added after a refusal");
    }

    #[test]
    fn decode_to_refuses_what_does_not_fit() {
        let mut out = b"left over".to_vec();
        let mut decode = |max, ok| decode_to(&mut out, max, |sink| { sink.push_slice(b"1234"); ok });
        assert!(decode(4, true) && decode(usize::MAX, true));
        assert!(!decode(3, true), "the decoder does not know that its output was cut");
        assert!(!decode(4, false));
        assert_eq!(out, b"1234");
    }

    #[test]
    fn stage_limit_saturates() {
        assert_eq!(stage_limit(10), 30 + (1 << 20));
        assert_eq!(stage_limit(usize::MAX), usize::MAX);
    }
}
