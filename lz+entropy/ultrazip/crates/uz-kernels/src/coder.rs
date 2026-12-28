//! Exact port of `src/coder.h`: carry-less 32-bit binary arithmetic coder.
//! Optimized with a local stack output buffer in `Encoder` (eliminating per-byte `Vec::push`
//! length/capacity reloads) and a raw-pointer fast path in `Decoder`.

use std::marker::PhantomData;

const ENC_BUF_CAP: usize = 256;

pub struct Encoder<'a> {
    pub x1: u32,
    pub x2: u32,
    pub out: &'a mut Vec<u8>,
    buf: [u8; ENC_BUF_CAP],
    buf_len: usize,
}

impl<'a> Encoder<'a> {
    #[inline(always)]
    pub fn new(out: &'a mut Vec<u8>) -> Self {
        Self {
            x1: 0,
            x2: 0xFFFF_FFFF,
            out,
            buf: [0u8; ENC_BUF_CAP],
            buf_len: 0,
        }
    }

    #[cold]
    #[inline(never)]
    fn drain_buf(&mut self) {
        self.out.extend_from_slice(&self.buf[..self.buf_len]);
        self.buf_len = 0;
    }

    #[inline(always)]
    pub fn encode(&mut self, bit: i32, p1: u32) {
        let mut x1 = self.x1;
        let mut x2 = self.x2;
        let xmid = x1.wrapping_add((((x2 - x1) as u64 * p1 as u64) >> 16) as u32);
        if bit != 0 {
            x2 = xmid;
        } else {
            x1 = xmid.wrapping_add(1);
        }
        if ((x1 ^ x2) & 0xFF00_0000) == 0 {
            if self.buf_len > ENC_BUF_CAP - 4 {
                self.drain_buf();
            }
            let mut bl = self.buf_len;
            loop {
                // SAFETY: bl <= ENC_BUF_CAP - 4 on entry, and after at most 4 iterations
                // x1 == 0 and x2 == 0xFFFF_FFFF, so (x1 ^ x2) & 0xFF00_0000 != 0.
                unsafe {
                    *self.buf.get_unchecked_mut(bl) = (x2 >> 24) as u8;
                }
                bl += 1;
                x1 <<= 8;
                x2 = (x2 << 8) | 0xFF;
                if ((x1 ^ x2) & 0xFF00_0000) != 0 {
                    break;
                }
            }
            self.buf_len = bl;
        }
        self.x1 = x1;
        self.x2 = x2;
    }

    #[inline(always)]
    pub fn flush(&mut self) {
        if self.buf_len != 0 {
            self.drain_buf();
        }
        self.out.push(((self.x1 >> 24).wrapping_add(1)) as u8);
    }
}

impl Drop for Encoder<'_> {
    #[inline]
    fn drop(&mut self) {
        if self.buf_len != 0 {
            self.drain_buf();
        }
    }
}

pub struct Decoder<'a> {
    pub x1: u32,
    pub x2: u32,
    pub x: u32,
    ptr: *const u8,
    end: *const u8,
    _marker: PhantomData<&'a [u8]>,
}

impl<'a> Decoder<'a> {
    #[inline(always)]
    pub fn new(data: &'a [u8]) -> Self {
        let ptr = data.as_ptr();
        // SAFETY: data.len() is within the allocation of data.
        let end = unsafe { ptr.add(data.len()) };
        let mut d = Self {
            x1: 0,
            x2: 0xFFFF_FFFF,
            x: 0,
            ptr,
            end,
            _marker: PhantomData,
        };
        if data.len() >= 4 {
            d.x = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
            // SAFETY: data.len() >= 4, so ptr + 4 stays within (or one past) the slice.
            d.ptr = unsafe { ptr.add(4) };
        } else {
            for _ in 0..4 {
                d.x = (d.x << 8) | d.next_cold();
            }
        }
        d
    }

    #[cold]
    #[inline(never)]
    fn next_cold(&mut self) -> u32 {
        if self.ptr < self.end {
            // SAFETY: ptr < end, and both point into the slice borrowed for 'a,
            // so ptr is in bounds and readable.
            let b = unsafe { *self.ptr };
            // SAFETY: ptr < end, so ptr + 1 is at most one past the end of the slice.
            self.ptr = unsafe { self.ptr.add(1) };
            b as u32
        } else {
            0
        }
    }

    #[inline(always)]
    pub fn decode(&mut self, p1: u32) -> i32 {
        let mut x1 = self.x1;
        let mut x2 = self.x2;
        let xmid = x1.wrapping_add((((x2 - x1) as u64 * p1 as u64) >> 16) as u32);
        let mut x = self.x;
        let bit = i32::from(x <= xmid);
        if bit != 0 {
            x2 = xmid;
        } else {
            x1 = xmid.wrapping_add(1);
        }
        if ((x1 ^ x2) & 0xFF00_0000) == 0 {
            if (self.end as usize) - (self.ptr as usize) >= 4 {
                let mut p = self.ptr;
                loop {
                    x1 <<= 8;
                    x2 = (x2 << 8) | 0xFF;
                    // SAFETY: end - ptr >= 4 on entry, and after at most 4 iterations
                    // x1 == 0 and x2 == 0xFFFF_FFFF, so (x1 ^ x2) & 0xFF00_0000 != 0.
                    let b = unsafe { *p };
                    // SAFETY: same bound as above; p + 1 <= end.
                    p = unsafe { p.add(1) };
                    x = (x << 8) | (b as u32);
                    if ((x1 ^ x2) & 0xFF00_0000) != 0 {
                        break;
                    }
                }
                self.ptr = p;
            } else {
                while ((x1 ^ x2) & 0xFF00_0000) == 0 {
                    x1 <<= 8;
                    x2 = (x2 << 8) | 0xFF;
                    x = (x << 8) | self.next_cold();
                }
            }
        }
        self.x1 = x1;
        self.x2 = x2;
        self.x = x;
        bit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_encode(bits: &[(i32, u32)]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut x1 = 0u32;
        let mut x2 = 0xFFFF_FFFFu32;
        for &(bit, p1) in bits {
            let xmid = x1.wrapping_add((((x2 - x1) as u64 * p1 as u64) >> 16) as u32);
            if bit != 0 {
                x2 = xmid;
            } else {
                x1 = xmid.wrapping_add(1);
            }
            while ((x1 ^ x2) & 0xFF00_0000) == 0 {
                out.push((x2 >> 24) as u8);
                x1 <<= 8;
                x2 = (x2 << 8) | 0xFF;
            }
        }
        out.push(((x1 >> 24).wrapping_add(1)) as u8);
        out
    }

    #[test]
    fn single_symbol_roundtrips_with_extreme_probabilities() {
        for p in [1, 32768, 65535] {
            for bit in [0, 1] {
                let mut encoded = vec![0xA5];
                {
                    let mut encoder = Encoder::new(&mut encoded);
                    encoder.encode(bit, p);
                    encoder.flush();
                }
                assert_eq!(encoded[0], 0xA5);
                assert_eq!(Decoder::new(&encoded[1..]).decode(p), bit);
            }
        }
    }

    #[test]
    fn test_coder_bit_exact_and_roundtrip() {
        let mut s = 0xCAFE_BABE_1234_5678u64;
        let mut bits = Vec::with_capacity(100_000);
        for i in 0..100_000 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let p1 = match i % 16 {
                0 => 1,
                1 => 65535,
                2 => 32768,
                _ => (((s >> 40) as u32) & 0xFFFF).clamp(1, 65535),
            };
            let bit = ((s >> 63) & 1) as i32;
            bits.push((bit, p1));
        }

        let expected = ref_encode(&bits);
        let mut actual = Vec::new();
        {
            let mut enc = Encoder::new(&mut actual);
            for &(bit, p1) in &bits {
                enc.encode(bit, p1);
            }
            enc.flush();
        }
        assert_eq!(actual, expected, "encoded stream must be 100% bit-exact");

        let mut dec = Decoder::new(&actual);
        for (idx, &(want_bit, p1)) in bits.iter().enumerate() {
            assert_eq!(dec.decode(p1), want_bit, "mismatch at bit {idx}");
        }

        // Edge case: tiny streams (< 4 bytes)
        for n in [0usize, 1, 2, 7, 15] {
            let sub = &bits[..n];
            let mut enc_out = Vec::new();
            {
                let mut enc = Encoder::new(&mut enc_out);
                for &(b, p) in sub {
                    enc.encode(b, p);
                }
                enc.flush();
            }
            assert_eq!(enc_out, ref_encode(sub));
            let mut dec = Decoder::new(&enc_out);
            for &(b, p) in sub {
                assert_eq!(dec.decode(p), b);
            }
        }
    }
}
