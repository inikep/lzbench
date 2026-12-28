//! Constants for folding a CRC-32 with carry-less multiplication, all computed from the polynomial
//!
//! A 64-bit operand stands for a polynomial with bit 63 - k as x^k, and the carry-less product of two of them is one
//! bit longer than the product of the polynomials: x · a · b. A 32-bit key in the low half of an operand stands for
//! x^32 · k. A 128-bit chunk of the message `bits` before another one is L · x^64 + H, with its first eight bytes L as
//! the high part. Moving it by `bits` means multiplying L by x^(64 + bits) and H by x^bits, so the keys are those
//! powers mod P, divided by the x^33 that the products add.
use super::plain::POLY;

/// c · x mod P
const fn mulx(c: u32) -> u32 {
    c >> 1 ^ (c & 1) * POLY
}

/// c / x mod P: P has the term 1, so the bit that comes out of `mulx` tells whether P was added.
const fn divx(c: u32) -> u32 {
    if c >> 31 == 0 { c << 1 } else { (c ^ POLY) << 1 | 1 }
}

/// a · b mod P
const fn mul(a: u32, b: u32) -> u32 {
    let mut r = 0;
    let mut i = 0;
    while i < 32 {
        r = mulx(r) ^ if b >> i & 1 != 0 { a } else { 0 };
        i += 1;
    }
    r
}

/// x^e mod P
pub(super) const fn xpow(e: i64) -> u32 {
    let mut r = 1 << 31;
    if e < 0 {
        let mut i = 0;
        while i < -e {
            r = divx(r);
            i += 1;
        }
        return r;
    }
    let (mut base, mut e) = (1 << 30, e);
    while e != 0 {
        if e & 1 != 0 {
            r = mul(r, base);
        }
        base = mul(base, base);
        e >>= 1;
    }
    r
}

/// The keys that move a 128-bit chunk by `bits`, for its low and its high 64 bits
#[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
pub(super) const fn fold(bits: i64) -> [u32; 2] {
    [xpow(bits + 31), xpow(bits - 33)]
}

/// The same as 64-bit operands
#[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
pub(super) const fn fold64(bits: i64) -> [u64; 2] {
    let [lo, hi] = fold(bits);
    [lo as u64, hi as u64]
}

/// P with its x^32, as an operand of 33 bits
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(super) const P: u64 = (POLY as u64) << 1 | 1;

/// x^95 / P, rounded down, as an operand: the reciprocal for Barrett's reduction of 96 bits to 32
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(super) const MU: u64 = {
    let p = (POLY.reverse_bits() as u128) | 1 << 32;
    let (mut r, mut q) = (1u128 << 95, 0u64);
    let mut i = 95;
    while i >= 32 {
        if r >> i & 1 != 0 {
            r ^= p << (i - 32);
            q |= 1 << (i - 32);
        }
        i -= 1;
    }
    q.reverse_bits()
};

#[cfg(test)]
mod tests {
    #[test]
    fn constants() {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        assert_eq!((super::P, super::MU), (0x1_db71_0641, 0xb4e5_b025_f701_1641));
        // The keys that others write out for 128 and 512 bits, x^(bits + 32) and x^(bits - 32) shifted by one
        let others = |bits: i64| [super::xpow(bits + 32) as u64 * 2, super::xpow(bits - 32) as u64 * 2];
        assert_eq!(others(128), [0x1_7519_97d0, 0x0_ccaa_009e]);
        assert_eq!(others(512), [0x1_5444_2bd4, 0x1_c6e4_1596]);
        // x^-1 is the inverse of x
        assert_eq!(super::mul(super::xpow(-1), super::xpow(1)), super::xpow(0));
    }
}
