//! Streaming 64-bit Bits-Back rANS coder (`O(1)` amortized per symbol) and dyadic simplex
//! quantization.
//!
//! Includes a self-delimiting outer `BigUint` wrapper (`wrap_outer` / `unwrap_outer`) with a
//! caller-enforced maximum decoded length cap to prevent untrusted length-inflation DoS.

use crate::fixed_math::exp2_neg_q16_to_q30;
use crate::{Error, Result};

/// Dyadic simplex precision `Q = 2^20`.
pub const SIMPLEX_Q_BITS: u32 = 20;
/// Total quantized mass on the simplex (`1 << 20`).
pub const SIMPLEX_Q: u32 = 1 << SIMPLEX_Q_BITS;
const SIMPLEX_Q_MASK: u32 = SIMPLEX_Q - 1;

/// Lower normalization bound for the 64-bit rANS state: `head in [2^31, 2^63)`.
pub const RANS_L: u64 = 1u64 << 31;
const RANS_M_SHIFTED: u64 = (RANS_L >> SIMPLEX_Q_BITS) << 32; // 2^43

/// Little-endian base-`2^32` unsigned integer used strictly for the outer `wrap_outer` integer.
///
/// Invariant: no trailing zero limbs (`limbs.last() != Some(&0)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BigUint {
    limbs: Vec<u32>,
}

impl BigUint {
    /// Returns zero.
    #[inline]
    pub fn zero() -> Self {
        Self { limbs: Vec::new() }
    }

    /// Constructs a `BigUint` from a `u64`.
    #[inline]
    pub fn from_u64(val: u64) -> Self {
        if val == 0 {
            return Self::zero();
        }
        let lo = val as u32;
        let hi = (val >> 32) as u32;
        if hi == 0 {
            Self { limbs: vec![lo] }
        } else {
            Self {
                limbs: vec![lo, hi],
            }
        }
    }

    #[inline]
    fn from_canonical_limbs_le(mut limbs: Vec<u32>) -> Self {
        normalize_limbs(&mut limbs);
        Self { limbs }
    }

    /// Returns `true` if the value is zero.
    #[inline]
    pub fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    /// Returns the low 64 bits.
    #[inline]
    pub fn low_u64(&self) -> u64 {
        match self.limbs.len() {
            0 => 0,
            1 => u64::from(self.limbs[0]),
            _ => u64::from(self.limbs[0]) | (u64::from(self.limbs[1]) << 32),
        }
    }

    /// Returns the minimum bit length required to represent this integer (`0` for zero).
    pub fn bit_len(&self) -> usize {
        match self.limbs.last() {
            None => 0,
            Some(&top) => (self.limbs.len() - 1) * 32 + (32 - top.leading_zeros() as usize),
        }
    }

    /// Returns the 2-adic valuation (trailing zero bit count; `0` for zero).
    pub fn trailing_zeros(&self) -> u32 {
        for (idx, &limb) in self.limbs.iter().enumerate() {
            if limb != 0 {
                return (idx as u32) * 32 + limb.trailing_zeros();
            }
        }
        0
    }

    /// Carry-free bitwise OR into the low 64 bits (caller guarantees cleared low bits).
    #[inline]
    pub fn or_low_u64(&mut self, val: u64) {
        if val == 0 {
            return;
        }
        let lo = val as u32;
        let hi = (val >> 32) as u32;
        let needed = if hi != 0 { 2 } else { 1 };
        if self.limbs.len() < needed {
            self.limbs.resize(needed, 0);
        }
        self.limbs[0] |= lo;
        if hi != 0 {
            self.limbs[1] |= hi;
        }
    }

    /// Shifts left by `bits` bits in `O(limbs.len())`.
    pub fn shl_bits(&mut self, bits: u32) {
        if self.is_zero() || bits == 0 {
            return;
        }
        let word_shift = (bits >> 5) as usize;
        let bit_shift = bits & 31;
        if bit_shift > 0 {
            let mut carry: u32 = 0;
            for limb in &mut self.limbs {
                let next_carry = *limb >> (32 - bit_shift);
                *limb = (*limb << bit_shift) | carry;
                carry = next_carry;
            }
            if carry > 0 {
                self.limbs.push(carry);
            }
        }
        if word_shift > 0 {
            let old_len = self.limbs.len();
            self.limbs.resize(old_len + word_shift, 0);
            self.limbs.copy_within(0..old_len, word_shift);
            self.limbs[..word_shift].fill(0);
        }
        normalize_limbs(&mut self.limbs);
    }

    /// Shifts right by `bits` bits in `O(limbs.len())`.
    pub fn shr_bits(&mut self, bits: u32) {
        if self.is_zero() || bits == 0 {
            return;
        }
        let word_shift = (bits >> 5) as usize;
        if word_shift >= self.limbs.len() {
            self.limbs.clear();
            return;
        }
        if word_shift > 0 {
            self.limbs.drain(0..word_shift);
        }
        let bit_shift = bits & 31;
        if bit_shift > 0 {
            let mut carry: u32 = 0;
            for limb in self.limbs.iter_mut().rev() {
                let next_carry = *limb << (32 - bit_shift);
                *limb = (*limb >> bit_shift) | carry;
                carry = next_carry;
            }
        }
        normalize_limbs(&mut self.limbs);
    }

    /// Serializes to minimal little-endian bytes (empty slice for zero).
    pub fn to_bytes_le(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.limbs.len() * 4);
        for &limb in &self.limbs {
            out.extend_from_slice(&limb.to_le_bytes());
        }
        while out.last() == Some(&0) {
            out.pop();
        }
        out
    }

    /// Deserializes from little-endian bytes, stripping trailing zeros.
    pub fn from_bytes_le(bytes: &[u8]) -> Self {
        let mut limbs = Vec::with_capacity(bytes.len().div_ceil(4));
        for chunk in bytes.chunks(4) {
            let mut buf = [0u8; 4];
            buf[..chunk.len()].copy_from_slice(chunk);
            limbs.push(u32::from_le_bytes(buf));
        }
        Self::from_canonical_limbs_le(limbs)
    }
}

#[inline]
fn normalize_limbs(limbs: &mut Vec<u32>) {
    while limbs.last() == Some(&0) {
        limbs.pop();
    }
}

/// Stack-allocated quantized probability simplex for a power-of-two alphabet size `K`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantizedSimplex<const K: usize> {
    pub freqs: [u32; K],
    pub cdf: [u32; K],
}

impl<const K: usize> QuantizedSimplex<K> {
    const VALID_K: () = assert!(
        K.is_power_of_two() && K >= 2 && K < SIMPLEX_Q as usize,
        "QuantizedSimplex alphabet size K must be a power of two in 2..SIMPLEX_Q"
    );

    /// Quantizes floating-point weights onto the dyadic simplex `Q = 2^20`.
    ///
    /// Non-finite (`NaN`, `+/-inf`) and non-positive entries are ignored; inputs with no valid
    /// positive mass fall back to a uniform distribution. Normalizes by `max_p` so large finite
    /// floats (e.g. `[1e308; K]`) never overflow and always maintain `sum(freqs) == SIMPLEX_Q`.
    #[inline]
    pub fn from_probs(probs: &[f64; K]) -> Self {
        let () = Self::VALID_K;
        let tilde_q = SIMPLEX_Q - (K as u32);

        let max_p = probs
            .iter()
            .copied()
            .filter(|p| p.is_finite() && *p > 0.0)
            .fold(0.0_f64, f64::max);

        let mut freqs = [1u32; K];
        let mut sum_floors: u32 = 0;

        if max_p > 0.0 {
            let mut sum_norm = 0.0_f64;
            for &p in probs {
                if p.is_finite() && p > 0.0 {
                    sum_norm += p / max_p;
                }
            }
            // `sum_norm` lies in [1.0, K], so division never overflows or produces NaN.
            let scale = f64::from(tilde_q) / sum_norm;
            let max_fl = f64::from(tilde_q);
            for i in 0..K {
                let p = probs[i];
                if p.is_finite() && p > 0.0 {
                    let fl = ((p / max_p) * scale).min(max_fl) as u32;
                    freqs[i] = 1 + fl;
                    sum_floors += fl;
                }
            }
        } else {
            let base = tilde_q / (K as u32);
            freqs.fill(1 + base);
            sum_floors = base * (K as u32);
        }

        Self::reconcile_and_build(freqs, sum_floors, tilde_q)
    }

    /// Quantizes unsigned integer weights deterministically using integer arithmetic only.
    ///
    /// Falls back to a uniform distribution when all weights are zero.
    #[inline]
    pub fn from_weights_u32(weights: &[u32; K]) -> Self {
        let () = Self::VALID_K;
        let tilde_q = SIMPLEX_Q - (K as u32);
        let sum_w: u64 = weights.iter().map(|&w| u64::from(w)).sum();

        let mut freqs = [1u32; K];
        let mut sum_floors: u32 = 0;

        if sum_w > 0 {
            let tq = u128::from(tilde_q);
            let sw = u128::from(sum_w);
            for i in 0..K {
                let w = u128::from(weights[i]);
                if w > 0 {
                    let fl = ((w * tq) / sw) as u32;
                    freqs[i] = 1 + fl;
                    sum_floors += fl;
                }
            }
        } else {
            let base = tilde_q / (K as u32);
            freqs.fill(1 + base);
            sum_floors = base * (K as u32);
        }

        Self::reconcile_and_build(freqs, sum_floors, tilde_q)
    }

    /// Quantizes base-2 Q16 log-weights (`p_i ~ 2^(logits_q16[i] / 65536)`) deterministically
    /// across all platforms without floating-point `libm` calls.
    #[inline]
    pub fn from_q16_logits(logits_q16: &[i32; K]) -> Self {
        let () = Self::VALID_K;
        let max_l = logits_q16.iter().copied().max().unwrap_or(0);
        let mut weights = [0u32; K];
        for i in 0..K {
            let diff =
                (i64::from(logits_q16[i]) - i64::from(max_l)).clamp(i64::from(i32::MIN), 0) as i32;
            weights[i] = exp2_neg_q16_to_q30(diff);
        }
        Self::from_weights_u32(&weights)
    }

    fn reconcile_and_build(mut freqs: [u32; K], sum_floors: u32, tilde_q: u32) -> Self {
        if sum_floors < tilde_q {
            let rem = tilde_q - sum_floors;
            let q = rem / (K as u32);
            let r = (rem % (K as u32)) as usize;
            if q > 0 {
                for f in &mut freqs {
                    *f += q;
                }
            }
            for f in freqs.iter_mut().take(r) {
                *f += 1;
            }
        } else if sum_floors > tilde_q {
            let mut excess = sum_floors - tilde_q;
            for f in freqs.iter_mut().rev() {
                if excess == 0 {
                    break;
                }
                let cut = (*f - 1).min(excess);
                *f -= cut;
                excess -= cut;
            }
        }

        let mut cdf = [0u32; K];
        let mut acc = 0u32;
        for i in 0..K {
            cdf[i] = acc;
            acc += freqs[i];
        }
        debug_assert_eq!(acc, SIMPLEX_Q);

        Self { freqs, cdf }
    }

    /// Branchless `log2(K)` binary search mapping `rem in 0..SIMPLEX_Q` to a symbol index.
    #[inline(always)]
    pub fn find_symbol(&self, rem: u32) -> usize {
        let () = Self::VALID_K;
        let mut base = 0usize;
        let mut step = K >> 1;
        while step > 0 {
            let mid = base + step;
            if self.cdf[mid] <= rem {
                base = mid;
            }
            step >>= 1;
        }
        base
    }
}

/// Streaming 64-bit Bits-Back rANS stack in amortized `O(1)` per operation.
///
/// Invariants:
/// 1. `RANS_L <= head < (RANS_L << 32)` (`[2^31, 2^63)`)
/// 2. `words.is_empty() || words[0] != 0` (canonical tail required for bijective Bits-Back)
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnsEngine {
    head: u64,
    words: Vec<u32>,
}

impl Default for AnsEngine {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl AnsEngine {
    /// Creates an empty canonical rANS engine.
    #[inline]
    pub fn new() -> Self {
        Self {
            head: RANS_L,
            words: Vec::new(),
        }
    }

    /// Creates an empty engine pre-sized for roughly `num_bytes` of symbols.
    #[inline]
    pub fn with_capacity(num_bytes: usize) -> Self {
        Self {
            head: RANS_L,
            words: Vec::with_capacity(num_bytes / 4 + 4),
        }
    }

    /// Returns `true` when the engine is in its initial canonical state `(RANS_L, [])`.
    #[inline]
    pub fn is_terminal(&self) -> bool {
        self.head == RANS_L && self.words.is_empty()
    }

    /// Encodes `sym` onto the rANS stack (`O(1)` amortized).
    #[inline(always)]
    pub fn push<const K: usize>(&mut self, sym: usize, dist: &QuantizedSimplex<K>) {
        let () = QuantizedSimplex::<K>::VALID_K;
        let f_y = u64::from(dist.freqs[sym]);
        let c_y = u64::from(dist.cdf[sym]);
        let x_max = RANS_M_SHIFTED * f_y;

        if self.head >= x_max {
            let low = self.head as u32;
            if !self.words.is_empty() || low != 0 {
                self.words.push(low);
            }
            self.head >>= 32;
        }

        let q = self.head / f_y;
        let r = self.head - q * f_y;
        self.head = (q << SIMPLEX_Q_BITS) | (c_y + r);
    }

    /// Decodes and pops one symbol from the rANS stack without integer division.
    #[inline(always)]
    pub fn pop<const K: usize>(&mut self, dist: &QuantizedSimplex<K>) -> usize {
        let () = QuantizedSimplex::<K>::VALID_K;
        let rem_q = (self.head as u32) & SIMPLEX_Q_MASK;
        let sym = dist.find_symbol(rem_q);
        let f_y = u64::from(dist.freqs[sym]);
        let c_y = u64::from(dist.cdf[sym]);

        self.head = f_y * (self.head >> SIMPLEX_Q_BITS) + (u64::from(rem_q) - c_y);

        if self.head < RANS_L {
            let low = u64::from(self.words.pop().unwrap_or(0));
            self.head = (self.head << 32) | low;
        }
        sym
    }

    /// Packs `(head, words)` bijectively into a non-negative `BigUint` (`(RANS_L, []) <-> 0`).
    pub fn pack_state_to_biguint(mut self) -> BigUint {
        let b_x = 63 - self.head.leading_zeros();
        let e_x = u64::from(b_x - 31);
        let r_x = self.head ^ (1u64 << b_x);

        self.words.reverse();
        let mut s1 = BigUint::from_canonical_limbs_le(self.words);
        s1.shl_bits(b_x);
        s1.or_low_u64(r_x);
        s1.shl_bits(5);
        s1.or_low_u64(e_x);
        s1
    }

    /// Inverse bijection from `s1` back to `(head, words)`.
    pub fn unpack_state_from_biguint(mut s1: BigUint) -> Self {
        let e_x = (s1.low_u64() & 0x1F) as u32;
        let b_x = e_x + 31;
        s1.shr_bits(5);

        let r_x = s1.low_u64() & ((1u64 << b_x) - 1);
        let head = (1u64 << b_x) | r_x;
        s1.shr_bits(b_x);

        let mut words = s1.limbs;
        words.reverse();
        debug_assert!(words.is_empty() || words[0] != 0);
        Self { head, words }
    }

    /// Wraps the engine state and length `n < 2^63 - 1` into a self-delimiting positive `BigUint`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `n >= (1 << 63) - 1`.
    pub fn wrap_outer(self, n: usize) -> Result<BigUint> {
        let n_u64 = u64::try_from(n)
            .map_err(|_| Error::InvalidInput("BB-rANS length exceeds u64".into()))?;
        let n1 = n_u64
            .checked_add(1)
            .filter(|&v| v < (1u64 << 63))
            .ok_or_else(|| Error::InvalidInput("BB-rANS length exceeds 2^63 - 2".into()))?;
        let b_n = 63 - n1.leading_zeros();
        let r_n = n1 - (1u64 << b_n);

        let mut c = self.pack_state_to_biguint();
        c.shl_bits(b_n + 1);
        c.or_low_u64((r_n << 1) | 1);
        c.shl_bits(b_n);
        Ok(c)
    }

    /// Exact bounded inverse of [`AnsEngine::wrap_outer`], rejecting decoded lengths above
    /// `max_output_len`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::CorruptStream`] if `code` is zero, has an invalid 2-adic valuation, or
    /// encodes a length exceeding `max_output_len`.
    pub fn unwrap_outer(code: &BigUint, max_output_len: usize) -> Result<(Self, usize)> {
        if code.is_zero() {
            return Err(Error::CorruptStream("BB-rANS code cannot be zero".into()));
        }
        let b_n = code.trailing_zeros();
        if b_n > 62 {
            return Err(Error::CorruptStream(
                "BB-rANS 2-adic length valuation overflow".into(),
            ));
        }
        let min_n = (1u64 << b_n) - 1;
        if min_n > max_output_len as u64 {
            return Err(Error::CorruptStream(format!(
                "BB-rANS decoded length {min_n}+ exceeds limit {max_output_len}"
            )));
        }

        let mut v = code.clone();
        v.shr_bits(b_n + 1);

        let mask = if b_n == 0 { 0 } else { (1u64 << b_n) - 1 };
        let r_n = v.low_u64() & mask;
        let n_u64 = (1u64 << b_n) + r_n - 1;
        let n = usize::try_from(n_u64)
            .ok()
            .filter(|&len| len <= max_output_len)
            .ok_or_else(|| {
                Error::CorruptStream(format!(
                    "BB-rANS decoded length {n_u64} exceeds limit {max_output_len}"
                ))
            })?;

        v.shr_bits(b_n);
        Ok((Self::unpack_state_from_biguint(v), n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixed_math::FP_ONE;

    fn assert_simplex_invariants<const K: usize>(dist: &QuantizedSimplex<K>) {
        let mut acc = 0u32;
        for i in 0..K {
            assert!(dist.freqs[i] >= 1, "frequency must stay >= 1 at index {i}");
            assert_eq!(dist.cdf[i], acc);
            acc += dist.freqs[i];
        }
        assert_eq!(acc, SIMPLEX_Q);
        assert_eq!(dist.find_symbol(0), 0);
        assert_eq!(dist.find_symbol(SIMPLEX_Q - 1), K - 1);
        for i in 0..K {
            let start = dist.cdf[i];
            let end = start + dist.freqs[i] - 1;
            assert_eq!(dist.find_symbol(start), i);
            assert_eq!(dist.find_symbol(end), i);
        }
    }

    #[test]
    fn unwrap_outer_rejects_oom_forged_payload() {
        let forged = BigUint::from_bytes_le(&[0, 0, 0, 0, 0, 0, 0, 1]);
        let err = AnsEngine::unwrap_outer(&forged, 1 << 20).unwrap_err();
        assert!(matches!(err, Error::CorruptStream(_)));

        let err_zero = AnsEngine::unwrap_outer(&BigUint::zero(), 1 << 20).unwrap_err();
        assert!(matches!(err_zero, Error::CorruptStream(_)));

        let exact = AnsEngine::new().wrap_outer(1024).unwrap();
        let (_, n_ok) = AnsEngine::unwrap_outer(&exact, 1024).unwrap();
        assert_eq!(n_ok, 1024);
        assert!(matches!(
            AnsEngine::unwrap_outer(&exact, 1023),
            Err(Error::CorruptStream(_))
        ));
    }

    #[test]
    fn from_probs_preserves_simplex_sum_on_extreme_inputs() {
        let cases: [&[f64; 16]; 8] = [
            &[1e308; 16],
            &[f64::MAX; 16],
            &[f64::INFINITY; 16],
            &[f64::NAN; 16],
            &[0.0; 16],
            &[-5.0; 16],
            &[1e-320; 16],
            &[
                f64::NAN,
                f64::NEG_INFINITY,
                -1.0,
                0.0,
                1e-320,
                1e-12,
                1.0,
                100.0,
                1e307,
                f64::INFINITY,
                0.5,
                0.25,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
        ];
        for probs in cases {
            let dist = QuantizedSimplex::<16>::from_probs(probs);
            assert_simplex_invariants(&dist);
        }

        let mut extreme256 = [1e308; 256];
        extreme256[0] = 1e-320;
        let dist256 = QuantizedSimplex::<256>::from_probs(&extreme256);
        assert_simplex_invariants(&dist256);
    }

    #[test]
    fn from_weights_and_q16_logits_are_deterministic_and_valid() {
        assert_simplex_invariants(&QuantizedSimplex::<16>::from_weights_u32(&[0; 16]));
        assert_simplex_invariants(&QuantizedSimplex::<16>::from_weights_u32(&[u32::MAX; 16]));
        let mut skewed = [0u32; 16];
        skewed[5] = 10_000_000;
        skewed[11] = 1;
        let dist_w = QuantizedSimplex::<16>::from_weights_u32(&skewed);
        assert_simplex_invariants(&dist_w);
        assert!(dist_w.freqs[5] > SIMPLEX_Q - 64);

        assert_simplex_invariants(&QuantizedSimplex::<16>::from_q16_logits(&[i32::MIN; 16]));
        assert_simplex_invariants(&QuantizedSimplex::<16>::from_q16_logits(&[i32::MAX; 16]));

        let mut logits = [0i32; 16];
        logits[3] = 8 * FP_ONE;
        logits[7] = -8 * FP_ONE;
        let dist_l = QuantizedSimplex::<16>::from_q16_logits(&logits);
        assert_simplex_invariants(&dist_l);
        assert!(dist_l.freqs[3] > dist_l.freqs[0] * 100);
        assert!(dist_l.freqs[0] > dist_l.freqs[7] * 100);
    }

    #[test]
    fn bits_back_invertibility_and_multiword_roundtrip() {
        let empty_code = AnsEngine::new().wrap_outer(0).unwrap();
        assert_eq!(empty_code, BigUint::from_u64(1));
        let (unwrapped, n0) = AnsEngine::unwrap_outer(&empty_code, 0).unwrap();
        assert_eq!(n0, 0);
        assert!(unwrapped.is_terminal());

        let mut raw16 = [1.0f64; 16];
        raw16[3] = 19.0;
        let dist16 = QuantizedSimplex::<16>::from_probs(&raw16);

        let mut raw256 = [0.02f64; 256];
        raw256[usize::from(b'a')] = 40.0;
        let dist256 = QuantizedSimplex::<256>::from_probs(&raw256);

        let mut eng = AnsEngine::new();
        let mut popped = Vec::new();
        for step in 0..60 {
            if step % 2 == 0 {
                popped.push((true, eng.pop(&dist16)));
            } else {
                popped.push((false, eng.pop(&dist256)));
            }
        }
        for &(is_16, sym) in popped.iter().rev() {
            if is_16 {
                eng.push(sym, &dist16);
            } else {
                eng.push(sym, &dist256);
            }
        }
        assert!(eng.is_terminal());

        for i in 0..2_500usize {
            eng.push(i & 255, &dist256);
        }
        let bytes = eng.wrap_outer(2_500).unwrap().to_bytes_le();
        let decoded_code = BigUint::from_bytes_le(&bytes);
        let (mut dec, dec_n) = AnsEngine::unwrap_outer(&decoded_code, 2_500).unwrap();
        assert_eq!(dec_n, 2_500);
        for i in (0..2_500usize).rev() {
            assert_eq!(dec.pop(&dist256), i & 255);
        }
        assert!(dec.is_terminal());
    }
}
