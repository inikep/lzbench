//! 16-bit numbers side by side
//!
//! Compilers turn equal operations that stand next to each other into a few SIMD instructions, on every CPU that has some.
//! So there are no loops here, which they would have to unroll first.
pub(crate) const LANES: usize = 8;
pub(crate) type Row = [u16; LANES];

/// What `f` makes of all lanes
#[inline(always)]
pub(crate) fn each<T>(f: impl Fn(usize) -> T) -> [T; LANES] {
    [f(0), f(1), f(2), f(3), f(4), f(5), f(6), f(7)]
}

#[derive(Clone, Copy)]
pub(crate) struct Lanes(pub(crate) [i16; LANES]);

impl Lanes {
    #[inline(always)]
    pub(crate) fn row(self) -> Row {
        each(|l| self.0[l] as u16)
    }
    #[inline(always)]
    pub(crate) fn all(v: i16) -> Lanes {
        Lanes(each(|_| v)) // An array that repeats a number would be a loop, and a function call on macOS.
    }
    #[inline(always)]
    pub(crate) fn add(self, o: Lanes) -> Lanes {
        Lanes(each(|l| self.0[l].wrapping_add(o.0[l])))
    }
    #[inline(always)]
    pub(crate) fn times(self, o: Lanes) -> Lanes {
        Lanes(each(|l| self.0[l].wrapping_mul(o.0[l])))
    }
    #[inline(always)]
    pub(crate) fn and(self, o: Lanes) -> Lanes {
        Lanes(each(|l| self.0[l] & o.0[l]))
    }
    #[inline(always)]
    pub(crate) fn max(self, o: Lanes) -> Lanes {
        Lanes(each(|l| self.0[l].max(o.0[l])))
    }
    /// All ones where it is larger, for [`pick`](Lanes::pick)
    #[inline(always)]
    pub(crate) fn above(self, o: Lanes) -> Lanes {
        Lanes(each(|l| if self.0[l] > o.0[l] { -1 } else { 0 }))
    }
    #[inline(always)]
    pub(crate) fn pick(self, yes: Lanes, no: Lanes) -> Lanes {
        Lanes(each(|l| self.0[l] & yes.0[l] | !self.0[l] & no.0[l]))
    }
}
