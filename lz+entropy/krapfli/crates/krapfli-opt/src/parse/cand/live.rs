// SPDX-License-Identifier: MIT
//! Pruning of copy lengths that cannot improve their end position.

use super::{Evaluator, infinite, lengths};
use crate::parse::codes::copy_code;
use crate::parse::graph::Graph;

/// Up to this length every length is evaluated without pruning.
const DENSE_LIMIT: u32 = 16;

impl Evaluator<'_> {
    /// Lists the lengths up to `longest` (capped) at which some copy from the
    /// current position could still improve its end position: a lower bound of
    /// any command cost from any start (literals, insert, command symbol, and
    /// extra bits; distance cost at least zero) must beat the end's labels.
    pub(super) fn build_live(&mut self, g: &Graph, longest: u32) {
        self.live_ready = false;
        if longest <= DENSE_LIMIT {
            return;
        }
        let upto = longest.min(self.cap);
        let need = copy_code(upto);
        let mut lb = [f64::INFINITY; crate::parse::codes::NUM_LEN_CODES];
        for p in &self.prep {
            let rows = p
                .explicit
                .iter()
                .chain(infinite())
                .zip(p.implicit.iter().chain(infinite()));
            for (slot, (&e, &i)) in lb.iter_mut().take(need.saturating_add(1)).zip(rows) {
                *slot = slot.min((p.base + e).min(p.base + i));
            }
        }
        self.live.clear();
        for len in 2..=upto {
            let bound = lb
                .get(self.len_code(len).0)
                .copied()
                .unwrap_or(f64::INFINITY);
            let end = self
                .s
                .saturating_add(usize::try_from(len).unwrap_or(usize::MAX));
            if bound < g.threshold(end) {
                self.live.push(len);
            }
        }
        self.live_ready = true;
    }

    /// Calls `f` with every length a candidate of maximum length `len` is
    /// evaluated at.
    pub(super) fn each_len(&self, len: u32, mut f: impl FnMut(u32)) {
        if !self.live_ready {
            lengths(len, self.cap).for_each(f);
            return;
        }
        for &l in self.live.iter().take_while(|&&l| l <= len) {
            f(l);
        }
        if len > self.cap {
            f(len);
        }
    }
}
