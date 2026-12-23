// SPDX-License-Identifier: MIT
//! Checked replacements for standard library calls that can panic, which
//! the workspace `clippy.toml` disallows (see `docs/QUALITY_BASELINE.md`).
//! A disallowed call that remains lives here, behind a check that rules out
//! its panic condition, with the reason in its `#[allow]`.

/// Removes the first `n` items of `v`, or all of them if `n > v.len()`.
pub(crate) fn remove_front<T>(v: &mut Vec<T>, n: usize) {
    let n = n.min(v.len());
    #[allow(
        clippy::disallowed_methods,
        reason = "the range `..n` is clamped to the length, so `drain` cannot panic"
    )]
    v.drain(..n);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn removes_a_clamped_prefix() {
        let mut v = Vec::from([1, 2, 3, 4]);
        remove_front(&mut v, 1);
        assert_eq!(v, [2, 3, 4]);
        remove_front(&mut v, 0);
        assert_eq!(v, [2, 3, 4]);
        remove_front(&mut v, 10);
        assert_eq!(v, []);
    }
}
