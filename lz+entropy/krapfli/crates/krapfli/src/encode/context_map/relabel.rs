// SPDX-License-Identifier: MIT
//! Tree renumbering. The trees addressed by a context map may be written in
//! any order: renumbering changes the context map values (and their cost)
//! but neither the data bits nor the prefix code definitions.

use crate::checked;

/// Candidate orders (`order[new] = old`): first appearance in the map, and
/// decreasing number of contexts (ties by first appearance). Trees the map
/// never uses go last. `None` if an allocation fails.
pub(super) fn candidate_orders(map: &[u8], num_trees: usize) -> Option<Vec<Vec<usize>>> {
    let mut first: Vec<usize> = checked::with_capacity(num_trees);
    let mut seen = checked::filled(num_trees, false)?;
    let mut count = checked::filled(num_trees, 0usize)?;
    for &v in map {
        let v = usize::from(v);
        if let Some(c) = count.get_mut(v) {
            *c = c.saturating_add(1);
        }
        if let Some(s) = seen.get_mut(v)
            && !*s
        {
            *s = true;
            first.push(v);
        }
    }
    for (t, &s) in seen.iter().enumerate() {
        if !s {
            first.push(t);
        }
    }
    let mut by_count = first.clone();
    checked::sort_by_key(&mut by_count, |&t| {
        core::cmp::Reverse(count.get(t).copied().unwrap_or(0))
    });
    let mut out = Vec::from([first]);
    if out.first() != Some(&by_count) {
        out.push(by_count);
    }
    out.retain(|o| o.iter().enumerate().any(|(i, &t)| i != t));
    Some(out)
}

/// The map with every value `old` replaced by its position in `order`.
pub(super) fn relabel(map: &[u8], order: &[usize]) -> Option<Vec<u8>> {
    let mut new_of = checked::filled(order.len(), 0u8)?;
    for (new, &old) in order.iter().enumerate() {
        *new_of.get_mut(old)? = u8::try_from(new).ok()?;
    }
    map.iter()
        .map(|&v| new_of.get(usize::from(v)).copied())
        .collect()
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "test code may use panicking and unbounded-allocation std APIs"
)]
mod tests {
    use super::*;

    #[test]
    fn orders() {
        let map = [2u8, 2, 0, 2, 0, 3];
        let orders = candidate_orders(&map, 5).unwrap();
        assert_eq!(orders, vec![vec![2, 0, 3, 1, 4]]);
        assert_eq!(relabel(&map, &orders[0]).unwrap(), vec![0, 0, 1, 0, 1, 2]);
        assert!(
            candidate_orders(&[0, 1, 1], 2)
                .unwrap()
                .iter()
                .all(|o| o == &vec![1, 0])
        );
        assert_eq!(
            candidate_orders(&[0, 0, 1], 2),
            Some(Vec::<Vec<usize>>::new())
        );
    }

    #[test]
    fn both_candidate_orders_are_offered() {
        // First appearance is 1, 0, 2; by decreasing use it is 2, 0, 1.
        let map = [1u8, 0, 0, 2, 2, 2];
        let orders = candidate_orders(&map, 3).unwrap();
        assert_eq!(orders, vec![vec![1, 0, 2], vec![2, 0, 1]]);
        assert_eq!(relabel(&map, &orders[1]).unwrap(), vec![2, 1, 1, 0, 0, 0]);
        // Unused trees go last in both orders.
        let orders = candidate_orders(&[2, 2, 0], 4).unwrap();
        assert_eq!(orders, vec![vec![2, 0, 1, 3]]);
    }
}
