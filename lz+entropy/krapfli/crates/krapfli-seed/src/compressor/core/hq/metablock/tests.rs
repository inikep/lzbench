// SPDX-License-Identifier: MIT
//! Unit tests for the parent module.

use super::*;

/// Builds commands that copy from a spread of distances.
fn commands(count: usize, dist: &DistanceParams) -> Vec<Command> {
    (0..count)
        .map(|index| Command::new(dist, 6, 10 + index % 40, 0, 20 + (index * 7) % 4000))
        .collect()
}

#[test]
fn the_split_iterator_walks_every_block_in_turn() {
    let split = BlockSplit {
        num_types: 3,
        num_blocks: 3,
        types: vec![0, 2, 1],
        lengths: vec![2, 3, 1],
    };
    let mut it = BlockSplitIterator::new(&split);
    let seen: Vec<usize> = (0..6).map(|_| it.next()).collect();
    assert_eq!(seen, vec![0, 0, 2, 2, 2, 1]);
}

#[test]
fn an_empty_split_reports_type_zero() {
    let split = BlockSplit::default();
    let mut it = BlockSplitIterator::new(&split);
    assert_eq!(it.next(), 0);
    assert_eq!(it.next(), 0);
}

#[test]
fn recomputing_prefixes_is_a_no_op_under_the_same_parameters() {
    let dist = DistanceParams::default();
    let mut cmds = commands(50, &dist);
    let before = cmds.clone();
    recompute_distance_prefixes(&mut cmds, &dist, &dist);
    assert_eq!(cmds, before);
}

#[test]
fn recomputing_prefixes_preserves_the_distance() {
    let original = DistanceParams::default();
    let new = DistanceParams::new(2, 8);
    let mut cmds = commands(200, &original);
    let distances: Vec<u32> = cmds
        .iter()
        .filter(|c| c.has_distance())
        .map(|c| c.restore_distance_code(&original))
        .collect();

    recompute_distance_prefixes(&mut cmds, &original, &new);

    let after: Vec<u32> = cmds
        .iter()
        .filter(|c| c.has_distance())
        .map(|c| c.restore_distance_code(&new))
        .collect();
    assert_eq!(distances, after);
}

#[test]
fn an_unrepresentable_distance_rules_a_candidate_out() {
    // More postfix bits *widen* the alphabet, so the narrowest candidate is
    // the plain one; a distance past its ceiling is what no candidate can
    // express. RFC 7932 window sizes never produce such a distance, so this
    // guard is unreachable in practice, but it is the reference's, and
    // getting it wrong would silently accept an invalid alphabet.
    let wide = DistanceParams::new(3, 120);
    let narrow = DistanceParams::default();
    assert!(narrow.max_distance < wide.max_distance);

    let mut tmp = HistogramDistance::default();
    let far = vec![Command::new(
        &wide,
        0,
        10,
        0,
        narrow.max_distance as usize + 1,
    )];
    assert!(compute_distance_cost(&far, &wide, &narrow, &mut tmp).is_none());
    // The same command under an alphabet that can hold it prices fine.
    assert!(compute_distance_cost(&far, &wide, &wide, &mut tmp).is_some());
}

#[test]
fn the_chosen_alphabet_can_express_every_distance() {
    let original = DistanceParams::default();
    let mut tmp = HistogramDistance::default();
    let cmds = commands(500, &original);
    let chosen = choose_distance_params(&cmds, original, &mut tmp);
    for command in &cmds {
        if command.has_distance() {
            assert!(command.restore_distance_code(&original) <= chosen.max_distance);
        }
    }
    assert!(chosen.postfix_bits <= MAX_NPOSTFIX);
}

#[test]
fn the_chosen_alphabet_never_costs_more_than_the_original() {
    let original = DistanceParams::default();
    let mut tmp = HistogramDistance::default();
    for cmds in [
        // One distance repeated: direct codes make its extra bits vanish.
        (0..300)
            .map(|_| Command::new(&original, 4, 12, 0, 20))
            .collect::<Vec<_>>(),
        // A spread of distances: the plain alphabet is hard to beat.
        commands(500, &original),
    ] {
        let chosen = choose_distance_params(&cmds, original, &mut tmp);
        let before = compute_distance_cost(&cmds, &original, &original, &mut tmp)
            .expect("the original alphabet always prices");
        let after = compute_distance_cost(&cmds, &original, &chosen, &mut tmp)
            .expect("the chosen alphabet always prices");
        assert!(
            after <= before,
            "chose a dearer alphabet: {after} vs {before}"
        );
    }
}

#[test]
fn a_distance_at_the_ceiling_still_prices() {
    let wide = DistanceParams::new(3, 120);
    let narrow = DistanceParams::default();
    let mut tmp = HistogramDistance::default();
    let edge = vec![Command::new(&wide, 0, 10, 0, narrow.max_distance as usize)];
    assert_eq!(edge[0].restore_distance_code(&wide), narrow.max_distance);
    assert!(compute_distance_cost(&edge, &wide, &narrow, &mut tmp).is_some());
}

#[test]
fn an_unvisited_original_alphabet_is_kept_when_it_is_cheapest() {
    // Every distance is a direct code of the original alphabet, which
    // the search's rows never reach, so only the final check finds it.
    let mut tmp = HistogramDistance::default();
    for (npostfix, ndirect, distance) in [(3, 120, 100), (1, 30, 25)] {
        let original = DistanceParams::new(npostfix, ndirect);
        let cmds: Vec<Command> = (0..300)
            .map(|index| Command::new(&original, 4, 12, 0, distance + index % 3))
            .collect();
        let chosen = choose_distance_params(&cmds, original, &mut tmp);
        assert_eq!(
            (chosen.postfix_bits, chosen.num_direct),
            (npostfix, ndirect)
        );
    }
}

#[test]
fn the_split_iterator_stays_on_the_last_block() {
    let split = BlockSplit {
        num_types: 2,
        num_blocks: 2,
        types: vec![0, 1],
        lengths: vec![1, 1],
    };
    let mut it = BlockSplitIterator::new(&split);
    let seen: Vec<usize> = (0..4).map(|_| it.next()).collect();
    assert_eq!(seen, vec![0, 1, 1, 1]);
}

#[test]
fn spreading_gives_each_block_type_all_of_its_contexts() {
    let mut map = vec![5, 7, 9];
    spread_context_map(&mut map, 3);
    assert_eq!(map.len(), 3 * 64);
    assert!(map[..64].iter().all(|&entry| entry == 5));
    assert!(map[64..128].iter().all(|&entry| entry == 7));
    assert!(map[128..].iter().all(|&entry| entry == 9));
}

#[test]
fn a_repeated_distance_earns_direct_codes() {
    // Every command at the same distance: a direct code spends no extra
    // bits on it at all, which is exactly what the search is looking for.
    let original = DistanceParams::default();
    let mut tmp = HistogramDistance::default();
    let cmds: Vec<Command> = (0..300)
        .map(|_| Command::new(&original, 4, 12, 0, 20))
        .collect();
    let chosen = choose_distance_params(&cmds, original, &mut tmp);
    assert!(chosen.num_direct > 0, "no direct codes were chosen");
}

#[test]
fn an_original_alphabet_the_search_skips_is_kept_when_it_is_cheapest() {
    // Distances 13 and 14 are cheapest under twelve direct codes, an alphabet
    // the search stops short of, so it has to be priced on its own.
    let original = DistanceParams::new(0, 12);
    let cmds: Vec<Command> = (0..100)
        .map(|index| Command::new(&original, 4, 12, 0, 28 + index % 2))
        .collect();
    let mut tmp = HistogramDistance::default();
    let chosen = choose_distance_params(&cmds, original, &mut tmp);
    assert_eq!((chosen.postfix_bits, chosen.num_direct), (0, 12));
}
