// SPDX-License-Identifier: MIT
//! Tests of the candidate evaluator's length filters.
#![allow(
    clippy::unwrap_used,
    reason = "tests unwrap the results of building fixtures"
)]

use super::*;
use crate::parse::dp::{DpInput, DpParams};
use crate::parse::frontier::Frontiers;
use crate::parse::layout::Layout;
use crate::parse::model::{CostModel, LiteralPrefix, ModelOptions};
use crate::parse::{CostMode, build_match_table};
use krapfli::MetaBlockEnv;
use krapfli::ir::{BlockSplit, CompressedMetaBlock, ContextMode, DistanceParams};
use krapfli_lz::Config;

const DATA: &[u8] = b"time and time and time and time and time and time and time and!!";
/// The dictionary reference for the "time" at the start of [`DATA`].
const TIME: (usize, u32, u32, u32) = (0, 4, 4, 0);
const CHEAP: [f64; NUM_LEN_CODES] = [10.0; NUM_LEN_CODES];
const NEVER: [f64; NUM_LEN_CODES] = [f64::INFINITY; NUM_LEN_CODES];
const CACHE: [u32; 4] = [4, 11, 15, 16];

/// Calls `check` with an evaluator over a meta-block of literals.
fn with_evaluator(check: impl FnOnce(&mut Evaluator<'_>)) {
    let mb = CompressedMetaBlock {
        commands: Vec::from([krapfli::ir::Command {
            insert_len: 64,
            copy_len: 0,
            distance: 0,
            dist_symbol: krapfli::ir::DistSymbol::Implicit,
        }]),
        literals: DATA.to_vec(),
        distance_params: DistanceParams::default(),
        literal_split: BlockSplit::single(64),
        command_split: BlockSplit::single(1),
        distance_split: BlockSplit::single(0),
        context_modes: Vec::from([ContextMode::Lsb6]),
        literal_context_map: Vec::from([0; 64]),
        distance_context_map: Vec::from([0; 4]),
        codes: None,
    };
    let env = MetaBlockEnv {
        data: DATA,
        start: 0,
        window_bits: 16,
    };
    let lay = Layout::of(&mb, &env).unwrap();
    let options = ModelOptions {
        mode: CostMode::Shannon,
        missing_penalty: 1.0,
        perturb: None,
    };
    let model = CostModel::build(&mb, &env, options).unwrap();
    let inp = DpInput {
        env,
        lay: &lay,
        model: &model,
        dict: None,
        seed_dict: &[TIME],
        start_cache: CACHE,
        params: DpParams {
            starts: 1,
            labels: 1,
            length_cap: 150,
            skip_len: 150,
            segment: 0,
        },
    };
    let table = build_match_table(&env, DATA.len(), Config::practical()).unwrap();
    let frontiers = Frontiers::Table(&table);
    let prefix = LiteralPrefix::new(&model, &lay, &env, (0, DATA.len())).unwrap();
    let seg = Segment {
        frontiers: &frontiers,
        prefix: &prefix,
        hi: DATA.len(),
    };
    check(&mut Evaluator::new(&inp, &seg, DATA, 1 << 16));
}

/// A reference of the seed parse is kept only if it ends inside the segment.
#[test]
fn a_dictionary_reference_fits_only_up_to_the_segment_end() {
    let loaded = |avail| {
        let mut count = 0;
        with_evaluator(|ev| {
            ev.avail = avail;
            ev.load_dictionary();
            count = ev.dict.len();
        });
        count
    };
    assert_eq!(loaded(4), 1);
    assert_eq!(loaded(3), 0);
}

/// The live lengths up to 40 when every end position holds a label of cost
/// `label`.
fn live_under(ev: &mut Evaluator<'_>, label: f64) -> Vec<u32> {
    let mut graph = Graph::new((0, 0, 64), 1, CACHE).unwrap();
    for node in 1..=64 {
        let arrival = Arrival {
            cost: label,
            pred: 0,
            pred_shortcut: 0,
            dist: 1,
            len: 2,
            kind: 0,
            word_len: 0,
            cache: CACHE,
        };
        graph.relax(node, &arrival);
    }
    ev.build_live(&graph, 40);
    ev.live.clone()
}

/// A length stays live while the cheapest command reaching its end, with the
/// explicit or the implicit distance, costs less than the label there.
#[test]
fn live_lengths_add_the_start_cost_and_the_command_cost() {
    for (explicit, implicit) in [(&CHEAP, &NEVER), (&NEVER, &CHEAP)] {
        with_evaluator(|ev| {
            ev.prep.clear();
            ev.prep.push(Prep {
                base: 10.0,
                explicit,
                implicit,
            });
            assert_eq!(live_under(ev, 25.0), (2..=40).collect::<Vec<_>>());
            assert_eq!(live_under(ev, 20.0), Vec::<u32>::new());
        });
    }
}
