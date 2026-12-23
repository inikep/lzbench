// SPDX-License-Identifier: MIT
//! Planning a compressed meta-block: prefix codes, block switch symbols,
//! context map encodings, and every other open encoding choice.
//!
//! A [`Planner`] serves one meta-block. It computes each context map
//! encoding once per effort, remembers the code built for each histogram
//! (above [`CodeEffort::Fast`]), and meters the header-aware code search
//! with a deterministic work budget.

mod kept;

use crate::bit_writer::{BitCounter, BitSink};
use crate::checked;
use crate::encode::code_table::CodeTable;
use crate::encode::context_map::{ContextMapEncoding, MapEncoder};
use crate::encode::histogram::{Histograms, num_trees};
use crate::encode::symbols::{SwitchPlan, TypeOrder, plan_switches_ordered};
use crate::encode::walk::MetaBlockEnv;
use crate::encode::write::write_compressed;
use crate::error::Error;
use crate::ir::{BlockSplit, CompressedMetaBlock, PrefixCode};
use crate::prefix::optimize::search_code_within;
use crate::prefix::work::Work;
use crate::prefix::{CodeEffort, MAX_CODE_LEN, optimal_code, smooth_for_rle};
use crate::tables::{NUM_BLOCK_LENGTH_SYMBOLS, NUM_COMMAND_SYMBOLS, NUM_LITERAL_SYMBOLS};
use std::collections::HashMap;

pub(crate) use kept::Kept;

/// Block switch plan and codes of one category.
#[derive(Debug, Clone)]
pub(crate) struct SwitchSide {
    pub(crate) plan: SwitchPlan,
    pub(crate) types: CodeTable,
    pub(crate) counts: CodeTable,
}

/// Every encoding decision for one compressed meta-block.
#[derive(Debug, Clone)]
pub(crate) struct Plan {
    pub(crate) switches: [Option<SwitchSide>; 3],
    pub(crate) literal: Vec<CodeTable>,
    pub(crate) command: Vec<CodeTable>,
    pub(crate) distance: Vec<CodeTable>,
    pub(crate) literal_map: Option<ContextMapEncoding>,
    pub(crate) distance_map: Option<ContextMapEncoding>,
    pub(crate) final_symbol: u16,
}

fn splits(mb: &CompressedMetaBlock) -> [&BlockSplit; 3] {
    [&mb.literal_split, &mb.command_split, &mb.distance_split]
}

fn alphabets(mb: &CompressedMetaBlock) -> [u32; 3] {
    let lit = u32::try_from(NUM_LITERAL_SYMBOLS).unwrap_or(256);
    let cmd = u32::try_from(NUM_COMMAND_SYMBOLS).unwrap_or(704);
    [lit, cmd, mb.distance_params.alphabet_size()]
}

/// Alphabet size of the block type code of a split with `num_types` types.
fn type_alphabet(num_types: u16) -> u32 {
    u32::from(num_types).saturating_add(2)
}

/// Alphabet size of the block count code.
const COUNT_ALPHABET: u32 = 26;

/// Histogram of the symbols a switch plan uses: (block type symbols, count symbols).
fn switch_histograms(plan: &SwitchPlan, num_types: u16) -> Result<(Vec<u32>, Vec<u32>), Error> {
    let zeroed = |len| checked::filled(len, 0u32).ok_or(Error::MemoryLimit);
    let mut types = zeroed(usize::from(num_types).saturating_add(2))?;
    let mut counts = zeroed(NUM_BLOCK_LENGTH_SYMBOLS)?;
    let bump = |v: &mut Vec<u32>, s: u16| {
        if let Some(x) = v.get_mut(usize::from(s)) {
            *x = x.saturating_add(1);
        }
    };
    bump(&mut counts, plan.first_count.symbol);
    for (t, c) in &plan.switches {
        bump(&mut types, *t);
        bump(&mut counts, c.symbol);
    }
    Ok((types, counts))
}

fn optimal(hist: &[u32]) -> Result<PrefixCode, Error> {
    optimal_code(hist, MAX_CODE_LEN).ok_or(Error::InvalidIr("histogram too large"))
}

/// Index of an effort in per-effort caches.
fn effort_index(effort: CodeEffort) -> usize {
    match effort {
        CodeEffort::Fast => 0,
        CodeEffort::Exact => 1,
        CodeEffort::Search => 2,
    }
}

/// Context map encodings of a meta-block (literal, distance).
type Maps = [Option<ContextMapEncoding>; 2];

/// Key of a remembered code: alphabet, effort index, histogram.
type TableKey = (u32, usize, Vec<u32>);

/// Plans one compressed meta-block, with caches shared by its plans.
pub(crate) struct Planner<'a> {
    pub(crate) mb: &'a CompressedMetaBlock,
    pub(crate) env: MetaBlockEnv<'a>,
    /// Context map encodings per effort.
    maps: [Option<Maps>; 3],
    /// Encoders of the context maps with two or more trees (literal, distance).
    encoders: [Option<MapEncoder<'a>>; 2],
    /// Codes built per histogram (efforts above `Fast` only).
    tables: HashMap<TableKey, CodeTable>,
    /// Work budget of the header-aware code search.
    pub(crate) work: Work,
}

impl<'a> Planner<'a> {
    /// A planner for `mb` whose code search may spend `work`.
    pub(crate) fn new(mb: &'a CompressedMetaBlock, env: MetaBlockEnv<'a>, work: Work) -> Self {
        Self {
            mb,
            env,
            maps: [None, None, None],
            encoders: [None, None],
            tables: HashMap::new(),
            work,
        }
    }

    /// Exact bits of `plan`, by category.
    pub(crate) fn cost(&self, plan: &Plan) -> Result<BitCounter, Error> {
        let mut counter = BitCounter::new(0);
        write_compressed(&mut counter, self.mb, &self.env, plan, false)?;
        Ok(counter)
    }

    /// Total bits of `plan`.
    pub(crate) fn bits(&self, plan: &Plan) -> Result<u64, Error> {
        Ok(self.cost(plan)?.bit_len())
    }

    /// The context map encodings at `effort`, computed once.
    fn context_maps(&mut self, effort: CodeEffort) -> Result<Maps, Error> {
        let index = effort_index(effort);
        if let Some(Some(maps)) = self.maps.get(index) {
            return Ok(maps.clone());
        }
        let mb = self.mb;
        let mut out = [None, None];
        let maps = [&mb.literal_context_map, &mb.distance_context_map];
        for ((enc, encoder), map) in out.iter_mut().zip(&mut self.encoders).zip(maps) {
            let n = num_trees(map);
            if n < 2 {
                continue;
            }
            let trees = u32::try_from(n).map_err(|_| Error::Overflow)?;
            let encoder = encoder.get_or_insert_with(|| MapEncoder::new(map, trees));
            let found = encoder.encode(effort, &mut self.work);
            *enc = Some(found.ok_or(Error::InvalidIr("context map"))?);
        }
        if let Some(slot) = self.maps.get_mut(index) {
            *slot = Some(out.clone());
        }
        Ok(out)
    }

    /// The code minimizing definition plus data bits among the candidates:
    /// optimal lengths for `hist`, and for its RLE-smoothed version (with
    /// [`CodeEffort::Search`], the result of the header-aware search).
    pub(crate) fn best_table(
        &mut self,
        hist: &[u32],
        alphabet: u32,
        effort: CodeEffort,
    ) -> Result<CodeTable, Error> {
        if effort == CodeEffort::Fast {
            return table_for(hist, alphabet, effort, &mut self.work);
        }
        let key: TableKey = (alphabet, effort_index(effort), hist.to_vec());
        if let Some(t) = self.tables.get(&key) {
            return Ok(t.clone());
        }
        let table = table_for(hist, alphabet, effort, &mut self.work)?;
        self.tables.insert(key, table.clone());
        Ok(table)
    }

    fn tables(
        &mut self,
        hists: &[Vec<u32>],
        alphabet: u32,
        effort: CodeEffort,
    ) -> Result<Vec<CodeTable>, Error> {
        hists
            .iter()
            .map(|h| self.best_table(h, alphabet, effort))
            .collect()
    }

    /// The switch side of `split` with symbols chosen by `plan`, coded optimally.
    fn switch_side(
        &mut self,
        split: &BlockSplit,
        plan: SwitchPlan,
        effort: CodeEffort,
    ) -> Result<SwitchSide, Error> {
        let (th, ch) = switch_histograms(&plan, split.num_types)?;
        let types = self.best_table(&th, type_alphabet(split.num_types), effort)?;
        let counts = self.best_table(&ch, COUNT_ALPHABET, effort)?;
        Ok(SwitchSide {
            plan,
            types,
            counts,
        })
    }

    /// Builds a plan with optimal codes for the data (codes in the IR are
    /// ignored), with block type symbols initially chosen by `order`.
    pub(crate) fn built(&mut self, effort: CodeEffort, order: TypeOrder) -> Result<Plan, Error> {
        let mb = self.mb;
        let hist = Histograms::collect(mb, &self.env)?;
        let mut switches = [None, None, None];
        for (slot, split) in switches.iter_mut().zip(splits(mb)) {
            if split.num_types >= 2 {
                let plan = plan_switches_ordered(split, None, order)?;
                *slot = Some(self.switch_side(split, plan, effort)?);
            }
        }
        let [la, ca, da] = alphabets(mb);
        let [literal_map, distance_map] = self.context_maps(effort)?;
        Ok(Plan {
            switches,
            literal: self.tables(&hist.literal, la, effort)?,
            command: self.tables(&hist.command, ca, effort)?,
            distance: self.tables(&hist.distance, da, effort)?,
            literal_map,
            distance_map,
            final_symbol: hist.final_symbol.unwrap_or(0),
        })
    }

    /// Rebuilds optimal codes for the symbol choices already made by `plan`.
    pub(crate) fn rebuilt(&mut self, plan: &Plan, effort: CodeEffort) -> Result<Plan, Error> {
        let mb = self.mb;
        let hist = Histograms::collect_with(mb, &self.env, Some(plan.final_symbol))?;
        let mut switches = [None, None, None];
        for ((slot, old), split) in switches.iter_mut().zip(&plan.switches).zip(splits(mb)) {
            if let Some(old) = old {
                *slot = Some(self.switch_side(split, old.plan.clone(), effort)?);
            }
        }
        let [la, ca, da] = alphabets(mb);
        // Context maps do not depend on the codes; recompute only for a higher effort.
        let [literal_map, distance_map] = if effort == CodeEffort::Search {
            self.context_maps(effort)?
        } else {
            [plan.literal_map.clone(), plan.distance_map.clone()]
        };
        Ok(Plan {
            switches,
            literal: self.tables(&hist.literal, la, effort)?,
            command: self.tables(&hist.command, ca, effort)?,
            distance: self.tables(&hist.distance, da, effort)?,
            literal_map,
            distance_map,
            final_symbol: plan.final_symbol,
        })
    }
}

/// The best table for `hist` at `effort` (see [`Planner::best_table`]).
fn table_for(
    hist: &[u32],
    alphabet: u32,
    effort: CodeEffort,
    work: &mut Work,
) -> Result<CodeTable, Error> {
    if effort == CodeEffort::Search {
        let code = search_code_within(hist, alphabet, work)
            .ok_or(Error::InvalidIr("histogram too large"))?;
        return Ok(CodeTable::with_effort(code, alphabet, effort));
    }
    let mut best = CodeTable::with_effort(optimal(hist)?, alphabet, effort);
    let Some(smoothed) = smooth_for_rle(hist) else {
        return Ok(best);
    };
    let candidate = CodeTable::with_effort(optimal(&smoothed)?, alphabet, effort);
    if candidate.total_bits(hist) < best.total_bits(hist) {
        best = candidate;
    }
    Ok(best)
}
