// SPDX-License-Identifier: MIT
//! Plans that reuse given codes: the codes stored in the IR, or the codes
//! of an earlier plan, whose definition encodings are reused as they are.

use super::{
    COUNT_ALPHABET, Plan, Planner, SwitchSide, alphabets, splits, switch_histograms, type_alphabet,
};
use crate::encode::code_table::CodeTable;
use crate::encode::histogram::{Histograms, num_trees};
use crate::encode::symbols::{final_symbol_with_code, plan_switches};
use crate::error::Error;
use crate::interpret::validate::{length_codes, validate_structure};
use crate::ir::{CompressedMetaBlock, PrefixCode, PrefixCodes};
use crate::prefix::build::data_cost;
use crate::prefix::{CodeEffort, is_valid_code};
use crate::tables::NUM_BLOCK_LENGTH_SYMBOLS;

/// Where reused codes come from.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Kept<'p> {
    /// Codes stored in the IR: validated, then encoded at the plan's effort.
    Ir(&'p PrefixCodes),
    /// The codes of an earlier plan built at the same effort.
    Plan(&'p Plan),
}

fn tree_counts(mb: &CompressedMetaBlock) -> [usize; 3] {
    [
        num_trees(&mb.literal_context_map),
        usize::from(mb.command_split.num_types),
        num_trees(&mb.distance_context_map),
    ]
}

impl Kept<'_> {
    /// The first `count` codes of tree category `cat` (literal, command,
    /// distance), if they are all valid over `alphabet`.
    fn trees(&self, cat: usize, count: usize, alphabet: u32) -> Option<Vec<&PrefixCode>> {
        let size = usize::try_from(alphabet).ok()?;
        let codes: Vec<&PrefixCode> = match self {
            Self::Ir(c) => [&c.literal, &c.command, &c.distance]
                .get(cat)?
                .get(..count)?
                .iter()
                .collect(),
            Self::Plan(p) => [&p.literal, &p.command, &p.distance]
                .get(cat)?
                .get(..count)?
                .iter()
                .map(CodeTable::code)
                .collect(),
        };
        codes
            .iter()
            .all(|c| is_valid_code(c, size))
            .then_some(codes)
    }

    /// Tables of the first `count` codes of category `cat` (checked by [`Kept::trees`]).
    fn tables(
        &self,
        cat: usize,
        count: usize,
        alphabet: u32,
        effort: CodeEffort,
    ) -> Vec<CodeTable> {
        match self {
            Self::Ir(c) => [&c.literal, &c.command, &c.distance]
                .get(cat)
                .and_then(|l| l.get(..count))
                .unwrap_or(&[])
                .iter()
                .map(|code| CodeTable::with_effort(code.clone(), alphabet, effort))
                .collect(),
            Self::Plan(p) => [&p.literal, &p.command, &p.distance]
                .get(cat)
                .and_then(|l| l.get(..count))
                .unwrap_or(&[])
                .to_vec(),
        }
    }

    /// The switch codes of category `i` as tables, if present and valid.
    fn switch(
        &self,
        i: usize,
        num_types: u16,
        effort: CodeEffort,
    ) -> Option<(CodeTable, CodeTable)> {
        match self {
            Self::Ir(c) => {
                let side = [&c.literal_switch, &c.command_switch, &c.distance_switch]
                    .get(i)?
                    .as_ref()?;
                let ok = is_valid_code(&side.types, usize::from(num_types).saturating_add(2))
                    && is_valid_code(&side.counts, NUM_BLOCK_LENGTH_SYMBOLS);
                ok.then(|| {
                    let types = side.types.clone();
                    let counts = side.counts.clone();
                    (
                        CodeTable::with_effort(types, type_alphabet(num_types), effort),
                        CodeTable::with_effort(counts, COUNT_ALPHABET, effort),
                    )
                })
            }
            Self::Plan(p) => {
                let side = p.switches.get(i)?.as_ref()?;
                Some((side.types.clone(), side.counts.clone()))
            }
        }
    }
}

/// True when every histogram is coded by its code.
fn covered(hists: &[Vec<u32>], codes: &[&PrefixCode]) -> bool {
    hists
        .iter()
        .zip(codes)
        .all(|(h, c)| data_cost(h, c).is_some())
}

impl Planner<'_> {
    /// Switch sides planned with the kept switch codes; `None` if any is
    /// missing or cannot code its block switches.
    fn kept_switches(&self, src: Kept<'_>, effort: CodeEffort) -> Option<[Option<SwitchSide>; 3]> {
        let mut out = [None, None, None];
        for (i, (slot, split)) in out.iter_mut().zip(splits(self.mb)).enumerate() {
            if split.num_types < 2 {
                continue;
            }
            let (types, counts) = src.switch(i, split.num_types, effort)?;
            let plan = plan_switches(split, Some((types.code(), counts.code()))).ok()?;
            let (th, ch) = switch_histograms(&plan, split.num_types).ok()?;
            data_cost(&th, types.code())?;
            data_cost(&ch, counts.code())?;
            *slot = Some(SwitchSide {
                plan,
                types,
                counts,
            });
        }
        Some(out)
    }

    /// The final command symbol the kept command codes allow (0 if the
    /// meta-block needs none); `Ok(None)` if they allow none.
    fn kept_final_symbol(&self, cmd: &[&PrefixCode]) -> Result<Option<u16>, Error> {
        let Some(last) = self.mb.commands.last().filter(|c| c.copy_len == 0) else {
            return Ok(Some(0));
        };
        let block_type = usize::from(self.mb.command_split.types.last().copied().unwrap_or(0));
        let (ins_code, _) = length_codes(last)?;
        let Some(code) = cmd.get(block_type) else {
            return Ok(None);
        };
        Ok(final_symbol_with_code(ins_code, code))
    }

    /// Builds a plan that reuses the codes of `src`; `None` if they cannot
    /// code the data. With [`Kept::Plan`], `effort` must be the effort that
    /// plan was built with.
    pub(crate) fn kept(
        &mut self,
        src: Kept<'_>,
        effort: CodeEffort,
    ) -> Result<Option<Plan>, Error> {
        let mb = self.mb;
        validate_structure(mb)?;
        let [la, ca, da] = alphabets(mb);
        let [nl, nc, nd] = tree_counts(mb);
        let (Some(lit), Some(cmd), Some(dist)) = (
            src.trees(0, nl, la),
            src.trees(1, nc, ca),
            src.trees(2, nd, da),
        ) else {
            return Ok(None);
        };
        let Some(switches) = self.kept_switches(src, effort) else {
            return Ok(None);
        };
        let Some(final_symbol) = self.kept_final_symbol(&cmd)? else {
            return Ok(None);
        };
        let hist = Histograms::collect_with(mb, &self.env, Some(final_symbol))?;
        if !(covered(&hist.literal, &lit)
            && covered(&hist.command, &cmd)
            && covered(&hist.distance, &dist))
        {
            return Ok(None);
        }
        let [literal_map, distance_map] = self.context_maps(effort)?;
        Ok(Some(Plan {
            switches,
            literal: src.tables(0, nl, la, effort),
            command: src.tables(1, nc, ca, effort),
            distance: src.tables(2, nd, da, effort),
            literal_map,
            distance_map,
            final_symbol,
        }))
    }
}
