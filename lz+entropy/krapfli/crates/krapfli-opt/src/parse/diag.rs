// SPDX-License-Identifier: MIT
//! Diagnostics: the bits the parser's cost model assigns to a parse.

use super::ParseConfig;
use super::codes::{copy_code, distance_context, insert_code};
use super::layout::{Layout, max_distance, window_max};
use super::model::{CostModel, LiteralPrefix, ModelOptions};
use crate::types::Error;
use krapfli::MetaBlockEnv;
use krapfli::ir::{CompressedMetaBlock, DistSymbol};

/// Bits a cost model assigns to a parse, by category.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Predicted {
    /// Literal symbols.
    pub literals: f64,
    /// Command symbols with insert and copy extra bits.
    pub commands: f64,
    /// Distance symbols with extra bits.
    pub distances: f64,
}

/// The cost the parser assigns to `parse` when its model is built from
/// `source` (the meta-block [`super::reparse_with`] starts from). Both must
/// produce the same bytes at `env.start`.
///
/// # Errors
/// Core errors for an invalid meta-block.
pub fn predict(
    source: &CompressedMetaBlock,
    parse: &CompressedMetaBlock,
    env: &MetaBlockEnv<'_>,
    cfg: &ParseConfig,
) -> Result<Predicted, Error> {
    let lay = Layout::of(source, env)?;
    let opts = ModelOptions {
        mode: cfg.cost_mode,
        missing_penalty: cfg.missing_penalty,
        perturb: None,
    };
    let model = CostModel::build(source, env, opts)?;
    let prefix = LiteralPrefix::new(&model, &lay, env, (0, lay.n))?;
    let window = window_max(env.window_bits)?;
    let mut out = Predicted::default();
    let mut pos = 0usize;
    let last = parse.commands.len().saturating_sub(1);
    for (i, cmd) in parse.commands.iter().enumerate() {
        let ins = usize::try_from(cmd.insert_len).unwrap_or(0);
        let cmd_type = lay.cmd_type.get(pos).copied().unwrap_or(0);
        let at = pos.saturating_add(ins);
        out.literals += prefix.literals(pos, at);
        let icode = insert_code(cmd.insert_len);
        if cmd.copy_len == 0 && i == last {
            out.commands += model.final_command(cmd_type, icode);
            break;
        }
        let implicit = cmd.dist_symbol == DistSymbol::Implicit;
        out.commands += model.command(cmd_type, icode, copy_code(cmd.copy_len), implicit);
        let tree = model.dist_tree(
            lay.dist_type.get(at).copied().unwrap_or(0),
            distance_context(cmd.copy_len),
        );
        out.distances += match cmd.dist_symbol {
            DistSymbol::Implicit => 0.0,
            DistSymbol::Cache(k) => model.dist_symbol(tree, usize::from(k)),
            DistSymbol::Explicit => model.explicit_distance(tree, cmd.distance),
        };
        let produced = if cmd.distance > max_distance(env, window, at) {
            super::layout::copy_output(cmd, env, window, at)?
        } else {
            usize::try_from(cmd.copy_len).unwrap_or(0)
        };
        pos = at.saturating_add(produced);
    }
    Ok(out)
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "tests build small fixtures with `vec!`"
)]
#[allow(clippy::indexing_slicing)]
mod tests {
    use super::*;
    use crate::types::Effort;
    use krapfli::ir::{BlockSplit, Command, ContextMode, DistanceParams};

    /// A meta-block of `literals` and copies `(insert, copy, distance)`,
    /// each with an explicit distance.
    fn block(commands: &[(u32, u32, u32)], literals: &[u8]) -> CompressedMetaBlock {
        let commands: Vec<Command> = commands
            .iter()
            .map(|&(insert_len, copy_len, distance)| Command {
                insert_len,
                copy_len,
                distance,
                dist_symbol: if copy_len == 0 {
                    DistSymbol::Implicit
                } else {
                    DistSymbol::Explicit
                },
            })
            .collect();
        let count = u32::try_from(commands.len()).unwrap_or(0);
        let copies = u32::try_from(commands.iter().filter(|c| c.copy_len > 0).count()).unwrap_or(0);
        CompressedMetaBlock {
            commands,
            literals: literals.to_vec(),
            distance_params: DistanceParams::default(),
            literal_split: BlockSplit::single(u32::try_from(literals.len()).unwrap_or(0)),
            command_split: BlockSplit::single(count),
            distance_split: BlockSplit::single(copies),
            context_modes: Vec::from([ContextMode::Lsb6]),
            literal_context_map: Vec::from([0; 64]),
            distance_context_map: Vec::from([0; 4]),
            codes: None,
        }
    }

    fn predicted(data: &[u8], mb: &CompressedMetaBlock) -> [String; 3] {
        let env = MetaBlockEnv {
            data,
            start: 0,
            window_bits: 16,
        };
        let cfg = ParseConfig::from_effort(&Effort { level: 1, seed: 0 });
        let p = predict(mb, mb, &env, &cfg).unwrap();
        [p.literals, p.commands, p.distances].map(|x| format!("{x:.4}"))
    }

    #[test]
    fn the_final_insert_is_priced_as_a_final_command() {
        // 30 bytes, a copy of all 30 from the first byte, then one literal.
        let mut data: Vec<u8> = (0..30u8).map(|i| b'a' + i % 26).collect();
        data.extend_from_slice(&data.clone());
        data.push(b'!');
        let mut literals: Vec<u8> = data[..30].to_vec();
        literals.push(b'!');
        let ending_in_insert = block(&[(30, 30, 30), (1, 0, 0)], &literals);
        assert_eq!(
            predicted(&data, &ending_in_insert),
            ["145.5801", "8.0000", "4.0000"].map(String::from)
        );
        // Without the final insert the last command is a copy.
        // A final insert too long for a command with the implicit distance.
        let mut long_tail = data[..60].to_vec();
        long_tail.extend_from_slice(&data[..30]);
        let tail_literals: Vec<u8> = data[..30].iter().chain(&data[..30]).copied().collect();
        let long_final = block(&[(30, 30, 30), (30, 0, 0)], &tail_literals);
        assert_eq!(
            predicted(&long_tail, &long_final),
            ["278.4134", "11.0000", "4.0000"].map(String::from)
        );
        let ending_in_copy = block(&[(30, 30, 30)], &data[..30]);
        assert_eq!(
            predicted(&data[..60], &ending_in_copy),
            ["139.2067", "6.0000", "4.0000"].map(String::from)
        );
    }
}
