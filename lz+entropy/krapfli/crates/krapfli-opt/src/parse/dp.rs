// SPDX-License-Identifier: MIT
//! The forward dynamic program over the positions of a meta-block, run in
//! overlapping segments so that its memory is bounded by the segment size.
//!
//! A segment evaluates copies starting at positions `first..hi`. Its root is
//! where its first command starts (the end of the last committed copy, at or
//! before `first`). Unless the segment reaches the end of the meta-block, only
//! the commands of its best path whose copies end by `first + segment` are
//! committed, and the next segment starts after the last of them, so every
//! decision sees at least `segment / 8` positions of lookahead.

use super::DictMatcher;
use super::assemble::Planned;
use super::cand::{Evaluator, Segment};
use super::codes::insert_code;
use super::frontier::Frontiers;
use super::graph::{
    Graph, KIND_DICT, KIND_EXPLICIT, KIND_IMPLICIT, Label, NONE, ROOT, Start, StartQueue,
};
use super::layout::{Layout, window_max};
use super::model::{CostModel, LiteralPrefix, PrefixSpan};
use crate::types::Error;
use krapfli::MetaBlockEnv;
use krapfli::ir::{Command, DistSymbol};

/// Search limits of one parse.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DpParams {
    /// Candidate command starts kept in the queue.
    pub(super) starts: usize,
    /// Labels (distinct distance caches) per position.
    pub(super) labels: usize,
    /// Copies are evaluated at every length up to this, beyond only at full length.
    pub(super) length_cap: u32,
    /// After a copy longer than this, the covered positions start no copies.
    pub(super) skip_len: u32,
    /// Positions committed per segment (the whole meta-block if 0).
    pub(super) segment: usize,
}

/// Everything one parse reads.
pub(super) struct DpInput<'a> {
    pub(super) env: MetaBlockEnv<'a>,
    pub(super) lay: &'a Layout,
    pub(super) model: &'a CostModel,
    pub(super) dict: Option<&'a dyn DictMatcher>,
    /// Dictionary references of the seed parse: (position, length, word length, offset).
    pub(super) seed_dict: &'a [(usize, u32, u32, u32)],
    pub(super) start_cache: [u32; 4],
    pub(super) params: DpParams,
}

/// Where the next segment starts.
#[derive(Debug, Clone, Copy)]
struct Cursor {
    root: usize,
    first: usize,
    cache: [u32; 4],
    /// Literal cost from `root` to `first` (0 when they are equal).
    base: f64,
}

/// Runs the parse; returns the commands with their positions.
pub(super) fn run(inp: &DpInput<'_>, frontiers: &mut Frontiers<'_>) -> Result<Vec<Planned>, Error> {
    let n = inp.lay.n;
    let mut plan = Vec::new();
    let mut cur = Cursor {
        root: 0,
        first: 0,
        cache: inp.start_cache,
        base: 0.0,
    };
    let seg_len = if inp.params.segment == 0 {
        n
    } else {
        inp.params.segment
    };
    let overlap = (seg_len / 8).max(1);
    loop {
        let limit = cur.first.saturating_add(seg_len);
        let hi = limit.saturating_add(overlap).min(n);
        let span = PrefixSpan {
            root: cur.root,
            lo: cur.first,
            hi,
            base: cur.base,
        };
        let prefix = LiteralPrefix::anchored(inp.model, inp.lay, &inp.env, span)?;
        let g = segment(inp, (frontiers, &prefix), cur, hi)?;
        if hi == n {
            plan.extend(finish(&g, inp, &prefix, cur)?);
            return Ok(plan);
        }
        cur = commit(&g, &prefix, (cur, limit, hi), &mut plan)?;
    }
}

/// Runs the forward pass of one segment.
fn segment(
    inp: &DpInput<'_>,
    (frontiers, prefix): (&mut Frontiers<'_>, &LiteralPrefix),
    cur: Cursor,
    hi: usize,
) -> Result<Graph, Error> {
    let window = window_max(inp.env.window_bits)?;
    let base = inp.env.start;
    frontiers.prepare(base.saturating_add(cur.first)..base.saturating_add(hi))?;
    let data = inp
        .env
        .data
        .get(..base.saturating_add(inp.lay.n))
        .ok_or(Error::InvariantViolated("meta-block outside the data"))?;
    let mut g = Graph::new((cur.root, cur.first, hi), inp.params.labels, cur.cache)?;
    let seg = Segment {
        frontiers: &*frontiers,
        prefix,
        hi,
    };
    let mut ev = Evaluator::new(inp, &seg, data, window);
    let mut queue = StartQueue::new(inp.params.starts)?;
    queue.push(root_start(inp, prefix, cur))?;
    let mut starts: Vec<Start> = Vec::new();
    let mut fresh: Vec<Start> = Vec::new();
    let mut skip_until = 0usize;
    for s in cur.first..hi {
        node_starts(&g, inp, (prefix, cur.root), s, &mut fresh);
        let skip = s < skip_until || (queue.entries().is_empty() && fresh.is_empty());
        if !skip {
            starts.clear();
            starts.extend_from_slice(queue.entries());
            starts.extend_from_slice(&fresh);
        }
        for st in &fresh {
            queue.push(*st)?;
        }
        if skip {
            continue;
        }
        let reach = ev.eval(&mut g, s, &starts);
        if reach > inp.params.skip_len {
            skip_until = s.saturating_add(usize::try_from(reach).unwrap_or(usize::MAX));
        }
    }
    Ok(g)
}

/// The root of a segment as a command start.
fn root_start(inp: &DpInput<'_>, prefix: &LiteralPrefix, cur: Cursor) -> Start {
    Start {
        cost: 0.0,
        costdiff: -prefix.literals(cur.root, cur.root),
        label: ROOT,
        shortcut: NONE,
        node: cur.root,
        cache: cur.cache,
        cmd_type: inp.lay.cmd_type.get(cur.root).copied().unwrap_or(0),
    }
}

/// The reachable labels of position `s` as command starts.
fn node_starts(
    g: &Graph,
    inp: &DpInput<'_>,
    (prefix, root): (&LiteralPrefix, usize),
    s: usize,
    out: &mut Vec<Start>,
) {
    out.clear();
    let lits = prefix.literals(root, s);
    let cmd_type = inp.lay.cmd_type.get(s).copied().unwrap_or(0);
    for (slot, l) in g.at(s).iter().enumerate() {
        if !l.cost.is_finite() {
            continue;
        }
        let label = u32::try_from(g.index(s, slot)).unwrap_or(NONE);
        out.push(Start {
            cost: l.cost,
            costdiff: l.cost - lits,
            label,
            shortcut: l.shortcut,
            node: s,
            cache: g.cache_of(label),
            cmd_type,
        });
    }
}

/// Every label of the segment (the root first) with its position.
fn labels_of(g: &Graph, cur: Cursor, hi: usize) -> impl Iterator<Item = (u32, usize, f64)> + '_ {
    let root = core::iter::once((ROOT, cur.root, 0.0));
    let rest = (cur.first..=hi).flat_map(move |j| {
        g.at(j).iter().enumerate().map(move |(slot, l)| {
            let index = u32::try_from(g.index(j, slot)).unwrap_or(NONE);
            (index, j, l.cost)
        })
    });
    root.chain(rest)
}

/// Cost of ending the parse at `j` with a final insert-only command.
fn tail_cost(inp: &DpInput<'_>, prefix: &LiteralPrefix, j: usize) -> f64 {
    let n = inp.lay.n;
    if j >= n {
        return 0.0;
    }
    let ins = insert_code(u32::try_from(n.saturating_sub(j)).unwrap_or(u32::MAX));
    let cmd_type = inp.lay.cmd_type.get(j).copied().unwrap_or(0);
    prefix.literals(j, n) + inp.model.final_command(cmd_type, ins)
}

/// The commands of the cheapest path ending at label `x`, in order.
fn chain(g: &Graph, mut x: u32) -> Result<Vec<(u32, Planned)>, Error> {
    let mut out = Vec::new();
    while let Some(l) = g.get(x).filter(|l| l.pred != NONE) {
        out.push((x, planned(g, x, l)?));
        x = l.pred;
    }
    out.reverse();
    Ok(out)
}

/// The commands of the last segment, including a final insert-only command.
fn finish(
    g: &Graph,
    inp: &DpInput<'_>,
    prefix: &LiteralPrefix,
    cur: Cursor,
) -> Result<Vec<Planned>, Error> {
    let n = inp.lay.n;
    let mut best = (f64::INFINITY, ROOT);
    for (index, j, cost) in labels_of(g, cur, n) {
        let total = cost + tail_cost(inp, prefix, j);
        if total < best.0 {
            best = (total, index);
        }
    }
    if !best.0.is_finite() {
        return Err(Error::InvariantViolated("no complete parse"));
    }
    let end = g.node_of(best.1);
    let mut plan: Vec<Planned> = chain(g, best.1)?.into_iter().map(|(_, p)| p).collect();
    if end < n {
        plan.push(Planned {
            cmd: Command {
                insert_len: u32::try_from(n.saturating_sub(end))
                    .map_err(|_| Error::InvariantViolated("insert"))?,
                copy_len: 0,
                distance: 0,
                dist_symbol: DistSymbol::Implicit,
            },
            start: end,
            out: 0,
        });
    }
    Ok(plan)
}

/// Commits the commands of the segment's best path whose copies end by
/// `limit` (at least one if the path has any); returns the next cursor.
fn commit(
    g: &Graph,
    prefix: &LiteralPrefix,
    (cur, limit, hi): (Cursor, usize, usize),
    plan: &mut Vec<Planned>,
) -> Result<Cursor, Error> {
    let mut best = (f64::INFINITY, ROOT);
    for (index, j, cost) in labels_of(g, cur, hi) {
        let total = cost + prefix.literals(j, hi);
        if total < best.0 {
            best = (total, index);
        }
    }
    let path = chain(g, best.1)?;
    let ends = |p: &Planned| p.start.saturating_add(p.out).saturating_add(cmd_insert(p));
    let keep = path
        .iter()
        .take_while(|(_, p)| ends(p) <= limit)
        .count()
        .max(path.len().min(1));
    let Some(&(last, last_plan)) = keep.checked_sub(1).and_then(|k| path.get(k)) else {
        // No copy in reach: keep the root and evaluate the next positions.
        return Ok(Cursor {
            first: limit,
            base: prefix.literals(cur.root, limit),
            ..cur
        });
    };
    plan.extend(path.iter().take(keep).map(|(_, p)| *p));
    let end = ends(&last_plan);
    Ok(Cursor {
        root: end,
        first: end,
        cache: g.cache_of(last),
        base: 0.0,
    })
}

/// Insert length of a planned command.
fn cmd_insert(p: &Planned) -> usize {
    usize::try_from(p.cmd.insert_len).unwrap_or(usize::MAX)
}

/// The command of label `x`.
fn planned(graph: &Graph, index: u32, label: &Label) -> Result<Planned, Error> {
    let end = graph.node_of(index);
    let start = graph.node_of(label.pred);
    let out = usize::try_from(label.len).map_err(|_| Error::InvariantViolated("len"))?;
    let copy_at = end
        .checked_sub(out)
        .filter(|&c| c >= start)
        .ok_or(Error::InvariantViolated("label positions"))?;
    let (copy_len, dist_symbol) = match label.kind {
        KIND_EXPLICIT => (label.len, DistSymbol::Explicit),
        KIND_IMPLICIT => (label.len, DistSymbol::Implicit),
        KIND_DICT => (u32::from(label.word_len), DistSymbol::Explicit),
        code => (label.len, DistSymbol::Cache(code)),
    };
    Ok(Planned {
        cmd: Command {
            insert_len: u32::try_from(copy_at.saturating_sub(start))
                .map_err(|_| Error::InvariantViolated("insert"))?,
            copy_len,
            distance: label.dist,
            dist_symbol,
        },
        start,
        out,
    })
}
