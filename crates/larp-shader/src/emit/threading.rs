//! Jump threading for uniform diamonds. One arm can set a flag that fixes
//! the join's next branch. Registers recycled on that arm then never reach
//! the other successor, even if an ordinary SSA phi joins their values.
use crate::gfx10::{Fields, Operand, Valu};
use crate::ir::{Exit, Program, Reg, Value};
use crate::structure::{Atom, Bool, LaneExit, Structured};
use std::collections::HashMap;

fn plain(v: &Valu) -> bool {
    v.abs == 0
        && v.neg == 0
        && v.opsel == 0
        && !v.clamp
        && v.omod == 0
        && v.sdwa.is_none()
        && v.dpp.is_none()
}

fn immediate(op: Operand) -> Option<u32> {
    match op {
        Operand::Const(c) => crate::resource::inline(c),
        Operand::Literal(n) => Some(n),
        _ => None,
    }
}

fn eval_known(
    bools: &crate::structure::Bools,
    node: Bool,
    known: &HashMap<Value, bool>,
    memo: &mut HashMap<Bool, Option<bool>>,
) -> Option<bool> {
    if node == Bool::TRUE {
        return Some(true);
    }
    if node == Bool::FALSE {
        return Some(false);
    }
    if let Some(&r) = memo.get(&node) {
        return r;
    }
    let Some((atom, lo, hi)) = bools.node(node) else {
        return None;
    };
    let r = if let Atom::Lane(id) = atom
        && let Some(&yes) = known.get(&id)
    {
        eval_known(bools, if yes { hi } else { lo }, known, memo)
    } else {
        match eval_known(bools, lo, known, memo) {
            Some(c0) => {
                if eval_known(bools, hi, known, memo) == Some(c0) {
                    Some(c0)
                } else {
                    None
                }
            }
            None => None,
        }
    };
    memo.insert(node, r);
    r
}

pub(super) fn constant_edges(p: &Program, st: &Structured) -> Vec<(usize, usize, usize)> {
    let mut constants = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            if inst.name() == "v_mov_b32"
                && st.guards[b][i].is_none()
                && let Fields::Valu(v) = &inst.fields
                && plain(v)
                && let [src] = v.src.as_slice()
                && let Some(word) = immediate(*src)
                && let [(_, dst)] = inst.writes.as_slice()
            {
                constants.insert(*dst, word);
            }
        }
    }
    let mut edges = Vec::new();
    for (join, block) in p.blocks.iter().enumerate() {
        let LaneExit::Branch {
            when,
            taken,
            not_taken,
        } = st.exits[join]
        else {
            continue;
        };
        if when == Bool::TRUE || when == Bool::FALSE {
            continue;
        }
        // Keep memory accesses and wave operations at their original
        // reconvergence point. Only duplicate scalar ALU and comparisons.
        if !block.insts.iter().all(|i| match &i.fields {
            Fields::Sop { .. } => true,
            Fields::Sopp { .. } => i.name().starts_with("s_cbranch_"),
            Fields::Valu(_) => i.name().starts_with("v_cmp_"),
            _ => false,
        }) {
            continue;
        }
        let [a, b] = block.preds.as_slice() else {
            continue;
        };
        // A triangle has a direct edge from the fork to the join. A full
        // diamond has an unconditional jump at the end of each arm.
        let arm_from = |arm: usize| match p.blocks[arm].preds.as_slice() {
            &[fork] if p.blocks[arm].exit == Exit::Jump(join) => Some(fork),
            _ => None,
        };
        let fork = match (arm_from(*a), arm_from(*b)) {
            (Some(f), Some(g)) if f == g => f,
            (_, Some(f)) if f == *a => f,
            (Some(f), _) if f == *b => f,
            _ => continue,
        };
        if fork == join || a == b {
            continue;
        }
        let LaneExit::Branch { when: entry, .. } = st.exits[fork] else {
            continue;
        };
        if !st
            .bools
            .support(entry)
            .iter()
            .all(|a| matches!(a, Atom::Uniform(_)))
        {
            continue;
        }
        for (edge, &pred) in block.preds.iter().enumerate() {
            let value = |v: Value| {
                let input = block
                    .phis
                    .iter()
                    .find(|p| p.value == v)
                    .map_or(v, |p| p.args[edge]);
                constants.get(&input).copied()
            };
            // Restrict the branch's decision diagram to known comparisons.
            // Unknown tests stop the proof. Keep the original join for the
            // other arm, which may still go either way.
            let mut known = HashMap::new();
            for inst in &block.insts {
                let Fields::Valu(v) = &inst.fields else { continue };
                if !plain(v) {
                    continue;
                }
                let [left, right] = v.src.as_slice() else {
                    continue;
                };
                let operand = |op| match op {
                    Operand::Vector { reg, dwords: 1 } => value(inst.read(Reg::V(reg))?),
                    _ => immediate(op),
                };
                let (Some(x), Some(y)) = (operand(*left), operand(*right)) else {
                    continue;
                };
                let yes = match inst.name() {
                    "v_cmp_eq_u32" | "v_cmp_eq_i32" => x == y,
                    "v_cmp_ne_u32" | "v_cmp_ne_i32" => x != y,
                    _ => continue,
                };
                for &(_, id) in &inst.writes {
                    known.insert(id, yes);
                }
            }
            let mut memo = HashMap::new();
            if let Some(res) = eval_known(&st.bools, when, &known, &mut memo) {
                edges.push((
                    pred,
                    join,
                    if res { taken } else { not_taken },
                ));
                break;
            }
        }
    }
    edges
}

#[cfg(test)]
mod tests {
    use super::eval_known;
    use crate::ir::Value;
    use crate::structure::{Atom, Bools};
    use std::collections::HashMap;

    #[test]
    fn eval_known_sees_lane_below_uniform_or_constant_in_reversed_order() {
        let mut b = Bools::new_reversed();
        let lane = Value(10);
        let a_lane = b.atom(Atom::Lane(lane), 1);
        // Uniform added after Lane sits closer to the BDD root under reversed order.
        let a_unif = b.atom(Atom::Uniform(Value(20)), 0);
        let a_const = b.atom(Atom::Constant(0xAA), 0);

        let and_unif = b.and(a_unif, a_lane);
        assert!(matches!(b.node(and_unif), Some((Atom::Uniform(_), _, _))));
        let mut known = HashMap::from([(lane, false)]);
        let mut memo = HashMap::new();
        assert_eq!(eval_known(&b, and_unif, &known, &mut memo), Some(false));

        known.insert(lane, true);
        memo.clear();
        assert_eq!(eval_known(&b, and_unif, &known, &mut memo), None);

        let or_const = b.or(a_const, a_lane);
        assert!(matches!(b.node(or_const), Some((Atom::Constant(_), _, _))));
        memo.clear();
        assert_eq!(eval_known(&b, or_const, &known, &mut memo), Some(true));

        known.insert(lane, false);
        memo.clear();
        assert_eq!(eval_known(&b, or_const, &known, &mut memo), None);
    }
}
