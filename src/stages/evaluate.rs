//! Evaluating expressions: the nodes that combine values, whatever the leaves read.
//!
//! A stage's expression is evaluated at one of its columns, where its leaves read noise, inputs and
//! the column's position; a generated table's at one of its rows, where they read the parent row
//! and the row's hash stream. The caller says what the leaves read through [`Leaves`]; arithmetic,
//! shaping and conditions are evaluated here, once for every place an expression is evaluated.

use super::pack::{Condition, Expr};
use super::runtime::StageError;

/// What an expression's leaves read where it is evaluated.
pub(crate) trait Leaves {
    /// The value of an expression [`evaluate`] does not combine itself: a leaf, or a node like
    /// `Match` whose meaning depends on the place.
    fn leaf(&self, expr: &Expr) -> Result<f32, StageError>;
}

/// The value of `expr`, its leaves read through `leaves`.
pub(crate) fn evaluate(expr: &Expr, leaves: &impl Leaves) -> Result<f32, StageError> {
    let value = |expr: &Expr| evaluate(expr, leaves);
    Ok(match expr {
        Expr::Constant(value) => *value,
        Expr::Add(a, b) => value(a)? + value(b)?,
        Expr::Sub(a, b) => value(a)? - value(b)?,
        Expr::Mul(a, b) => value(a)? * value(b)?,
        Expr::Min(a, b) => value(a)?.min(value(b)?),
        Expr::Max(a, b) => value(a)?.max(value(b)?),
        Expr::Abs(a) => value(a)?.abs(),
        Expr::Pow(a, exponent) => {
            let a = value(a)?;
            a.signum() * libm::powf(a.abs(), *exponent)
        }
        Expr::Floor(a) => value(a)?.floor(),
        Expr::Sin(a) => libm::sinf(value(a)?),
        Expr::Clamp(a, low, high) => value(a)?.clamp(*low, *high),
        Expr::Smoothstep(low, high, a) => {
            let t = ((value(a)? - low) / (high - low)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        }
        Expr::Remap(a, from, to) => remap(value(a)?, *from, *to),
        Expr::Curve(a, points) => curve(points, value(a)?),
        Expr::Select {
            when,
            then,
            otherwise,
        } => {
            let chosen = if holds(when, leaves)? {
                then
            } else {
                otherwise
            };
            value(chosen)?
        }
        Expr::Noise { .. }
        | Expr::FastNoise(_)
        | Expr::Input(_)
        | Expr::X
        | Expr::Y
        | Expr::Z
        | Expr::Distance(_)
        | Expr::Angle(_)
        | Expr::Is(..)
        | Expr::Match { .. }
        | Expr::Row(..)
        | Expr::Param(_)
        | Expr::Parent(_)
        | Expr::Random(..)
        | Expr::Index
        | Expr::Count
        | Expr::Share(_) => leaves.leaf(expr)?,
    })
}

/// Whether `condition` holds, its expressions' leaves read through `leaves`.
pub(crate) fn holds(condition: &Condition, leaves: &impl Leaves) -> Result<bool, StageError> {
    let value = |expr: &Expr| evaluate(expr, leaves);
    Ok(match condition {
        Condition::Less(a, b) => value(a)? < value(b)?,
        Condition::Greater(a, b) => value(a)? > value(b)?,
        Condition::Between(a, low, high) => (*low..=*high).contains(&value(a)?),
    })
}

/// `value` mapped linearly from the range `from` onto the range `to`, not clamped.
fn remap(value: f32, (from_low, from_high): (f32, f32), (to_low, to_high): (f32, f32)) -> f32 {
    to_low + (value - from_low) / (from_high - from_low) * (to_high - to_low)
}

/// A piecewise-linear curve at `x`: level beyond its first and last points, linear between.
/// The points are in increasing x and at least two, which loading checks.
fn curve(points: &[(f32, f32)], x: f32) -> f32 {
    let (first, last) = (points[0], points[points.len() - 1]);
    if x <= first.0 {
        return first.1;
    }
    if x >= last.0 {
        return last.1;
    }
    let after = points.partition_point(|point| point.0 <= x);
    let ((x0, y0), (x1, y1)) = (points[after - 1], points[after]);
    y0 + (x - x0) / (x1 - x0) * (y1 - y0)
}

/// `expr` without the terms of its outermost `Max` that cannot be the largest anywhere in an area
/// whose columns' `X` lie within `x` and `Y` within `y`, ends included: the same value at every
/// column of the area, bit for bit, without evaluating the terms that cannot win. A term is dropped
/// only when its bounds lie wholly below the lowest value another term's bounds allow, so the
/// result is never one of them, and the kept terms keep their order and their nesting. `None`
/// where no term can be dropped, which spares a copy of the expression.
pub(crate) fn pruned(expr: &Expr, x: [f32; 2], y: [f32; 2]) -> Option<Expr> {
    let mut terms = Vec::new();
    max_terms(expr, &mut terms);
    let least_winner = terms
        .iter()
        .filter_map(|term| bounds(term, x, y))
        .map(|[low, _]| low)
        .fold(f32::NEG_INFINITY, f32::max);
    let can_win = |term: &Expr| bounds(term, x, y).is_none_or(|[_, high]| high >= least_winner);
    if terms.iter().all(|term| can_win(term)) {
        return None;
    }
    Some(kept(expr, &can_win).expect("the term with the highest lower bound is kept"))
}

/// The terms of `expr`'s outermost `Max`, in order: `expr` itself if it is not a `Max`.
fn max_terms<'e>(expr: &'e Expr, terms: &mut Vec<&'e Expr>) {
    match expr {
        Expr::Max(a, b) => {
            max_terms(a, terms);
            max_terms(b, terms);
        }
        term => terms.push(term),
    }
}

/// `expr`'s outermost `Max` with only the terms `keep` keeps, each `Max` left with one term
/// replaced by it; `None` if it keeps none.
fn kept(expr: &Expr, keep: &impl Fn(&Expr) -> bool) -> Option<Expr> {
    match expr {
        Expr::Max(a, b) => match (kept(a, keep), kept(b, keep)) {
            (Some(a), Some(b)) => Some(Expr::Max(Box::new(a), Box::new(b))),
            (one, other) => one.or(other),
        },
        term => keep(term).then(|| term.clone()),
    }
}

/// The lowest and highest values `expr` takes where `X` lies within `x` and `Y` within `y`, if
/// `expr` reads nothing else and every value is finite. Each bound is the node's own f32 operation
/// on its inputs' bounds, which rounding keeps in order, so no column's value lies outside them.
/// `None` for anything else: a noise, an input, a curve, a condition.
fn bounds(expr: &Expr, x: [f32; 2], y: [f32; 2]) -> Option<[f32; 2]> {
    let of = |expr: &Expr| bounds(expr, x, y);
    let [low, high] = match expr {
        Expr::Constant(value) => [*value, *value],
        Expr::X => x,
        Expr::Y => y,
        Expr::Add(a, b) => {
            let ([a0, a1], [b0, b1]) = (of(a)?, of(b)?);
            [a0 + b0, a1 + b1]
        }
        Expr::Sub(a, b) => {
            let ([a0, a1], [b0, b1]) = (of(a)?, of(b)?);
            [a0 - b1, a1 - b0]
        }
        Expr::Mul(a, b) => {
            let ([a0, a1], [b0, b1]) = (of(a)?, of(b)?);
            let corners = [a0 * b0, a0 * b1, a1 * b0, a1 * b1];
            [
                corners.into_iter().fold(f32::INFINITY, f32::min),
                corners.into_iter().fold(f32::NEG_INFINITY, f32::max),
            ]
        }
        Expr::Min(a, b) => {
            let ([a0, a1], [b0, b1]) = (of(a)?, of(b)?);
            [a0.min(b0), a1.min(b1)]
        }
        Expr::Max(a, b) => {
            let ([a0, a1], [b0, b1]) = (of(a)?, of(b)?);
            [a0.max(b0), a1.max(b1)]
        }
        Expr::Abs(a) => match of(a)? {
            [a0, a1] if a0 >= 0.0 => [a0, a1],
            [a0, a1] if a1 <= 0.0 => [-a1, -a0],
            [a0, a1] => [0.0, (-a0).max(a1)],
        },
        Expr::Floor(a) => {
            let [a0, a1] = of(a)?;
            [a0.floor(), a1.floor()]
        }
        Expr::Sin(a) => {
            of(a)?;
            [-1.0, 1.0]
        }
        Expr::Clamp(a, low, high) => {
            let [a0, a1] = of(a)?;
            [a0.clamp(*low, *high), a1.clamp(*low, *high)]
        }
        Expr::Remap(a, from, to) => {
            let [a0, a1] = of(a)?;
            let (p, q) = (remap(a0, *from, *to), remap(a1, *from, *to));
            [p.min(q), p.max(q)]
        }
        _ => return None,
    };
    (low.is_finite() && high.is_finite()).then_some([low, high])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Max of ridges along x every 40 cells: `100 - |x - 40 k|`.
    fn ridges(count: u32) -> Expr {
        let ridge = |k: u32| {
            Expr::Sub(
                Box::new(Expr::Constant(100.0)),
                Box::new(Expr::Abs(Box::new(Expr::Sub(
                    Box::new(Expr::X),
                    Box::new(Expr::Constant((k * 40) as f32)),
                )))),
            )
        };
        (1..count).fold(ridge(0), |all, k| {
            Expr::Max(Box::new(all), Box::new(ridge(k)))
        })
    }

    fn count_terms(expr: &Expr) -> usize {
        let mut terms = Vec::new();
        max_terms(expr, &mut terms);
        terms.len()
    }

    #[test]
    fn the_terms_that_cannot_win_over_an_area_are_dropped() {
        let wide = ridges(64);

        let narrow = pruned(&wide, [410.5, 435.5], [0.5, 15.5]).expect("terms dropped");

        // Over x 410 to 436 the ridge at 440 gives at least 70.5 and the one at 400 at most 89.5,
        // so both can win; the next, at 360 and 480, give at most 55.5.
        assert_eq!(count_terms(&narrow), 2);
    }

    #[test]
    fn a_term_whose_bounds_are_unknown_is_kept() {
        let wide = Expr::Max(
            Box::new(ridges(64)),
            Box::new(Expr::Input("height".to_owned())),
        );

        let narrow = pruned(&wide, [400.5, 415.5], [0.5, 15.5]).expect("terms dropped");

        assert!(matches!(&narrow, Expr::Max(_, b) if **b == Expr::Input("height".to_owned())));
    }
}
