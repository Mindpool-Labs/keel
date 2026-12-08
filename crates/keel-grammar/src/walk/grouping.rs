//! Rejects unaggregated projection columns in grouped or aggregate `SELECT`s.
//!
//! `DuckDB` rejects any `SELECT` that mixes aggregate functions with bare
//! columns omitted from `GROUP BY` (for example `SELECT a, MAX(b) FROM t`).
//! Catching that in the static validator keeps Gate 2 plan validation at 100%
//! and turns malformed emissions into fail-closed refusals.

use std::collections::BTreeSet;

use keel_core::identifier::fold_ident;
use keel_core::wire::RefuseReasonCode;
use sqlparser::ast::{
    Expr, Function, FunctionArg, FunctionArgExpr, FunctionArguments, Ident, InTarget,
    ObjectNamePart, OrderBy, OrderByKind, SelectItem, Value, ValueWithSpan, WindowType,
};

use super::Res;
use crate::functions::is_aggregate_function;

/// Checks that every projection, `HAVING`, and `ORDER BY` expression is valid
/// under SQL `GROUP BY` rules when the `SELECT` contains an aggregate, `HAVING`,
/// or non-empty `GROUP BY`.
pub(crate) fn validate_grouping(
    projection: &[SelectItem],
    group_by_exprs: &[Expr],
    having: Option<&Expr>,
    order_by: Option<&OrderBy>,
) -> Res<()> {
    let order_exprs: Vec<&Expr> = match order_by {
        Some(OrderBy {
            kind: OrderByKind::Expressions(items),
            ..
        }) => items.iter().map(|item| &item.expr).collect(),
        _ => Vec::new(),
    };
    let has_aggregate = projection
        .iter()
        .filter_map(select_item_expr)
        .any(expr_contains_aggregate)
        || order_exprs.iter().any(|expr| expr_contains_aggregate(expr));
    let is_grouped = !group_by_exprs.is_empty() || having.is_some() || has_aggregate;
    if !is_grouped {
        return Ok(());
    }

    let mut grouped_ordinals = BTreeSet::new();
    let mut grouped_exprs = Vec::new();

    for expr in group_by_exprs {
        if let Some(ordinal) = parse_positive_ordinal(expr) {
            if let Some(slot_expr) = projection.get(ordinal - 1).and_then(select_item_expr) {
                if expr_contains_aggregate(slot_expr) {
                    return Err(RefuseReasonCode::UnsupportedConstruct);
                }
                grouped_exprs.push(slot_expr);
            }
            grouped_ordinals.insert(ordinal);
            continue;
        }
        if expr_contains_aggregate(expr) {
            return Err(RefuseReasonCode::UnsupportedConstruct);
        }
        grouped_exprs.push(expr);
    }

    for (idx, item) in projection.iter().enumerate() {
        let Some(expr) = select_item_expr(item) else {
            continue;
        };
        if grouped_ordinals.contains(&(idx + 1)) {
            continue;
        }
        check_grouped_expr(expr, &grouped_exprs)?;
    }
    if let Some(having_expr) = having {
        check_grouped_expr(having_expr, &grouped_exprs)?;
    }
    for order_expr in order_exprs {
        if parse_positive_ordinal(order_expr).is_some() {
            continue;
        }
        check_grouped_expr(order_expr, &grouped_exprs)?;
    }
    Ok(())
}

fn select_item_expr(item: &SelectItem) -> Option<&Expr> {
    match item {
        SelectItem::UnnamedExpr(expr) | SelectItem::ExprWithAlias { expr, .. } => Some(expr),
        SelectItem::ExprWithAliases { .. }
        | SelectItem::QualifiedWildcard(_, _)
        | SelectItem::Wildcard(_) => None,
    }
}

fn parse_positive_ordinal(expr: &Expr) -> Option<usize> {
    let Expr::Value(ValueWithSpan {
        value: Value::Number(text, _),
        ..
    }) = expr
    else {
        return None;
    };
    let n = text.parse::<usize>().ok()?;
    (n >= 1).then_some(n)
}

fn is_aggregate_call(func: &Function) -> bool {
    if func.over.is_some() {
        return false;
    }
    let [ObjectNamePart::Identifier(ident)] = func.name.0.as_slice() else {
        return false;
    };
    fold_ident(&ident.value).is_ok_and(|folded| is_aggregate_function(&folded))
}

fn expr_contains_aggregate(expr: &Expr) -> bool {
    match expr {
        Expr::Function(func) => {
            if is_aggregate_call(func) {
                return true;
            }
            if function_args_any(&func.args, expr_contains_aggregate) {
                return true;
            }
            if func.filter.as_deref().is_some_and(expr_contains_aggregate) {
                return true;
            }
            if let Some(WindowType::WindowSpec(spec)) = &func.over {
                if spec.partition_by.iter().any(expr_contains_aggregate)
                    || spec
                        .order_by
                        .iter()
                        .any(|o| expr_contains_aggregate(&o.expr))
                {
                    return true;
                }
            }
            false
        }
        Expr::BinaryOp { left, right, .. } => {
            expr_contains_aggregate(left) || expr_contains_aggregate(right)
        }
        Expr::UnaryOp { expr, .. }
        | Expr::Nested(expr)
        | Expr::Cast { expr, .. }
        | Expr::IsNull(expr)
        | Expr::IsNotNull(expr)
        | Expr::IsTrue(expr)
        | Expr::IsFalse(expr)
        | Expr::IsNotTrue(expr)
        | Expr::IsNotFalse(expr)
        | Expr::Extract { expr, .. }
        | Expr::Ceil { expr, .. }
        | Expr::Floor { expr, .. } => expr_contains_aggregate(expr),
        Expr::In { expr, target, .. } => {
            expr_contains_aggregate(expr)
                || matches!(target, InTarget::List(items) if items.iter().any(expr_contains_aggregate))
        }
        Expr::Case {
            operand,
            conditions,
            else_result,
            ..
        } => {
            operand.as_deref().is_some_and(expr_contains_aggregate)
                || conditions.iter().any(|c| {
                    expr_contains_aggregate(&c.condition) || expr_contains_aggregate(&c.result)
                })
                || else_result.as_deref().is_some_and(expr_contains_aggregate)
        }
        Expr::Between {
            expr, low, high, ..
        } => {
            expr_contains_aggregate(expr)
                || expr_contains_aggregate(low)
                || expr_contains_aggregate(high)
        }
        Expr::Like { expr, pattern, .. } | Expr::ILike { expr, pattern, .. } => {
            expr_contains_aggregate(expr) || expr_contains_aggregate(pattern)
        }
        Expr::Trim {
            expr,
            trim_what,
            trim_characters,
            ..
        } => {
            expr_contains_aggregate(expr)
                || trim_what.as_deref().is_some_and(expr_contains_aggregate)
                || trim_characters
                    .as_ref()
                    .is_some_and(|v| v.iter().any(expr_contains_aggregate))
        }
        Expr::Substring {
            expr,
            substring_from,
            substring_for,
            ..
        } => {
            expr_contains_aggregate(expr)
                || substring_from
                    .as_deref()
                    .is_some_and(expr_contains_aggregate)
                || substring_for
                    .as_deref()
                    .is_some_and(expr_contains_aggregate)
        }
        Expr::Position { expr, r#in } => {
            expr_contains_aggregate(expr) || expr_contains_aggregate(r#in)
        }
        _ => false,
    }
}

fn function_args_any(args: &FunctionArguments, pred: fn(&Expr) -> bool) -> bool {
    let FunctionArguments::List(list) = args else {
        return false;
    };
    list.args.iter().any(|arg| match arg {
        FunctionArg::Unnamed(FunctionArgExpr::Expr(e))
        | FunctionArg::Named {
            arg: FunctionArgExpr::Expr(e),
            ..
        } => pred(e),
        _ => false,
    })
}

#[allow(clippy::too_many_lines)]
fn check_grouped_expr(expr: &Expr, grouped_exprs: &[&Expr]) -> Res<()> {
    if grouped_exprs
        .iter()
        .any(|group| expr_matches_group(expr, group))
    {
        return Ok(());
    }
    match expr {
        Expr::Function(func) => {
            if is_aggregate_call(func) {
                return Ok(());
            }
            if let FunctionArguments::List(list) = &func.args {
                for arg in &list.args {
                    if let FunctionArg::Unnamed(FunctionArgExpr::Expr(e))
                    | FunctionArg::Named {
                        arg: FunctionArgExpr::Expr(e),
                        ..
                    } = arg
                    {
                        check_grouped_expr(e, grouped_exprs)?;
                    }
                }
            }
            if let Some(filter) = &func.filter {
                check_grouped_expr(filter, grouped_exprs)?;
            }
            if let Some(WindowType::WindowSpec(spec)) = &func.over {
                for e in &spec.partition_by {
                    check_grouped_expr(e, grouped_exprs)?;
                }
                for o in &spec.order_by {
                    check_grouped_expr(&o.expr, grouped_exprs)?;
                }
            }
            Ok(())
        }
        Expr::Identifier(_) | Expr::CompoundIdentifier(_) => {
            Err(RefuseReasonCode::UnsupportedConstruct)
        }
        Expr::BinaryOp { left, right, .. } => {
            check_grouped_expr(left, grouped_exprs)?;
            check_grouped_expr(right, grouped_exprs)
        }
        Expr::UnaryOp { expr, .. }
        | Expr::Nested(expr)
        | Expr::Cast { expr, .. }
        | Expr::IsNull(expr)
        | Expr::IsNotNull(expr)
        | Expr::IsTrue(expr)
        | Expr::IsFalse(expr)
        | Expr::IsNotTrue(expr)
        | Expr::IsNotFalse(expr)
        | Expr::Extract { expr, .. }
        | Expr::Ceil { expr, .. }
        | Expr::Floor { expr, .. } => check_grouped_expr(expr, grouped_exprs),
        Expr::In { expr, target, .. } => {
            check_grouped_expr(expr, grouped_exprs)?;
            if let InTarget::List(items) = target {
                for e in items {
                    check_grouped_expr(e, grouped_exprs)?;
                }
            }
            Ok(())
        }
        Expr::Case {
            operand,
            conditions,
            else_result,
            ..
        } => {
            if let Some(op) = operand {
                check_grouped_expr(op, grouped_exprs)?;
            }
            for c in conditions {
                check_grouped_expr(&c.condition, grouped_exprs)?;
                check_grouped_expr(&c.result, grouped_exprs)?;
            }
            if let Some(el) = else_result {
                check_grouped_expr(el, grouped_exprs)?;
            }
            Ok(())
        }
        Expr::Between {
            expr, low, high, ..
        } => {
            check_grouped_expr(expr, grouped_exprs)?;
            check_grouped_expr(low, grouped_exprs)?;
            check_grouped_expr(high, grouped_exprs)
        }
        Expr::Like { expr, pattern, .. } | Expr::ILike { expr, pattern, .. } => {
            check_grouped_expr(expr, grouped_exprs)?;
            check_grouped_expr(pattern, grouped_exprs)
        }
        Expr::Trim {
            expr,
            trim_what,
            trim_characters,
            ..
        } => {
            check_grouped_expr(expr, grouped_exprs)?;
            if let Some(w) = trim_what {
                check_grouped_expr(w, grouped_exprs)?;
            }
            if let Some(chars) = trim_characters {
                for c in chars {
                    check_grouped_expr(c, grouped_exprs)?;
                }
            }
            Ok(())
        }
        Expr::Substring {
            expr,
            substring_from,
            substring_for,
            ..
        } => {
            check_grouped_expr(expr, grouped_exprs)?;
            if let Some(from) = substring_from {
                check_grouped_expr(from, grouped_exprs)?;
            }
            if let Some(for_expr) = substring_for {
                check_grouped_expr(for_expr, grouped_exprs)?;
            }
            Ok(())
        }
        Expr::Position { expr, r#in } => {
            check_grouped_expr(expr, grouped_exprs)?;
            check_grouped_expr(r#in, grouped_exprs)
        }
        _ => Ok(()),
    }
}

fn expr_matches_group(expr: &Expr, group: &Expr) -> bool {
    if expr == group {
        return true;
    }
    match (column_parts(expr), column_parts(group)) {
        (Some((q1, c1)), Some((q2, c2))) => {
            let Ok(c1f) = fold_ident(&c1.value) else {
                return false;
            };
            let Ok(c2f) = fold_ident(&c2.value) else {
                return false;
            };
            if c1f != c2f {
                return false;
            }
            match (q1, q2) {
                (Some(a), Some(b)) => fold_ident(&a.value)
                    .ok()
                    .zip(fold_ident(&b.value).ok())
                    .is_some_and(|(af, bf)| af == bf),
                _ => true,
            }
        }
        _ => false,
    }
}

fn column_parts(expr: &Expr) -> Option<(Option<&Ident>, &Ident)> {
    match expr {
        Expr::Identifier(ident) => Some((None, ident)),
        Expr::CompoundIdentifier(parts) => match parts.as_slice() {
            [col] => Some((None, col)),
            [qual, col] => Some((Some(qual), col)),
            _ => None,
        },
        _ => None,
    }
}
