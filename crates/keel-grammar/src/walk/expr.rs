//! Walks expressions, function calls, window specifications, and literals.

use sqlparser::ast::{
    BinaryOperator, CaseWhen, CastKind, Expr, ExtractSyntax, Function, FunctionArg,
    FunctionArgExpr, FunctionArgumentList, FunctionArguments, InTarget, Interval, ObjectName,
    ObjectNamePart, OrderByExpr, OrderByOptions, OrderBySort, TypedString, UnaryOperator, Value,
    ValueWithSpan, WindowFrame, WindowFrameBound, WindowFrameUnits, WindowSpec, WindowType,
};

use keel_core::identifier::fold_ident;
use keel_core::wire::RefuseReasonCode;

use super::types::{check_ceil_floor, check_data_type, check_datetime_field};
use super::{Res, Walker};
use crate::is_allowed_function;

impl Walker<'_> {
    /// Walks one expression. Columns resolve against the innermost scope.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn walk_expr(&mut self, expr: &Expr, depth: usize) -> Res<()> {
        self.visit(depth)?;
        match expr {
            Expr::Identifier(ident) => self.resolve_identifier(ident),
            Expr::CompoundIdentifier(parts) => self.resolve_compound(parts),
            Expr::IsNull(inner) | Expr::IsNotNull(inner) | Expr::Nested(inner) => {
                self.walk_expr(inner, depth + 1)
            }
            Expr::BinaryOp { left, op, right } => {
                check_binary_operator(op)?;
                self.walk_expr(left, depth + 1)?;
                self.walk_expr(right, depth + 1)
            }
            Expr::UnaryOp { op, expr: inner } => {
                check_unary_operator(*op)?;
                self.walk_expr(inner, depth + 1)
            }
            Expr::Between {
                expr: inner,
                negated: _,
                low,
                high,
            } => {
                self.walk_expr(inner, depth + 1)?;
                self.walk_expr(low, depth + 1)?;
                self.walk_expr(high, depth + 1)
            }
            Expr::In {
                expr: inner,
                target,
                negated: _,
                global,
            } => {
                if *global {
                    return Err(RefuseReasonCode::UnsupportedConstruct);
                }
                self.walk_expr(inner, depth + 1)?;
                match target {
                    InTarget::List(items) => {
                        for item in items {
                            self.walk_expr(item, depth + 1)?;
                        }
                        Ok(())
                    }
                    InTarget::Subquery(query) => self.walk_query(query, depth + 1).map(|_| ()),
                    InTarget::Unnest(_) | InTarget::Table { name: _, args: _ } => {
                        Err(RefuseReasonCode::UnsupportedConstruct)
                    }
                }
            }
            Expr::Like {
                negated: _,
                any,
                expr: inner,
                pattern,
                escape_char,
            }
            | Expr::ILike {
                negated: _,
                any,
                expr: inner,
                pattern,
                escape_char,
            } => {
                if *any {
                    return Err(RefuseReasonCode::UnsupportedConstruct);
                }
                self.walk_expr(inner, depth + 1)?;
                self.walk_expr(pattern, depth + 1)?;
                if let Some(escape) = escape_char {
                    self.walk_expr(escape, depth + 1)?;
                }
                Ok(())
            }
            Expr::Cast {
                kind,
                expr: inner,
                data_type,
                format,
            } => {
                match kind {
                    CastKind::Cast => {}
                    CastKind::TryCast | CastKind::DoubleColon | CastKind::SafeCast => {
                        return Err(RefuseReasonCode::UnsupportedConstruct);
                    }
                }
                if format.is_some() {
                    return Err(RefuseReasonCode::UnsupportedConstruct);
                }
                check_data_type(data_type)?;
                self.walk_expr(inner, depth + 1)
            }
            Expr::Case {
                case_token: _,
                end_token: _,
                operand,
                conditions,
                else_result,
            } => {
                if let Some(operand) = operand {
                    self.walk_expr(operand, depth + 1)?;
                }
                for case_when in conditions {
                    let CaseWhen { condition, result } = case_when;
                    self.walk_expr(condition, depth + 1)?;
                    self.walk_expr(result, depth + 1)?;
                }
                if let Some(else_result) = else_result {
                    self.walk_expr(else_result, depth + 1)?;
                }
                Ok(())
            }
            Expr::Exists {
                subquery,
                negated: _,
            } => self.walk_query(subquery, depth + 1).map(|_| ()),
            Expr::Subquery(query) => self.walk_query(query, depth + 1).map(|_| ()),
            Expr::Tuple(items) => {
                for item in items {
                    self.walk_expr(item, depth + 1)?;
                }
                Ok(())
            }
            Expr::Value(ValueWithSpan { value, span: _ }) => check_value(value),
            Expr::TypedString(typed) => Self::walk_typed_string(typed),
            Expr::Function(function) => self.walk_function(function, depth),
            Expr::Extract {
                field,
                syntax,
                expr: inner,
            } => {
                check_datetime_field(field)?;
                match syntax {
                    ExtractSyntax::From | ExtractSyntax::Comma => {}
                }
                self.walk_expr(inner, depth + 1)
            }
            Expr::Ceil { expr: inner, field } | Expr::Floor { expr: inner, field } => {
                check_ceil_floor(field)?;
                self.walk_expr(inner, depth + 1)
            }
            Expr::Substring {
                expr: inner,
                substring_from,
                substring_for,
                special: _,
                shorthand: _,
            } => {
                self.walk_expr(inner, depth + 1)?;
                if let Some(from) = substring_from {
                    self.walk_expr(from, depth + 1)?;
                }
                if let Some(length) = substring_for {
                    self.walk_expr(length, depth + 1)?;
                }
                Ok(())
            }
            Expr::Trim {
                trim_where: _,
                trim_what,
                expr: inner,
                trim_characters,
            } => {
                if trim_characters.is_some() {
                    return Err(RefuseReasonCode::UnsupportedConstruct);
                }
                if let Some(what) = trim_what {
                    self.walk_expr(what, depth + 1)?;
                }
                self.walk_expr(inner, depth + 1)
            }
            Expr::Interval(interval) => self.walk_interval(interval, depth),
            Expr::Wildcard(_) | Expr::QualifiedWildcard(_, _) => {
                Err(RefuseReasonCode::WildcardForbidden)
            }
            Expr::CompoundFieldAccess {
                root: _,
                access_chain: _,
            }
            | Expr::JsonAccess { value: _, path: _ }
            | Expr::IsFalse(_)
            | Expr::IsNotFalse(_)
            | Expr::IsTrue(_)
            | Expr::IsNotTrue(_)
            | Expr::IsUnknown(_)
            | Expr::IsNotUnknown(_)
            | Expr::IsDistinctFrom(_, _)
            | Expr::IsNotDistinctFrom(_, _)
            | Expr::IsJson {
                expr: _,
                kind: _,
                unique_keys: _,
                negated: _,
            }
            | Expr::IsNormalized {
                expr: _,
                form: _,
                negated: _,
            }
            | Expr::SimilarTo {
                negated: _,
                expr: _,
                pattern: _,
                escape_char: _,
            }
            | Expr::RLike {
                negated: _,
                expr: _,
                pattern: _,
                regexp: _,
            }
            | Expr::AnyOp {
                left: _,
                compare_op: _,
                right: _,
                is_some: _,
            }
            | Expr::AllOp {
                left: _,
                compare_op: _,
                right: _,
            }
            | Expr::Convert {
                is_try: _,
                expr: _,
                data_type: _,
                charset: _,
                target_before_value: _,
                styles: _,
            }
            | Expr::AtTimeZone {
                timestamp: _,
                time_zone: _,
            }
            | Expr::Position { expr: _, r#in: _ }
            | Expr::Overlay {
                expr: _,
                overlay_what: _,
                overlay_from: _,
                overlay_for: _,
            }
            | Expr::Collate {
                expr: _,
                collation: _,
            }
            | Expr::Prefixed {
                prefix: _,
                value: _,
            }
            | Expr::GroupingSets(_)
            | Expr::Cube(_)
            | Expr::Rollup(_)
            | Expr::Struct {
                values: _,
                fields: _,
            }
            | Expr::Named { expr: _, name: _ }
            | Expr::Dictionary(_)
            | Expr::Map(_)
            | Expr::Array(_)
            | Expr::MatchAgainst {
                columns: _,
                match_value: _,
                opt_search_modifier: _,
            }
            | Expr::OuterJoin(_)
            | Expr::Prior(_)
            | Expr::Lambda(_)
            | Expr::MemberOf(_) => Err(RefuseReasonCode::UnsupportedConstruct),
        }
    }

    fn walk_typed_string(typed: &TypedString) -> Res<()> {
        let TypedString {
            data_type,
            value,
            uses_odbc_syntax,
        } = typed;
        if *uses_odbc_syntax {
            return Err(RefuseReasonCode::UnsupportedConstruct);
        }
        check_data_type(data_type)?;
        let ValueWithSpan { value, span: _ } = value;
        match value {
            Value::SingleQuotedString(_) => Ok(()),
            Value::Number(_, _)
            | Value::DollarQuotedString(_)
            | Value::TripleSingleQuotedString(_)
            | Value::TripleDoubleQuotedString(_)
            | Value::EscapedStringLiteral(_)
            | Value::UnicodeStringLiteral(_)
            | Value::SingleQuotedByteStringLiteral(_)
            | Value::DoubleQuotedByteStringLiteral(_)
            | Value::TripleSingleQuotedByteStringLiteral(_)
            | Value::TripleDoubleQuotedByteStringLiteral(_)
            | Value::SingleQuotedRawStringLiteral(_)
            | Value::DoubleQuotedRawStringLiteral(_)
            | Value::TripleSingleQuotedRawStringLiteral(_)
            | Value::TripleDoubleQuotedRawStringLiteral(_)
            | Value::NationalStringLiteral(_)
            | Value::QuoteDelimitedStringLiteral(_)
            | Value::NationalQuoteDelimitedStringLiteral(_)
            | Value::HexStringLiteral(_)
            | Value::DoubleQuotedString(_)
            | Value::Boolean(_)
            | Value::Null
            | Value::Placeholder(_) => Err(RefuseReasonCode::UnsupportedConstruct),
        }
    }

    fn walk_interval(&mut self, interval: &Interval, depth: usize) -> Res<()> {
        let Interval {
            value,
            leading_field,
            leading_precision: _,
            last_field,
            fractional_seconds_precision: _,
        } = interval;
        if let Some(field) = leading_field {
            check_datetime_field(field)?;
        }
        if let Some(field) = last_field {
            check_datetime_field(field)?;
        }
        self.walk_expr(value, depth + 1)
    }

    /// Checks a function name, its arguments, and its window clause.
    fn walk_function(&mut self, function: &Function, depth: usize) -> Res<()> {
        let Function {
            name,
            uses_odbc_syntax,
            parameters,
            args,
            within_group,
            filter,
            null_treatment,
            over,
        } = function;
        let name = function_name(name)?;
        if !is_allowed_function(&name) {
            return Err(RefuseReasonCode::DisallowedFunction);
        }
        if *uses_odbc_syntax
            || !within_group.is_empty()
            || filter.is_some()
            || null_treatment.is_some()
        {
            return Err(RefuseReasonCode::UnsupportedConstruct);
        }
        match parameters {
            FunctionArguments::None => {}
            FunctionArguments::List(_) | FunctionArguments::Subquery(_) => {
                return Err(RefuseReasonCode::UnsupportedConstruct);
            }
        }
        match args {
            FunctionArguments::None => {}
            FunctionArguments::Subquery(_) => return Err(RefuseReasonCode::UnsupportedConstruct),
            FunctionArguments::List(list) => self.walk_argument_list(list, &name, depth)?,
        }
        if let Some(window) = over {
            self.walk_window_type(window, depth)?;
        }
        Ok(())
    }

    fn walk_argument_list(
        &mut self,
        list: &FunctionArgumentList,
        name: &str,
        depth: usize,
    ) -> Res<()> {
        let FunctionArgumentList {
            duplicate_treatment,
            args,
            clauses,
        } = list;
        if !clauses.is_empty() {
            return Err(RefuseReasonCode::UnsupportedConstruct);
        }
        for arg in args {
            self.visit(depth)?;
            match arg {
                FunctionArg::Unnamed(FunctionArgExpr::Expr(expr)) => {
                    self.walk_expr(expr, depth + 1)?;
                }
                FunctionArg::Unnamed(FunctionArgExpr::Wildcard) => {
                    // COUNT(*) is the only permitted wildcard argument.
                    if name != "count" || args.len() != 1 || duplicate_treatment.is_some() {
                        return Err(RefuseReasonCode::WildcardForbidden);
                    }
                }
                FunctionArg::Unnamed(
                    FunctionArgExpr::QualifiedWildcard(_) | FunctionArgExpr::WildcardWithOptions(_),
                ) => {
                    return Err(RefuseReasonCode::WildcardForbidden);
                }
                FunctionArg::Named {
                    name: _,
                    arg: _,
                    operator: _,
                }
                | FunctionArg::ExprNamed {
                    name: _,
                    arg: _,
                    operator: _,
                } => return Err(RefuseReasonCode::UnsupportedConstruct),
            }
        }
        Ok(())
    }

    fn walk_window_type(&mut self, window: &WindowType, depth: usize) -> Res<()> {
        let spec = match window {
            WindowType::WindowSpec(spec) => spec,
            WindowType::NamedWindow(_) => return Err(RefuseReasonCode::UnsupportedConstruct),
        };
        let WindowSpec {
            window_name,
            partition_by,
            order_by,
            window_frame,
        } = spec;
        if window_name.is_some() {
            return Err(RefuseReasonCode::UnsupportedConstruct);
        }
        for expr in partition_by {
            self.walk_expr(expr, depth + 1)?;
        }
        for item in order_by {
            self.walk_sort_key(item, depth + 1)?;
        }
        if let Some(frame) = window_frame {
            self.walk_window_frame(frame, depth + 1)?;
        }
        Ok(())
    }

    fn walk_window_frame(&mut self, frame: &WindowFrame, depth: usize) -> Res<()> {
        let WindowFrame {
            units,
            start_bound,
            end_bound,
        } = frame;
        match units {
            WindowFrameUnits::Rows | WindowFrameUnits::Range | WindowFrameUnits::Groups => {}
        }
        self.walk_frame_bound(start_bound, depth)?;
        match end_bound {
            Some(bound) => self.walk_frame_bound(bound, depth),
            None => Ok(()),
        }
    }

    fn walk_frame_bound(&mut self, bound: &WindowFrameBound, depth: usize) -> Res<()> {
        match bound {
            WindowFrameBound::CurrentRow => Ok(()),
            WindowFrameBound::Preceding(offset) | WindowFrameBound::Following(offset) => {
                match offset {
                    Some(offset) => self.walk_expr(offset, depth + 1),
                    None => Ok(()),
                }
            }
        }
    }

    /// Checks one sort key inside a window `ORDER BY`.
    fn walk_sort_key(&mut self, item: &OrderByExpr, depth: usize) -> Res<()> {
        let OrderByExpr {
            expr,
            options,
            with_fill,
        } = item;
        if with_fill.is_some() {
            return Err(RefuseReasonCode::UnsupportedConstruct);
        }
        check_sort_options(options)?;
        self.walk_expr(expr, depth + 1)
    }
}

/// Returns the folded name of a single-part function call.
///
/// A schema-qualified call is refused as `disallowed_function`.
fn function_name(name: &ObjectName) -> Res<String> {
    let ObjectName(parts) = name;
    let [part] = parts.as_slice() else {
        return Err(RefuseReasonCode::DisallowedFunction);
    };
    match part {
        ObjectNamePart::Identifier(ident) => {
            fold_ident(&ident.value).map_err(|_| RefuseReasonCode::DisallowedFunction)
        }
        ObjectNamePart::Function(_) => Err(RefuseReasonCode::UnsupportedConstruct),
    }
}

fn check_sort_options(options: &OrderByOptions) -> Res<()> {
    let OrderByOptions {
        sort,
        nulls_first: _,
    } = options;
    match sort {
        None | Some(OrderBySort::Asc | OrderBySort::Desc) => Ok(()),
        Some(OrderBySort::Using(_)) => Err(RefuseReasonCode::UnsupportedConstruct),
    }
}

fn check_binary_operator(op: &BinaryOperator) -> Res<()> {
    match op {
        BinaryOperator::Plus
        | BinaryOperator::Minus
        | BinaryOperator::Multiply
        | BinaryOperator::Divide
        | BinaryOperator::Modulo
        | BinaryOperator::Gt
        | BinaryOperator::Lt
        | BinaryOperator::GtEq
        | BinaryOperator::LtEq
        | BinaryOperator::Eq
        | BinaryOperator::NotEq
        | BinaryOperator::And
        | BinaryOperator::Or => Ok(()),
        BinaryOperator::StringConcat
        | BinaryOperator::Spaceship
        | BinaryOperator::Xor
        | BinaryOperator::BitwiseOr
        | BinaryOperator::BitwiseAnd
        | BinaryOperator::BitwiseXor
        | BinaryOperator::DuckIntegerDivide
        | BinaryOperator::MyIntegerDivide
        | BinaryOperator::Match
        | BinaryOperator::Regexp
        | BinaryOperator::Glob
        | BinaryOperator::Custom(_)
        | BinaryOperator::PGBitwiseXor
        | BinaryOperator::PGBitwiseShiftLeft
        | BinaryOperator::PGBitwiseShiftRight
        | BinaryOperator::PGExp
        | BinaryOperator::PGOverlap
        | BinaryOperator::PGRegexMatch
        | BinaryOperator::PGRegexIMatch
        | BinaryOperator::PGRegexNotMatch
        | BinaryOperator::PGRegexNotIMatch
        | BinaryOperator::PGLikeMatch
        | BinaryOperator::PGILikeMatch
        | BinaryOperator::PGNotLikeMatch
        | BinaryOperator::PGNotILikeMatch
        | BinaryOperator::PGStartsWith
        | BinaryOperator::Arrow
        | BinaryOperator::LongArrow
        | BinaryOperator::HashArrow
        | BinaryOperator::HashLongArrow
        | BinaryOperator::AtAt
        | BinaryOperator::AtArrow
        | BinaryOperator::ArrowAt
        | BinaryOperator::HashMinus
        | BinaryOperator::AtQuestion
        | BinaryOperator::Question
        | BinaryOperator::QuestionAnd
        | BinaryOperator::QuestionPipe
        | BinaryOperator::PGCustomBinaryOperator(_)
        | BinaryOperator::Overlaps
        | BinaryOperator::DoubleHash
        | BinaryOperator::LtDashGt
        | BinaryOperator::AndLt
        | BinaryOperator::AndGt
        | BinaryOperator::LtLtPipe
        | BinaryOperator::PipeGtGt
        | BinaryOperator::AndLtPipe
        | BinaryOperator::PipeAndGt
        | BinaryOperator::LtCaret
        | BinaryOperator::GtCaret
        | BinaryOperator::QuestionHash
        | BinaryOperator::QuestionDash
        | BinaryOperator::QuestionDashPipe
        | BinaryOperator::QuestionDoublePipe
        | BinaryOperator::At
        | BinaryOperator::TildeEq
        | BinaryOperator::Assignment
        | BinaryOperator::Is
        | BinaryOperator::IsNot => Err(RefuseReasonCode::UnsupportedConstruct),
    }
}

fn check_unary_operator(op: UnaryOperator) -> Res<()> {
    match op {
        UnaryOperator::Not | UnaryOperator::Plus | UnaryOperator::Minus => Ok(()),
        UnaryOperator::AtDashAt
        | UnaryOperator::BangNot
        | UnaryOperator::BitwiseNot
        | UnaryOperator::DoubleAt
        | UnaryOperator::Hash
        | UnaryOperator::PGAbs
        | UnaryOperator::PGCubeRoot
        | UnaryOperator::PGPostfixFactorial
        | UnaryOperator::PGPrefixFactorial
        | UnaryOperator::PGSquareRoot
        | UnaryOperator::QuestionDash
        | UnaryOperator::QuestionPipe => Err(RefuseReasonCode::UnsupportedConstruct),
    }
}

/// Accepts the literal kinds that candidate SQL may contain.
fn check_value(value: &Value) -> Res<()> {
    match value {
        Value::Number(_, _) | Value::SingleQuotedString(_) | Value::Boolean(_) | Value::Null => {
            Ok(())
        }
        Value::DollarQuotedString(_)
        | Value::TripleSingleQuotedString(_)
        | Value::TripleDoubleQuotedString(_)
        | Value::EscapedStringLiteral(_)
        | Value::UnicodeStringLiteral(_)
        | Value::SingleQuotedByteStringLiteral(_)
        | Value::DoubleQuotedByteStringLiteral(_)
        | Value::TripleSingleQuotedByteStringLiteral(_)
        | Value::TripleDoubleQuotedByteStringLiteral(_)
        | Value::SingleQuotedRawStringLiteral(_)
        | Value::DoubleQuotedRawStringLiteral(_)
        | Value::TripleSingleQuotedRawStringLiteral(_)
        | Value::TripleDoubleQuotedRawStringLiteral(_)
        | Value::NationalStringLiteral(_)
        | Value::QuoteDelimitedStringLiteral(_)
        | Value::NationalQuoteDelimitedStringLiteral(_)
        | Value::HexStringLiteral(_)
        | Value::DoubleQuotedString(_)
        | Value::Placeholder(_) => Err(RefuseReasonCode::UnsupportedConstruct),
    }
}
