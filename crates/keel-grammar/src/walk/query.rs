//! Walks queries, set operations, `SELECT` bodies, `FROM` clauses, and joins.

use sqlparser::ast::{
    Cte, Distinct, Expr, GroupByExpr, Join, JoinConstraint, JoinOperator, LimitClause, ObjectName,
    ObjectNamePart, Offset, OffsetRows, OrderBy, OrderByExpr, OrderByKind, OrderByOptions,
    OrderBySort, Query, Select, SelectFlavor, SelectItem, SetExpr, SetOperator, SetQuantifier,
    TableAlias, TableFactor, TableWithJoins, Value, ValueWithSpan, With,
};

use keel_core::identifier::{fold_ident, TableKey};
use keel_core::wire::RefuseReasonCode;

use super::{fold_name, CteDef, Res, Walker};
use crate::scope::Source;

/// Output names of a query. `None` marks an unnamed expression.
pub(crate) type Names = Vec<Option<String>>;

impl Walker<'_> {
    pub(crate) fn walk_query(&mut self, query: &Query, depth: usize) -> Res<Names> {
        self.visit(depth)?;
        let Query {
            with,
            body,
            order_by,
            limit_clause,
            fetch,
            locks,
            for_clause,
            settings,
            format_clause,
            pipe_operators,
        } = query;
        if fetch.is_some()
            || !locks.is_empty()
            || for_clause.is_some()
            || settings.is_some()
            || format_clause.is_some()
            || !pipe_operators.is_empty()
        {
            return Err(RefuseReasonCode::UnsupportedConstruct);
        }

        let ctes_before = self.ctes_len();
        if let Some(with) = with {
            self.walk_with(with, depth + 1)?;
        }
        let names = self.walk_set_expr(body, depth, order_by.as_ref())?;
        if let Some(limit) = limit_clause {
            self.walk_limit(limit, depth + 1)?;
        }
        self.truncate_ctes(ctes_before);
        Ok(names)
    }

    fn walk_with(&mut self, with: &With, depth: usize) -> Res<()> {
        let With {
            with_token: _,
            recursive,
            cte_tables,
        } = with;
        if *recursive {
            return Err(RefuseReasonCode::RecursiveCteForbidden);
        }
        let first = self.ctes_len();
        for cte in cte_tables {
            self.visit(depth)?;
            let Cte {
                alias,
                query,
                from,
                materialized,
                closing_paren_token: _,
            } = cte;
            if from.is_some() || materialized.is_some() {
                return Err(RefuseReasonCode::UnsupportedConstruct);
            }
            let name = table_alias_name(alias)?;
            if self.cte_defined_since(first, &name) {
                return Err(RefuseReasonCode::UnsupportedConstruct);
            }
            let names = self.walk_query(query, depth + 1)?;
            self.push_cte(CteDef {
                name,
                columns: names,
            });
        }
        Ok(())
    }

    fn walk_set_expr(
        &mut self,
        body: &SetExpr,
        depth: usize,
        order_by: Option<&OrderBy>,
    ) -> Res<Names> {
        self.visit(depth)?;
        match body {
            SetExpr::Select(select) => self.walk_select(select, depth, order_by),
            SetExpr::Query(query) => {
                let names = self.walk_query(query, depth + 1)?;
                self.walk_ordinal_order_by(order_by, names.len())?;
                Ok(names)
            }
            SetExpr::SetOperation {
                left,
                op,
                set_quantifier,
                right,
            } => {
                match op {
                    SetOperator::Union | SetOperator::Except | SetOperator::Intersect => {}
                    SetOperator::Minus => return Err(RefuseReasonCode::UnsupportedConstruct),
                }
                match set_quantifier {
                    SetQuantifier::All | SetQuantifier::Distinct | SetQuantifier::None => {}
                    SetQuantifier::ByName
                    | SetQuantifier::AllByName
                    | SetQuantifier::DistinctByName => {
                        return Err(RefuseReasonCode::UnsupportedConstruct);
                    }
                }
                let names = self.walk_set_expr(left, depth + 1, None)?;
                let right_names = self.walk_set_expr(right, depth + 1, None)?;
                if names.len() != right_names.len() {
                    return Err(RefuseReasonCode::UnsupportedConstruct);
                }
                self.walk_ordinal_order_by(order_by, names.len())?;
                Ok(names)
            }
            SetExpr::Values(_) | SetExpr::Table(_) => Err(RefuseReasonCode::UnsupportedConstruct),
            SetExpr::Insert(_) | SetExpr::Update(_) | SetExpr::Delete(_) | SetExpr::Merge(_) => {
                Err(RefuseReasonCode::NonQueryStatement)
            }
        }
    }

    /// Walks one `SELECT`. The query-level `ORDER BY` runs in this scope.
    #[allow(clippy::too_many_lines)]
    fn walk_select(
        &mut self,
        select: &Select,
        depth: usize,
        order_by: Option<&OrderBy>,
    ) -> Res<Names> {
        self.visit(depth)?;
        let Select {
            select_token: _,
            optimizer_hints,
            distinct,
            select_modifiers,
            top,
            top_before_distinct: _,
            projection,
            exclude,
            into,
            from,
            lateral_views,
            prewhere,
            selection,
            connect_by,
            group_by,
            cluster_by,
            distribute_by,
            sort_by,
            having,
            named_window,
            qualify,
            window_before_qualify: _,
            value_table_mode,
            flavor,
        } = select;

        let plain = optimizer_hints.is_empty()
            && select_modifiers.is_none()
            && top.is_none()
            && exclude.is_none()
            && into.is_none()
            && lateral_views.is_empty()
            && prewhere.is_none()
            && connect_by.is_empty()
            && cluster_by.is_empty()
            && distribute_by.is_empty()
            && sort_by.is_empty()
            && named_window.is_empty()
            && qualify.is_none()
            && value_table_mode.is_none();
        if !plain {
            return Err(RefuseReasonCode::UnsupportedConstruct);
        }
        match flavor {
            SelectFlavor::Standard => {}
            SelectFlavor::FromFirst | SelectFlavor::FromFirstNoSelect => {
                return Err(RefuseReasonCode::UnsupportedConstruct);
            }
        }
        match distinct {
            None | Some(Distinct::All | Distinct::Distinct) => {}
            Some(Distinct::On(_)) => return Err(RefuseReasonCode::UnsupportedConstruct),
        }

        self.push_scope();
        match from.as_slice() {
            [] => {}
            [only] => self.walk_table_with_joins(only, depth)?,
            [_, _, ..] => return Err(RefuseReasonCode::UnsupportedConstruct),
        }

        let width = projection.len();
        let mut names = Vec::with_capacity(width);
        for item in projection {
            names.push(self.walk_select_item(item, depth)?);
        }
        if let Some(selection) = selection {
            self.walk_expr(selection, depth + 1)?;
        }
        if let Some(having) = having {
            self.walk_expr(having, depth + 1)?;
        }
        let group_by_exprs = match group_by {
            GroupByExpr::All(_) => return Err(RefuseReasonCode::UnsupportedConstruct),
            GroupByExpr::Expressions(exprs, modifiers) => {
                if !modifiers.is_empty() {
                    return Err(RefuseReasonCode::UnsupportedConstruct);
                }
                for expr in exprs {
                    self.walk_ordinal_or_expr(expr, width, depth)?;
                }
                exprs.as_slice()
            }
        };
        super::grouping::validate_grouping(projection, group_by_exprs, having.as_ref(), order_by)?;
        if let Some(order_by) = order_by {
            self.walk_order_by_items(order_by, width, depth)?;
        }
        self.pop_scope();
        Ok(names)
    }

    fn walk_select_item(&mut self, item: &SelectItem, depth: usize) -> Res<Option<String>> {
        self.visit(depth)?;
        match item {
            SelectItem::UnnamedExpr(expr) => {
                self.walk_expr(expr, depth + 1)?;
                Ok(output_name(expr))
            }
            SelectItem::ExprWithAlias { expr, alias } => {
                self.walk_expr(expr, depth + 1)?;
                Ok(Some(fold_name(
                    alias,
                    RefuseReasonCode::UnsupportedConstruct,
                )?))
            }
            SelectItem::ExprWithAliases {
                expr: _,
                aliases: _,
            } => Err(RefuseReasonCode::UnsupportedConstruct),
            SelectItem::QualifiedWildcard(_, _) | SelectItem::Wildcard(_) => {
                Err(RefuseReasonCode::WildcardForbidden)
            }
        }
    }

    /// Walks the `ORDER BY` of a `SELECT`. Its keys may name scope columns.
    fn walk_order_by_items(&mut self, order_by: &OrderBy, width: usize, depth: usize) -> Res<()> {
        self.walk_order_by(order_by, width, Some(depth))
    }

    /// Walks an `ORDER BY` on a set operation or a parenthesized query.
    ///
    /// Only positive ordinals are accepted, because no scope is visible.
    fn walk_ordinal_order_by(&mut self, order_by: Option<&OrderBy>, width: usize) -> Res<()> {
        match order_by {
            None => Ok(()),
            Some(order_by) => self.walk_order_by(order_by, width, None),
        }
    }

    /// Checks the keys of one `ORDER BY`. `depth` is `None` for ordinal-only.
    fn walk_order_by(&mut self, order_by: &OrderBy, width: usize, depth: Option<usize>) -> Res<()> {
        let OrderBy { kind, interpolate } = order_by;
        if interpolate.is_some() {
            return Err(RefuseReasonCode::UnsupportedConstruct);
        }
        let items = match kind {
            OrderByKind::All(_) => return Err(RefuseReasonCode::UnsupportedConstruct),
            OrderByKind::Expressions(items) => items,
        };
        for item in items {
            let OrderByExpr {
                expr,
                options,
                with_fill,
            } = item;
            if with_fill.is_some() {
                return Err(RefuseReasonCode::UnsupportedConstruct);
            }
            check_order_options(options)?;
            if let Some(depth) = depth {
                self.walk_ordinal_or_expr(expr, width, depth)?;
            } else {
                self.visit(0)?;
                check_ordinal(expr, width)?;
            }
        }
        Ok(())
    }

    /// Accepts a positive ordinal in range, or walks the expression.
    ///
    /// An ordinal is a node of its own. An expression counts in `walk_expr`.
    fn walk_ordinal_or_expr(&mut self, expr: &Expr, width: usize, depth: usize) -> Res<()> {
        if let Expr::Value(ValueWithSpan {
            value: Value::Number(text, _),
            span: _,
        }) = expr
        {
            self.visit(depth)?;
            return ordinal_in_range(text, width);
        }
        self.walk_expr(expr, depth + 1)
    }

    fn walk_limit(&mut self, limit: &LimitClause, depth: usize) -> Res<()> {
        self.visit(depth)?;
        match limit {
            LimitClause::LimitOffset {
                limit,
                offset,
                limit_by,
            } => {
                if !limit_by.is_empty() {
                    return Err(RefuseReasonCode::UnsupportedConstruct);
                }
                if let Some(limit) = limit {
                    self.walk_expr(limit, depth + 1)?;
                }
                if let Some(offset) = offset {
                    let Offset { value, rows } = offset;
                    match rows {
                        OffsetRows::None => {}
                        OffsetRows::Row | OffsetRows::Rows => {
                            return Err(RefuseReasonCode::UnsupportedConstruct);
                        }
                    }
                    self.walk_expr(value, depth + 1)?;
                }
                Ok(())
            }
            LimitClause::OffsetCommaLimit {
                offset: _,
                limit: _,
            } => Err(RefuseReasonCode::UnsupportedConstruct),
        }
    }

    fn walk_table_with_joins(&mut self, twj: &TableWithJoins, depth: usize) -> Res<()> {
        self.visit(depth)?;
        let TableWithJoins { relation, joins } = twj;
        let source = self.walk_table_factor(relation, depth)?;
        self.current_scope_mut()?.sources.push(source);
        for join in joins {
            self.walk_join(join, depth)?;
        }
        Ok(())
    }

    fn walk_join(&mut self, join: &Join, depth: usize) -> Res<()> {
        self.visit(depth)?;
        let Join {
            relation,
            global,
            join_operator,
        } = join;
        if *global {
            return Err(RefuseReasonCode::UnsupportedConstruct);
        }
        self.count_join()?;
        let source = self.walk_table_factor(relation, depth)?;
        let constraint = match join_operator {
            JoinOperator::Join(constraint)
            | JoinOperator::Inner(constraint)
            | JoinOperator::Left(constraint)
            | JoinOperator::LeftOuter(constraint)
            | JoinOperator::Right(constraint)
            | JoinOperator::RightOuter(constraint)
            | JoinOperator::FullOuter(constraint) => constraint,
            JoinOperator::CrossJoin(_)
            | JoinOperator::Semi(_)
            | JoinOperator::LeftSemi(_)
            | JoinOperator::RightSemi(_)
            | JoinOperator::Anti(_)
            | JoinOperator::LeftAnti(_)
            | JoinOperator::RightAnti(_)
            | JoinOperator::CrossApply
            | JoinOperator::OuterApply
            | JoinOperator::AsOf {
                match_condition: _,
                constraint: _,
            }
            | JoinOperator::StraightJoin(_)
            | JoinOperator::ArrayJoin
            | JoinOperator::LeftArrayJoin
            | JoinOperator::InnerArrayJoin => {
                return Err(RefuseReasonCode::UnsupportedConstruct);
            }
        };
        match constraint {
            JoinConstraint::On(expr) => {
                self.current_scope_mut()?.sources.push(source);
                self.walk_expr(expr, depth + 1)
            }
            JoinConstraint::Using(names) => self.walk_using(names, source, depth),
            JoinConstraint::Natural => Err(RefuseReasonCode::NaturalJoinForbidden),
            JoinConstraint::UsingAlias(_, _) | JoinConstraint::None => {
                Err(RefuseReasonCode::UnsupportedConstruct)
            }
        }
    }

    /// Checks `USING` columns on both inputs, then adds the right input.
    ///
    /// Each `USING` name is one node. Every base column that the join reads
    /// is recorded, on the right input and on each left input that holds it.
    fn walk_using(&mut self, names: &[ObjectName], source: Source, depth: usize) -> Res<()> {
        let mut columns = Vec::with_capacity(names.len());
        for name in names {
            self.visit(depth)?;
            columns.push(single_identifier(name)?);
        }
        let scope = self.current_scope_mut()?;
        let mut touched: Vec<(TableKey, String)> = Vec::new();
        for column in columns {
            let left: usize = scope
                .sources
                .iter()
                .map(|left| left.occurrences(&column))
                .sum();
            let merged = scope.using.get(&column).copied().unwrap_or(0);
            match left {
                0 => return Err(RefuseReasonCode::UnresolvedColumn),
                n if n != merged + 1 => return Err(RefuseReasonCode::AmbiguousColumn),
                _ => {}
            }
            match source.occurrences(&column) {
                0 => return Err(RefuseReasonCode::UnresolvedColumn),
                1 => {}
                _ => return Err(RefuseReasonCode::AmbiguousColumn),
            }
            for left in &scope.sources {
                if let Some(base) = &left.base {
                    if left.occurrences(&column) > 0 {
                        touched.push((base.clone(), column.clone()));
                    }
                }
            }
            if let Some(base) = &source.base {
                touched.push((base.clone(), column.clone()));
            }
            *scope.using.entry(column).or_insert(0) += 1;
        }
        scope.sources.push(source);
        for (table, column) in touched {
            self.record_column(table, column);
        }
        Ok(())
    }

    /// Builds the `Source` for one relation in a `FROM` clause.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn walk_table_factor(&mut self, factor: &TableFactor, depth: usize) -> Res<Source> {
        self.visit(depth)?;
        match factor {
            TableFactor::Table {
                name,
                alias,
                args,
                with_hints,
                version,
                with_ordinality,
                partitions,
                json_path,
                sample,
                index_directives,
                inheritance,
            } => {
                if args.is_some()
                    || !with_hints.is_empty()
                    || version.is_some()
                    || *with_ordinality
                    || !partitions.is_empty()
                    || json_path.is_some()
                    || sample.is_some()
                    || !index_directives.is_empty()
                    || inheritance.is_some()
                {
                    return Err(RefuseReasonCode::UnsupportedConstruct);
                }
                let alias = optional_alias(alias.as_ref())?;
                let explicit_alias = alias.is_some();
                let parts = table_name_parts(name)?;
                if let [only] = parts.as_slice() {
                    let cte = self
                        .find_cte(only)
                        .ok_or(RefuseReasonCode::UnauthorizedTable)?;
                    let columns = cte.columns.iter().flatten().cloned().collect();
                    return Ok(Source {
                        alias: alias.or_else(|| Some(only.clone())),
                        explicit_alias,
                        base: None,
                        columns,
                    });
                }
                if is_system_catalog(&parts) {
                    return Err(RefuseReasonCode::UnauthorizedTable);
                }
                let columns = self
                    .schema()
                    .columns(&parts)
                    .ok_or(RefuseReasonCode::UnauthorizedTable)?
                    .iter()
                    .map(|column| column.name.clone())
                    .collect();
                self.record_table(&parts);
                Ok(Source {
                    alias,
                    explicit_alias,
                    base: Some(parts),
                    columns,
                })
            }
            TableFactor::Derived {
                lateral,
                subquery,
                alias,
                sample,
            } => {
                if *lateral || sample.is_some() {
                    return Err(RefuseReasonCode::UnsupportedConstruct);
                }
                let alias = optional_alias(alias.as_ref())?;
                let explicit_alias = alias.is_some();
                // A derived table cannot see the enclosing FROM clause.
                let outer = self.take_scopes();
                let names = self.walk_query(subquery, depth + 1)?;
                self.restore_scopes(outer);
                Ok(Source {
                    alias,
                    explicit_alias,
                    base: None,
                    columns: names.into_iter().flatten().collect(),
                })
            }
            TableFactor::TableFunction { expr: _, alias: _ }
            | TableFactor::Function {
                lateral: _,
                name: _,
                args: _,
                with_ordinality: _,
                alias: _,
            }
            | TableFactor::UNNEST {
                alias: _,
                array_exprs: _,
                with_offset: _,
                with_offset_alias: _,
                with_ordinality: _,
            }
            | TableFactor::JsonTable {
                json_expr: _,
                json_path: _,
                columns: _,
                alias: _,
            }
            | TableFactor::OpenJsonTable {
                json_expr: _,
                json_path: _,
                columns: _,
                alias: _,
            }
            | TableFactor::NestedJoin {
                table_with_joins: _,
                alias: _,
            }
            | TableFactor::Pivot {
                table: _,
                aggregate_functions: _,
                value_column: _,
                value_source: _,
                default_on_null: _,
                alias: _,
            }
            | TableFactor::Unpivot {
                table: _,
                value: _,
                name: _,
                columns: _,
                null_inclusion: _,
                alias: _,
            }
            | TableFactor::UnpivotExpr {
                expression: _,
                value_alias: _,
                attribute_alias: _,
            }
            | TableFactor::MatchRecognize {
                table: _,
                partition_by: _,
                order_by: _,
                measures: _,
                rows_per_match: _,
                after_match_skip: _,
                pattern: _,
                symbols: _,
                alias: _,
            }
            | TableFactor::XmlTable {
                namespaces: _,
                row_expression: _,
                passing: _,
                columns: _,
                alias: _,
            }
            | TableFactor::SemanticView {
                name: _,
                dimensions: _,
                metrics: _,
                facts: _,
                where_clause: _,
                alias: _,
            } => Err(RefuseReasonCode::UnsupportedConstruct),
        }
    }
}

/// Returns the output name of a projected expression, if it has one.
#[allow(clippy::too_many_lines)]
fn output_name(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Identifier(ident) => fold_ident(&ident.value).ok(),
        Expr::CompoundIdentifier(parts) => {
            parts.last().and_then(|part| fold_ident(&part.value).ok())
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
        | Expr::IsNull(_)
        | Expr::IsNotNull(_)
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
        | Expr::In {
            expr: _,
            target: _,
            negated: _,
            global: _,
        }
        | Expr::Between {
            expr: _,
            negated: _,
            low: _,
            high: _,
        }
        | Expr::BinaryOp {
            left: _,
            op: _,
            right: _,
        }
        | Expr::Like {
            negated: _,
            any: _,
            expr: _,
            pattern: _,
            escape_char: _,
        }
        | Expr::ILike {
            negated: _,
            any: _,
            expr: _,
            pattern: _,
            escape_char: _,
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
        | Expr::UnaryOp { op: _, expr: _ }
        | Expr::Convert {
            is_try: _,
            expr: _,
            data_type: _,
            charset: _,
            target_before_value: _,
            styles: _,
        }
        | Expr::Cast {
            kind: _,
            expr: _,
            data_type: _,
            format: _,
        }
        | Expr::AtTimeZone {
            timestamp: _,
            time_zone: _,
        }
        | Expr::Extract {
            field: _,
            syntax: _,
            expr: _,
        }
        | Expr::Ceil { expr: _, field: _ }
        | Expr::Floor { expr: _, field: _ }
        | Expr::Position { expr: _, r#in: _ }
        | Expr::Substring {
            expr: _,
            substring_from: _,
            substring_for: _,
            special: _,
            shorthand: _,
        }
        | Expr::Trim {
            trim_where: _,
            trim_what: _,
            expr: _,
            trim_characters: _,
        }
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
        | Expr::Nested(_)
        | Expr::Value(_)
        | Expr::Prefixed {
            prefix: _,
            value: _,
        }
        | Expr::TypedString(_)
        | Expr::Function(_)
        | Expr::Case {
            case_token: _,
            end_token: _,
            operand: _,
            conditions: _,
            else_result: _,
        }
        | Expr::Exists {
            subquery: _,
            negated: _,
        }
        | Expr::Subquery(_)
        | Expr::GroupingSets(_)
        | Expr::Cube(_)
        | Expr::Rollup(_)
        | Expr::Tuple(_)
        | Expr::Struct {
            values: _,
            fields: _,
        }
        | Expr::Named { expr: _, name: _ }
        | Expr::Dictionary(_)
        | Expr::Map(_)
        | Expr::Array(_)
        | Expr::Interval(_)
        | Expr::MatchAgainst {
            columns: _,
            match_value: _,
            opt_search_modifier: _,
        }
        | Expr::Wildcard(_)
        | Expr::QualifiedWildcard(_, _)
        | Expr::OuterJoin(_)
        | Expr::Prior(_)
        | Expr::Lambda(_)
        | Expr::MemberOf(_) => None,
    }
}

fn check_order_options(options: &OrderByOptions) -> Res<()> {
    let OrderByOptions {
        sort,
        nulls_first: _,
    } = options;
    match sort {
        None | Some(OrderBySort::Asc | OrderBySort::Desc) => Ok(()),
        Some(OrderBySort::Using(_)) => Err(RefuseReasonCode::UnsupportedConstruct),
    }
}

fn check_ordinal(expr: &Expr, width: usize) -> Res<()> {
    if let Expr::Value(ValueWithSpan {
        value: Value::Number(text, _),
        span: _,
    }) = expr
    {
        return ordinal_in_range(text, width);
    }
    Err(RefuseReasonCode::UnresolvedColumn)
}

fn ordinal_in_range(text: &str, width: usize) -> Res<()> {
    let ordinal: usize = text
        .parse()
        .map_err(|_| RefuseReasonCode::UnsupportedConstruct)?;
    if (1..=width).contains(&ordinal) {
        Ok(())
    } else {
        Err(RefuseReasonCode::UnresolvedColumn)
    }
}

fn optional_alias(alias: Option<&TableAlias>) -> Res<Option<String>> {
    match alias {
        None => Ok(None),
        Some(alias) => table_alias_name(alias).map(Some),
    }
}

/// `DuckDB` reserved keywords that `sqlparser` may accept as an unquoted table
/// alias even though `DuckDB` rejects them without quotes.
const RESERVED_UNQUOTED_TABLE_ALIASES: &[&str] = &[
    "all",
    "alter",
    "and",
    "as",
    "asc",
    "attach",
    "between",
    "by",
    "call",
    "case",
    "cast",
    "copy",
    "create",
    "delete",
    "desc",
    "distinct",
    "drop",
    "else",
    "end",
    "except",
    "exists",
    "explain",
    "false",
    "from",
    "grant",
    "group",
    "having",
    "ilike",
    "in",
    "insert",
    "intersect",
    "into",
    "is",
    "join",
    "lateral",
    "like",
    "limit",
    "not",
    "null",
    "offset",
    "on",
    "or",
    "order",
    "over",
    "partition",
    "pragma",
    "qualify",
    "returning",
    "select",
    "set",
    "table",
    "then",
    "to",
    "trailing",
    "true",
    "union",
    "update",
    "using",
    "values",
    "when",
    "where",
    "window",
    "with",
];

/// Returns the folded name of a table alias. Column lists and unquoted
/// reserved keywords are refused.
fn table_alias_name(alias: &TableAlias) -> Res<String> {
    let TableAlias {
        explicit: _,
        name,
        columns,
        at,
    } = alias;
    if !columns.is_empty() || at.is_some() {
        return Err(RefuseReasonCode::UnsupportedConstruct);
    }
    let folded = fold_name(name, RefuseReasonCode::UnsupportedConstruct)?;
    if name.quote_style.is_none()
        && RESERVED_UNQUOTED_TABLE_ALIASES
            .binary_search(&folded.as_str())
            .is_ok()
    {
        return Err(RefuseReasonCode::UnsupportedConstruct);
    }
    Ok(folded)
}

/// Folds every part of a table name. Functions and string literals fail.
fn table_name_parts(name: &ObjectName) -> Res<TableKey> {
    let ObjectName(parts) = name;
    parts
        .iter()
        .map(|part| match part {
            ObjectNamePart::Identifier(ident) => {
                if ident.quote_style == Some('\'') {
                    return Err(RefuseReasonCode::UnsupportedConstruct);
                }
                fold_ident(&ident.value).map_err(|_| RefuseReasonCode::UnauthorizedTable)
            }
            ObjectNamePart::Function(_) => Err(RefuseReasonCode::UnsupportedConstruct),
        })
        .collect()
}

fn single_identifier(name: &ObjectName) -> Res<String> {
    let ObjectName(parts) = name;
    let [part] = parts.as_slice() else {
        return Err(RefuseReasonCode::UnsupportedConstruct);
    };
    match part {
        ObjectNamePart::Identifier(ident) => {
            fold_ident(&ident.value).map_err(|_| RefuseReasonCode::UnresolvedColumn)
        }
        ObjectNamePart::Function(_) => Err(RefuseReasonCode::UnsupportedConstruct),
    }
}

/// Returns true for catalogs that hold metadata rather than warehouse data.
fn is_system_catalog(parts: &[String]) -> bool {
    parts.first().is_some_and(|first| {
        first == "information_schema"
            || first == "pg_catalog"
            || first.starts_with("duckdb_")
            || first.starts_with("sqlite_")
    })
}
