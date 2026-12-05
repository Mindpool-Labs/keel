//! Lexical scopes and the references collected while walking one statement.

use std::collections::{BTreeMap, BTreeSet};

use keel_core::identifier::TableKey;

/// One relation visible in a `FROM` clause.
///
/// A base table has `base` set. A CTE or derived table has `base` unset and
/// lists its output names in `columns`. `columns` holds only authorized
/// names, so a denied column is absent and cannot be referenced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Source {
    pub(crate) alias: Option<String>,
    /// True when the query text wrote the alias. A CTE name is an implicit alias.
    pub(crate) explicit_alias: bool,
    pub(crate) base: Option<TableKey>,
    pub(crate) columns: Vec<String>,
}

impl Source {
    /// Returns true when a folded qualifier names this source exactly.
    ///
    /// An explicit alias is the only qualifier for an aliased source. An
    /// unaliased base table matches its full folded name, and nothing else.
    pub(crate) fn matches_qualifier(&self, qualifier: &[String]) -> bool {
        match (&self.alias, &self.base) {
            (Some(alias), _) => qualifier.len() == 1 && qualifier[0] == *alias,
            (None, Some(key)) => key.as_slice() == qualifier,
            (None, None) => false,
        }
    }

    /// Returns true when a folded qualifier could name this source.
    ///
    /// `DuckDB` also binds a trailing part of an unaliased base table's name,
    /// so `orders` can name `analytics.orders`. The walker refuses that short
    /// form, but it must still see it, because it can shadow an outer alias.
    pub(crate) fn shadows_qualifier(&self, qualifier: &[String]) -> bool {
        if qualifier.is_empty() {
            return false;
        }
        match (&self.alias, &self.base) {
            (Some(alias), _) => qualifier.len() == 1 && qualifier[0] == *alias,
            (None, Some(key)) => key.ends_with(qualifier),
            (None, None) => false,
        }
    }

    /// Counts how many output columns carry the folded `column` name.
    pub(crate) fn occurrences(&self, column: &str) -> usize {
        self.columns
            .iter()
            .filter(|name| name.as_str() == column)
            .count()
    }
}

/// The relations of one `SELECT`, plus the `USING` merges applied to them.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct Scope {
    pub(crate) sources: Vec<Source>,
    /// Folded column name to the number of `USING` joins that merged it.
    pub(crate) using: BTreeMap<String, usize>,
}

/// Base tables and base columns that a statement touches.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct References {
    pub(crate) tables: BTreeSet<TableKey>,
    pub(crate) columns: BTreeSet<(TableKey, String)>,
}
