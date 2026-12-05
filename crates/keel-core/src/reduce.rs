//! Policy and schema reduction into `effective_schema`.
//!
//! A `(table, column)` pair survives only when all four hold:
//!
//! 1. the deployment policy grants the pair,
//! 2. the request schema contains the pair,
//! 3. the request allowlist names the table, and
//! 4. the request denied list does not name the pair.
//!
//! Caller input can only remove pairs. It cannot add them.

use std::collections::{BTreeMap, BTreeSet};

use crate::error::CoreError;
use crate::identifier::{fold_ident, fold_table, TableKey};
use crate::limits::{MAX_COLUMNS_PER_TABLE, MAX_TABLES, SCHEMA_VERSION};
use crate::wire::{Dialect, KeelPolicyV1, RbacAllowlist, RefuseReasonCode, SchemaSpec};

/// Dialects that Phase 0 accepts. Every other dialect is refused.
pub const ACCEPTED_DIALECTS: &[Dialect] = &[Dialect::DuckDb];

/// A deployment policy after folding. Duplicate grants are rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NormalizedPolicy {
    grants: BTreeSet<(TableKey, String)>,
}

impl NormalizedPolicy {
    /// Returns true when the policy grants the folded `(table, column)` pair.
    #[must_use]
    pub fn grants(&self, table: &TableKey, column: &str) -> bool {
        self.grants.contains(&(table.clone(), column.to_owned()))
    }
}

/// Folds and validates a deployment policy.
///
/// # Errors
///
/// Returns an error for an unsupported `schema_version`, a table with fewer
/// than two parts, a non-ASCII or control-character identifier, or a grant
/// that repeats after folding.
pub fn normalize_policy(policy: &KeelPolicyV1) -> Result<NormalizedPolicy, CoreError> {
    if policy.schema_version != SCHEMA_VERSION {
        return Err(CoreError::new("unsupported_policy_schema_version"));
    }
    let mut grants = BTreeSet::new();
    for grant in &policy.allowed_columns {
        let table = fold_table(&grant.table)?;
        let column = fold_ident(&grant.column)?;
        if !grants.insert((table, column)) {
            return Err(CoreError::new("duplicate_policy_grant_after_folding"));
        }
    }
    Ok(NormalizedPolicy { grants })
}

/// One column in `effective_schema`. The name is folded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectiveColumn {
    pub name: String,
    pub column_type: String,
    pub enum_values: Option<Vec<String>>,
}

/// The reduced schema. Only the prompt and the validator read it.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct EffectiveSchema {
    tables: BTreeMap<TableKey, Vec<EffectiveColumn>>,
}

impl EffectiveSchema {
    /// Returns the sorted, authorized columns of `table`, if any survive.
    #[must_use]
    pub fn columns(&self, table: &TableKey) -> Option<&[EffectiveColumn]> {
        self.tables.get(table).map(Vec::as_slice)
    }

    /// Returns true when the folded `(table, column)` pair is authorized.
    #[must_use]
    pub fn contains(&self, table: &TableKey, column: &str) -> bool {
        self.columns(table)
            .is_some_and(|cols| cols.iter().any(|c| c.name == column))
    }

    /// Iterates over authorized tables in sorted order.
    pub fn tables(&self) -> impl Iterator<Item = &TableKey> {
        self.tables.keys()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tables.is_empty()
    }
}

/// The outcome of reduction. A refusal is a valid outcome, not an error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Reduction {
    Accepted(EffectiveSchema),
    Refused(RefuseReasonCode),
}

/// Builds `effective_schema` from the policy, the request schema, and the
/// request allowlist.
///
/// The dialect check runs first and returns a refusal, not an error.
///
/// # Errors
///
/// Returns an error when the schema exceeds the wire bounds, a table name is
/// not fully qualified, or two entries repeat after folding.
pub fn reduce_schema(
    policy: &NormalizedPolicy,
    dialect: Dialect,
    schema: &SchemaSpec,
    rbac: &RbacAllowlist,
) -> Result<Reduction, CoreError> {
    if !ACCEPTED_DIALECTS.contains(&dialect) {
        return Ok(Reduction::Refused(RefuseReasonCode::DialectUnsupported));
    }
    if schema.tables.len() > MAX_TABLES {
        return Err(CoreError::new("too_many_tables"));
    }

    let mut request_tables: BTreeMap<TableKey, Vec<EffectiveColumn>> = BTreeMap::new();
    for table in &schema.tables {
        if table.columns.len() > MAX_COLUMNS_PER_TABLE {
            return Err(CoreError::new("too_many_columns"));
        }
        let key = fold_table(&table.parts)?;
        let mut seen = BTreeSet::new();
        let mut columns = Vec::with_capacity(table.columns.len());
        for column in &table.columns {
            let name = fold_ident(&column.name)?;
            if !seen.insert(name.clone()) {
                return Err(CoreError::new("duplicate_column_after_folding"));
            }
            columns.push(EffectiveColumn {
                name,
                column_type: column.column_type.clone(),
                enum_values: column.enum_values.clone(),
            });
        }
        if request_tables.insert(key, columns).is_some() {
            return Err(CoreError::new("duplicate_table_after_folding"));
        }
    }

    let mut allowed_tables = BTreeSet::new();
    for parts in &rbac.allowed_tables {
        allowed_tables.insert(fold_table(parts)?);
    }
    let mut denied = BTreeSet::new();
    for entry in &rbac.denied_columns {
        denied.insert((fold_table(&entry.table)?, fold_ident(&entry.column)?));
    }

    let mut tables = BTreeMap::new();
    for (table, mut columns) in request_tables {
        if !allowed_tables.contains(&table) {
            continue;
        }
        columns.retain(|column| {
            policy.grants(&table, &column.name)
                && !denied.contains(&(table.clone(), column.name.clone()))
        });
        if columns.is_empty() {
            continue;
        }
        columns.sort_by(|a, b| a.name.cmp(&b.name));
        tables.insert(table, columns);
    }

    Ok(Reduction::Accepted(EffectiveSchema { tables }))
}
