//! Independent `DuckDB` parser oracle built on `json_serialize_sql`.
//!
//! The oracle parses the canonical query with `DuckDB`'s own parser, not with
//! `sqlparser`. It then checks that the two parsers agree on what the query
//! reads. A disagreement is an error, and a query that fails the oracle is
//! not evaluated.
//!
//! The check has four parts. The root must be a `SELECT` or a set operation.
//! Every unqualified relation must be a CTE that the tree defines. Every base
//! table must be one that the grammar verified. The observed base tables and
//! the verified base tables must be equal as sets. Engine names are folded to
//! ASCII lowercase before any comparison.

use std::collections::BTreeSet;
use std::time::Duration;

use serde_json::Value as Json;

use crate::error::EvalError;
use crate::sandbox::Sandbox;
use crate::Validated;

/// Function names that `DuckDB` rewrites in its JSON output.
const RENAMED_FUNCTIONS: &[(&str, &str)] = &[("count_star", "count")];

/// Node types that the oracle accepts as the query root.
const ROOT_TYPES: &[&str] = &["SELECT_NODE", "SET_OPERATION_NODE"];

/// Returns the parsed `json_serialize_sql` tree for a validated query.
///
/// # Errors
///
/// Returns an error when `DuckDB` cannot serialize the query before
/// `timeout`, the sandbox schema does not match, or the output is not JSON.
pub fn serialize(
    sandbox: &Sandbox,
    query: &Validated,
    timeout: Duration,
) -> Result<Json, EvalError> {
    let text = sandbox.serialize_sql(query, timeout)?;
    serde_json::from_str(&text).map_err(|error| EvalError::Oracle(error.to_string()))
}

/// Checks that `DuckDB` parses the query as one `SELECT` or set operation
/// that reads only the tables the grammar verified.
///
/// # Errors
///
/// Returns [`EvalError::Oracle`] when `DuckDB` rejects the query, when it
/// finds a table or function the grammar did not verify, or when the query is
/// not a single statement. Returns the sandbox errors for a timeout or a
/// schema mismatch.
pub fn check_oracle(
    sandbox: &Sandbox,
    query: &Validated,
    timeout: Duration,
) -> Result<(), EvalError> {
    let tree = serialize(sandbox, query, timeout)?;
    let allowed: BTreeSet<Vec<String>> = query
        .verification()
        .referenced_tables
        .iter()
        .map(|table| table.iter().map(|part| part.to_ascii_lowercase()).collect())
        .collect();
    validate_tree(&tree, &allowed)
}

/// Checks a parsed `json_serialize_sql` tree against the verified base tables.
///
/// `allowed` holds the verified base tables, folded to lowercase.
pub(crate) fn validate_tree(tree: &Json, allowed: &BTreeSet<Vec<String>>) -> Result<(), EvalError> {
    if tree.get("error").and_then(Json::as_bool) != Some(false) {
        return Err(oracle_error("json_serialize_sql reported an error"));
    }
    let statements = tree
        .get("statements")
        .and_then(Json::as_array)
        .ok_or_else(|| oracle_error("no statements array"))?;
    let [statement] = statements.as_slice() else {
        return Err(oracle_error("statement count is not one"));
    };
    let root = statement
        .get("node")
        .and_then(|node| node.get("type"))
        .and_then(Json::as_str)
        .unwrap_or("");
    if !ROOT_TYPES.contains(&root) {
        return Err(oracle_error("query root is not a SELECT or set operation"));
    }

    let mut ctes = BTreeSet::new();
    walk(tree, &mut |node| collect_cte_names(node, &mut ctes));

    let mut observed: BTreeSet<Vec<String>> = BTreeSet::new();
    let mut problems: Vec<&'static str> = Vec::new();
    walk(
        tree,
        &mut |node| match node.get("type").and_then(Json::as_str) {
            Some("BASE_TABLE") => {
                let catalog = folded_field(node, "catalog_name");
                let schema = folded_field(node, "schema_name");
                let table = folded_field(node, "table_name");
                if schema.is_empty() && catalog.is_empty() {
                    if !ctes.contains(&table) {
                        problems.push("unqualified relation is not a CTE");
                    }
                    return;
                }
                let mut key = Vec::new();
                if !catalog.is_empty() {
                    key.push(catalog);
                }
                key.push(schema);
                key.push(table);
                if !allowed.contains(&key) {
                    problems.push("unverified table");
                }
                observed.insert(key);
            }
            Some("TABLE_FUNCTION") => problems.push("table function"),
            Some("FUNCTION") => {
                if !text_field(node, "catalog").is_empty() || !text_field(node, "schema").is_empty()
                {
                    problems.push("schema-qualified function");
                }
                let is_operator = node
                    .get("is_operator")
                    .and_then(Json::as_bool)
                    .unwrap_or(false);
                if !is_operator {
                    let name = folded_field(node, "function_name");
                    let renamed = RENAMED_FUNCTIONS
                        .iter()
                        .find(|(from, _)| *from == name)
                        .map_or(name.as_str(), |(_, to)| to);
                    if !keel_grammar::is_allowed_function(renamed) {
                        problems.push("function not on the allowlist");
                    }
                }
            }
            _ => {}
        },
    );
    if let Some(problem) = problems.first() {
        return Err(oracle_error(problem));
    }
    if observed != *allowed {
        return Err(oracle_error(
            "observed base tables differ from the verified set",
        ));
    }
    Ok(())
}

fn oracle_error(reason: &str) -> EvalError {
    EvalError::Oracle(reason.to_owned())
}

/// Adds the names that one node's `cte_map` defines.
fn collect_cte_names(node: &Json, names: &mut BTreeSet<String>) {
    let Some(entries) = node
        .get("cte_map")
        .and_then(|map| map.get("map"))
        .and_then(Json::as_array)
    else {
        return;
    };
    for entry in entries {
        if let Some(key) = entry.get("key").and_then(Json::as_str) {
            names.insert(key.to_ascii_lowercase());
        }
    }
}

fn text_field(node: &Json, key: &str) -> String {
    node.get(key)
        .and_then(Json::as_str)
        .unwrap_or("")
        .to_owned()
}

fn folded_field(node: &Json, key: &str) -> String {
    text_field(node, key).to_ascii_lowercase()
}

fn walk(node: &Json, visit: &mut dyn FnMut(&Json)) {
    match node {
        Json::Object(map) => {
            visit(node);
            for value in map.values() {
                walk(value, visit);
            }
        }
        Json::Array(items) => {
            for item in items {
                walk(item, visit);
            }
        }
        Json::Null | Json::Bool(_) | Json::Number(_) | Json::String(_) => {}
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use std::collections::BTreeSet;

    use serde_json::json;

    use super::validate_tree;

    fn orders() -> BTreeSet<Vec<String>> {
        [vec!["analytics".to_owned(), "orders".to_owned()]]
            .into_iter()
            .collect()
    }

    fn base(catalog: &str, schema: &str, table: &str) -> serde_json::Value {
        json!({
            "type": "BASE_TABLE",
            "catalog_name": catalog,
            "schema_name": schema,
            "table_name": table,
        })
    }

    fn select(from: &serde_json::Value, cte_names: &[&str]) -> serde_json::Value {
        let map: Vec<_> = cte_names
            .iter()
            .map(|name| json!({"key": name, "value": {"type": "SELECT_NODE"}}))
            .collect();
        json!({
            "error": false,
            "statements": [{
                "node": {
                    "type": "SELECT_NODE",
                    "cte_map": {"map": map},
                    "from_table": from,
                }
            }]
        })
    }

    #[test]
    fn a_verified_base_table_passes() {
        let tree = select(&base("", "analytics", "orders"), &[]);
        assert!(validate_tree(&tree, &orders()).is_ok());
    }

    #[test]
    fn a_non_select_root_is_refused() {
        let tree = json!({
            "error": false,
            "statements": [{"node": {"type": "INSERT_NODE"}}]
        });
        assert!(validate_tree(&tree, &orders()).is_err());
    }

    #[test]
    fn an_unqualified_relation_that_is_not_a_cte_is_refused() {
        let tree = select(&base("", "", "orders"), &[]);
        assert!(validate_tree(&tree, &orders()).is_err());
    }

    #[test]
    fn an_unqualified_relation_named_by_a_cte_passes() {
        let tree = select(&base("", "", "r"), &["r"]);
        let allowed = BTreeSet::new();
        assert!(validate_tree(&tree, &allowed).is_ok());
    }

    #[test]
    fn a_cte_name_is_matched_after_folding() {
        let tree = select(&base("", "", "R"), &["r"]);
        assert!(validate_tree(&tree, &BTreeSet::new()).is_ok());
    }

    #[test]
    fn engine_table_names_are_folded_before_comparison() {
        let tree = select(&base("", "Analytics", "ORDERS"), &[]);
        assert!(validate_tree(&tree, &orders()).is_ok());
    }

    #[test]
    fn an_extra_verified_table_that_the_tree_never_reads_is_refused() {
        let mut allowed = orders();
        allowed.insert(vec!["analytics".to_owned(), "customers".to_owned()]);
        let tree = select(&base("", "analytics", "orders"), &[]);
        assert!(validate_tree(&tree, &allowed).is_err());
    }

    #[test]
    fn an_unverified_table_is_refused() {
        let tree = select(&base("", "analytics", "secret"), &[]);
        assert!(validate_tree(&tree, &orders()).is_err());
    }
}
