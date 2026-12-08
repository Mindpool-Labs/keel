//! Scope-aware walker over the `sqlparser` AST.
//!
//! The walker accepts `Statement::Query` only. Each walked node is matched
//! exhaustively. Rejection arms are generated lists of every variant the
//! walker does not handle, so a new upstream variant fails to compile.

mod expr;
mod grouping;
mod query;
mod types;

use keel_core::identifier::{fold_ident, TableKey};
use keel_core::reduce::EffectiveSchema;
use keel_core::wire::RefuseReasonCode;
use sqlparser::ast::{Ident, Statement};

use crate::scope::{References, Scope};
use crate::{MAX_AST_DEPTH, MAX_AST_NODES, MAX_JOINS};

pub(crate) type Res<T> = Result<T, RefuseReasonCode>;

/// Validates one parsed statement and returns its references.
///
/// # Errors
///
/// Returns the first refusal found by the walker.
#[allow(clippy::too_many_lines)] // The rejection list names every non-query statement variant.
pub(crate) fn walk_statement(statement: &Statement, schema: &EffectiveSchema) -> Res<References> {
    let mut walker = Walker::new(schema);
    match statement {
        Statement::Query(query) => {
            walker.walk_query(query, 0)?;
        }
        Statement::Analyze(_)
        | Statement::Set(_)
        | Statement::Truncate(_)
        | Statement::Msck(_)
        | Statement::Insert(_)
        | Statement::Install { extension_name: _ }
        | Statement::Load { extension_name: _ }
        | Statement::Directory {
            overwrite: _,
            local: _,
            path: _,
            file_format: _,
            source: _,
        }
        | Statement::Case(_)
        | Statement::If(_)
        | Statement::While(_)
        | Statement::Raise(_)
        | Statement::Call(_)
        | Statement::Copy {
            source: _,
            to: _,
            target: _,
            options: _,
            legacy_options: _,
            payload: _,
        }
        | Statement::CopyIntoSnowflake {
            kind: _,
            into: _,
            into_columns: _,
            from_obj: _,
            from_obj_alias: _,
            stage_params: _,
            from_transformations: _,
            from_query: _,
            files: _,
            pattern: _,
            file_format: _,
            copy_options: _,
            validation_mode: _,
            partition: _,
        }
        | Statement::Open(_)
        | Statement::Close { cursor: _ }
        | Statement::Update(_)
        | Statement::Delete(_)
        | Statement::CreateView(_)
        | Statement::CreateTable(_)
        | Statement::CreateVirtualTable {
            name: _,
            if_not_exists: _,
            module_name: _,
            module_args: _,
        }
        | Statement::CreateIndex(_)
        | Statement::CreateRole(_)
        | Statement::CreateSecret {
            or_replace: _,
            temporary: _,
            if_not_exists: _,
            name: _,
            storage_specifier: _,
            secret_type: _,
            options: _,
        }
        | Statement::CreateServer(_)
        | Statement::CreateForeignTable(_)
        | Statement::CreateForeignDataWrapper(_)
        | Statement::CreateUserMapping(_)
        | Statement::CreatePolicy(_)
        | Statement::CreateRule(_)
        | Statement::CreateConnector(_)
        | Statement::CreateOperator(_)
        | Statement::CreateOperatorFamily(_)
        | Statement::CreateOperatorClass(_)
        | Statement::CreateTextSearch(_)
        | Statement::CreateAggregate(_)
        | Statement::AlterTable(_)
        | Statement::AlterSchema(_)
        | Statement::AlterIndex {
            name: _,
            operation: _,
        }
        | Statement::AlterView(_)
        | Statement::AlterFunction(_)
        | Statement::AlterType(_)
        | Statement::AlterCollation(_)
        | Statement::AlterOperator(_)
        | Statement::AlterOperatorFamily(_)
        | Statement::AlterOperatorClass(_)
        | Statement::AlterTextSearch(_)
        | Statement::AlterRole {
            name: _,
            operation: _,
        }
        | Statement::AlterPolicy(_)
        | Statement::AlterTrigger(_)
        | Statement::AlterConnector {
            name: _,
            properties: _,
            url: _,
            owner: _,
        }
        | Statement::AlterSession {
            set: _,
            session_params: _,
        }
        | Statement::AttachDatabase {
            schema_name: _,
            database_file_name: _,
            database: _,
        }
        | Statement::AttachDuckDBDatabase {
            if_not_exists: _,
            database: _,
            database_path: _,
            database_alias: _,
            attach_options: _,
        }
        | Statement::DetachDuckDBDatabase {
            if_exists: _,
            database: _,
            database_alias: _,
        }
        | Statement::Drop {
            object_type: _,
            if_exists: _,
            names: _,
            cascade: _,
            restrict: _,
            purge: _,
            temporary: _,
            table: _,
        }
        | Statement::DropFunction(_)
        | Statement::DropDomain(_)
        | Statement::DropProcedure {
            if_exists: _,
            proc_desc: _,
            drop_behavior: _,
        }
        | Statement::DropSecret {
            if_exists: _,
            temporary: _,
            name: _,
            storage_specifier: _,
        }
        | Statement::DropPolicy(_)
        | Statement::DropRule(_)
        | Statement::DropConnector {
            if_exists: _,
            name: _,
        }
        | Statement::Declare {
            stmts: _,
            separator: _,
        }
        | Statement::CreateExtension(_)
        | Statement::CreateCollation(_)
        | Statement::DropExtension(_)
        | Statement::DropOperator(_)
        | Statement::DropOperatorFamily(_)
        | Statement::DropOperatorClass(_)
        | Statement::Fetch {
            name: _,
            direction: _,
            position: _,
            into: _,
        }
        | Statement::Flush {
            object_type: _,
            location: _,
            channel: _,
            read_lock: _,
            export: _,
            tables: _,
        }
        | Statement::Discard { object_type: _ }
        | Statement::ShowFunctions { filter: _ }
        | Statement::ShowVariable { variable: _ }
        | Statement::ShowStatus {
            filter: _,
            global: _,
            session: _,
        }
        | Statement::ShowVariables {
            filter: _,
            global: _,
            session: _,
        }
        | Statement::ShowCreate {
            obj_type: _,
            obj_name: _,
        }
        | Statement::ShowColumns {
            extended: _,
            full: _,
            show_options: _,
        }
        | Statement::ShowCatalogs {
            terse: _,
            history: _,
            show_options: _,
        }
        | Statement::ShowDatabases {
            terse: _,
            history: _,
            show_options: _,
        }
        | Statement::ShowProcessList { full: _ }
        | Statement::ShowSchemas {
            terse: _,
            history: _,
            show_options: _,
        }
        | Statement::ShowCharset(_)
        | Statement::ShowObjects(_)
        | Statement::ShowTables {
            terse: _,
            history: _,
            extended: _,
            full: _,
            external: _,
            show_options: _,
        }
        | Statement::ShowViews {
            terse: _,
            materialized: _,
            show_options: _,
        }
        | Statement::ShowCollation { filter: _ }
        | Statement::Use(_)
        | Statement::StartTransaction {
            modes: _,
            begin: _,
            transaction: _,
            modifier: _,
            statements: _,
            exception: _,
            has_end_keyword: _,
        }
        | Statement::Comment {
            object_type: _,
            object_name: _,
            comment: _,
            if_exists: _,
        }
        | Statement::Commit {
            chain: _,
            end: _,
            modifier: _,
        }
        | Statement::Rollback {
            chain: _,
            savepoint: _,
        }
        | Statement::CreateSchema {
            schema_name: _,
            or_replace: _,
            if_not_exists: _,
            with: _,
            options: _,
            default_collate_spec: _,
            clone: _,
        }
        | Statement::CreateDatabase {
            db_name: _,
            if_not_exists: _,
            location: _,
            managed_location: _,
            or_replace: _,
            transient: _,
            clone: _,
            data_retention_time_in_days: _,
            max_data_extension_time_in_days: _,
            external_volume: _,
            catalog: _,
            replace_invalid_characters: _,
            default_ddl_collation: _,
            storage_serialization_policy: _,
            comment: _,
            default_charset: _,
            default_collation: _,
            catalog_sync: _,
            catalog_sync_namespace_mode: _,
            catalog_sync_namespace_flatten_delimiter: _,
            with_tags: _,
            with_contacts: _,
        }
        | Statement::CreateFunction(_)
        | Statement::CreateTrigger(_)
        | Statement::DropTrigger(_)
        | Statement::CreateProcedure {
            or_alter: _,
            name: _,
            params: _,
            language: _,
            body: _,
        }
        | Statement::CreateMacro {
            or_replace: _,
            temporary: _,
            name: _,
            args: _,
            definition: _,
        }
        | Statement::CreateStage {
            or_replace: _,
            temporary: _,
            if_not_exists: _,
            name: _,
            stage_params: _,
            directory_table_params: _,
            file_format: _,
            copy_options: _,
            comment: _,
        }
        | Statement::CreateFileFormat {
            or_replace: _,
            temporary: _,
            volatile: _,
            if_not_exists: _,
            name: _,
            options: _,
            comment: _,
        }
        | Statement::CreateWarehouse(_)
        | Statement::Assert {
            condition: _,
            message: _,
        }
        | Statement::Grant(_)
        | Statement::GrantRole(_)
        | Statement::Deny(_)
        | Statement::Revoke(_)
        | Statement::RevokeRole(_)
        | Statement::AlterDefaultPrivileges(_)
        | Statement::Deallocate {
            name: _,
            prepare: _,
        }
        | Statement::Execute {
            name: _,
            parameters: _,
            has_parentheses: _,
            immediate: _,
            into: _,
            using: _,
            output: _,
            default: _,
        }
        | Statement::Prepare {
            name: _,
            data_types: _,
            statement: _,
        }
        | Statement::Kill { modifier: _, id: _ }
        | Statement::ExplainTable {
            describe_alias: _,
            hive_format: _,
            has_table_keyword: _,
            table_name: _,
        }
        | Statement::Explain {
            describe_alias: _,
            analyze: _,
            verbose: _,
            query_plan: _,
            estimate: _,
            statement: _,
            format: _,
            options: _,
        }
        | Statement::Savepoint { name: _ }
        | Statement::ReleaseSavepoint { name: _ }
        | Statement::Merge(_)
        | Statement::Cache {
            table_flag: _,
            table_name: _,
            has_as: _,
            options: _,
            query: _,
        }
        | Statement::UNCache {
            table_name: _,
            if_exists: _,
        }
        | Statement::CreateSequence {
            temporary: _,
            if_not_exists: _,
            name: _,
            sequence_options: _,
        }
        | Statement::CreateDomain(_)
        | Statement::CreateType {
            name: _,
            representation: _,
        }
        | Statement::Pragma {
            name: _,
            value: _,
            is_eq: _,
        }
        | Statement::Lock(_)
        | Statement::LockTables { tables: _ }
        | Statement::UnlockTables
        | Statement::Unload {
            query: _,
            query_text: _,
            to: _,
            auth: _,
            with: _,
            options: _,
        }
        | Statement::OptimizeTable {
            name: _,
            has_table_keyword: _,
            on_cluster: _,
            partition: _,
            include_final: _,
            deduplicate: _,
            predicate: _,
            zorder: _,
        }
        | Statement::LISTEN { channel: _ }
        | Statement::UNLISTEN { channel: _ }
        | Statement::NOTIFY {
            channel: _,
            payload: _,
        }
        | Statement::LoadData {
            local: _,
            inpath: _,
            overwrite: _,
            table_name: _,
            partitioned: _,
            table_format: _,
        }
        | Statement::RenameTable(_)
        | Statement::List(_)
        | Statement::Put {
            source: _,
            stage: _,
            options: _,
        }
        | Statement::Remove(_)
        | Statement::RaisError {
            message: _,
            severity: _,
            state: _,
            arguments: _,
            options: _,
        }
        | Statement::Throw(_)
        | Statement::Print(_)
        | Statement::WaitFor(_)
        | Statement::Return(_)
        | Statement::ExportData(_)
        | Statement::CreateUser(_)
        | Statement::AlterUser(_)
        | Statement::Vacuum(_)
        | Statement::Reset(_)
        | Statement::RefreshMaterializedView(_) => return Err(RefuseReasonCode::NonQueryStatement),
    }
    Ok(walker.refs)
}

/// One non-recursive CTE visible to the statements that follow it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CteDef {
    pub(crate) name: String,
    /// Output names. `None` marks an expression without a name.
    pub(crate) columns: Vec<Option<String>>,
}

#[derive(Debug)]
pub(crate) struct Walker<'a> {
    schema: &'a EffectiveSchema,
    nodes: usize,
    joins: usize,
    ctes: Vec<CteDef>,
    scopes: Vec<Scope>,
    refs: References,
}

impl<'a> Walker<'a> {
    fn new(schema: &'a EffectiveSchema) -> Self {
        Self {
            schema,
            nodes: 0,
            joins: 0,
            ctes: Vec::new(),
            scopes: Vec::new(),
            refs: References::default(),
        }
    }

    /// Counts one node and checks the node and depth budgets.
    pub(crate) fn visit(&mut self, depth: usize) -> Res<()> {
        self.nodes += 1;
        if self.nodes > MAX_AST_NODES || depth > MAX_AST_DEPTH {
            return Err(RefuseReasonCode::ResourceLimitExceeded);
        }
        Ok(())
    }

    pub(crate) fn count_join(&mut self) -> Res<()> {
        self.joins += 1;
        if self.joins > MAX_JOINS {
            return Err(RefuseReasonCode::ResourceLimitExceeded);
        }
        Ok(())
    }

    pub(crate) fn schema(&self) -> &'a EffectiveSchema {
        self.schema
    }

    pub(crate) fn take_scopes(&mut self) -> Vec<Scope> {
        std::mem::take(&mut self.scopes)
    }

    pub(crate) fn restore_scopes(&mut self, scopes: Vec<Scope>) {
        self.scopes = scopes;
    }

    pub(crate) fn push_scope(&mut self) {
        self.scopes.push(Scope::default());
    }

    pub(crate) fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    pub(crate) fn current_scope_mut(&mut self) -> Res<&mut Scope> {
        self.scopes
            .last_mut()
            .ok_or(RefuseReasonCode::UnresolvedColumn)
    }

    pub(crate) fn ctes_len(&self) -> usize {
        self.ctes.len()
    }

    pub(crate) fn truncate_ctes(&mut self, len: usize) {
        self.ctes.truncate(len);
    }

    pub(crate) fn push_cte(&mut self, cte: CteDef) {
        self.ctes.push(cte);
    }

    /// Returns the innermost CTE with the folded `name`.
    pub(crate) fn find_cte(&self, name: &str) -> Option<&CteDef> {
        self.ctes.iter().rev().find(|cte| cte.name == name)
    }

    /// Returns true when a CTE defined at index `from` or later has `name`.
    pub(crate) fn cte_defined_since(&self, from: usize, name: &str) -> bool {
        self.ctes.iter().skip(from).any(|cte| cte.name == name)
    }

    pub(crate) fn record_table(&mut self, key: &TableKey) {
        self.refs.tables.insert(key.clone());
    }

    pub(crate) fn record_column(&mut self, table: TableKey, column: String) {
        self.refs.columns.insert((table, column));
    }

    /// Resolves a bare identifier against the innermost scope only.
    ///
    /// Outer scopes are never searched, so an unqualified name cannot reach
    /// an outer relation. A select alias never resolves here.
    pub(crate) fn resolve_identifier(&mut self, ident: &Ident) -> Res<()> {
        let name = fold_ident(&ident.value).map_err(|_| RefuseReasonCode::UnresolvedColumn)?;
        let scope = self
            .scopes
            .last()
            .ok_or(RefuseReasonCode::UnresolvedColumn)?;

        let mut hits: Vec<Option<TableKey>> = Vec::new();
        for source in &scope.sources {
            for _ in 0..source.occurrences(&name) {
                hits.push(source.base.clone());
            }
        }
        if hits.is_empty() {
            let whole_row = scope
                .sources
                .iter()
                .any(|source| source.alias.as_deref() == Some(name.as_str()));
            return Err(if whole_row {
                RefuseReasonCode::WildcardForbidden
            } else {
                RefuseReasonCode::UnresolvedColumn
            });
        }
        let merged = scope.using.get(&name).copied().unwrap_or(0);
        if hits.len() != 1 && hits.len() != merged + 1 {
            return Err(RefuseReasonCode::AmbiguousColumn);
        }
        for base in hits.into_iter().flatten() {
            self.record_column(base, name.clone());
        }
        Ok(())
    }

    /// Resolves `qualifier.column` against every visible scope.
    ///
    /// The qualifier must match exactly one source in total, across all
    /// scopes. A name that an inner scope and an outer scope both carry is
    /// ambiguous. A match in an outer scope is a correlated reference, and
    /// it needs an explicit alias.
    pub(crate) fn resolve_compound(&mut self, parts: &[Ident]) -> Res<()> {
        let (last, prefix) = parts
            .split_last()
            .ok_or(RefuseReasonCode::UnresolvedColumn)?;
        let column = fold_ident(&last.value).map_err(|_| RefuseReasonCode::UnresolvedColumn)?;
        let qualifier = prefix
            .iter()
            .map(|part| fold_ident(&part.value))
            .collect::<Result<Vec<String>, _>>()
            .map_err(|_| RefuseReasonCode::UnresolvedColumn)?;

        let mut matches: Vec<(usize, usize)> = Vec::new();
        for (scope_index, scope) in self.scopes.iter().enumerate() {
            for (source_index, source) in scope.sources.iter().enumerate() {
                if source.shadows_qualifier(&qualifier) {
                    matches.push((scope_index, source_index));
                }
            }
        }
        let (scope_index, source_index) = match matches.as_slice() {
            [] => return Err(RefuseReasonCode::UnresolvedColumn),
            [only] => *only,
            [_, _, ..] => return Err(RefuseReasonCode::AmbiguousColumn),
        };
        let source = self
            .scopes
            .get(scope_index)
            .and_then(|scope| scope.sources.get(source_index))
            .ok_or(RefuseReasonCode::UnresolvedColumn)?;
        if !source.matches_qualifier(&qualifier) {
            return Err(RefuseReasonCode::UnresolvedColumn);
        }
        let innermost = self.scopes.len().saturating_sub(1);
        if scope_index != innermost && !source.explicit_alias {
            return Err(RefuseReasonCode::UnsupportedConstruct);
        }

        match source.occurrences(&column) {
            0 if source.base.is_some() => Err(RefuseReasonCode::UnauthorizedColumn),
            0 => Err(RefuseReasonCode::UnresolvedColumn),
            1 => {
                if let Some(base) = source.base.clone() {
                    self.record_column(base, column);
                }
                Ok(())
            }
            _ => Err(RefuseReasonCode::AmbiguousColumn),
        }
    }
}

/// Folds an identifier that names a select alias, CTE, or table alias.
pub(crate) fn fold_name(ident: &Ident, reason: RefuseReasonCode) -> Res<String> {
    fold_ident(&ident.value).map_err(|_| reason)
}
