//! Disposable in-memory `DuckDB` sandbox.
//!
//! The sandbox turns off external access and extension loading, caps temp
//! space and memory, and pins one thread. It locks the configuration last, so
//! no later statement can undo these settings.
//!
//! A sandbox built with [`Sandbox::with_schema`] accepts only queries that
//! were validated against an equal schema. Every planner, oracle, and
//! execution call runs under the wall-clock watchdog.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use duckdb::types::Value as DuckValue;
use duckdb::Connection;
use keel_core::reduce::EffectiveSchema;

use crate::cell::{Cell, ResultSet};
use crate::column_type::ColumnType;
use crate::error::EvalError;
use crate::Validated;

const SANDBOX_SETTINGS: &str = "
    SET enable_external_access = false;
    SET allow_unsigned_extensions = false;
    SET autoinstall_known_extensions = false;
    SET autoload_known_extensions = false;
    SET max_temp_directory_size = '0B';
    SET threads = 1;
    SET memory_limit = '256MB';
    SET lock_configuration = true;
";

/// Largest total size of one collected result, counted in cell bytes.
pub const MAX_RESULT_BYTES: usize = 16 * 1024 * 1024;

/// One in-memory connection with the sandbox settings applied.
///
/// The bundled `DuckDB` build has no ICU extension, so `TimeZone` is not a
/// settable option. Without ICU, time zones collapse to UTC. [`Sandbox::open`]
/// checks that behavior and fails when it does not hold.
#[derive(Debug)]
pub struct Sandbox {
    conn: Connection,
    schema: EffectiveSchema,
}

impl Sandbox {
    /// Opens an empty sandbox with the settings locked.
    ///
    /// # Errors
    ///
    /// Returns an error when `DuckDB` cannot open or rejects a setting.
    pub fn open() -> Result<Self, EvalError> {
        let conn = Connection::open_in_memory()?;
        conn.execute_batch(SANDBOX_SETTINGS)?;
        let zone: String = conn.query_row(
            "SELECT CAST(TIMESTAMPTZ '2026-01-01 12:00:00+05' AS VARCHAR)",
            [],
            |row| row.get(0),
        )?;
        if zone != "2026-01-01 07:00:00+00" {
            return Err(EvalError::Sandbox(format!(
                "timestamps are not UTC: {zone}"
            )));
        }
        Ok(Self {
            conn,
            schema: EffectiveSchema::default(),
        })
    }

    /// Opens a sandbox and creates one empty table per effective table.
    ///
    /// Table and column names are quoted. Each column type is parsed into a
    /// closed set before any DDL runs, so an unsupported type fails here.
    /// Queries validated against an equal schema are the only ones this
    /// sandbox accepts.
    ///
    /// # Errors
    ///
    /// Returns an error for an unsupported column type or a `DuckDB` failure.
    pub fn with_schema(schema: &EffectiveSchema) -> Result<Self, EvalError> {
        let mut sandbox = Self::open()?;
        let mut ddl = String::new();
        for table in schema.tables() {
            let Some(columns) = schema.columns(table) else {
                continue;
            };
            let mut defs = Vec::with_capacity(columns.len());
            for column in columns {
                let column_type = ColumnType::parse(&column.column_type)?;
                defs.push(format!(
                    "{} {}",
                    quote_ident(&column.name),
                    column_type.ddl()
                ));
            }
            let qualified = join_quoted(table);
            let schema_name = join_quoted(&table[..table.len() - 1]);
            let _ = write!(ddl, "CREATE SCHEMA IF NOT EXISTS {schema_name};");
            let _ = write!(ddl, "CREATE TABLE {qualified} ({});", defs.join(", "));
        }
        sandbox.execute_trusted(&ddl)?;
        sandbox.schema = schema.clone();
        Ok(sandbox)
    }

    /// Runs trusted setup SQL, such as dataset `CREATE` and `INSERT` statements.
    ///
    /// Only harness-owned text may reach this method. Candidate SQL must go
    /// through [`Validated`].
    ///
    /// # Errors
    ///
    /// Returns an error when `DuckDB` rejects the statements.
    pub fn execute_trusted(&self, sql: &str) -> Result<(), EvalError> {
        self.conn.execute_batch(sql)?;
        Ok(())
    }

    /// Runs trusted setup SQL under the wall-clock watchdog.
    ///
    /// Fixture loads use this method, so a slow load obeys the same deadline
    /// as a query.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError::Timeout`] when `timeout` expires first, and a
    /// `DuckDB` error when the statements are rejected.
    pub fn execute_trusted_within(&self, sql: &str, timeout: Duration) -> Result<(), EvalError> {
        self.guarded(timeout, |conn| {
            conn.execute_batch(sql)?;
            Ok(())
        })
    }

    /// Plans a validated query with `EXPLAIN`. The planner must accept it.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError::SchemaMismatch`] for a query from another schema,
    /// [`EvalError::Timeout`] when `timeout` expires, and a `DuckDB` error
    /// when the planner rejects the query.
    pub fn explain(&self, query: &Validated, timeout: Duration) -> Result<(), EvalError> {
        self.check_schema(query)?;
        let sql = format!("EXPLAIN {}", query.sql());
        self.guarded(timeout, |conn| {
            conn.execute_batch(&sql)?;
            Ok(())
        })
    }

    /// Runs a validated query and collects at most `row_cap` rows.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError::SchemaMismatch`] for a query from another schema,
    /// [`EvalError::RowCapExceeded`] when the result has more than `row_cap`
    /// rows, [`EvalError::ResultTooLarge`] when the cells exceed
    /// [`MAX_RESULT_BYTES`], [`EvalError::Timeout`] when `timeout` expires
    /// first, and a `DuckDB` error for any other failure.
    pub fn run(
        &self,
        query: &Validated,
        row_cap: usize,
        timeout: Duration,
    ) -> Result<ResultSet, EvalError> {
        self.check_schema(query)?;
        let sql = query.sql();
        self.guarded(timeout, |conn| collect(conn, sql, row_cap))
    }

    /// Returns the `json_serialize_sql` text for a validated query.
    pub(crate) fn serialize_sql(
        &self,
        query: &Validated,
        timeout: Duration,
    ) -> Result<String, EvalError> {
        self.check_schema(query)?;
        let sql = query.sql();
        self.guarded(timeout, |conn| {
            let text: String =
                conn.query_row("SELECT json_serialize_sql(?)", [sql], |row| row.get(0))?;
            Ok(text)
        })
    }

    fn check_schema(&self, query: &Validated) -> Result<(), EvalError> {
        if query.schema() == &self.schema {
            Ok(())
        } else {
            Err(EvalError::SchemaMismatch)
        }
    }

    /// Runs one operation with an interrupt after `timeout`.
    ///
    /// When the watchdog fires, the operation is interrupted and the result is
    /// [`EvalError::Timeout`], whatever the operation returned.
    fn guarded<T>(
        &self,
        timeout: Duration,
        operation: impl FnOnce(&Connection) -> Result<T, EvalError>,
    ) -> Result<T, EvalError> {
        let handle = self.conn.interrupt_handle();
        let (done, waiting) = mpsc::channel::<()>();
        let timed_out = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&timed_out);
        let watchdog = thread::spawn(move || {
            if let Err(RecvTimeoutError::Timeout) = waiting.recv_timeout(timeout) {
                flag.store(true, Ordering::SeqCst);
                handle.interrupt();
            }
        });

        let outcome = operation(&self.conn);
        drop(done);
        let _joined = watchdog.join();

        if timed_out.load(Ordering::SeqCst) {
            return Err(EvalError::Timeout);
        }
        outcome
    }
}

fn collect(conn: &Connection, sql: &str, row_cap: usize) -> Result<ResultSet, EvalError> {
    let mut statement = conn.prepare(sql)?;
    let mut rows = statement.query([])?;
    // Column names exist only after the statement has run.
    let columns = rows
        .as_ref()
        .map(duckdb::Statement::column_names)
        .unwrap_or_default();
    let mut out = Vec::new();
    let mut bytes = 0usize;
    while let Some(row) = rows.next()? {
        if out.len() == row_cap {
            return Err(EvalError::RowCapExceeded(row_cap));
        }
        let mut cells = Vec::with_capacity(columns.len());
        for index in 0..columns.len() {
            let value: DuckValue = row.get(index)?;
            let cell = Cell::from_value(value);
            bytes = bytes.saturating_add(cell.approx_bytes());
            if bytes > MAX_RESULT_BYTES {
                return Err(EvalError::ResultTooLarge(MAX_RESULT_BYTES));
            }
            cells.push(cell);
        }
        out.push(cells);
    }
    Ok(ResultSet { columns, rows: out })
}

/// Quotes one identifier for `DuckDB`. A double quote is doubled.
pub(crate) fn quote_ident(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

/// Joins identifier parts with dots, quoting each part.
pub(crate) fn join_quoted(parts: &[String]) -> String {
    parts
        .iter()
        .map(|part| quote_ident(part))
        .collect::<Vec<_>>()
        .join(".")
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use std::thread;
    use std::time::Duration;

    use keel_core::reduce::EffectiveSchema;

    use super::Sandbox;
    use crate::error::EvalError;

    /// The deadline wrapper that `explain`, the oracle, and `run` all share.
    /// The operation sleeps past the deadline. The result must be a timeout.
    #[test]
    fn the_deadline_turns_a_slow_operation_into_a_timeout() {
        let sandbox = Sandbox::with_schema(&EffectiveSchema::default()).expect("sandbox");
        let outcome = sandbox.guarded(Duration::from_millis(10), |_conn| {
            thread::sleep(Duration::from_millis(200));
            Ok(())
        });
        assert!(
            matches!(outcome, Err(EvalError::Timeout)),
            "got {outcome:?}"
        );
    }

    #[test]
    fn an_operation_inside_its_deadline_keeps_its_result() {
        let sandbox = Sandbox::with_schema(&EffectiveSchema::default()).expect("sandbox");
        let outcome = sandbox.guarded(Duration::from_secs(5), |_conn| Ok(7_u8));
        assert_eq!(outcome.expect("inside the deadline"), 7);
    }
}
