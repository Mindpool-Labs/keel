//! `keel` command-line interface.
//!
//! `keel validate` runs the deterministic checks on one candidate request and
//! prints a `KeelSqlResponseV1` JSON object. The exit code is `0` for `sql`,
//! `1` for `refuse`, and `2` for input or policy faults. The binary links no
//! database engine.
//!
//! Every file read stops at a byte cap. Every fault prints a fixed code on
//! stderr. The code never includes a file path or a value from the input.

use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use keel_core::limits::MAX_REQUEST_BYTES;
use keel_core::wire::{KeelPolicyV1, KeelSqlResponseV1, KeelValidateRequestV1};
use serde::de::DeserializeOwned;

/// Largest policy file that the CLI reads (`1 MiB`).
const MAX_POLICY_BYTES: usize = 1024 * 1024;

#[derive(Debug, Parser)]
#[command(
    name = "keel",
    version,
    about = "Deterministic read-only SQL validator"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Validate one candidate SQL request against a deployment policy.
    Validate {
        /// Path to a `KeelPolicyV1` JSON file.
        #[arg(long)]
        policy: std::path::PathBuf,
        /// Path to a `KeelValidateRequestV1` JSON file.
        #[arg(long)]
        input: std::path::PathBuf,
    },
}

fn main() -> ExitCode {
    match Cli::parse().command {
        Command::Validate { policy, input } => validate(&policy, &input),
    }
}

fn validate(policy_path: &Path, input_path: &Path) -> ExitCode {
    let policy: KeelPolicyV1 = match read_json(policy_path, MAX_POLICY_BYTES, "policy") {
        Ok(policy) => policy,
        Err(code) => return code,
    };
    let request: KeelValidateRequestV1 = match read_json(input_path, MAX_REQUEST_BYTES, "input") {
        Ok(request) => request,
        Err(code) => return code,
    };

    match keel_grammar::validate_request(&policy, &request) {
        Ok(response) => emit(&mut io::stdout().lock(), &response),
        Err(error) => fault(&format!("invalid_request: {}", error.reason)),
    }
}

/// Reads at most `limit + 1` bytes, then parses. Larger input is a fault.
fn read_json<T: DeserializeOwned>(path: &Path, limit: usize, label: &str) -> Result<T, ExitCode> {
    let bytes = read_bounded(path, limit).map_err(|error| match error {
        ReadError::Unreadable => fault(&format!("{label}_unreadable")),
        ReadError::TooLarge => fault(&format!("{label}_too_large")),
    })?;
    serde_json::from_slice(&bytes).map_err(|_| fault(&format!("{label}_invalid_json")))
}

enum ReadError {
    Unreadable,
    TooLarge,
}

fn read_bounded(path: &Path, limit: usize) -> Result<Vec<u8>, ReadError> {
    let file = File::open(path).map_err(|_| ReadError::Unreadable)?;
    let cap = u64::try_from(limit).unwrap_or(u64::MAX).saturating_add(1);
    let mut bytes = Vec::new();
    file.take(cap)
        .read_to_end(&mut bytes)
        .map_err(|_| ReadError::Unreadable)?;
    if bytes.len() > limit {
        return Err(ReadError::TooLarge);
    }
    Ok(bytes)
}

/// Writes one response. A write failure is a fault, not a panic.
fn emit<W: Write>(out: &mut W, response: &KeelSqlResponseV1) -> ExitCode {
    let Ok(text) = serde_json::to_string_pretty(response) else {
        return fault("response_encode_failed");
    };
    if writeln!(out, "{text}").and_then(|()| out.flush()).is_err() {
        return fault("stdout_write_failed");
    }
    if response.status_str() == "sql" {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// Prints one fixed diagnostic code and returns the fault exit code.
fn fault(code: &str) -> ExitCode {
    eprintln!("keel: error: {code}");
    ExitCode::from(2)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use std::io;

    use keel_core::wire::{Dialect, KeelSqlResponseV1, Provenance, RefuseReasonCode};

    use super::emit;

    /// A writer that always fails, as a closed pipe does.
    struct ClosedPipe;

    impl io::Write for ClosedPipe {
        fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
            Err(io::Error::from(io::ErrorKind::BrokenPipe))
        }

        fn flush(&mut self) -> io::Result<()> {
            Err(io::Error::from(io::ErrorKind::BrokenPipe))
        }
    }

    fn refusal() -> KeelSqlResponseV1 {
        KeelSqlResponseV1::Refuse {
            schema_version: 1,
            dialect: Dialect::DuckDb,
            reason_code: RefuseReasonCode::ParseError,
            provenance: Provenance {
                pack_id: "sql-warehouse-v1".to_owned(),
                weights_sha256: None,
                acceptance_sha256: None,
            },
        }
    }

    #[test]
    fn a_failed_stdout_write_exits_with_the_fault_code() {
        let code = emit(&mut ClosedPipe, &refusal());
        assert_eq!(code, std::process::ExitCode::from(2));
    }

    #[test]
    fn a_successful_write_keeps_the_refusal_exit_code() {
        let mut sink = Vec::new();
        let code = emit(&mut sink, &refusal());
        assert_eq!(code, std::process::ExitCode::FAILURE);
        assert!(String::from_utf8(sink).expect("utf-8").contains("refuse"));
    }
}
