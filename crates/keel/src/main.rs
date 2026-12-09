//! `keel` command-line interface.
//!
//! `keel validate` runs the deterministic checks on one candidate request and
//! prints a `KeelSqlResponseV1` JSON object. The exit code is `0` for `sql`,
//! `1` for `refuse`, and `2` for input or policy faults. The binary links no
//! database engine.
//!
//! `keel verify` checks one release bundle against a pinned `acceptance.json`
//! digest. `keel sql` verifies the bundle first, then generates one response
//! with the local model. The `checkpoint` feature enables the model backend.
//!
//! Every file read stops at a byte cap. Every fault prints one fixed code on
//! stderr. The code never includes a file path or a value from the input.

use std::fs::File;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::error::ErrorKind;
use clap::{Args, Parser, Subcommand};
use keel::service::read_policy_for_release;
use keel_core::limits::MAX_REQUEST_BYTES;
use keel_core::wire::{
    KeelPolicy, KeelPolicyV1, KeelSqlRequestV1, KeelSqlResponseV1, KeelValidateRequestV1,
};
use keel_runtime::{
    prepare_request, read_checked_file, verify_release, PreparedOrRefused, PreparedRequest,
    RuntimeError, VerifiedRelease,
};
use serde::de::DeserializeOwned;
use serde_json::json;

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
        policy: PathBuf,
        /// Path to a `KeelValidateRequestV1` JSON file.
        #[arg(long)]
        input: PathBuf,
    },
    /// Verify a release bundle against a pinned `acceptance.json` digest.
    Verify {
        #[command(flatten)]
        bundle: BundleArgs,
    },
    /// Verify a release bundle, then generate one SQL response with the local model.
    Sql {
        #[command(flatten)]
        bundle: BundleArgs,
        /// Path to a `KeelPolicyV1` JSON file.
        #[arg(long)]
        policy: PathBuf,
        /// Path to a `KeelSqlRequestV1` JSON file.
        #[arg(long)]
        input: PathBuf,
    },
    /// Serve the verified release on a local Unix socket with mode `0600`.
    Daemon {
        #[command(flatten)]
        bundle: BundleArgs,
        /// Path to a `KeelPolicyV1` JSON file.
        #[arg(long)]
        policy: PathBuf,
        /// Unix socket path. It must not exist. Its parent directory must be mode `0700` or stricter.
        #[arg(long)]
        socket: PathBuf,
    },
    /// Serve the verified release as an MCP tool server over stdin and stdout.
    Mcp {
        #[command(flatten)]
        bundle: BundleArgs,
        /// Path to a `KeelPolicyV1` JSON file.
        #[arg(long)]
        policy: PathBuf,
    },
}

/// The release bundle and its pins. Every subcommand that loads a model takes these.
#[derive(Debug, Args)]
struct BundleArgs {
    /// Directory holding `release.json`, the weights, the pack, and the tokenizer.
    #[arg(long)]
    release_dir: PathBuf,
    /// Path to `acceptance.json`.
    #[arg(long)]
    acceptance: PathBuf,
    /// Path to `fit.json`.
    #[arg(long)]
    fit: PathBuf,
    /// The deployment-pinned SHA-256 of `acceptance.json`, as 64 lowercase hex characters.
    #[arg(long)]
    pinned_acceptance_sha256: String,
}

fn main() -> ExitCode {
    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(error) => return parse_fault(&error),
    };
    match cli.command {
        Command::Validate { policy, input } => validate(&policy, &input),
        Command::Verify { bundle } => verify(&bundle),
        Command::Sql {
            bundle,
            policy,
            input,
        } => sql(&bundle, &policy, &input),
        Command::Daemon {
            bundle,
            policy,
            socket,
        } => daemon(&bundle, &policy, &socket),
        Command::Mcp { bundle, policy } => mcp(&bundle, &policy),
    }
}

/// Prints help or version to stdout and returns success. Every other parse error
/// is the fixed `invalid_arguments` fault. The fault never echoes a caller argument.
fn parse_fault(error: &clap::Error) -> ExitCode {
    match error.kind() {
        ErrorKind::DisplayHelp | ErrorKind::DisplayVersion => {
            if error.print().is_ok() {
                ExitCode::SUCCESS
            } else {
                fault("stdout_write_failed")
            }
        }
        _ => fault("invalid_arguments"),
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

/// Verifies the bundle and prints a JSON summary. Exit `0` on success.
fn verify(bundle: &BundleArgs) -> ExitCode {
    let verified = match verify_bundle(bundle) {
        Ok(verified) => verified,
        Err(code) => return code,
    };
    let summary = json!({
        "verified": true,
        "pack_id": verified.release().pack_id(),
        "quantization": verified.release().quantization().as_str(),
        "release_sha256": verified.release_sha256(),
        "fit_sha256": verified.fit_sha256(),
        "acceptance_sha256": verified.acceptance_sha256(),
        "weights_sha256": verified.weights_sha256(),
        "min_score_bp": verified.fit().min_score_bp,
    });
    let Ok(text) = serde_json::to_string_pretty(&summary) else {
        return fault("response_encode_failed");
    };
    let mut out = io::stdout().lock();
    if writeln!(out, "{text}").and_then(|()| out.flush()).is_err() {
        return fault("stdout_write_failed");
    }
    ExitCode::SUCCESS
}

/// Verifies the bundle, then runs one request through the local model.
///
/// The request checks and the schema reduction run before any model weights load.
/// A refused request exits `1` without loading the model.
fn sql(bundle: &BundleArgs, policy_path: &Path, input_path: &Path) -> ExitCode {
    let verified = match verify_bundle(bundle) {
        Ok(verified) => verified,
        Err(code) => return code,
    };
    let policy: KeelPolicyV1 = match read_checked_json(policy_path, MAX_POLICY_BYTES, "policy") {
        Ok(policy) => policy,
        Err(code) => return code,
    };
    let request: KeelSqlRequestV1 = match read_checked_json(input_path, MAX_REQUEST_BYTES, "input")
    {
        Ok(request) => request,
        Err(code) => return code,
    };
    let Some(sql_pack) = verified.sql_pack() else {
        return fault("pack_kind_mismatch");
    };
    let config = verified.to_generate_config();
    let prepared = match prepare_request(sql_pack, &policy, &request, &config) {
        Ok(PreparedOrRefused::Prepared(prepared)) => *prepared,
        Ok(PreparedOrRefused::Refused(response)) => {
            return emit(&mut io::stdout().lock(), &response);
        }
        Err(error) => return runtime_fault(&error),
    };
    generate_sql(&bundle.release_dir, &verified, prepared)
}

/// Verifies the bundle and reads the kind-matched policy. Both pass before any backend loads.
fn service_inputs(
    bundle: &BundleArgs,
    policy_path: &Path,
) -> Result<(VerifiedRelease, KeelPolicy), ExitCode> {
    let verified = verify_bundle(bundle)?;
    let policy = read_policy_for_release(&verified, policy_path).map_err(fault)?;
    Ok((verified, policy))
}

#[cfg(feature = "checkpoint")]
fn daemon(bundle: &BundleArgs, policy_path: &Path, socket: &Path) -> ExitCode {
    let (verified, policy) = match service_inputs(bundle, policy_path) {
        Ok(inputs) => inputs,
        Err(code) => return code,
    };
    let mut service = match load_service(bundle, verified, policy) {
        Ok(service) => service,
        Err(code) => return code,
    };
    match keel::daemon::run(&mut service, socket) {
        Ok(()) => ExitCode::SUCCESS,
        Err(code) => fault(code),
    }
}

#[cfg(not(feature = "checkpoint"))]
fn daemon(bundle: &BundleArgs, policy_path: &Path, _socket: &Path) -> ExitCode {
    match service_inputs(bundle, policy_path) {
        Ok(_) => fault("checkpoint_feature_disabled"),
        Err(code) => code,
    }
}

#[cfg(feature = "checkpoint")]
fn mcp(bundle: &BundleArgs, policy_path: &Path) -> ExitCode {
    let (verified, policy) = match service_inputs(bundle, policy_path) {
        Ok(inputs) => inputs,
        Err(code) => return code,
    };
    let mut service = match load_service(bundle, verified, policy) {
        Ok(service) => service,
        Err(code) => return code,
    };
    let stdin = io::stdin();
    match keel::mcp::serve(&mut service, stdin.lock(), io::stdout().lock()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(_) => fault("stdio_failed"),
    }
}

#[cfg(not(feature = "checkpoint"))]
fn mcp(bundle: &BundleArgs, policy_path: &Path) -> ExitCode {
    match service_inputs(bundle, policy_path) {
        Ok(_) => fault("checkpoint_feature_disabled"),
        Err(code) => code,
    }
}

/// Loads the model for a verified release and wraps it in the shared service.
#[cfg(feature = "checkpoint")]
fn load_service(
    bundle: &BundleArgs,
    verified: VerifiedRelease,
    policy: KeelPolicy,
) -> Result<keel::service::Service<keel_runtime::gemma4::Gemma4Backend>, ExitCode> {
    use keel_runtime::gemma4::Gemma4Backend;
    use keel_runtime::PublicPrefixCacheLimits;

    let backend = Gemma4Backend::load_verified(
        &bundle.release_dir,
        &verified,
        PublicPrefixCacheLimits::default(),
    )
    .map_err(|error| runtime_fault(&error))?;
    keel::service::Service::new_with_policy(backend, verified, policy).map_err(fault)
}

/// Runs the verifier. A failure prints its fixed code and returns exit `2`.
fn verify_bundle(bundle: &BundleArgs) -> Result<VerifiedRelease, ExitCode> {
    verify_release(
        &bundle.release_dir,
        &bundle.acceptance,
        &bundle.fit,
        &bundle.pinned_acceptance_sha256,
    )
    .map_err(|error| runtime_fault(&error))
}

#[cfg(feature = "checkpoint")]
fn generate_sql(
    release_dir: &Path,
    verified: &VerifiedRelease,
    prepared: PreparedRequest,
) -> ExitCode {
    use keel_runtime::gemma4::Gemma4Backend;
    use keel_runtime::{generate_prepared, PublicPrefixCacheLimits};

    let mut backend = match Gemma4Backend::load_verified(
        release_dir,
        verified,
        PublicPrefixCacheLimits::default(),
    ) {
        Ok(backend) => backend,
        Err(error) => return runtime_fault(&error),
    };
    match generate_prepared(&mut backend, prepared) {
        Ok(response) => emit(&mut io::stdout().lock(), &response),
        Err(error) => runtime_fault(&error),
    }
}

#[cfg(not(feature = "checkpoint"))]
fn generate_sql(
    _release_dir: &Path,
    _verified: &VerifiedRelease,
    _prepared: PreparedRequest,
) -> ExitCode {
    fault("checkpoint_feature_disabled")
}

/// Reads at most `limit + 1` bytes, then parses. Larger input is a fault.
fn read_json<T: DeserializeOwned>(path: &Path, limit: usize, label: &str) -> Result<T, ExitCode> {
    let bytes = read_bounded(path, limit).map_err(|error| match error {
        ReadError::Unreadable => fault(&format!("{label}_unreadable")),
        ReadError::TooLarge => fault(&format!("{label}_too_large")),
    })?;
    serde_json::from_slice(&bytes).map_err(|_| fault(&format!("{label}_invalid_json")))
}

/// Reads one JSON file through the symlink-safe reader. Any unsafe or oversize
/// path is a fault. The parse runs on the bytes that the reader checked.
fn read_checked_json<T: DeserializeOwned>(
    path: &Path,
    limit: usize,
    label: &str,
) -> Result<T, ExitCode> {
    let cap = u64::try_from(limit).unwrap_or(u64::MAX);
    let bytes = read_checked_file(path, cap).map_err(|_| fault(&format!("{label}_unreadable")))?;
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

/// Prints the fixed code of a runtime error and returns the fault exit code.
fn runtime_fault(error: &RuntimeError) -> ExitCode {
    fault(error.code())
}

/// Prints one fixed diagnostic code and returns the fault exit code. A closed
/// stderr does not panic. The exit code is still `2`.
fn fault(code: &str) -> ExitCode {
    let _ = writeln!(io::stderr().lock(), "keel: error: {code}");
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
