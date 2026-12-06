//! `keel-eval` command-line interface.
//!
//! `keel-eval verify-pool` checks every item of a JSONL evaluation pool and
//! writes a manifest only when the pool passes. The exit code is `0` when the
//! pool passes, `1` when the pool fails, and `2` for an input or output
//! fault. The input is read as a stream under the default pool limits.

use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use keel_eval::equiv::Limits;
use keel_eval::pool::{verify_pool_reader, PoolError, PoolLimits, PoolReport};
use keel_eval::track_s::{self, TrackSError};

#[derive(Debug, Parser)]
#[command(
    name = "keel-eval",
    version,
    about = "Sandboxed DuckDB evaluation harness for Keel"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Verify every item of a JSONL pool and write its manifest.
    VerifyPool {
        /// Path to the JSONL pool, one `PoolItemV1` per line.
        #[arg(long)]
        input: PathBuf,
        /// Path for the JSON manifest. Written only when every item passes.
        /// It must not name the input file.
        #[arg(long)]
        manifest_out: PathBuf,
    },
    /// Fit the confidence threshold on a calibration pool.
    ///
    /// Needs the `checkpoint` feature. The output path must not exist.
    FitCalibration {
        /// Release directory with `release.json`, `model.gguf`, and its files.
        #[arg(long)]
        release_dir: PathBuf,
        /// Calibration pool, JSON Lines, one `PoolItemV1` per line.
        #[arg(long)]
        pool: PathBuf,
        /// Path for the new `fit.json`.
        #[arg(long)]
        out: PathBuf,
    },
    /// Run the Track S gates once on the sealed pool.
    ///
    /// Needs the `checkpoint` feature. Both output paths must not exist. The
    /// exit code is `0` when every gate passes and `1` when a gate fails.
    RunAcceptance {
        /// Release directory with `release.json`, `model.gguf`, and its files.
        #[arg(long)]
        release_dir: PathBuf,
        /// The `fit.json` that the release was fit with.
        #[arg(long)]
        fit: PathBuf,
        /// Sealed test pool, JSON Lines, one `PoolItemV1` per line.
        #[arg(long)]
        pool: PathBuf,
        /// Path for the new `acceptance.json`.
        #[arg(long)]
        out: PathBuf,
        /// Path for the new content-free run log.
        #[arg(long)]
        run_log: PathBuf,
    },
}

fn main() -> ExitCode {
    match Cli::parse().command {
        Command::VerifyPool {
            input,
            manifest_out,
        } => verify(&input, &manifest_out),
        Command::FitCalibration {
            release_dir,
            pool,
            out,
        } => fit_calibration(&release_dir, &pool, &out),
        Command::RunAcceptance {
            release_dir,
            fit,
            pool,
            out,
            run_log,
        } => run_acceptance(&release_dir, &fit, &pool, &out, &run_log),
    }
}

fn fit_calibration(release_dir: &Path, pool: &Path, out: &Path) -> ExitCode {
    match track_s::fit_calibration(release_dir, pool, out) {
        Ok(fit) => {
            eprintln!(
                "keel-eval: fit-calibration wrote min_score_bp {} from {} items (wilson_lower_bound_bp {})",
                fit.min_score_bp, fit.calibration_items, fit.wilson_lower_bound_bp
            );
            ExitCode::SUCCESS
        }
        Err(error) => track_s_fault(&error),
    }
}

fn run_acceptance(
    release_dir: &Path,
    fit: &Path,
    pool: &Path,
    out: &Path,
    run_log: &Path,
) -> ExitCode {
    match track_s::run_acceptance(release_dir, fit, pool, out, run_log) {
        Ok(summary) if summary.passed => {
            eprintln!("keel-eval: run-acceptance passed every gate");
            ExitCode::SUCCESS
        }
        Ok(_) => {
            eprintln!("keel-eval: run-acceptance FAILED: at least one gate did not pass");
            ExitCode::FAILURE
        }
        Err(error) => track_s_fault(&error),
    }
}

/// Prints the fixed code of a Track S error. A pool that fails verification
/// exits `1`, as `verify-pool` does. Every other error exits `2`.
fn track_s_fault(error: &TrackSError) -> ExitCode {
    if *error == TrackSError::PoolFailed {
        eprintln!("keel-eval: error: {}", error.code());
        return ExitCode::FAILURE;
    }
    fault(error.code())
}

fn verify(input: &Path, manifest_out: &Path) -> ExitCode {
    if same_file(input, manifest_out) {
        return fault("manifest_out_is_input");
    }
    let Ok(file) = File::open(input) else {
        return fault("input_unreadable");
    };
    let report = verify_pool_reader(
        BufReader::new(file),
        Limits::default(),
        PoolLimits::default(),
    );
    if let Some(code) = input_fault(&report) {
        return fault(code);
    }
    if !report.passed() {
        print_failure(&report);
        return ExitCode::FAILURE;
    }

    let manifest = &report.manifest;
    let Ok(mut text) = serde_json::to_string_pretty(manifest) else {
        return fault("manifest_encode_failed");
    };
    text.push('\n');
    if write_atomic(manifest_out, &text).is_err() {
        return fault("manifest_write_failed");
    }
    eprintln!(
        "keel-eval: verify-pool passed: {} items ({} answerable, {} abstain, {} refuse), pool_sha256 {}",
        manifest.items, manifest.answerable, manifest.abstain, manifest.refuse, manifest.pool_sha256
    );
    ExitCode::SUCCESS
}

/// Returns the fault code for a pool that could not be read in full.
fn input_fault(report: &PoolReport) -> Option<&'static str> {
    match report.pool_error {
        Some(PoolError::TooLarge { .. }) => Some("input_too_large"),
        Some(PoolError::Unreadable) => Some("input_unreadable"),
        Some(PoolError::NoItems | PoolError::TooManyItems { .. } | PoolError::OutOfTime) | None => {
            None
        }
    }
}

/// Prints the pool fault and the retained failures. The text is escaped.
fn print_failure(report: &PoolReport) {
    if let Some(error) = &report.pool_error {
        eprintln!("keel-eval: verify-pool FAILED: {error}");
    } else {
        eprintln!(
            "keel-eval: verify-pool FAILED: {} of {} items failed (pool_sha256 {})",
            report.failure_count, report.manifest.items, report.manifest.pool_sha256
        );
    }
    for failure in &report.failures {
        let id = failure
            .id
            .as_deref()
            .map_or_else(|| "-".to_owned(), escape_for_terminal);
        eprintln!(
            "keel-eval:   line {} id {}: {}",
            failure.line,
            id,
            escape_for_terminal(&failure.reason)
        );
    }
    let hidden = report.failure_count.saturating_sub(report.failures.len());
    if hidden > 0 {
        eprintln!("keel-eval:   {hidden} more failures not shown");
    }
    eprintln!("keel-eval: no manifest written");
}

/// Escapes control and line-break characters, and limits the length.
///
/// An item id or reason comes from the pool file, so it can hold any text.
fn escape_for_terminal(text: &str) -> String {
    const MAX_CHARS: usize = 256;
    let mut out = String::new();
    for (index, ch) in text.chars().enumerate() {
        if index == MAX_CHARS {
            out.push_str("...");
            break;
        }
        if is_display_hazard(ch) {
            let _ = write!(out, "\\u{{{:x}}}", u32::from(ch));
        } else {
            out.push(ch);
        }
    }
    out
}

fn is_display_hazard(ch: char) -> bool {
    ch.is_control()
        || matches!(
            ch,
            '\u{2028}' | '\u{2029}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}'
        )
}

/// Returns true when `a` and `b` name the same file, by path or by inode.
fn same_file(a: &Path, b: &Path) -> bool {
    if let (Ok(left), Ok(right)) = (fs::canonicalize(a), fs::canonicalize(b)) {
        if left == right {
            return true;
        }
    }
    same_inode(a, b)
}

#[cfg(unix)]
fn same_inode(a: &Path, b: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    match (fs::metadata(a), fs::metadata(b)) {
        (Ok(left), Ok(right)) => left.dev() == right.dev() && left.ino() == right.ino(),
        _ => false,
    }
}

#[cfg(not(unix))]
fn same_inode(_a: &Path, _b: &Path) -> bool {
    false
}

/// Writes `text` to `path` through a temporary file in the same directory,
/// then renames the file into place. A failed write leaves no partial manifest.
fn write_atomic(path: &Path, text: &str) -> io::Result<()> {
    let dir = match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    let name = path.file_name().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "manifest path has no file name",
        )
    })?;
    let temp = dir.join(format!(
        ".{}.{}.tmp",
        name.to_string_lossy(),
        std::process::id()
    ));
    let result = write_and_rename(&temp, path, text);
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

fn write_and_rename(temp: &Path, path: &Path, text: &str) -> io::Result<()> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(temp)?;
    file.write_all(text.as_bytes())?;
    file.sync_all()?;
    drop(file);
    fs::rename(temp, path)
}

/// Prints one fixed diagnostic code and returns the fault exit code.
fn fault(code: &str) -> ExitCode {
    eprintln!("keel-eval: error: {code}");
    ExitCode::from(2)
}
