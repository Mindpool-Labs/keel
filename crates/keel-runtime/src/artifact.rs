//! Bounded, symlink-safe reads of release artifacts.
//!
//! The reader rejects `..` and symlinks in every directory component. It opens
//! the file once, checks that the opened handle is a regular file, and reads at
//! most `max_bytes` from that handle. The path is checked again after the read,
//! so a file swapped during the read fails closed. A byte-read reader hashes
//! and parses the same bytes. A streamed weights file is hashed in one pass and
//! parsed in a second pass over the same handle. The handle identity and the
//! change time bind the two passes. They do not prove that the second pass
//! reads the same bytes as the first.
//!
//! On Unix the open passes `O_NOFOLLOW | O_NONBLOCK`. A symlink at the leaf
//! fails the open, and a FIFO never blocks it. Only the file type check after
//! the open decides whether the handle is a regular file.
//!
//! Pass a canonical directory path. A symlink in any component is rejected,
//! including a link that the operator meant as an alias.
//!
//! Deployment-owned policy and release directories must live on
//! deployment-controlled, non-writable storage. This reader detects a swapped
//! file. It cannot stop a writer that already holds access to the directory, or
//! a filesystem that serves different bytes on each read.

use std::fs::{self, File, Metadata};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};

use sha2::{Digest, Sha256};

/// Read size for streaming hashes. Keeps memory flat for large weights.
const HASH_CHUNK_BYTES: usize = 64 * 1024;

/// `O_NOFOLLOW | O_NONBLOCK` on macOS.
#[cfg(target_os = "macos")]
const SAFE_OPEN_FLAGS: i32 = 0x0100 | 0x0004;
/// `O_NOFOLLOW | O_NONBLOCK` on Linux.
#[cfg(target_os = "linux")]
const SAFE_OPEN_FLAGS: i32 = 0x20000 | 0x0800;
/// Other Unix targets open with no extra flags.
#[cfg(all(unix, not(any(target_os = "macos", target_os = "linux"))))]
const SAFE_OPEN_FLAGS: i32 = 0;

fn invalid(reason: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, reason)
}

/// Rejects `..` and any symlink in the directory path.
pub(crate) fn check_directory(dir: &Path) -> io::Result<()> {
    let mut current = PathBuf::new();
    for component in dir.components() {
        match component {
            Component::ParentDir => return Err(invalid("path contains a parent reference")),
            Component::Normal(_) => {
                current.push(component);
                if fs::symlink_metadata(&current)?.file_type().is_symlink() {
                    return Err(invalid("path component is a symlink"));
                }
            }
            Component::RootDir | Component::Prefix(_) | Component::CurDir => {
                current.push(component);
            }
        }
    }
    Ok(())
}

/// Checks that `dir` is a real directory with a safe path.
///
/// # Errors
///
/// Returns an I/O error when the path is unsafe or is not a directory.
pub(crate) fn check_real_directory(dir: &Path) -> io::Result<()> {
    check_directory(dir)?;
    if fs::symlink_metadata(dir)?.file_type().is_dir() {
        Ok(())
    } else {
        Err(invalid("path is not a directory"))
    }
}

#[cfg(unix)]
fn same_file(before: &Metadata, opened: &Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    before.dev() == opened.dev() && before.ino() == opened.ino()
}

#[cfg(not(unix))]
fn same_file(_before: &Metadata, _opened: &Metadata) -> bool {
    true
}

/// The inode change time, as seconds and nanoseconds. Only the kernel sets it.
#[cfg(unix)]
fn change_time(metadata: &Metadata) -> (i64, i64) {
    use std::os::unix::fs::MetadataExt;
    (metadata.ctime(), metadata.ctime_nsec())
}

#[cfg(not(unix))]
fn change_time(_metadata: &Metadata) -> (i64, i64) {
    (0, 0)
}

/// Opens a path for reading. On Unix the open refuses a symlink at the leaf and
/// never blocks on a FIFO.
#[cfg(unix)]
fn open_no_follow(path: &Path) -> io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    fs::OpenOptions::new()
        .read(true)
        .custom_flags(SAFE_OPEN_FLAGS)
        .open(path)
}

#[cfg(not(unix))]
fn open_no_follow(path: &Path) -> io::Result<File> {
    File::open(path)
}

/// Splits a file path into its directory and its file name. A bare name has the
/// directory `.`, so the checks run on the current directory.
///
/// # Errors
///
/// Returns an I/O error when the path has no UTF-8 file name.
pub(crate) fn split_path(path: &Path) -> io::Result<(PathBuf, String)> {
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| invalid("path has no file name"))?;
    let dir = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        _ => PathBuf::from("."),
    };
    Ok((dir, name.to_owned()))
}

/// True when two checked directories are the same directory.
///
/// On a non-Unix platform this returns `false`. Those platforms have no device
/// and inode numbers to compare, so no external manifest may widen the release
/// directory allowlist there.
#[cfg(unix)]
pub(crate) fn same_dir(first: &Path, second: &Path) -> io::Result<bool> {
    check_real_directory(first)?;
    check_real_directory(second)?;
    Ok(same_file(&fs::metadata(first)?, &fs::metadata(second)?))
}

/// True when two checked directories are the same directory. Always `false` on
/// a non-Unix platform, which fails closed. See the Unix version.
#[cfg(not(unix))]
pub(crate) fn same_dir(first: &Path, second: &Path) -> io::Result<bool> {
    check_real_directory(first)?;
    check_real_directory(second)?;
    Ok(false)
}

/// Returns the file name when `path` is a direct child of `dir`, otherwise `None`.
pub(crate) fn direct_child_name(path: &Path, dir: &Path) -> io::Result<Option<String>> {
    let (parent, name) = split_path(path)?;
    if same_dir(&parent, dir)? {
        Ok(Some(name))
    } else {
        Ok(None)
    }
}

/// Confirms that the path still names the file that was opened.
fn still_named(dir: &Path, name: &str, opened: &Metadata) -> io::Result<()> {
    let now = fs::symlink_metadata(dir.join(name))?;
    if now.file_type().is_file() && same_file(&now, opened) {
        Ok(())
    } else {
        Err(invalid("artifact changed while it was read"))
    }
}

/// One regular file, opened once. The handle and the identity recorded at open
/// are the only source for the bytes that a caller hashes or parses.
#[derive(Debug)]
pub(crate) struct OpenArtifact {
    file: File,
    opened: Metadata,
}

impl OpenArtifact {
    /// Opens one regular file in a checked directory. The file must hold at most
    /// `max_bytes` bytes.
    pub(crate) fn open(dir: &Path, name: &str, max_bytes: u64) -> io::Result<Self> {
        check_directory(dir)?;
        let path = dir.join(name);
        let before = fs::symlink_metadata(&path)?;
        if !before.file_type().is_file() {
            return Err(invalid("artifact is not a regular file"));
        }
        let file = open_no_follow(&path)?;
        let opened = file.metadata()?;
        if !opened.is_file() || !same_file(&before, &opened) {
            return Err(invalid("artifact changed while it was opened"));
        }
        if opened.len() > max_bytes {
            return Err(invalid("artifact exceeds its byte limit"));
        }
        Ok(Self { file, opened })
    }

    /// The open handle. The caller rewinds it before it reads.
    #[cfg(feature = "checkpoint")]
    pub(crate) fn file_mut(&mut self) -> &mut File {
        &mut self.file
    }

    /// Reads the handle from its start, at most `max_bytes` long.
    pub(crate) fn read_all(&mut self, max_bytes: u64) -> io::Result<Vec<u8>> {
        self.file.seek(SeekFrom::Start(0))?;
        let mut bytes = Vec::new();
        // Saturating: `u64::MAX` reads the whole file and never overflows.
        (&mut self.file)
            .take(max_bytes.saturating_add(1))
            .read_to_end(&mut bytes)?;
        if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > max_bytes {
            return Err(invalid("artifact exceeds its byte limit"));
        }
        Ok(bytes)
    }

    /// Streams the handle from its start through SHA-256. Returns the lowercase
    /// hex digest and the byte count. The file is never held in memory whole.
    pub(crate) fn sha256(&mut self, max_bytes: u64) -> io::Result<(String, u64)> {
        self.file.seek(SeekFrom::Start(0))?;
        let mut hasher = Sha256::new();
        let mut chunk = vec![0_u8; HASH_CHUNK_BYTES];
        let mut total: u64 = 0;
        loop {
            let read = match self.file.read(&mut chunk) {
                Ok(0) => break,
                Ok(read) => read,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error),
            };
            total += u64::try_from(read).unwrap_or(u64::MAX);
            if total > max_bytes {
                return Err(invalid("artifact exceeds its byte limit"));
            }
            hasher.update(&chunk[..read]);
        }
        Ok((hex_lower(&hasher.finalize()), total))
    }

    /// Confirms that the handle still holds the opened file, with the same device,
    /// inode, length, modification time, and change time, and that the path still
    /// names it. A user-space process cannot set the change time, so a rewrite that
    /// resets the modification time still fails this check.
    ///
    /// # Errors
    ///
    /// Returns an I/O error with a fixed reason when the file changed.
    pub(crate) fn confirm(&self, dir: &Path, name: &str) -> io::Result<()> {
        let now = self.file.metadata()?;
        let unchanged = now.is_file()
            && same_file(&now, &self.opened)
            && now.len() == self.opened.len()
            && now.modified()? == self.opened.modified()?
            && change_time(&now) == change_time(&self.opened);
        if !unchanged {
            return Err(invalid("artifact changed while it was read"));
        }
        still_named(dir, name, &self.opened)
    }
}

/// Reads one regular file from a checked directory, at most `max_bytes` long.
///
/// # Errors
///
/// Returns an I/O error with a fixed reason when the path holds a `..` or a
/// symlink, the file is not regular, the file changes during the read, or the
/// file is longer than `max_bytes`.
pub(crate) fn read_artifact(dir: &Path, name: &str, max_bytes: u64) -> io::Result<Vec<u8>> {
    let mut artifact = OpenArtifact::open(dir, name, max_bytes)?;
    let bytes = artifact.read_all(max_bytes)?;
    artifact.confirm(dir, name)?;
    Ok(bytes)
}

/// Reads one regular file by path, at most `max_bytes` long. The same checks as
/// the release loader apply to every component of the path.
///
/// # Errors
///
/// Returns an I/O error with a fixed reason when the path is unsafe, the file
/// is not regular, or the file is longer than `max_bytes`.
pub fn read_checked_file(path: &Path, max_bytes: u64) -> io::Result<Vec<u8>> {
    let (dir, name) = split_path(path)?;
    read_artifact(&dir, &name, max_bytes)
}

/// Streams one regular file through SHA-256 and returns the lowercase hex digest
/// and the byte count. The file is never held in memory whole.
///
/// # Errors
///
/// Returns an I/O error with a fixed reason under the same rules as
/// [`read_artifact`].
pub(crate) fn hash_artifact(dir: &Path, name: &str, max_bytes: u64) -> io::Result<(String, u64)> {
    let mut artifact = OpenArtifact::open(dir, name, max_bytes)?;
    let digest = artifact.sha256(max_bytes)?;
    artifact.confirm(dir, name)?;
    Ok(digest)
}

fn hex_lower(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(char::from(DIGITS[usize::from(byte >> 4)]));
        out.push(char::from(DIGITS[usize::from(byte & 0x0f)]));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn scratch(tag: &str) -> Result<PathBuf, Box<dyn std::error::Error>> {
        let dir = std::env::temp_dir().join(format!("keel-artifact-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir)?;
        Ok(dir.canonicalize()?)
    }

    #[test]
    fn reads_a_regular_file_within_the_limit() -> TestResult {
        let dir = scratch("ok")?;
        fs::write(dir.join("a.bin"), b"abcd")?;
        assert_eq!(read_artifact(&dir, "a.bin", 4)?, b"abcd");
        Ok(())
    }

    #[test]
    fn rejects_a_file_one_byte_over_the_limit() -> TestResult {
        let dir = scratch("over")?;
        fs::write(dir.join("a.bin"), b"abcde")?;
        assert!(read_artifact(&dir, "a.bin", 4).is_err());
        Ok(())
    }

    #[test]
    fn a_u64_max_limit_reads_the_file_without_overflow() -> TestResult {
        let dir = scratch("u64-max")?;
        fs::write(dir.join("a.bin"), b"abcd")?;
        assert_eq!(read_artifact(&dir, "a.bin", u64::MAX)?, b"abcd");
        Ok(())
    }

    #[test]
    fn rejects_parent_references_in_the_directory() -> TestResult {
        let dir = scratch("parent")?;
        let name = dir.file_name().unwrap_or_default();
        fs::write(dir.join("a.bin"), b"abcd")?;
        assert!(read_artifact(&dir.join("..").join(name), "a.bin", 4).is_err());
        Ok(())
    }

    #[test]
    fn streamed_hash_matches_the_bytes_and_counts_them() -> TestResult {
        let dir = scratch("hash")?;
        fs::write(dir.join("a.bin"), b"abcd")?;
        let (digest, len) = hash_artifact(&dir, "a.bin", 16)?;
        assert_eq!(len, 4);
        assert_eq!(digest, keel_core::hash::sha256_hex(b"abcd"));
        Ok(())
    }

    #[test]
    fn streamed_hash_rejects_a_file_over_the_limit() -> TestResult {
        let dir = scratch("hash-over")?;
        fs::write(dir.join("a.bin"), b"abcde")?;
        assert!(hash_artifact(&dir, "a.bin", 4).is_err());
        Ok(())
    }

    #[test]
    fn open_artifact_hash_then_read_sees_the_same_bytes() -> TestResult {
        let dir = scratch("handle")?;
        fs::write(dir.join("a.bin"), b"abcd")?;
        let mut artifact = OpenArtifact::open(&dir, "a.bin", 16)?;
        let (digest, len) = artifact.sha256(16)?;
        assert_eq!(len, 4);
        assert_eq!(digest, keel_core::hash::sha256_hex(b"abcd"));
        assert_eq!(artifact.read_all(16)?, b"abcd");
        artifact.confirm(&dir, "a.bin")?;
        Ok(())
    }

    #[test]
    fn read_checked_file_reads_a_canonical_absolute_path() -> TestResult {
        let dir = scratch("bare")?;
        fs::write(dir.join("a.bin"), b"abcd")?;
        assert_eq!(read_checked_file(&dir.join("a.bin"), 4)?, b"abcd");
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn rejects_a_symlinked_file() -> TestResult {
        let dir = scratch("link-file")?;
        fs::write(dir.join("real.bin"), b"abcd")?;
        std::os::unix::fs::symlink(dir.join("real.bin"), dir.join("link.bin"))?;
        assert!(read_artifact(&dir, "link.bin", 16).is_err());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn the_open_refuses_a_symlink_at_the_leaf() -> TestResult {
        let dir = scratch("nofollow")?;
        fs::write(dir.join("real.bin"), b"abcd")?;
        std::os::unix::fs::symlink(dir.join("real.bin"), dir.join("link.bin"))?;
        assert!(open_no_follow(&dir.join("link.bin")).is_err());
        assert!(open_no_follow(&dir.join("real.bin")).is_ok());
        Ok(())
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn the_open_does_not_block_on_a_fifo() -> TestResult {
        let dir = scratch("fifo")?;
        let fifo = dir.join("pipe.bin");
        let status = std::process::Command::new("mkfifo").arg(&fifo).status()?;
        assert!(status.success());
        let file = open_no_follow(&fifo)?;
        assert!(!file.metadata()?.is_file());
        assert!(read_artifact(&dir, "pipe.bin", 16).is_err());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn rejects_a_symlinked_directory_component() -> TestResult {
        let dir = scratch("link-dir")?;
        let real = dir.join("real");
        fs::create_dir_all(&real)?;
        fs::write(real.join("a.bin"), b"abcd")?;
        let alias = dir.join("alias");
        std::os::unix::fs::symlink(&real, &alias)?;
        assert!(read_artifact(&alias, "a.bin", 16).is_err());
        Ok(())
    }

    #[test]
    fn rejects_a_directory_named_as_the_artifact() -> TestResult {
        let dir = scratch("dir-as-file")?;
        fs::create_dir_all(dir.join("sub"))?;
        assert!(read_artifact(&dir, "sub", 16).is_err());
        Ok(())
    }
}
