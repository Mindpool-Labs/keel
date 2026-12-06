//! Bounded, symlink-safe reads of release artifacts.
//!
//! The reader rejects `..` and symlinks in every directory component. It opens
//! the file once, checks that the opened handle is a regular file, and reads at
//! most `max_bytes` from that handle. The bytes that get hashed are the bytes
//! that get parsed.
//!
//! Pass a canonical directory path. A symlink in any component is rejected,
//! including a link that the operator meant as an alias.

use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Component, Path, PathBuf};

fn invalid(reason: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, reason)
}

/// Rejects `..` and any symlink in the directory path.
fn check_directory(dir: &Path) -> io::Result<()> {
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

#[cfg(unix)]
fn same_file(before: &fs::Metadata, opened: &fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    before.dev() == opened.dev() && before.ino() == opened.ino()
}

#[cfg(not(unix))]
fn same_file(_before: &fs::Metadata, _opened: &fs::Metadata) -> bool {
    true
}

/// Reads one regular file from a checked directory, at most `max_bytes` long.
///
/// # Errors
///
/// Returns an I/O error with a fixed reason when the path holds a `..` or a
/// symlink, the file is not regular, the file changes between the check and
/// the open, or the file is longer than `max_bytes`.
pub(crate) fn read_artifact(dir: &Path, name: &str, max_bytes: u64) -> io::Result<Vec<u8>> {
    check_directory(dir)?;
    let path = dir.join(name);
    let before = fs::symlink_metadata(&path)?;
    if !before.file_type().is_file() {
        return Err(invalid("artifact is not a regular file"));
    }
    let mut file = File::open(&path)?;
    let opened = file.metadata()?;
    if !opened.is_file() || !same_file(&before, &opened) {
        return Err(invalid("artifact changed while it was opened"));
    }
    if opened.len() > max_bytes {
        return Err(invalid("artifact exceeds its byte limit"));
    }
    let mut bytes = Vec::new();
    (&mut file).take(max_bytes + 1).read_to_end(&mut bytes)?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > max_bytes {
        return Err(invalid("artifact exceeds its byte limit"));
    }
    Ok(bytes)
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
    fn rejects_parent_references_in_the_directory() -> TestResult {
        let dir = scratch("parent")?;
        let name = dir.file_name().unwrap_or_default();
        fs::write(dir.join("a.bin"), b"abcd")?;
        assert!(read_artifact(&dir.join("..").join(name), "a.bin", 4).is_err());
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
