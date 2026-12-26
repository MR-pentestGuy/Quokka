//! Shared low-level I/O, binary parsing, path validation, and output-sanitization utilities.
//!
//! Centralizing these primitives keeps `unsafe` memory mapping confined to a single,
//! well-documented call site and guarantees consistent bounds checking, UTF-8 handling,
//! and terminal safety across every scanner, forensics engine, and report generator.

use memmap2::Mmap;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Read;
use std::path::Path;

/// Canonical upstream project repository URL emitted in reports (SARIF, CycloneDX, Markdown).
pub const PROJECT_URL: &str = "https://github.com/MR-pentestGuy/Quokka";

/// Metadata key used on [`crate::types::Finding`] to transport statically surfaced trigger keywords.
pub const SUSPECTED_TRIGGERS_META_KEY: &str = "suspected_triggers";

/// ASCII Unit Separator (`0x1F`) used to join multiple candidate triggers inside finding metadata
/// without colliding with whitespace, punctuation, or delimiter characters inside triggers.
pub const SUSPECTED_TRIGGERS_SEP: char = '\u{1F}';

/// Maps an existing file into read-only memory without reading it onto the heap.
///
/// Centralizing `memmap2::Mmap::map` here ensures every zero-copy scanner and forensics pass
/// shares the same documented safety boundary.
///
/// # Errors
/// Returns an I/O error if the file cannot be opened or mapped (for example, on missing paths,
/// permission errors, or non-mappable special files).
pub fn mmap_readonly(path: &Path) -> std::io::Result<Mmap> {
    let file = File::open(path)?;
    mmap_readonly_file(&file)
}

/// Maps an already-open read-only [`File`] handle into memory.
///
/// # Errors
/// Returns an I/O error if the operating system rejects the `mmap` call.
pub fn mmap_readonly_file(file: &File) -> std::io::Result<Mmap> {
    // SAFETY:
    // - `file` is opened read-only and the returned `Mmap` only exposes `&[u8]`, never mutable
    //   references, so Quokka itself cannot alias or mutate the backing storage.
    // - Callers (such as `sanitize_artifact`) verify that output paths do not alias mapped inputs
    //   before opening outputs for writing.
    // - Note: On POSIX systems, an external process concurrently truncating a memory-mapped file
    //   can raise `SIGBUS`; this is an inherent OS-level precondition of `mmap` on static model
    //   artifacts on disk.
    unsafe { Mmap::map(file) }
}

/// Reads a little-endian `u16` at `offset` with overflow-safe bounds checking.
#[inline]
pub fn read_u16_le(data: &[u8], offset: usize) -> Option<u16> {
    let end = offset.checked_add(2)?;
    let slice = data.get(offset..end)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

/// Reads a little-endian `u32` at `offset` with overflow-safe bounds checking.
#[inline]
pub fn read_u32_le(data: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let slice = data.get(offset..end)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Reads a little-endian `i32` at `offset` with overflow-safe bounds checking.
#[inline]
pub fn read_i32_le(data: &[u8], offset: usize) -> Option<i32> {
    let end = offset.checked_add(4)?;
    let slice = data.get(offset..end)?;
    Some(i32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Reads a little-endian `u64` at `offset` with overflow-safe bounds checking.
#[inline]
pub fn read_u64_le(data: &[u8], offset: usize) -> Option<u64> {
    let end = offset.checked_add(8)?;
    let slice = data.get(offset..end)?;
    Some(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

/// Reads a little-endian IEEE-754 `f32` at `offset` with overflow-safe bounds checking.
#[inline]
pub fn read_f32_le(data: &[u8], offset: usize) -> Option<f32> {
    read_u32_le(data, offset).map(f32::from_bits)
}

/// Reads up to `max_bytes` from `path` and decodes the result as UTF-8 lossily.
///
/// Using lossy decoding prevents a single non-UTF-8 byte (e.g., a Latin-1 comment in a `.py`
/// file or a multi-byte character split right at `max_bytes`) from causing a read error that
/// silently skips static analysis.
///
/// # Errors
/// Returns an I/O error if opening or reading the file fails.
pub fn read_text_capped_lossy(path: &Path, max_bytes: u64) -> std::io::Result<String> {
    let file = File::open(path)?;
    let mut buf = Vec::new();
    file.take(max_bytes).read_to_end(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

/// Streams `path` in 64 KiB chunks and returns its lowercase hex-encoded SHA-256 digest.
///
/// # Errors
/// Returns an I/O error if the file cannot be opened or read.
pub fn sha256_file(path: &Path) -> std::io::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65_536];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(hex, "{:02x}", b);
    }
    Ok(hex)
}

/// Returns `true` when an untrusted artifact path attempts directory traversal, absolute path
/// access, Windows drive-letter escaping, URI scheme redirection, or NUL-byte injection.
pub fn is_unsafe_relative_path(raw_path: &str) -> bool {
    let trimmed = raw_path.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return true;
    }
    if trimmed.starts_with('/') || trimmed.starts_with('\\') || trimmed.starts_with('~') {
        return true;
    }
    if trimmed.contains("://") {
        return true;
    }
    // Reject Windows drive prefixes such as `C:\...` or `D:/...`.
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return true;
    }
    // Reject any path component equal to `..` across both Unix and Windows separators.
    trimmed.split(['/', '\\']).any(|seg| seg == "..")
}

/// Strips ANSI/OSC terminal escape sequences and control characters from untrusted text
/// before rendering it on a single terminal line (prevents CWE-150 terminal injection).
pub fn sanitize_terminal_inline(input: &str) -> String {
    sanitize_terminal_impl(input, false)
}

/// Strips ANSI/OSC terminal escape sequences and dangerous C0/C1 control characters while
/// preserving line breaks (`\n`) and horizontal tabs (`\t`) for multi-line terminal blocks.
pub fn sanitize_terminal_multiline(input: &str) -> String {
    sanitize_terminal_impl(input, true)
}

fn sanitize_terminal_impl(input: &str, allow_newlines: bool) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            // Skip CSI (`ESC [ ... final`), OSC (`ESC ] ... BEL/ST`), or 2-byte ESC sequences.
            match chars.peek().copied() {
                Some('[') => {
                    chars.next();
                    for c in chars.by_ref() {
                        if ('@'..='~').contains(&c) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    chars.next();
                    while let Some(c) = chars.next() {
                        if c == '\x07' {
                            break;
                        }
                        if c == '\x1b' && chars.peek() == Some(&'\\') {
                            chars.next();
                            break;
                        }
                    }
                }
                Some(_) => {
                    chars.next();
                }
                None => {}
            }
            continue;
        }

        if ch == '\n' || ch == '\r' || ch == '\t' {
            if allow_newlines && (ch == '\n' || ch == '\t') {
                out.push(ch);
            } else {
                out.push(' ');
            }
            continue;
        }

        // Drop all other C0/C1 control characters and DEL to keep terminal output safe.
        if ch.is_control() {
            continue;
        }
        out.push(ch);
    }
    out
}

/// Formats a byte count into a human-readable binary unit string (`B`, `KiB`, `MiB`, `GiB`, `TiB`).
pub fn human_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    const TIB: f64 = GIB * 1024.0;
    let bf = bytes as f64;
    if bf >= TIB {
        format!("{:.2} TiB", bf / TIB)
    } else if bf >= GIB {
        format!("{:.2} GiB", bf / GIB)
    } else if bf >= MIB {
        format!("{:.2} MiB", bf / MIB)
    } else if bf >= KIB {
        format!("{:.1} KiB", bf / KIB)
    } else {
        format!("{} B", bytes)
    }
}

/// Joins candidate trigger keywords using [`SUSPECTED_TRIGGERS_SEP`] for finding metadata.
pub fn encode_suspected_triggers(triggers: &[String]) -> String {
    let mut out = String::new();
    for (idx, trig) in triggers.iter().enumerate() {
        if idx > 0 {
            out.push(SUSPECTED_TRIGGERS_SEP);
        }
        out.push_str(trig);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_le_readers_handle_bounds_and_overflow() {
        let buf = [0x01u8, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08];
        assert_eq!(read_u16_le(&buf, 0), Some(0x0201));
        assert_eq!(read_u32_le(&buf, 0), Some(0x0403_0201));
        assert_eq!(read_u64_le(&buf, 0), Some(0x0807_0605_0403_0201));
        assert_eq!(read_u32_le(&buf, 6), None);
        assert_eq!(read_u64_le(&buf, usize::MAX - 2), None);
    }

    #[test]
    fn unsafe_relative_path_catches_traversals_and_accepts_normal_paths() {
        assert!(is_unsafe_relative_path("../secret.bin"));
        assert!(is_unsafe_relative_path("a/../../etc/passwd"));
        assert!(is_unsafe_relative_path("/etc/shadow"));
        assert!(is_unsafe_relative_path("C:\\Windows\\System32\\cmd.exe"));
        assert!(is_unsafe_relative_path("file:///etc/passwd"));
        assert!(is_unsafe_relative_path("foo\0bar.safetensors"));
        assert!(!is_unsafe_relative_path("model-00001-of-00002.safetensors"));
        assert!(!is_unsafe_relative_path("subdir/weights..v2.safetensors"));
    }

    #[test]
    fn terminal_sanitizer_strips_ansi_and_osc_escapes() {
        let evil = "clean\x1b[31mRED\x1b[0m \x1b]52;c;ZWFzdGVy\x07ok\nline2";
        assert_eq!(sanitize_terminal_inline(evil), "cleanRED ok line2");
        assert_eq!(sanitize_terminal_multiline(evil), "cleanRED ok\nline2");
    }

    #[test]
    fn human_bytes_scales_across_units() {
        assert_eq!(human_bytes(512), "512 B");
        assert_eq!(human_bytes(2048), "2.0 KiB");
        assert_eq!(human_bytes(5 * 1024 * 1024), "5.00 MiB");
        assert_eq!(human_bytes(2 * 1024 * 1024 * 1024), "2.00 GiB");
        assert_eq!(human_bytes(3 * 1024 * 1024 * 1024 * 1024), "3.00 TiB");
    }
}
