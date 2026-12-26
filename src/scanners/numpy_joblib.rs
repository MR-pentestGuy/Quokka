//! NumPy (`.npy`, `.npz`) and compressed Pickle / Joblib (`.pkl`, `.joblib`, `.dill`,
//! `.cloudpickle`) security scanner.
//!
//! NumPy and scikit-learn model artifacts are frequently assumed to be inert numerical arrays,
//! yet both formats carry high-severity arbitrary code execution vectors:
//!
//! - **NumPy `.npy` object arrays (`QK-NPY-001`)**: `.npy` format v1/v2/v3 headers embed a Python
//!   dictionary (`{'descr': ..., 'fortran_order': ..., 'shape': ...}`). Whenever any scalar or
//!   structured field uses an object dtype (`|O`, `<O`, `>O`, `=O`, `O`, `O8`, `object`), the
//!   payload is actually a raw Python **pickle** stream executed upon `numpy.load(..., allow_pickle=True)`.
//!   Quokka flags the object dtype and immediately feeds the payload into the Pickle symbolic VM
//!   ([`crate::scanners::pickle::scan_pickle_bytes`]).
//! - **NumPy `.npz` archives**: ZIP bundles of `.npy` arrays checked for duplicate-entry
//!   shadowing, trailing polyglots, ZipSlip traversal paths, embedded pickles, and unexpected
//!   executable/script members.
//! - **Compressed Pickle / Joblib streams**: automatically detects and safely unwraps gzip
//!   (`1F 8B`), RFC 1950 zlib, zstd (`28 B5 2F FD`), bzip2 (`BZh1..9`), xz (`\xFD7zXZ\0`), and
//!   legacy lzma (`FORMAT_ALONE`) streams with a bounded 64 MiB cap and decompression-bomb
//!   detection (`QK-BIN-002`).

use crate::io_util::{
    is_unsafe_relative_path, mmap_readonly, read_u16_le, read_u32_le, read_u64_le,
};
use crate::scanners::binary::scan_magic_signatures;
use crate::scanners::lzma::{decompress_lzma_alone_bounded, decompress_xz_bounded};
use crate::scanners::pickle::scan_pickle_bytes;
use crate::scanners::pytorch::check_zip_duplicate_entries_and_polyglots;
use crate::types::{Confidence, Finding, Severity, ThreatCategory};
use regex::Regex;
use std::fs::File;
use std::io::{Cursor, Read};
use std::path::Path;
use std::sync::OnceLock;

/// Safe decompression and file-read cap (64 MiB) to defend against compression bombs.
const MAX_DECOMPRESSED_BYTES: u64 = 64 * 1024 * 1024;

/// `usize` alias for [`MAX_DECOMPRESSED_BYTES`] used by in-memory bounded decompressors.
const MAX_JOBLIB_DECOMPRESSED: usize = MAX_DECOMPRESSED_BYTES as usize;

/// Scans a NumPy `.npy` file on disk by reading up to 64 MiB and delegating to
/// [`scan_npy_bytes`].
pub fn scan_npy_file(path: &Path, display_loc: &str) -> Vec<Finding> {
    let Ok(bytes) = read_bounded(path, MAX_DECOMPRESSED_BYTES) else {
        return Vec::new();
    };
    scan_npy_bytes(&bytes, display_loc)
}

/// Scans an in-memory NumPy `.npy` buffer.
///
/// Parses the NumPy magic (`\x93NUMPY`), format major version (1, 2, or 3), and header dict
/// length (`u16` LE for v1; `u32` LE for v2/v3). If the `descr` metadata declares an object
/// dtype (`'|O'`, `'<O'`, `'>O'`, `'=O'`, `'O'`, `'O8'`, `'object'`, including inside structured
/// dtypes), emits `QK-NPY-001` and analyzes the trailing payload through the Pickle VM scanner.
pub fn scan_npy_bytes(data: &[u8], display_loc: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    // Layout: [0..6] = "\x93NUMPY", [6] = major, [7] = minor,
    //         v1: [8..10] = u16 header_len, [10..] = ASCII/UTF-8 header dict
    //         v2/v3: [8..12] = u32 header_len, [12..] = header dict
    if data.len() < 12 || &data[0..6] != b"\x93NUMPY" {
        return findings;
    }

    let major = data[6];
    let (header_len, header_start) = if major == 1 {
        let Some(len) = read_u16_le(data, 8) else {
            return findings;
        };
        (len as usize, 10usize)
    } else if major == 2 || major == 3 {
        let Some(len) = read_u32_le(data, 8) else {
            return findings;
        };
        (len as usize, 12usize)
    } else {
        return findings;
    };

    let Some(payload_start) = header_start.checked_add(header_len) else {
        return findings;
    };
    if payload_start > data.len() {
        return findings;
    }

    let header_str = String::from_utf8_lossy(&data[header_start..payload_start]);
    if header_has_object_dtype(&header_str) {
        findings.push(Finding::new(
            "QK-NPY-001",
            "NumPy Object Array (dtype='O') Requires Unsafe Pickle Deserialization",
            Severity::High,
            Confidence::Deterministic,
            ThreatCategory::ArbitraryCodeExecution,
            display_loc,
            "This .npy file stores Python objects via pickle rather than numeric arrays. Loading with numpy.load(..., allow_pickle=True) executes embedded pickle bytecode.",
            format!("NumPy header: {}", header_str.trim()),
            "Inspect the embedded pickle findings below and re-save numeric weights without object dtypes.",
        ));

        let pickle_payload = &data[payload_start..];
        findings.extend(scan_pickle_bytes(
            pickle_payload,
            &format!("{}::npy_object_pickle", display_loc),
        ));
    }

    findings
}

/// Returns `true` when a `.npy` header dictionary declares any scalar or structured Python
/// object dtype (`|O`, `<O`, `>O`, `=O`, `O`, `O8`, `object`, or comma-delimited object fields).
fn header_has_object_dtype(header_str: &str) -> bool {
    static NPY_OBJECT_DTYPE_RE: OnceLock<Regex> = OnceLock::new();
    let re = NPY_OBJECT_DTYPE_RE.get_or_init(|| {
        // Matches quoted or comma-delimited NumPy object dtype descriptors in both scalar
        // (`'descr': '<O'`) and structured (`'descr': [('x', '<f4'), ('obj', 'O8')]`) headers
        // without matching ordinary numeric/string codes (`<f4`, `|S16`, `<U32`) or field names.
        Regex::new(r#"(?:['"]|,\s*)(?:[|<>=]?O\d*|object)(?:['"]|\s*,)"#)
            .expect("valid static regex")
    });
    re.is_match(header_str)
}

/// Scans a NumPy `.npz` archive (ZIP bundle of `.npy` arrays) for duplicate-entry shadowing,
/// trailing polyglots, ZipSlip traversal paths, embedded pickles, unexpected executable/script
/// members, and object-dtype `.npy` arrays.
pub fn scan_npz_file(path: &Path, display_loc: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    let Ok(mmap) = mmap_readonly(path) else {
        return findings;
    };

    findings.extend(check_zip_duplicate_entries_and_polyglots(
        &mmap,
        display_loc,
    ));

    let cursor = Cursor::new(&mmap[..]);
    let Ok(mut archive) = zip::ZipArchive::new(cursor) else {
        return findings;
    };

    for i in 0..archive.len() {
        let Ok(mut entry) = archive.by_index(i) else {
            continue;
        };
        let name = entry.name().to_string();
        let member_loc = format!("{}::{}", display_loc, name);
        let lower = name.to_lowercase();

        // Catch ZipSlip path traversal, absolute paths, Windows drive letters, URIs, and NULs.
        if is_unsafe_relative_path(&name) {
            findings.push(Finding::new(
                "QK-NPY-001",
                format!("ZipSlip Path Traversal Entry in .npz Archive ('{}')", name),
                Severity::Critical,
                Confidence::Deterministic,
                ThreatCategory::PathTraversal,
                &member_loc,
                "NumPy .npz archive contains a member path attempting directory traversal or host-filesystem escape.",
                format!("Archive entry: '{}'", name),
                "Do NOT extract or load untrusted .npz archives containing unsafe member paths.",
            ));
        }

        if lower.ends_with(".npy") {
            let mut buf = Vec::new();
            if (&mut entry)
                .take(MAX_DECOMPRESSED_BYTES)
                .read_to_end(&mut buf)
                .is_ok()
            {
                findings.extend(scan_npy_bytes(&buf, &member_loc));
            }
        } else if lower.ends_with(".pkl") || lower.ends_with(".pickle") {
            let mut buf = Vec::new();
            if (&mut entry)
                .take(MAX_DECOMPRESSED_BYTES)
                .read_to_end(&mut buf)
                .is_ok()
            {
                findings.extend(scan_pickle_bytes(&buf, &member_loc));
            }
        } else if lower.ends_with(".py")
            || lower.ends_with(".sh")
            || lower.ends_with(".bash")
            || lower.ends_with(".bat")
            || lower.ends_with(".ps1")
            || lower.ends_with(".so")
            || lower.ends_with(".dll")
            || lower.ends_with(".dylib")
            || lower.ends_with(".exe")
        {
            findings.push(Finding::new(
                "QK-BIN-001",
                format!("Unexpected Code/Binary Member Inside .npz Archive ('{}')", name),
                Severity::Critical,
                Confidence::Deterministic,
                ThreatCategory::PolyglotPayload,
                &member_loc,
                "NumPy .npz archive contains an unexpected script or executable binary outside normal .npy array members.",
                format!("Entry: '{}'", name),
                "Quarantine this .npz archive and verify why executable code was bundled.",
            ));
        }
    }

    findings
}

/// Scans `.pkl`, `.pickle`, `.joblib`, `.dill`, or `.cloudpickle` files on disk, reading up to
/// 64 MiB and delegating to [`scan_pickle_or_joblib_bytes`].
pub fn scan_pickle_or_joblib_file(path: &Path, display_loc: &str) -> Vec<Finding> {
    let Ok(raw) = read_bounded(path, MAX_DECOMPRESSED_BYTES) else {
        return Vec::new();
    };
    scan_pickle_or_joblib_bytes(&raw, display_loc)
}

/// Scans an in-memory Pickle, Joblib, Dill, or Cloudpickle payload, automatically unwrapping
/// gzip, RFC 1950 zlib, zstd, bzip2, xz, and legacy lzma (`FORMAT_ALONE`) compression streams
/// with decompression-bomb protection before invoking the Pickle VM scanner.
pub fn scan_pickle_or_joblib_bytes(raw: &[u8], display_loc: &str) -> Vec<Finding> {
    if raw.len() < 4 {
        return Vec::new();
    }

    // 1. Gzip-compressed joblib/pickle (`1F 8B`).
    if raw.len() >= 10 && raw[0] == 0x1F && raw[1] == 0x8B {
        let decoder = flate2::read::GzDecoder::new(Cursor::new(raw));
        return scan_decompressed_reader(decoder, raw.len() as u64, "gzip", display_loc);
    }

    // 2. Zstd-compressed pickle/joblib (`28 B5 2F FD`).
    if &raw[..4] == b"\x28\xB5\x2F\xFD" {
        if let Ok(decoder) = ruzstd::StreamingDecoder::new(Cursor::new(raw)) {
            return scan_decompressed_reader(decoder, raw.len() as u64, "zstd", display_loc);
        }
    }

    // 3. Bzip2-compressed joblib (`BZh` + block-size level `'1'..='9'`).
    if raw.len() >= 10 && &raw[..3] == b"BZh" && (b'1'..=b'9').contains(&raw[3]) {
        let decoder = bzip2::read::BzDecoder::new(Cursor::new(raw));
        return scan_decompressed_reader(decoder, raw.len() as u64, "bzip2", display_loc);
    }

    // 4. XZ-compressed joblib (`\xFD7zXZ\0` / LZMA2).
    if raw.len() >= 12 && &raw[..6] == b"\xFD7zXZ\0" {
        if let Some((out, truncated)) = decompress_xz_bounded(raw, MAX_JOBLIB_DECOMPRESSED) {
            return scan_decompressed_buffer(&out, truncated, raw.len() as u64, "xz", display_loc);
        }
        return Vec::new();
    }

    // 5. Zlib-compressed joblib (any valid RFC 1950 CMF/FLG header).
    //    Because some RFC 1950 header pairs (e.g. `0x28 0x53` = `(S`) can collide with raw
    //    Protocol 0 pickle opcodes, fall through to raw pickle scanning if zlib decoding fails
    //    immediately with zero output bytes.
    if raw.len() >= 6 && is_valid_zlib_header(raw[0], raw[1]) {
        let decoder = flate2::read::ZlibDecoder::new(Cursor::new(raw));
        if let Some((out, truncated)) = decompress_reader_bounded(decoder, MAX_JOBLIB_DECOMPRESSED)
        {
            if !out.is_empty() || truncated {
                return scan_decompressed_buffer(
                    &out,
                    truncated,
                    raw.len() as u64,
                    "zlib",
                    display_loc,
                );
            }
        }
    }

    // 6. Legacy LZMA-compressed joblib (`FORMAT_ALONE`: props < 225, plausible dict size,
    //    uncompressed size `u64::MAX` or `< 4 GiB`, followed by `0x00` range-coder init byte).
    if is_plausible_lzma_alone_header(raw) {
        if let Some((out, truncated)) = decompress_lzma_alone_bounded(raw, MAX_JOBLIB_DECOMPRESSED)
        {
            if !out.is_empty() || truncated {
                return scan_decompressed_buffer(
                    &out,
                    truncated,
                    raw.len() as u64,
                    "lzma",
                    display_loc,
                );
            }
        }
    }

    // 7. Raw uncompressed pickle / joblib stream.
    scan_joblib_pickle_payload(raw, display_loc)
}

/// Returns `true` when `(cmf, flg)` forms a valid RFC 1950 zlib stream header (Deflate method 8,
/// window size `<= 32 KiB`, and 16-bit header check divisible by 31).
fn is_valid_zlib_header(cmf: u8, flg: u8) -> bool {
    (cmf & 0x0F) == 8 && (cmf >> 4) <= 7 && (((cmf as u16) * 256 + (flg as u16)) % 31 == 0)
}

/// Heuristically validates whether `raw` begins with a legacy LZMA1 `FORMAT_ALONE` header
/// without colliding with raw Pickle Protocol 0–5 streams.
fn is_plausible_lzma_alone_header(raw: &[u8]) -> bool {
    if raw.len() < 18 {
        return false;
    }
    let props = raw[0];
    if props >= 225 {
        return false;
    }
    let Some(dict_size) = read_u32_le(raw, 1) else {
        return false;
    };
    let plausible_dict = (4096..=(1 << 30)).contains(&dict_size)
        && (dict_size.is_power_of_two()
            || (dict_size % 3 == 0 && (dict_size / 3).is_power_of_two()));
    if !plausible_dict {
        return false;
    }
    let Some(uncomp_size) = read_u64_le(raw, 5) else {
        return false;
    };
    let plausible_size = uncomp_size == u64::MAX || uncomp_size < 4 * 1024 * 1024 * 1024;
    if !plausible_size {
        return false;
    }
    raw[13] == 0x00
}

fn decompress_reader_bounded<R: Read>(reader: R, max_out: usize) -> Option<(Vec<u8>, bool)> {
    let mut out = Vec::new();
    let limit = (max_out as u64).saturating_add(1);
    let res = reader.take(limit).read_to_end(&mut out);
    if res.is_err() && out.is_empty() {
        return None;
    }
    let truncated = out.len() > max_out;
    if truncated {
        out.truncate(max_out);
    }
    Some((out, truncated))
}

fn scan_decompressed_reader<R: Read>(
    reader: R,
    compressed_len: u64,
    codec: &str,
    display_loc: &str,
) -> Vec<Finding> {
    let Some((out, truncated)) = decompress_reader_bounded(reader, MAX_JOBLIB_DECOMPRESSED) else {
        return Vec::new();
    };
    scan_decompressed_buffer(&out, truncated, compressed_len, codec, display_loc)
}

fn scan_decompressed_buffer(
    out: &[u8],
    truncated: bool,
    compressed_len: u64,
    codec: &str,
    display_loc: &str,
) -> Vec<Finding> {
    let mut findings = Vec::new();
    let out_len = out.len() as u64;
    let ratio = out_len / compressed_len.max(1);

    // Flag BOTH cap-hitting streams (e.g. a 2 MiB bomb expanding past 64 MiB where 64/2 < 100)
    // AND high-expansion-ratio streams (> 100x) as decompression bombs.
    if truncated || out_len > compressed_len.saturating_mul(100) {
        let detail = if truncated {
            format!(
                "codec={}, compressed={} bytes, exceeded {} MiB cap (ratio >={}x)",
                codec,
                compressed_len,
                MAX_JOBLIB_DECOMPRESSED / (1024 * 1024),
                ratio
            )
        } else {
            format!(
                "codec={}, compressed={} bytes, decompressed={} bytes (ratio {}x > 100x)",
                codec, compressed_len, out_len, ratio
            )
        };
        findings.push(Finding::new(
            "QK-BIN-002",
            format!("Decompression Bomb Detected ({} stream)", codec),
            Severity::High,
            Confidence::Deterministic,
            ThreatCategory::IntegrityViolation,
            display_loc,
            "Compressed pickle/joblib artifact exceeds safe decompression limits or exhibits an extreme expansion ratio.",
            detail,
            "Do not decompress or load this artifact.",
        ));
    }

    findings.extend(scan_joblib_pickle_payload(
        out,
        &format!("{}::{}->pickle", display_loc, codec),
    ));
    findings
}

/// Scans a pickle payload (raw or unwrapped from a Joblib container) and filters spurious
/// `QK-PKL-004` "Trailing Data After Pickle STOP Opcode" alerts ONLY for benign
/// `joblib.numpy_pickle.NumpyArrayWrapper` streams followed strictly by raw numeric array bytes.
///
/// Genuine trailing polyglot headers (ELF/PE/Mach-O/ZIP/7z/shebang), stacked pickles, and any
/// stream containing RCE or gadget findings are never suppressed.
fn scan_joblib_pickle_payload(data: &[u8], location: &str) -> Vec<Finding> {
    let mut findings = scan_pickle_bytes(data, location);

    let has_rce_or_gadget = findings.iter().any(|f| {
        matches!(
            f.rule_id.as_str(),
            "QK-PKL-001" | "QK-PKL-002" | "QK-PKL-003"
        )
    });

    // Locate any `QK-PKL-004` trailing-bytes finding produced at a `STOP` opcode offset.
    let stop_offset = findings
        .iter()
        .find(|f| f.rule_id == "QK-PKL-004" && f.title == "Trailing Data After Pickle STOP Opcode")
        .and_then(|f| f.byte_offset)
        .map(|o| o as usize);

    let Some(stop_off) = stop_offset else {
        return findings;
    };

    let prefix = data.get(..=stop_off).unwrap_or(&[]);
    let trailing = data.get(stop_off.saturating_add(1)..).unwrap_or(&[]);

    // Always inspect the trailing region for embedded polyglot executables/archives or padded
    // stacked pickle streams.
    let trailing_magic = scan_magic_signatures(trailing, stop_off.saturating_add(1) as u64);
    for h in &trailing_magic {
        findings.push(
            Finding::new(
                "QK-BIN-001",
                format!("Trailing Polyglot {} After Pickle STOP", h.kind),
                Severity::Critical,
                Confidence::Deterministic,
                ThreatCategory::PolyglotPayload,
                location,
                "Executable or archive signature found in trailing bytes after Pickle STOP.",
                h.detail.clone(),
                "Quarantine this Pickle/Joblib artifact immediately.",
            )
            .with_offset(stop_off.saturating_add(1).saturating_add(h.offset) as u64),
        );
    }

    let stacked_pickle_slice = find_stacked_pickle_in_trailing(trailing);
    if let Some((rel_off, stacked)) = stacked_pickle_slice {
        findings.extend(scan_pickle_bytes(
            stacked,
            &format!(
                "{}::trailing_pickle@0x{:x}",
                location,
                stop_off + 1 + rel_off
            ),
        ));
    }

    // Suppress spurious `QK-PKL-004` trailing-bytes warning ONLY for clean Joblib
    // `NumpyArrayWrapper` streams with zero RCE/gadgets, zero magic polyglots, and zero
    // stacked pickles in the trailing region.
    let is_joblib_array_wrapper = contains_subslice(prefix, b"joblib.numpy_pickle")
        && (contains_subslice(prefix, b"NumpyArrayWrapper")
            || contains_subslice(prefix, b"NDArrayWrapper"));

    if is_joblib_array_wrapper
        && !has_rce_or_gadget
        && trailing_magic.is_empty()
        && stacked_pickle_slice.is_none()
    {
        findings.retain(|f| {
            !(f.rule_id == "QK-PKL-004" && f.title == "Trailing Data After Pickle STOP Opcode")
        });
    }

    findings
}

/// Detects whether a trailing byte slice after `STOP` begins (optionally after NUL/whitespace
/// padding) with a stacked Pickle stream (Protocol 0 `GLOBAL` or Protocol 2–5 `PROTO`).
fn find_stacked_pickle_in_trailing(trailing: &[u8]) -> Option<(usize, &[u8])> {
    let skip = trailing
        .iter()
        .position(|&b| b != 0 && !b.is_ascii_whitespace())?;
    let trimmed = &trailing[skip..];

    // Protocol 2..=5 header (`0x80 <proto>`) followed by a valid starter opcode.
    if trimmed.len() >= 3
        && trimmed[0] == 0x80
        && (2..=5).contains(&trimmed[1])
        && matches!(
            trimmed[2],
            0x95 | b'c' | b'(' | b'}' | b']' | 0x8C | b'X' | b'K' | b'N' | b'I'
        )
    {
        return Some((skip, trimmed));
    }

    // Protocol 0 `GLOBAL` (`c<module>\n<name>\n`) or `MARK` + `GLOBAL` (`(c...`).
    let candidate = if trimmed.starts_with(b"(c") {
        &trimmed[1..]
    } else {
        trimmed
    };
    if candidate.starts_with(b"c") && looks_like_proto0_global(candidate) {
        return Some((skip, trimmed));
    }

    None
}

fn looks_like_proto0_global(slice: &[u8]) -> bool {
    let rest = &slice[1..slice.len().min(256)];
    let Some(nl1) = rest.iter().position(|&b| b == b'\n') else {
        return false;
    };
    if nl1 == 0 || nl1 > 80 {
        return false;
    }
    let module = &rest[..nl1];
    if !module
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.')
    {
        return false;
    }
    let after1 = &rest[nl1 + 1..];
    let Some(nl2) = after1.iter().position(|&b| b == b'\n') else {
        return false;
    };
    if nl2 == 0 || nl2 > 80 {
        return false;
    }
    let name = &after1[..nl2];
    name.iter().all(|&b| b.is_ascii_alphanumeric() || b == b'_')
}

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
}

fn read_bounded(path: &Path, cap: u64) -> std::io::Result<Vec<u8>> {
    let f = File::open(path)?;
    let mut buf = Vec::new();
    f.take(cap).read_to_end(&mut buf)?;
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Genuine Python `lzma.compress(evil_pickle, format=lzma.FORMAT_XZ)` (`os.system`).
    const EVIL_PICKLE_XZ: &[u8] = &[
        253, 55, 122, 88, 90, 0, 0, 4, 230, 214, 180, 70, 2, 0, 33, 1, 22, 0, 0, 0, 116, 47, 229,
        163, 224, 0, 255, 0, 99, 93, 0, 64, 0, 139, 37, 110, 191, 112, 248, 175, 250, 250, 24, 185,
        232, 2, 141, 60, 223, 254, 123, 120, 77, 231, 30, 123, 30, 38, 33, 36, 221, 16, 255, 71,
        54, 18, 199, 131, 98, 126, 215, 222, 138, 195, 61, 184, 212, 207, 128, 136, 235, 166, 203,
        251, 75, 106, 199, 141, 11, 232, 104, 182, 91, 254, 35, 46, 99, 28, 138, 99, 56, 165, 76,
        236, 192, 96, 220, 154, 197, 29, 197, 181, 180, 59, 49, 208, 185, 126, 138, 200, 92, 208,
        93, 64, 218, 185, 106, 97, 197, 0, 0, 0, 229, 29, 188, 95, 34, 182, 86, 84, 0, 1, 127, 128,
        2, 0, 0, 0, 208, 19, 206, 34, 177, 196, 103, 251, 2, 0, 0, 0, 0, 4, 89, 90,
    ];

    /// Genuine Python `lzma.compress(evil_pickle, format=lzma.FORMAT_ALONE)` (`os.system`).
    const EVIL_PICKLE_ALONE: &[u8] = &[
        93, 0, 0, 128, 0, 255, 255, 255, 255, 255, 255, 255, 255, 0, 64, 0, 139, 37, 110, 191, 112,
        248, 175, 250, 250, 24, 185, 232, 2, 141, 60, 223, 254, 123, 120, 77, 231, 30, 123, 30, 38,
        33, 36, 221, 16, 255, 71, 54, 18, 199, 131, 98, 126, 215, 222, 138, 195, 61, 184, 212, 207,
        128, 136, 235, 166, 203, 251, 75, 106, 199, 141, 11, 232, 104, 182, 91, 254, 35, 46, 99,
        28, 138, 99, 56, 165, 76, 236, 192, 96, 220, 154, 197, 29, 197, 181, 180, 59, 49, 208, 185,
        126, 138, 200, 92, 208, 93, 64, 218, 185, 109, 241, 165, 161, 255, 255, 42, 156, 0, 0,
    ];

    /// Genuine Python `bz2.compress(evil_pickle)` (`os.system`).
    const EVIL_PICKLE_BZ2: &[u8] = &[
        66, 90, 104, 57, 49, 65, 89, 38, 83, 89, 238, 26, 214, 110, 0, 0, 127, 251, 192, 80, 80,
        64, 8, 64, 65, 254, 16, 16, 64, 174, 110, 223, 38, 66, 0, 32, 0, 148, 9, 42, 128, 102, 83,
        98, 158, 163, 35, 4, 13, 15, 106, 131, 37, 52, 208, 0, 0, 208, 0, 52, 45, 64, 172, 21, 16,
        98, 66, 11, 107, 7, 78, 28, 39, 95, 122, 106, 152, 203, 36, 56, 130, 132, 32, 40, 8, 241,
        4, 246, 187, 98, 37, 218, 252, 49, 203, 6, 23, 145, 122, 23, 209, 48, 168, 43, 44, 208, 83,
        21, 229, 180, 22, 151, 58, 161, 51, 72, 79, 20, 114, 21, 49, 20, 35, 57, 198, 167, 116,
        145, 74, 218, 216, 10, 19, 19, 146, 144, 171, 226, 207, 119, 241, 119, 36, 83, 133, 9, 14,
        225, 173, 102, 224,
    ];

    /// Genuine Python `lzma.compress(benign_ordered_dict, format=lzma.FORMAT_XZ)`.
    const BENIGN_PICKLE_XZ: &[u8] = &[
        253, 55, 122, 88, 90, 0, 0, 4, 230, 214, 180, 70, 2, 0, 33, 1, 22, 0, 0, 0, 116, 47, 229,
        163, 224, 0, 235, 0, 80, 93, 0, 64, 0, 136, 20, 171, 188, 158, 246, 162, 79, 247, 114, 42,
        99, 44, 41, 147, 172, 59, 149, 32, 125, 251, 82, 62, 249, 69, 193, 229, 110, 14, 56, 80,
        249, 63, 76, 253, 30, 188, 140, 191, 209, 24, 162, 143, 46, 206, 164, 143, 213, 115, 164,
        236, 59, 21, 224, 56, 95, 221, 164, 165, 16, 100, 133, 108, 244, 95, 85, 95, 112, 155, 254,
        125, 159, 124, 165, 31, 170, 219, 0, 0, 217, 25, 172, 143, 203, 220, 191, 179, 0, 1, 108,
        236, 1, 0, 0, 0, 71, 86, 251, 233, 177, 196, 103, 251, 2, 0, 0, 0, 0, 4, 89, 90,
    ];

    /// Genuine Python `lzma.compress(benign_ordered_dict, format=lzma.FORMAT_ALONE)`.
    const BENIGN_PICKLE_ALONE: &[u8] = &[
        93, 0, 0, 128, 0, 255, 255, 255, 255, 255, 255, 255, 255, 0, 64, 0, 136, 20, 171, 188, 158,
        246, 162, 79, 247, 114, 42, 99, 44, 41, 147, 172, 59, 149, 32, 125, 251, 82, 62, 249, 69,
        193, 229, 110, 14, 56, 80, 249, 63, 76, 253, 30, 188, 140, 191, 209, 24, 162, 143, 46, 206,
        164, 143, 213, 115, 164, 236, 59, 21, 224, 56, 95, 221, 164, 165, 16, 100, 133, 108, 244,
        95, 85, 95, 112, 155, 254, 125, 159, 124, 165, 46, 59, 150, 95, 255, 247, 227, 52, 0,
    ];

    /// Genuine Python `bz2.compress(benign_ordered_dict)`.
    const BENIGN_PICKLE_BZ2: &[u8] = &[
        66, 90, 104, 57, 49, 65, 89, 38, 83, 89, 2, 9, 243, 54, 0, 0, 118, 127, 192, 80, 80, 64, 0,
        0, 97, 126, 0, 4, 0, 144, 64, 190, 173, 159, 32, 64, 0, 32, 0, 114, 25, 80, 200, 61, 16, 0,
        208, 0, 245, 4, 85, 53, 61, 67, 64, 122, 141, 61, 16, 3, 106, 121, 72, 12, 70, 0, 223, 112,
        54, 192, 105, 72, 12, 246, 254, 189, 200, 27, 148, 124, 70, 82, 138, 111, 231, 135, 73,
        227, 97, 160, 251, 27, 12, 135, 183, 204, 244, 150, 152, 214, 20, 28, 170, 58, 199, 62, 3,
        235, 17, 217, 106, 138, 131, 80, 50, 86, 138, 196, 96, 214, 128, 80, 22, 130, 191, 139,
        185, 34, 156, 40, 72, 1, 4, 249, 155, 0,
    ];

    /// Genuine Python `lzma.compress(b"\x00" * 204800, format=lzma.FORMAT_XZ)` (ratio ~1248x).
    const BOMB_200K_XZ: &[u8] = &[
        253, 55, 122, 88, 90, 0, 0, 4, 230, 214, 180, 70, 2, 0, 33, 1, 22, 0, 0, 0, 116, 47, 229,
        163, 227, 31, 255, 0, 98, 93, 0, 0, 111, 253, 255, 255, 163, 183, 255, 71, 62, 72, 21, 114,
        57, 97, 81, 184, 146, 40, 230, 163, 134, 7, 249, 238, 228, 30, 130, 211, 47, 197, 58, 60,
        1, 75, 177, 126, 201, 138, 138, 77, 47, 163, 13, 217, 127, 166, 227, 140, 35, 17, 83, 224,
        89, 24, 197, 117, 138, 226, 119, 248, 182, 148, 127, 12, 106, 192, 222, 116, 73, 100, 226,
        233, 92, 83, 178, 4, 216, 247, 68, 12, 171, 95, 13, 109, 70, 233, 229, 195, 118, 136, 183,
        149, 214, 246, 128, 117, 0, 0, 0, 0, 165, 237, 16, 73, 171, 151, 244, 31, 0, 1, 126, 128,
        192, 12, 0, 0, 156, 31, 204, 60, 177, 196, 103, 251, 2, 0, 0, 0, 0, 4, 89, 90,
    ];

    fn build_npy(descr: &str, payload: &[u8]) -> Vec<u8> {
        let mut hdr = format!(
            "{{'descr': {}, 'fortran_order': False, 'shape': (1,), }}",
            descr
        );
        while (10 + hdr.len() + 1) % 16 != 0 {
            hdr.push(' ');
        }
        hdr.push('\n');
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        out.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
        out.extend_from_slice(hdr.as_bytes());
        out.extend_from_slice(payload);
        out
    }

    fn make_elf64() -> Vec<u8> {
        let mut elf = vec![0u8; 64];
        elf[0..4].copy_from_slice(b"\x7FELF");
        elf[4] = 2;
        elf[5] = 1;
        elf[6] = 1;
        elf[16..18].copy_from_slice(&2u16.to_le_bytes());
        elf[18..20].copy_from_slice(&0x3Eu16.to_le_bytes());
        elf
    }

    #[test]
    fn npy_object_dtype_catches_endian_sized_and_structured_variants() {
        let benign = build_npy("[('offset', '<f4'), ('order', '<i8')]", &[0u8; 12]);
        assert!(scan_npy_bytes(&benign, "clean_struct.npy").is_empty());

        for descr in [
            "'<O'",
            "'>O'",
            "'=O'",
            "'O8'",
            "'object'",
            "[('a', '<i4'), ('b', '<O')]",
        ] {
            let evil = build_npy(descr, b"\x80\x02cos\nsystem\nX\x02\x00\x00\x00id\x85R.");
            let findings = scan_npy_bytes(&evil, "evil.npy");
            assert!(
                findings.iter().any(|f| f.rule_id == "QK-NPY-001"),
                "expected QK-NPY-001 for descr={}: {:?}",
                descr,
                findings
            );
            assert!(findings.iter().any(|f| f.rule_id == "QK-PKL-001"));
        }
    }

    #[test]
    fn npz_catches_zipslip_and_unexpected_script_members() {
        let dir = tempfile::tempdir().unwrap();
        let npz_path = dir.path().join("bad.npz");
        {
            let f = File::create(&npz_path).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("C:\\Windows\\evil.npy", opts).unwrap();
            zw.write_all(&build_npy("'<f4'", &[0u8; 4])).unwrap();
            zw.start_file("dropper.sh", opts).unwrap();
            zw.write_all(b"#!/bin/sh\nid\n").unwrap();
            zw.finish().unwrap();
        }
        let findings = scan_npz_file(&npz_path, "bad.npz");
        assert!(findings
            .iter()
            .any(|f| f.rule_id == "QK-NPY-001" && f.category == ThreatCategory::PathTraversal));
        assert!(findings.iter().any(|f| f.rule_id == "QK-BIN-001"));
    }

    #[test]
    fn joblib_unwraps_bz2_xz_lzma_and_rfc1950_zlib_accurately() {
        // Malicious compressed pickles -> QK-PKL-001
        for (name, data) in [
            ("evil.joblib.bz2", EVIL_PICKLE_BZ2),
            ("evil.joblib.xz", EVIL_PICKLE_XZ),
            ("evil.joblib.lzma", EVIL_PICKLE_ALONE),
        ] {
            let f = scan_pickle_or_joblib_bytes(data, name);
            assert!(
                f.iter().any(|x| x.rule_id == "QK-PKL-001"),
                "expected QK-PKL-001 for {}: {:?}",
                name,
                f
            );
        }

        // Benign compressed pickles -> 0 findings
        for (name, data) in [
            ("clean.joblib.bz2", BENIGN_PICKLE_BZ2),
            ("clean.joblib.xz", BENIGN_PICKLE_XZ),
            ("clean.joblib.lzma", BENIGN_PICKLE_ALONE),
        ] {
            let f = scan_pickle_or_joblib_bytes(data, name);
            assert!(
                f.is_empty(),
                "expected 0 findings for benign {}: {:?}",
                name,
                f
            );
        }

        // Non-78 RFC 1950 zlib header (`cmf = 0x68` = 16 KiB window, valid mod-31 check)
        // plus raw Protocol 0 pickle starting with `(S` (`0x28 0x53`, mod 31 == 0!) must not break.
        let proto0_evil = b"(S'id'\ncos\nsystem\ntR.";
        let f_p0 = scan_pickle_or_joblib_bytes(proto0_evil, "proto0.pkl");
        assert!(
            f_p0.iter().any(|x| x.rule_id == "QK-PKL-001"),
            "expected Protocol 0 pickle starting with (S to fall through zlib check: {:?}",
            f_p0
        );
    }

    #[test]
    fn decompression_bomb_flagged_on_ratio_and_truncation_cap() {
        // Ratio > 100x (164 bytes -> 200 KiB XZ bomb) -> QK-BIN-002
        let f_ratio = scan_pickle_or_joblib_bytes(BOMB_200K_XZ, "ratio_bomb.joblib");
        assert!(
            f_ratio.iter().any(|x| x.rule_id == "QK-BIN-002"),
            "expected QK-BIN-002 on >100x XZ bomb: {:?}",
            f_ratio
        );

        // Truncated cap hit even when ratio < 100x (e.g. 2 MiB compressed -> >64 MiB output).
        let f_trunc = scan_decompressed_buffer(
            b"\x80\x02}.",
            true,
            2 * 1024 * 1024,
            "bzip2",
            "cap_bomb.joblib",
        );
        assert!(
            f_trunc.iter().any(|x| x.rule_id == "QK-BIN-002"),
            "expected QK-BIN-002 when truncated cap is hit even if ratio < 100x: {:?}",
            f_trunc
        );
    }

    #[test]
    fn joblib_numpy_array_wrapper_filters_clean_array_bytes_but_keeps_polyglots_and_stacked() {
        // Clean Joblib NumpyArrayWrapper + raw numeric f32 array bytes after STOP -> 0 findings!
        let mut clean_joblib = b"\x80\x02cjoblib.numpy_pickle\nNumpyArrayWrapper\n)R.".to_vec();
        for i in 0..32u32 {
            clean_joblib.extend_from_slice(&(i as f32 * 0.25 + 1.0).to_le_bytes());
        }
        let f_clean = scan_pickle_or_joblib_bytes(&clean_joblib, "weights.joblib");
        assert!(
            f_clean.is_empty(),
            "expected clean Joblib NumpyArrayWrapper to have 0 findings, got: {:?}",
            f_clean
        );

        // Trailing ELF polyglot after STOP -> MUST NOT be suppressed!
        let mut poly_joblib = clean_joblib.clone();
        poly_joblib.extend_from_slice(&make_elf64());
        let f_poly = scan_pickle_or_joblib_bytes(&poly_joblib, "poly.joblib");
        assert!(
            f_poly.iter().any(|x| x.rule_id == "QK-BIN-001"),
            "expected QK-BIN-001 for ELF after Joblib STOP: {:?}",
            f_poly
        );
        assert!(f_poly.iter().any(|x| x.rule_id == "QK-PKL-004"));

        // Stacked malicious pickle after STOP (with NUL padding) -> MUST be detected!
        let mut stacked = b"\x80\x02cjoblib.numpy_pickle\nNumpyArrayWrapper\n)R.".to_vec();
        stacked.extend_from_slice(&[0u8; 8]);
        stacked.extend_from_slice(b"\x80\x02cos\nsystem\nX\x02\x00\x00\x00id\x85R.");
        let f_stack = scan_pickle_or_joblib_bytes(&stacked, "stacked.joblib");
        assert!(
            f_stack.iter().any(|x| x.rule_id == "QK-PKL-001"),
            "expected QK-PKL-001 for stacked pickle after Joblib STOP: {:?}",
            f_stack
        );
    }
}
