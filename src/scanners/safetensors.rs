//! Zero-copy static scanner for Hugging Face `.safetensors` files and sharded weight indexes.
//!
//! ## Wire Layout & Security Invariants
//! A compliant `.safetensors` file has an exact, gap-free binary layout:
//! ```text
//! [8-byte LE u64: header_len][UTF-8 JSON header (header_len bytes)][contiguous raw tensor payload]
//! ```
//! Because the Safetensors specification forbids overlapping ranges, unreferenced gaps between
//! tensors, and trailing bytes after the last tensor, any violation is a deterministic signal
//! of either parser-DoS tampering (`QK-ST-001`) or hidden slack/polyglot payload smuggling
//! (`QK-ST-002`).
//!
//! This module also inspects `__metadata__` values for shell/Unicode payloads (`QK-ST-003`),
//! embedded ComfyUI/Diffusion workflow graphs (`QK-DIFFU-001`), and `*.index.json` shard weight
//! maps for directory traversal (`QK-ST-004`) and stealth Unicode (`QK-ST-003`).

use crate::io_util::{is_unsafe_relative_path, mmap_readonly, read_u64_le};
use crate::scanners::binary::{
    scan_magic_signatures, scan_metadata_string, scan_stealth_unicode, SignatureHit,
};
use crate::types::{Confidence, Finding, Severity, ThreatCategory};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;

/// Maximum permitted Safetensors JSON header length (100 MiB DoS cap).
const MAX_SAFETENSORS_HEADER_BYTES: u64 = 100 * 1024 * 1024;
/// Bounded prefix window scanned for polyglot magic signatures in slack gaps / trailing bytes.
const MAX_POLYGLOT_HEAD_SCAN: usize = 4 * 1024 * 1024;
/// Bounded suffix window scanned when an unreferenced region exceeds head+tail size.
const MAX_POLYGLOT_TAIL_SCAN: usize = 2 * 1024 * 1024;

/// Parsed metadata for a single tensor declared in a `.safetensors` JSON header.
#[derive(Debug, Clone)]
pub struct SafetensorEntry {
    /// Fully qualified tensor name (e.g. `"model.layers.0.mlp.gate_proj.weight"`).
    pub name: String,
    /// Safetensors dtype tag (e.g. `"F32"`, `"F16"`, `"BF16"`, `"U32"`, `"I8"`).
    pub dtype: String,
    /// Tensor dimensions in row-major order.
    pub shape: Vec<usize>,
    /// Start byte offset relative to [`ParsedSafetensorsHeader::data_start`].
    pub rel_start: u64,
    /// Exclusive end byte offset relative to [`ParsedSafetensorsHeader::data_start`].
    pub rel_end: u64,
}

/// Parsed Safetensors header metadata and tensor index returned for downstream weight forensics.
#[derive(Debug, Clone)]
pub struct ParsedSafetensorsHeader {
    /// Declared byte length of the JSON header prefix (excluding the 8-byte length prefix itself).
    pub header_len: u64,
    /// Absolute file offset where the raw tensor payload section begins (`8 + header_len`).
    pub data_start: u64,
    /// Key-value entries extracted from the optional `"__metadata__"` header object.
    pub metadata: BTreeMap<String, String>,
    /// All valid tensor descriptors parsed from the JSON header.
    pub tensors: Vec<SafetensorEntry>,
}

/// Parses and validates a Safetensors header from raw bytes.
///
/// Works identically on a full memory-mapped local file OR a partial prefix fetched via HTTP
/// `Range` requests (`total_file_size` may exceed `bytes.len()` during remote triage).
pub fn parse_safetensors_header(
    bytes: &[u8],
    total_file_size: Option<u64>,
    display_loc: &str,
) -> (Option<ParsedSafetensorsHeader>, Vec<Finding>) {
    let mut findings = Vec::new();
    let Some(header_len) = read_u64_le(bytes, 0) else {
        findings.push(Finding::new(
            "QK-ST-001",
            "Truncated Safetensors File (<8 bytes)",
            Severity::Medium,
            Confidence::Deterministic,
            ThreatCategory::IntegrityViolation,
            display_loc,
            "File is too short to contain a valid 8-byte Safetensors header length prefix.",
            format!("File length: {} bytes", bytes.len()),
            "Verify download integrity.",
        ));
        return (None, findings);
    };

    if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
        findings.push(Finding::new(
            "QK-ST-001",
            "Invalid or DoS-Sized Safetensors Header Length",
            Severity::Critical,
            Confidence::Deterministic,
            ThreatCategory::IntegrityViolation,
            display_loc,
            "Safetensors 8-byte header size prefix is zero or exceeds the 100 MiB safety limit (potential parser OOM/DoS attack or corrupted/polyglot file).",
            format!("Declared header_len = {} bytes", header_len),
            "Do not load this file; inspect its magic bytes and provenance.",
        ));
        return (None, findings);
    }

    let data_start = 8u64.saturating_add(header_len);
    if (bytes.len() as u64) < data_start {
        // In remote zero-download mode, the initial HTTP Range window may be smaller than a huge header.
        return (None, findings);
    }

    let header_slice = &bytes[8..data_start as usize];
    let header_str = match std::str::from_utf8(header_slice) {
        Ok(s) => s,
        Err(e) => {
            findings.push(Finding::new(
                "QK-ST-001",
                "Non-UTF8 Bytes in Safetensors JSON Header",
                Severity::High,
                Confidence::Deterministic,
                ThreatCategory::IntegrityViolation,
                display_loc,
                "Safetensors header contains invalid UTF-8 bytes.",
                format!("UTF-8 error: {}", e),
                "Reject corrupted or tampered safetensors file.",
            ));
            return (None, findings);
        }
    };

    let json: Value = match serde_json::from_str(header_str) {
        Ok(v) => v,
        Err(e) => {
            findings.push(Finding::new(
                "QK-ST-001",
                "Malformed JSON in Safetensors Header",
                Severity::High,
                Confidence::Deterministic,
                ThreatCategory::IntegrityViolation,
                display_loc,
                "Failed to parse Safetensors JSON header.",
                format!("JSON parse error: {}", e),
                "Reject malformed safetensors file.",
            ));
            return (None, findings);
        }
    };

    let Some(obj) = json.as_object() else {
        findings.push(Finding::new(
            "QK-ST-001",
            "Safetensors Header Is Not a JSON Object",
            Severity::High,
            Confidence::Deterministic,
            ThreatCategory::IntegrityViolation,
            display_loc,
            "Safetensors header must be a JSON object.",
            "Top-level JSON value is not an object.",
            "Reject invalid safetensors file.",
        ));
        return (None, findings);
    };

    let mut metadata = BTreeMap::new();
    let mut tensors = Vec::new();

    for (key, val) in obj {
        if key == "__metadata__" {
            if let Some(meta_obj) = val.as_object() {
                for (mk, mv) in meta_obj {
                    let mv_str = mv
                        .as_str()
                        .map(String::from)
                        .unwrap_or_else(|| mv.to_string());
                    findings.extend(scan_metadata_string(mk, &mv_str, display_loc, "QK-ST-003"));
                    // Inspect ComfyUI / Diffusion workflow graphs embedded inside __metadata__.
                    let mkl = mk.to_lowercase();
                    if mkl.contains("workflow")
                        || mkl.contains("prompt")
                        || mv_str.contains("\"class_type\"")
                    {
                        findings.extend(
                            crate::scanners::extra_formats::scan_comfyui_workflow_json(
                                &mv_str,
                                &format!("{}::__metadata__[{}]", display_loc, mk),
                            ),
                        );
                    }
                    metadata.insert(mk.clone(), mv_str);
                }
            }
            continue;
        }

        let Some(t_obj) = val.as_object() else {
            continue;
        };
        let dtype = t_obj
            .get("dtype")
            .and_then(|v| v.as_str())
            .unwrap_or("UNKNOWN")
            .to_string();
        let shape: Vec<usize> = t_obj
            .get("shape")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_u64().map(|n| n as usize))
                    .collect()
            })
            .unwrap_or_default();
        let offsets = t_obj.get("data_offsets").and_then(|v| v.as_array());
        let (rel_start, rel_end) = match offsets {
            Some(arr) if arr.len() == 2 => {
                (arr[0].as_u64().unwrap_or(0), arr[1].as_u64().unwrap_or(0))
            }
            _ => {
                findings.push(
                    Finding::new(
                        "QK-ST-001",
                        format!("Missing/Invalid data_offsets for Tensor '{}'", key),
                        Severity::High,
                        Confidence::Deterministic,
                        ThreatCategory::IntegrityViolation,
                        display_loc,
                        "Tensor descriptor lacks valid [start, end] byte offsets.",
                        format!("Tensor '{}': {:?}", key, offsets),
                        "Verify safetensors file integrity.",
                    )
                    .with_tensor(key),
                );
                continue;
            }
        };

        if rel_end < rel_start {
            findings.push(
                Finding::new(
                    "QK-ST-001",
                    format!("Inverted Byte Offsets for Tensor '{}'", key),
                    Severity::Critical,
                    Confidence::Deterministic,
                    ThreatCategory::IntegrityViolation,
                    display_loc,
                    "Tensor end offset is smaller than start offset.",
                    format!("Tensor '{}': [{}, {}]", key, rel_start, rel_end),
                    "Reject tampered safetensors file.",
                )
                .with_tensor(key),
            );
            continue;
        }

        // Verify declared byte range matches `ceil(product(shape) * dtype_bits / 8)`.
        if let Some(elem_bits) = dtype_bits(&dtype) {
            let num_elems: u128 = shape
                .iter()
                .fold(1u128, |acc, &d| acc.saturating_mul(d as u128));
            let expected_bytes = num_elems.saturating_mul(elem_bits as u128).div_ceil(8);
            let actual_bytes = (rel_end - rel_start) as u128;
            if actual_bytes != expected_bytes {
                findings.push(
                    Finding::new(
                        "QK-ST-001",
                        format!("Tensor Size Mismatch for '{}'", key),
                        Severity::High,
                        Confidence::Deterministic,
                        ThreatCategory::IntegrityViolation,
                        display_loc,
                        "Tensor byte range does not match dtype * shape dimensions (potential hidden slack data or parser exploit).",
                        format!(
                            "Tensor '{}' ({} {:?}): actual={} bytes, expected={} bytes",
                            key, dtype, shape, actual_bytes, expected_bytes
                        ),
                        "Reject or re-serialize this safetensors file.",
                    )
                    .with_tensor(key),
                );
            }
        }

        tensors.push(SafetensorEntry {
            name: key.clone(),
            dtype,
            shape,
            rel_start,
            rel_end,
        });
    }

    // Validate strict contiguous layout invariants: out-of-bounds, overlaps, slack gaps, trailing bytes.
    let mut sorted = tensors.clone();
    sorted.sort_by_key(|t| (t.rel_start, t.rel_end));

    let data_section_len = total_file_size.map(|sz| sz.saturating_sub(data_start));
    let mut cursor = 0u64;
    let mut slack_gaps: Vec<(u64, u64)> = Vec::new();

    for t in &sorted {
        if let Some(dlen) = data_section_len {
            if t.rel_end > dlen {
                findings.push(
                    Finding::new(
                        "QK-ST-001",
                        format!("Out-of-Bounds Tensor Offset ('{}')", t.name),
                        Severity::Critical,
                        Confidence::Deterministic,
                        ThreatCategory::IntegrityViolation,
                        display_loc,
                        "Tensor byte range extends beyond the end of the file.",
                        format!(
                            "Tensor '{}': rel_end={} > available data bytes={}",
                            t.name, t.rel_end, dlen
                        ),
                        "Do not load truncated or malformed safetensors files.",
                    )
                    .with_tensor(&t.name),
                );
            }
        }

        if t.rel_start < cursor {
            findings.push(
                Finding::new(
                    "QK-ST-001",
                    format!("Overlapping Tensor Byte Ranges ('{}')", t.name),
                    Severity::Critical,
                    Confidence::Deterministic,
                    ThreatCategory::IntegrityViolation,
                    display_loc,
                    "Safetensors specification strictly forbids overlapping tensor buffers. Overlapping ranges can cause memory aliasing or hide concealed payloads.",
                    format!(
                        "Tensor '{}' starts at {} while previous tensor ended at {}",
                        t.name, t.rel_start, cursor
                    ),
                    "Reject non-compliant safetensors file.",
                )
                .with_tensor(&t.name),
            );
        } else if t.rel_start > cursor {
            slack_gaps.push((cursor, t.rel_start));
        }
        cursor = cursor.max(t.rel_end);
    }

    // Inspect unreferenced gaps between tensors using bounded head+tail polyglot scanning.
    for (g_start, g_end) in slack_gaps {
        let gap_len = g_end - g_start;
        let abs_start = data_start.saturating_add(g_start);
        let abs_end = data_start.saturating_add(g_end);
        findings.push(build_unreferenced_region_finding(
            bytes,
            abs_start,
            abs_end,
            gap_len,
            display_loc,
            "Hidden Unreferenced Slack Space Between Safetensors Tensors",
            "The Safetensors format requires contiguous tensor buffers with zero gaps. Unreferenced gaps are frequently used to smuggle malware, scripts, or hidden archives past naive validators.",
            format!(
                "{} unreferenced slack bytes between tensors at file offset 0x{:x}..0x{:x}",
                gap_len, abs_start, abs_end
            ),
            "CONTAINS EMBEDDED PAYLOAD",
            "Inspect the gap bytes and re-save weights cleanly to strip any concealed payload.",
        ));
    }

    // Inspect trailing bytes appended AFTER the final tensor using the same bounded scanner.
    if let Some(dlen) = data_section_len {
        if dlen > cursor {
            let trail_len = dlen - cursor;
            let abs_start = data_start.saturating_add(cursor);
            let abs_end = data_start.saturating_add(dlen);
            findings.push(build_unreferenced_region_finding(
                bytes,
                abs_start,
                abs_end,
                trail_len,
                display_loc,
                "Trailing Polyglot Bytes Appended After Safetensors Payload",
                "Unexpected data exists after the final tensor's byte offset. Attackers append executables, ZIP archives, or shell scripts to create polyglot Safetensors files.",
                format!(
                    "{} trailing bytes appended after last tensor (file offset 0x{:x})",
                    trail_len, abs_start
                ),
                "POLYGLOT EXECUTABLE/ARCHIVE DETECTED",
                "Inspect trailing bytes and strip/re-export weights from a clean source.",
            ));
        }
    }

    (
        Some(ParsedSafetensorsHeader {
            header_len,
            data_start,
            metadata,
            tensors,
        }),
        findings,
    )
}

/// Scans an unreferenced byte range `[abs_start, abs_end)` inside `bytes` using bounded prefix
/// (4 MiB) and suffix (2 MiB) windows so a crafted multi-gigabyte slack gap or trailing payload
/// cannot stall scanning.
fn scan_unreferenced_region(bytes: &[u8], abs_start: u64, abs_end: u64) -> Vec<SignatureHit> {
    let Ok(s_idx) = usize::try_from(abs_start) else {
        return Vec::new();
    };
    if s_idx >= bytes.len() {
        return Vec::new();
    }
    let e_idx = usize::try_from(abs_end)
        .unwrap_or(bytes.len())
        .min(bytes.len());
    if s_idx >= e_idx {
        return Vec::new();
    }

    let region_len = e_idx - s_idx;
    if region_len <= MAX_POLYGLOT_HEAD_SCAN + MAX_POLYGLOT_TAIL_SCAN {
        return scan_magic_signatures(&bytes[s_idx..e_idx], abs_start);
    }

    let mut hits = scan_magic_signatures(&bytes[s_idx..s_idx + MAX_POLYGLOT_HEAD_SCAN], abs_start);
    let tail_start = e_idx - MAX_POLYGLOT_TAIL_SCAN;
    let tail_abs = abs_start.saturating_add((tail_start - s_idx) as u64);
    hits.extend(scan_magic_signatures(&bytes[tail_start..e_idx], tail_abs));
    hits
}

/// Builds a `QK-ST-002` finding for an unreferenced Safetensors slack gap or trailing payload,
/// automatically escalating severity to `Critical` when an executable/archive header is found.
#[allow(clippy::too_many_arguments)]
fn build_unreferenced_region_finding(
    bytes: &[u8],
    abs_start: u64,
    abs_end: u64,
    region_len: u64,
    display_loc: &str,
    title: &str,
    description: &str,
    mut detail: String,
    hit_label: &str,
    remediation: &str,
) -> Finding {
    let mut sev = if region_len >= 64 {
        Severity::High
    } else {
        Severity::Medium
    };
    let hits = scan_unreferenced_region(bytes, abs_start, abs_end);
    if !hits.is_empty() {
        sev = Severity::Critical;
        detail = format!(
            "{}; {}: {}",
            detail,
            hit_label,
            hits.iter()
                .map(|h| format!("{} ({})", h.kind, h.detail))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    Finding::new(
        "QK-ST-002",
        title,
        sev,
        Confidence::Deterministic,
        ThreatCategory::PolyglotPayload,
        display_loc,
        description,
        detail,
        remediation,
    )
    .with_offset(abs_start)
}

/// Scans a local `.safetensors` file using zero-copy read-only memory mapping.
///
/// Returns the parsed header (consumed by deep weight forensics) together with all structural,
/// metadata, and slack/polyglot findings.
pub fn scan_safetensors_file(
    path: &Path,
    display_loc: &str,
) -> (Option<ParsedSafetensorsHeader>, Vec<Finding>) {
    let Ok(meta) = std::fs::metadata(path) else {
        return (None, Vec::new());
    };
    if meta.len() == 0 {
        return (None, Vec::new());
    }
    let Ok(mmap) = mmap_readonly(path) else {
        return (None, Vec::new());
    };
    parse_safetensors_header(&mmap, Some(mmap.len() as u64), display_loc)
}

/// Scans `model.safetensors.index.json` (or `pytorch_model.bin.index.json`) for path traversal
/// in shard filenames (`../`, absolute roots, Windows drive letters, URI schemes) and stealth
/// Unicode smuggling.
pub fn scan_sharded_index_json(content: &str, display_loc: &str) -> Vec<Finding> {
    let mut findings = Vec::new();

    if let Some((kind, detail)) = scan_stealth_unicode(content) {
        findings.push(Finding::new(
            "QK-ST-003",
            format!("Stealth Unicode in Sharded Weight Index ({})", kind),
            Severity::High,
            Confidence::Deterministic,
            ThreatCategory::PromptInjection,
            display_loc,
            "Sharded weight index JSON embeds invisible Unicode characters that can conceal tampered metadata or shard mappings.",
            detail,
            "Inspect raw bytes of the sharded index JSON and strip non-printable control/tag codepoints.",
        ));
    }

    let Ok(json) = serde_json::from_str::<Value>(content) else {
        return findings;
    };

    if let Some(wmap) = json.get("weight_map").and_then(|v| v.as_object()) {
        let mut flagged = std::collections::HashSet::new();
        for (tensor_name, file_val) in wmap {
            if let Some(shard) = file_val.as_str() {
                if is_unsafe_relative_path(shard) && flagged.insert(shard.to_string()) {
                    findings.push(
                        Finding::new(
                            "QK-ST-004",
                            format!("Path Traversal in Sharded Weight Index ('{}')", shard),
                            Severity::Critical,
                            Confidence::Deterministic,
                            ThreatCategory::PathTraversal,
                            display_loc,
                            "Sharded model index weight_map references a file path escaping the model directory.",
                            format!("weight_map['{}'] = '{}'", tensor_name, shard),
                            "Do not load this sharded model; sanitize weight_map paths.",
                        )
                        .with_tensor(tensor_name),
                    );
                }
            }
        }
    }

    findings
}

/// Returns the bit width of a recognized Safetensors element dtype, or `None` if unknown.
pub fn dtype_bits(dtype: &str) -> Option<usize> {
    match dtype {
        "BOOL" | "U8" | "I8" | "F8_E5M2" | "F8_E4M3" => Some(8),
        "F16" | "BF16" | "I16" | "U16" => Some(16),
        "F32" | "I32" | "U32" => Some(32),
        "F64" | "I64" | "U64" => Some(64),
        "F4" => Some(4),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sharded_index_catches_windows_drive_and_stealth_unicode() {
        let idx = "{\"weight_map\":{\"a\":\"C:\\\\evil.safetensors\"},\"note\":\"x\u{E0044}\u{E0045}\u{E0050}\u{E004C}\"}";
        let findings = scan_sharded_index_json(idx, "model.safetensors.index.json");
        assert!(findings.iter().any(|f| f.rule_id == "QK-ST-004"));
        assert!(findings.iter().any(|f| f.rule_id == "QK-ST-003"));
    }

    #[test]
    fn unreferenced_region_scans_tail_of_large_gap_in_bounded_time() {
        // Construct a 7 MiB buffer (> head 4 MiB + tail 2 MiB) with a valid ELF near the end.
        let mut buf = vec![0u8; 7 * 1024 * 1024];
        let elf_pos = buf.len() - 128;
        buf[elf_pos..elf_pos + 4].copy_from_slice(b"\x7FELF");
        buf[elf_pos + 4] = 2;
        buf[elf_pos + 5] = 1;
        buf[elf_pos + 6] = 1;
        buf[elf_pos + 16..elf_pos + 18].copy_from_slice(&2u16.to_le_bytes());

        let hits = scan_unreferenced_region(&buf, 0, buf.len() as u64);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].kind, "ELF Executable/Shared Library");
    }
}
