//! Keras (`.keras`, `.h5`/`.hdf5`) and TensorFlow (`saved_model.pb`, frozen `.pb`) security scanner.
//!
//! Inspects Keras v3 ZIP archives, legacy HDF5 checkpoints, and TensorFlow SavedModel/GraphDef
//! protobuf graphs **without requiring `libhdf5`, Python, Keras, or TensorFlow runtimes**:
//!
//! - **Keras v3 `.keras` archives (`QK-KERAS-001`)**: checks for ZIP duplicate-entry shadowing,
//!   appended polyglots, embedded `.pkl`/`.h5` members, rogue scripts/shared libraries, and
//!   recursively audits `config.json`.
//! - **Keras `Lambda` & custom-module RCE (`CVE-2024-3660`)**: detects `Lambda` layers carrying
//!   serialized Python `marshal` bytecode (base64-decoding printable opcode strings such as
//!   `os`, `system`, `curl` for analyst evidence), non-Keras `module` instantiations, and
//!   dangerous `builtins.{eval,exec,__import__,compile,open,getattr,setattr,globals}` calls.
//! - **HDF5 `.h5`/`.hdf5` carving**: flexibly locates embedded JSON `model_config` attribute
//!   payloads (handling arbitrary whitespace and key ordering) in bounded head/tail metadata
//!   windows without a C HDF5 parser, and scans for embedded executable/archive polyglots
//!   (`QK-BIN-001`).
//! - **TensorFlow `SavedModel` / frozen `GraphDef` protobufs (`QK-TF-001`)**: cleanly dispatches
//!   between `SavedModel` and frozen `GraphDef` containers, audits `FunctionDefLibrary` functions,
//!   `MetaGraphDef.asset_file_def` path traversal, `NodeDef.attr` payloads (including `PrintV2`
//!   `output_stream` `file://` writes and `PyFunc` `token`/`body` attributes), and dangerous
//!   graph ops (`PyFunc`, `EagerPyFunc`, `ReadFile`, `WriteFile`, `Save*`, `SystemConfig`, etc.).

use crate::io_util::{is_unsafe_relative_path, mmap_readonly};
use crate::scanners::binary::{safe_utf8_slice, scan_magic_signatures, scan_metadata_string};
use crate::scanners::onnx::{parse_single_string_field, read_pb_bytes, read_pb_key, skip_pb_value};
use crate::scanners::pickle::scan_pickle_bytes;
use crate::scanners::pytorch::check_zip_duplicate_entries_and_polyglots;
use crate::types::{Confidence, Finding, Severity, ThreatCategory};
use base64::Engine;
use serde_json::Value;
use std::collections::HashSet;
use std::io::{Cursor, Read};
use std::path::Path;

/// Bounded head region scanned in HDF5 files for embedded JSON attributes and polyglots (8 MiB).
const HDF5_HEAD_SCAN_BYTES: usize = 8 * 1024 * 1024;

/// Bounded tail region scanned in HDF5 files where trailing object headers can reside (2 MiB).
const HDF5_TAIL_SCAN_BYTES: usize = 2 * 1024 * 1024;

/// Maximum number of JSON objects carved per HDF5 metadata chunk to bound worst-case scan time.
const MAX_CARVED_JSON_PER_CHUNK: usize = 128;

/// Maximum byte size of a single TensorFlow `AttrValue.s` string attribute inspected in detail.
const MAX_TF_ATTR_STRING_BYTES: usize = 64 * 1024;

/// Scans a Keras v3 `.keras` ZIP archive (`config.json`, `model.weights.h5`, embedded pickles,
/// duplicate ZIP entries, polyglots, and unexpected scripts/binaries).
pub fn scan_keras_file(path: &Path, display_loc: &str) -> Vec<Finding> {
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

        if lower == "config.json" || lower.ends_with("/config.json") {
            let mut text = String::new();
            if (&mut entry)
                .take(16 * 1024 * 1024)
                .read_to_string(&mut text)
                .is_ok()
            {
                findings.extend(scan_keras_config_json(&text, &member_loc));
            }
        } else if lower.ends_with(".pkl") || lower.ends_with(".pickle") {
            let mut buf = Vec::new();
            if (&mut entry)
                .take(32 * 1024 * 1024)
                .read_to_end(&mut buf)
                .is_ok()
            {
                findings.extend(scan_pickle_bytes(&buf, &member_loc));
            }
        } else if lower.ends_with(".h5") || lower.ends_with(".hdf5") {
            let mut buf = Vec::new();
            if (&mut entry)
                .take(64 * 1024 * 1024)
                .read_to_end(&mut buf)
                .is_ok()
            {
                findings.extend(scan_hdf5_bytes(&buf, &member_loc));
            }
        } else if lower.ends_with(".py")
            || lower.ends_with(".so")
            || lower.ends_with(".dll")
            || lower.ends_with(".sh")
        {
            findings.push(Finding::new(
                "QK-KERAS-001",
                format!("Unexpected Code/Binary Inside .keras Archive ('{}')", name),
                Severity::Critical,
                Confidence::Deterministic,
                ThreatCategory::PolyglotPayload,
                &member_loc,
                "Keras .keras archive contains an unexpected script or executable binary.",
                format!("Entry: '{}'", name),
                "Do not load untrusted .keras archives with unexpected members.",
            ));
        }
    }

    findings
}

/// Memory-maps a Keras/HDF5 `.h5` or `.hdf5` file read-only and scans it without requiring
/// native `libhdf5`.
pub fn scan_hdf5_file(path: &Path, display_loc: &str) -> Vec<Finding> {
    let Ok(mmap) = mmap_readonly(path) else {
        return Vec::new();
    };
    scan_hdf5_bytes(&mmap, display_loc)
}

/// Scans an in-memory HDF5 (`.h5`/`.hdf5`) buffer by carving embedded Keras `model_config` JSON
/// attributes and checking bounded head/tail metadata windows for executable/archive polyglots.
pub fn scan_hdf5_bytes(data: &[u8], display_loc: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    // Verify the 8-byte HDF5 superblock signature `\x89HDF\r\n\x1a\n`.
    if data.len() < 16 || &data[..8] != b"\x89HDF\r\n\x1a\n" {
        return findings;
    }

    // HDF5 stores root-group attributes (`model_config`) near the file header or in trailing
    // object-header continuation blocks. Scan non-overlapping head and tail windows while
    // preserving exact file offsets (`chunk_base`) for accurate polyglot reporting.
    let head_len = data.len().min(HDF5_HEAD_SCAN_BYTES);
    let mut chunks: Vec<(usize, &[u8])> = vec![(0, &data[..head_len])];
    if data.len() > head_len {
        let tail_start = data
            .len()
            .saturating_sub(HDF5_TAIL_SCAN_BYTES)
            .max(head_len);
        chunks.push((tail_start, &data[tail_start..]));
    }

    let mut inspected_json = HashSet::new();
    for (chunk_base, chunk) in chunks {
        for json_str in extract_keras_json_blobs(chunk) {
            if inspected_json.insert(json_str.clone()) {
                findings.extend(scan_keras_config_json(&json_str, display_loc));
            }
        }
        // Check for embedded ELF/PE/Mach-O/ZIP/shebang signatures in metadata chunks.
        for h in scan_magic_signatures(chunk, chunk_base as u64) {
            findings.push(
                Finding::new(
                    "QK-BIN-001",
                    format!("Embedded {} Inside HDF5 File", h.kind),
                    Severity::Critical,
                    Confidence::Deterministic,
                    ThreatCategory::PolyglotPayload,
                    display_loc,
                    "HDF5 model file contains an embedded executable or archive signature.",
                    h.detail,
                    "Quarantine this HDF5 model file.",
                )
                .with_offset(chunk_base as u64 + h.offset as u64),
            );
        }
    }

    findings
}

/// Recursively inspects a Keras `config.json` / HDF5 `model_config` JSON tree for:
/// - `class_name == "Lambda"` layers carrying arbitrary Python `marshal` bytecode
///   (`CVE-2024-3660` / `safe_mode=False` RCE), decoding printable strings inside the bytecode
///   for forensic evidence;
/// - Non-Keras `module` instantiations outside the `keras` / `tensorflow.keras` / `tf_keras` /
///   `builtins` namespaces;
/// - Dangerous Python `builtins` callables (`eval`, `exec`, `__import__`, `compile`, `open`,
///   `getattr`, `setattr`, `globals`).
pub fn scan_keras_config_json(content: &str, location: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    let Ok(val) = serde_json::from_str::<Value>(content) else {
        return findings;
    };
    walk_keras_value(&val, location, &mut findings);
    findings
}

/// Returns `true` when `module` equals `root` or is a dot-delimited submodule (`"<root>.*"`),
/// preventing prefix-confusion bypasses such as `"keras_evil"` matching `"keras"`.
fn is_module_or_submodule(module: &str, root: &str) -> bool {
    module == root
        || module
            .strip_prefix(root)
            .is_some_and(|rest| rest.starts_with('.'))
}

fn walk_keras_value(val: &Value, location: &str, findings: &mut Vec<Finding>) {
    match val {
        Value::Object(map) => {
            let class_name = map.get("class_name").and_then(|v| v.as_str()).unwrap_or("");
            let module = map.get("module").and_then(|v| v.as_str()).unwrap_or("");

            // 1. Keras Lambda layer = arbitrary Python `marshal` bytecode execution (CVE-2024-3660).
            if class_name == "Lambda" || class_name == "__lambda__" {
                let layer_name = map
                    .get("config")
                    .and_then(|c| c.get("name"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("unnamed");
                let mut evidence = format!("Lambda layer '{}' found in Keras config", layer_name);

                // Extract & decode printable strings from the base64 Python marshal bytecode blob.
                if let Some(func_val) = map
                    .get("config")
                    .and_then(|c| c.get("function"))
                    .or_else(|| map.get("function"))
                {
                    if let Some(decoded_hints) = inspect_keras_lambda_function(func_val) {
                        evidence =
                            format!("{}; decoded bytecode tokens: {}", evidence, decoded_hints);
                    }
                }

                findings.push(Finding::new(
                    "QK-KERAS-001",
                    format!("Keras Lambda Layer Arbitrary Python Bytecode ('{}')", layer_name),
                    Severity::Critical,
                    Confidence::Deterministic,
                    ThreatCategory::ArbitraryCodeExecution,
                    location,
                    "Keras Lambda layers serialize raw Python bytecode (marshal) or arbitrary functions that execute immediately when loaded (CVE-2024-3660 / safe_mode=False RCE).",
                    evidence,
                    "Do NOT load with safe_mode=False. Replace Lambda layers with built-in Keras ops or convert weights to Safetensors.",
                ));
            }

            // 2. Keras v3 deserialization allows instantiating arbitrary `module.class_name`.
            //    Use exact module-boundary matching so spoofed packages like `keras_evil` cannot
            //    slip past the allowlist.
            let is_allowed_keras_ns = is_module_or_submodule(module, "keras")
                || is_module_or_submodule(module, "tensorflow.keras")
                || is_module_or_submodule(module, "tf_keras");

            if !module.is_empty() && !is_allowed_keras_ns && module != "builtins" {
                let sev = if matches!(
                    module,
                    "os" | "posix"
                        | "nt"
                        | "subprocess"
                        | "sys"
                        | "importlib"
                        | "ctypes"
                        | "shutil"
                        | "socket"
                        | "urllib"
                ) {
                    Severity::Critical
                } else {
                    Severity::High
                };
                findings.push(Finding::new(
                    "QK-KERAS-001",
                    format!(
                        "Non-Keras Custom Module Instantiation ('{}.{}')",
                        module, class_name
                    ),
                    sev,
                    Confidence::Deterministic,
                    ThreatCategory::ArbitraryCodeExecution,
                    location,
                    "Keras config requests instantiating a class from an external Python module outside keras.*.",
                    format!("module='{}', class_name='{}'", module, class_name),
                    "Verify the external module and reject untrusted custom objects.",
                ));
            } else if module == "builtins"
                && matches!(
                    class_name,
                    "eval"
                        | "exec"
                        | "__import__"
                        | "compile"
                        | "open"
                        | "getattr"
                        | "setattr"
                        | "globals"
                )
            {
                findings.push(Finding::new(
                    "QK-KERAS-001",
                    format!("Keras Config Invokes builtins.{}", class_name),
                    Severity::Critical,
                    Confidence::Deterministic,
                    ThreatCategory::ArbitraryCodeExecution,
                    location,
                    "Keras config directly targets a dangerous Python builtin callable.",
                    format!("module='builtins', class_name='{}'", class_name),
                    "Quarantine this Keras model immediately.",
                ));
            }

            for v in map.values() {
                walk_keras_value(v, location, findings);
            }
        }
        Value::Array(arr) => {
            for item in arr {
                walk_keras_value(item, location, findings);
            }
        }
        _ => {}
    }
}

/// Extracts printable ASCII identifier runs from a base64-encoded Python `marshal` code object
/// embedded inside a Keras `Lambda` layer's `function` field.
fn inspect_keras_lambda_function(func: &Value) -> Option<String> {
    // Keras stores Lambda bytecode either as `["<b64>", ...]`, `{"config": {"code": "<b64>"}}`,
    // `{"code": "<b64>"}`, or directly as `"<b64>"`.
    let b64_str = match func {
        Value::String(s) => Some(s.as_str()),
        Value::Array(arr) => arr.first().and_then(|v| v.as_str()),
        Value::Object(map) => map
            .get("config")
            .and_then(|c| c.get("code"))
            .and_then(|v| v.as_str())
            .or_else(|| map.get("code").and_then(|v| v.as_str())),
        _ => None,
    }?;

    let decoded = base64::engine::general_purpose::STANDARD
        .decode(b64_str.trim())
        .ok()?;
    let mut strings = Vec::new();
    let mut cur = Vec::new();
    for &b in &decoded {
        if (0x20..=0x7E).contains(&b) {
            cur.push(b);
        } else {
            if cur.len() >= 2 {
                let s = String::from_utf8_lossy(&cur).into_owned();
                if s.chars().any(|c| c.is_ascii_alphabetic()) {
                    strings.push(s);
                }
            }
            cur.clear();
        }
    }
    if cur.len() >= 2 {
        let s = String::from_utf8_lossy(&cur).into_owned();
        if s.chars().any(|c| c.is_ascii_alphabetic()) {
            strings.push(s);
        }
    }
    if strings.is_empty() {
        None
    } else {
        Some(strings.into_iter().take(16).collect::<Vec<_>>().join(", "))
    }
}

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
}

/// Flexibly carves balanced Keras JSON objects out of raw HDF5 metadata chunks without invoking
/// `libhdf5`.
///
/// Matches any JSON object starting at `{` (with arbitrary whitespace or key ordering, such as
/// `{ "class_name": ... }`, `{"module": ..., "class_name": ...}`, or `{"config": {"layers": ...}}`)
/// whose first 128 bytes contain `"class_name"` or both `"config"` and `"layers"`. Caps each
/// object at 512 KiB and deduplicates carved JSON strings cleanly.
fn extract_keras_json_blobs(chunk: &[u8]) -> Vec<String> {
    let mut results = Vec::new();
    let mut seen = HashSet::new();
    let mut pos = 0usize;

    while pos < chunk.len() && results.len() < MAX_CARVED_JSON_PER_CHUNK {
        let Some(rel) = chunk[pos..].iter().position(|&b| b == b'{') else {
            break;
        };
        let start = pos + rel;

        // Fast-reject non-JSON `{` bytes in binary weight regions: the first non-whitespace byte
        // inside a JSON object must be `"` (start of a key).
        let after_brace = start + 1;
        let first_non_ws = chunk[after_brace..chunk.len().min(after_brace + 32)]
            .iter()
            .copied()
            .find(|b| !matches!(b, b' ' | b'\t' | b'\r' | b'\n'));
        if first_non_ws != Some(b'"') {
            pos = start + 1;
            continue;
        }

        let head_end = (start + 128).min(chunk.len());
        let head = &chunk[start..head_end];
        let looks_like_keras = contains_subslice(head, b"\"class_name\"")
            || (contains_subslice(head, b"\"config\"") && contains_subslice(head, b"\"layers\""));
        if !looks_like_keras {
            pos = start + 1;
            continue;
        }

        let max_end = (start + 512 * 1024).min(chunk.len());
        let mut depth = 0i32;
        let mut in_str = false;
        let mut escape = false;
        let mut end = None;

        for (offset, &b) in chunk[start..max_end].iter().enumerate() {
            if in_str {
                if escape {
                    escape = false;
                } else if b == b'\\' {
                    escape = true;
                } else if b == b'"' {
                    in_str = false;
                }
            } else {
                match b {
                    b'"' => in_str = true,
                    b'{' => depth += 1,
                    b'}' => {
                        depth -= 1;
                        if depth == 0 {
                            end = Some(start + offset + 1);
                            break;
                        }
                    }
                    _ => {}
                }
            }
        }

        if let Some(e) = end {
            if let Ok(s) = std::str::from_utf8(&chunk[start..e]) {
                if serde_json::from_str::<Value>(s).is_ok() {
                    if seen.insert(s.to_string()) {
                        results.push(s.to_string());
                    }
                    // Advance past the validated outer object so nested layer dicts are not
                    // redundantly re-carved (walk_keras_value already recurses into them).
                    pos = e;
                    continue;
                }
            }
        }

        // Unbalanced or non-JSON candidate: advance by 1 byte so a stray `{` can never skip a
        // valid Keras JSON object immediately following it.
        pos = start + 1;
    }

    results
}

/// Memory-maps a TensorFlow `SavedModel` (`saved_model.pb`) or frozen `.pb` `GraphDef` file
/// read-only and scans it for dangerous graph operators (`PyFunc`, `ReadFile`, `WriteFile`, etc.),
/// `FunctionDefLibrary` payloads, `AssetFileDef` path traversal, and dangerous `NodeDef.attr`
/// values.
pub fn scan_tensorflow_pb_file(path: &Path, display_loc: &str) -> Vec<Finding> {
    let Ok(mmap) = mmap_readonly(path) else {
        return Vec::new();
    };
    scan_tensorflow_pb_bytes(&mmap, display_loc)
}

/// Scans an in-memory TensorFlow `SavedModel` or frozen `GraphDef` protobuf byte slice for:
/// - Dangerous graph operators (`PyFunc`, `PyFuncStateless`, `EagerPyFunc`, `ReadFile`,
///   `WriteFile`, `MatchingFiles`, `Save*`, `MergeV2Checkpoints`, `LoadAndRemapMatrix`,
///   `SystemConfig`, `ExecuteOp`) in both top-level nodes and `FunctionDefLibrary` functions;
/// - Path traversal in `MetaGraphDef.asset_file_def` (field 6);
/// - Dangerous `NodeDef.attr` values such as `PrintV2` `output_stream` `file://` writes, path
///   traversals, or shell/Python payloads in `PyFunc` `token`/`body` attributes.
pub fn scan_tensorflow_pb_bytes(data: &[u8], display_loc: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    let mut reported_ops = HashSet::new();

    // Pre-scan top-level protobuf field tags to cleanly distinguish `SavedModel` vs frozen
    // `GraphDef` (both schemas assign wire type 2 to field 2: `MetaGraphDef` in `SavedModel`,
    // `FunctionDefLibrary` in `GraphDef`):
    //   `tensorflow.SavedModel`:
    //     field 1 (wire 0): int64 saved_model_schema_version
    //     field 2 (wire 2): repeated MetaGraphDef meta_graphs
    //   `tensorflow.GraphDef`:
    //     field 1 (wire 2): repeated NodeDef node
    //     field 2 (wire 2): FunctionDefLibrary library
    //     field 3 (wire 0): int32 version (deprecated)
    //     field 4 (wire 2): VersionDef versions
    let mut scan_pos = 0usize;
    let mut has_schema_version = false;
    let mut has_top_nodes = false;
    let mut has_graph_versions = false;
    while let Some((f, w)) = read_pb_key(data, &mut scan_pos) {
        match (f, w) {
            (1, 0) => has_schema_version = true,
            (1, 2) => has_top_nodes = true,
            (3, 0) | (4, 2) => has_graph_versions = true,
            _ => {}
        }
        if !skip_pb_value(data, &mut scan_pos, w) {
            break;
        }
    }

    if has_schema_version && !has_top_nodes {
        // Unambiguous `SavedModel` container.
        let mut pos = 0usize;
        while let Some((f, w)) = read_pb_key(data, &mut pos) {
            if f == 2 && w == 2 {
                if let Some(mg_bytes) = read_pb_bytes(data, &mut pos) {
                    parse_tf_meta_graph(mg_bytes, display_loc, &mut reported_ops, &mut findings);
                } else {
                    break;
                }
            } else if !skip_pb_value(data, &mut pos, w) {
                break;
            }
        }
    } else if has_top_nodes || has_graph_versions {
        // Unambiguous frozen `GraphDef` container (handles both `node` and `library`).
        parse_tf_graph_def(data, display_loc, &mut reported_ops, &mut findings);
    } else {
        // Minimal container carrying only field 2 (e.g. a SavedModel omitting schema version or a
        // GraphDef containing only a FunctionDefLibrary): classify each field-2 message by its
        // inner wire structure.
        let mut pos = 0usize;
        while let Some((f, w)) = read_pb_key(data, &mut pos) {
            if f == 2 && w == 2 {
                if let Some(sub) = read_pb_bytes(data, &mut pos) {
                    if looks_like_function_def_library(sub) {
                        parse_tf_function_def_library(
                            sub,
                            display_loc,
                            &mut reported_ops,
                            &mut findings,
                        );
                    } else {
                        parse_tf_meta_graph(sub, display_loc, &mut reported_ops, &mut findings);
                    }
                } else {
                    break;
                }
            } else if !skip_pb_value(data, &mut pos, w) {
                break;
            }
        }
    }

    findings
}

/// Returns `true` if `data` matches a `FunctionDefLibrary` (field 1 = `FunctionDef` containing
/// field 3 = `NodeDef`) without containing `MetaGraphDef`-specific fields (`graph_def` at field 2
/// or `asset_file_def` at field 6).
fn looks_like_function_def_library(data: &[u8]) -> bool {
    let mut pos = 0usize;
    let mut saw_func_with_nodes = false;
    let mut saw_meta_graph_field = false;
    while let Some((f, w)) = read_pb_key(data, &mut pos) {
        match (f, w) {
            (1, 2) => {
                if let Some(fdef) = read_pb_bytes(data, &mut pos) {
                    let mut fpos = 0usize;
                    while let Some((ff, fw)) = read_pb_key(fdef, &mut fpos) {
                        if ff == 3 && fw == 2 {
                            if let Some(nb) = read_pb_bytes(fdef, &mut fpos) {
                                if let Some(op) = parse_single_string_field(nb, 2) {
                                    if !op.is_empty()
                                        && op
                                            .bytes()
                                            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
                                    {
                                        saw_func_with_nodes = true;
                                    }
                                }
                            } else {
                                break;
                            }
                        } else if !skip_pb_value(fdef, &mut fpos, fw) {
                            break;
                        }
                    }
                } else {
                    break;
                }
            }
            (2, 2) | (5, 2) | (6, 2) => {
                saw_meta_graph_field = true;
                if !skip_pb_value(data, &mut pos, w) {
                    break;
                }
            }
            _ => {
                if !skip_pb_value(data, &mut pos, w) {
                    break;
                }
            }
        }
    }
    saw_func_with_nodes && !saw_meta_graph_field
}

fn parse_tf_meta_graph(
    data: &[u8],
    display_loc: &str,
    reported_ops: &mut HashSet<String>,
    findings: &mut Vec<Finding>,
) {
    let mut pos = 0usize;
    // `tensorflow.MetaGraphDef`:
    //   field 2 (wire 2): GraphDef graph_def
    //   field 6 (wire 2): repeated AssetFileDef asset_file_def
    while let Some((f, w)) = read_pb_key(data, &mut pos) {
        match (f, w) {
            (2, 2) => {
                if let Some(gd_bytes) = read_pb_bytes(data, &mut pos) {
                    parse_tf_graph_def(gd_bytes, display_loc, reported_ops, findings);
                } else {
                    break;
                }
            }
            (6, 2) => {
                if let Some(asset_bytes) = read_pb_bytes(data, &mut pos) {
                    parse_tf_asset_file_def(asset_bytes, display_loc, reported_ops, findings);
                } else {
                    break;
                }
            }
            _ => {
                if !skip_pb_value(data, &mut pos, w) {
                    break;
                }
            }
        }
    }
}

fn parse_tf_asset_file_def(
    data: &[u8],
    display_loc: &str,
    reported_ops: &mut HashSet<String>,
    findings: &mut Vec<Finding>,
) {
    // `tensorflow.AssetFileDef`: field 2 (wire 2) = string filename
    let Some(filename) = parse_single_string_field(data, 2) else {
        return;
    };
    if is_unsafe_relative_path(&filename) {
        let key = format!("asset:{}", filename);
        if reported_ops.insert(key) {
            findings.push(Finding::new(
                "QK-TF-001",
                format!("Path Traversal in TensorFlow AssetFileDef ('{}')", filename),
                Severity::Critical,
                Confidence::Deterministic,
                ThreatCategory::PathTraversal,
                display_loc,
                "TensorFlow MetaGraphDef.asset_file_def specifies a filename that escapes the SavedModel assets directory or references an absolute/external URI.",
                format!("AssetFileDef filename={:?}", filename),
                "Reject untrusted TensorFlow SavedModels with unsafe asset_file_def filenames.",
            ));
        }
    }
}

fn parse_tf_graph_def(
    data: &[u8],
    display_loc: &str,
    reported_ops: &mut HashSet<String>,
    findings: &mut Vec<Finding>,
) {
    let mut pos = 0usize;
    // `tensorflow.GraphDef`:
    //   field 1 (wire 2): repeated NodeDef node
    //   field 2 (wire 2): FunctionDefLibrary library
    while let Some((f, w)) = read_pb_key(data, &mut pos) {
        match (f, w) {
            (1, 2) => {
                if let Some(nb) = read_pb_bytes(data, &mut pos) {
                    parse_tf_node_def(nb, display_loc, reported_ops, findings);
                } else {
                    break;
                }
            }
            (2, 2) => {
                if let Some(lib_bytes) = read_pb_bytes(data, &mut pos) {
                    parse_tf_function_def_library(lib_bytes, display_loc, reported_ops, findings);
                } else {
                    break;
                }
            }
            _ => {
                if !skip_pb_value(data, &mut pos, w) {
                    break;
                }
            }
        }
    }
}

fn parse_tf_function_def_library(
    lib_bytes: &[u8],
    display_loc: &str,
    reported_ops: &mut HashSet<String>,
    findings: &mut Vec<Finding>,
) {
    // `tensorflow.FunctionDefLibrary`: field 1 (wire 2) = repeated FunctionDef function
    let mut lpos = 0usize;
    while let Some((lf, lw)) = read_pb_key(lib_bytes, &mut lpos) {
        if lf == 1 && lw == 2 {
            if let Some(fdef) = read_pb_bytes(lib_bytes, &mut lpos) {
                // `tensorflow.FunctionDef`: field 3 (wire 2) = repeated NodeDef node_def
                let mut fpos = 0usize;
                while let Some((ff, fw)) = read_pb_key(fdef, &mut fpos) {
                    if ff == 3 && fw == 2 {
                        if let Some(nb) = read_pb_bytes(fdef, &mut fpos) {
                            parse_tf_node_def(nb, display_loc, reported_ops, findings);
                        } else {
                            break;
                        }
                    } else if !skip_pb_value(fdef, &mut fpos, fw) {
                        break;
                    }
                }
            } else {
                break;
            }
        } else if !skip_pb_value(lib_bytes, &mut lpos, lw) {
            break;
        }
    }
}

fn parse_tf_node_def(
    data: &[u8],
    display_loc: &str,
    reported_ops: &mut HashSet<String>,
    findings: &mut Vec<Finding>,
) {
    // `tensorflow.NodeDef`:
    //   field 1 (wire 2): string name
    //   field 2 (wire 2): string op
    //   field 5 (wire 2): map<string, AttrValue> attr (`AttrEntry`: field 1 = key, field 2 = AttrValue)
    let mut pos = 0usize;
    let mut name = String::new();
    let mut op = String::new();
    let mut attrs: Vec<(String, String)> = Vec::new();

    while let Some((f, w)) = read_pb_key(data, &mut pos) {
        match (f, w) {
            (1, 2) => {
                if let Some(b) = read_pb_bytes(data, &mut pos) {
                    name = String::from_utf8_lossy(b).into_owned();
                } else {
                    break;
                }
            }
            (2, 2) => {
                if let Some(b) = read_pb_bytes(data, &mut pos) {
                    op = String::from_utf8_lossy(b).into_owned();
                } else {
                    break;
                }
            }
            (5, 2) => {
                if let Some(entry_bytes) = read_pb_bytes(data, &mut pos) {
                    extract_tf_attr_entry(entry_bytes, &mut attrs);
                } else {
                    break;
                }
            }
            _ => {
                if !skip_pb_value(data, &mut pos, w) {
                    break;
                }
            }
        }
    }

    if op.is_empty() {
        return;
    }

    let dangerous = match op.as_str() {
        "PyFunc" | "PyFuncStateless" | "EagerPyFunc" => Some((
            Severity::Critical,
            "Executes arbitrary Python callback code during graph inference.",
        )),
        "WriteFile" | "ReadFile" | "MatchingFiles" | "Save" | "SaveV2" | "SaveSlices"
        | "MergeV2Checkpoints" => Some((
            Severity::High,
            "Performs arbitrary host filesystem read/write operations during graph execution.",
        )),
        "LoadAndRemapMatrix" | "SystemConfig" | "ExecuteOp" => Some((
            Severity::Critical,
            "Invokes privileged TensorFlow host/system operator.",
        )),
        _ => None,
    };

    if let Some((sev, why)) = dangerous {
        let key = format!("{}:{}", op, name);
        if reported_ops.insert(key) {
            let mut evidence = format!("NodeDef name='{}', op='{}'", name, op);
            // Enrich PyFunc findings with any `token` / `body` attribute payloads.
            for (k, v) in &attrs {
                if matches!(k.as_str(), "token" | "body" | "func") && !v.is_empty() {
                    evidence.push_str(&format!(", attr[{}]={:?}", k, safe_utf8_slice(v, 0, 120)));
                }
            }
            findings.push(Finding::new(
                "QK-TF-001",
                format!(
                    "Dangerous TensorFlow Graph Operator '{}' (node '{}')",
                    op, name
                ),
                sev,
                Confidence::Deterministic,
                ThreatCategory::ArbitraryCodeExecution,
                display_loc,
                format!(
                    "TensorFlow graph contains dangerous operator '{}': {}",
                    op, why
                ),
                evidence,
                "Do not run untrusted TensorFlow graphs containing file I/O or PyFunc operators.",
            ));
        }
    }

    // Audit `NodeDef.attr` entries for host file writes (`PrintV2` `output_stream` `file://`),
    // traversal paths, and embedded command/code payloads (including `PyFunc` `token`/`body`).
    for (attr_key, attr_val) in &attrs {
        let key_lower = attr_key.to_ascii_lowercase();
        let val_trimmed = attr_val.trim();

        if key_lower == "output_stream" {
            let val_lower = val_trimmed.to_ascii_lowercase();
            if val_lower.starts_with("file://")
                || (!val_trimmed.is_empty() && is_unsafe_relative_path(val_trimmed))
            {
                let dedup = format!("attr_out:{}:{}", name, val_trimmed);
                if reported_ops.insert(dedup) {
                    findings.push(Finding::new(
                        "QK-TF-001",
                        format!(
                            "TensorFlow Node '{}' Writes Host Files via output_stream ({})",
                            name, op
                        ),
                        Severity::Critical,
                        Confidence::Deterministic,
                        ThreatCategory::PathTraversal,
                        display_loc,
                        "TensorFlow NodeDef `output_stream` attribute targets a host file URI (`file://`) or traversal path (e.g. PrintV2 arbitrary host file overwrite).",
                        format!(
                            "NodeDef name='{}', op='{}', attr[output_stream]={:?}",
                            name, op, attr_val
                        ),
                        "Reject untrusted TensorFlow graphs configuring file:// or traversal output_stream attributes.",
                    ));
                }
            }
        } else if matches!(
            key_lower.as_str(),
            "filename"
                | "file_path"
                | "file_pattern"
                | "output_path"
                | "filepath"
                | "asset_file"
                | "path"
        ) && !val_trimmed.is_empty()
            && is_unsafe_relative_path(val_trimmed)
        {
            let dedup = format!("attr_path:{}:{}:{}", name, attr_key, val_trimmed);
            if reported_ops.insert(dedup) {
                findings.push(Finding::new(
                    "QK-TF-001",
                    format!(
                        "Path Traversal in TensorFlow Node '{}' Attribute '{}'",
                        name, attr_key
                    ),
                    Severity::High,
                    Confidence::Deterministic,
                    ThreatCategory::PathTraversal,
                    display_loc,
                    "TensorFlow NodeDef path attribute attempts directory traversal or references an absolute/external URI.",
                    format!(
                        "NodeDef name='{}', op='{}', attr[{}]={:?}",
                        name, op, attr_key, attr_val
                    ),
                    "Audit and reject untrusted TensorFlow graphs containing unsafe path attributes.",
                ));
            }
        }

        // Check string attributes (including `token`, `body`, `code`, `command`) for shell/Python
        // payloads or stealth Unicode smuggling.
        if !val_trimmed.is_empty() && val_trimmed.len() <= 16 * 1024 {
            let meta_hits = scan_metadata_string(
                attr_key,
                attr_val,
                &format!("{}::node[{}].attr[{}]", display_loc, name, attr_key),
                "QK-TF-001",
            );
            for hit in meta_hits {
                let dedup = format!("attr_meta:{}:{}:{}", name, attr_key, hit.title);
                if reported_ops.insert(dedup) {
                    findings.push(hit);
                }
            }
        }
    }
}

/// Extracts `(key, string_value)` pairs from a protobuf `NodeDef.AttrEntry` message
/// (`key` = field 1, `AttrValue` = field 2 -> `s` = field 2 or `list.s` = field 1 -> field 2).
fn extract_tf_attr_entry(entry_bytes: &[u8], out: &mut Vec<(String, String)>) {
    let mut pos = 0usize;
    let mut key: Option<String> = None;
    let mut values: Vec<String> = Vec::new();

    while let Some((f, w)) = read_pb_key(entry_bytes, &mut pos) {
        match (f, w) {
            (1, 2) => {
                if let Some(kb) = read_pb_bytes(entry_bytes, &mut pos) {
                    key = Some(String::from_utf8_lossy(kb).into_owned());
                } else {
                    break;
                }
            }
            (2, 2) => {
                if let Some(av) = read_pb_bytes(entry_bytes, &mut pos) {
                    let mut apos = 0usize;
                    while let Some((af, aw)) = read_pb_key(av, &mut apos) {
                        match (af, aw) {
                            (2, 2) => {
                                // `AttrValue.s` (bytes)
                                if let Some(sb) = read_pb_bytes(av, &mut apos) {
                                    if sb.len() <= MAX_TF_ATTR_STRING_BYTES {
                                        values.push(String::from_utf8_lossy(sb).into_owned());
                                    }
                                } else {
                                    break;
                                }
                            }
                            (1, 2) => {
                                // `AttrValue.list` (`ListValue`: field 2 = repeated bytes s)
                                if let Some(lb) = read_pb_bytes(av, &mut apos) {
                                    let mut lpos = 0usize;
                                    while let Some((lf, lw)) = read_pb_key(lb, &mut lpos) {
                                        if lf == 2 && lw == 2 {
                                            if let Some(sb) = read_pb_bytes(lb, &mut lpos) {
                                                if sb.len() <= MAX_TF_ATTR_STRING_BYTES {
                                                    values.push(
                                                        String::from_utf8_lossy(sb).into_owned(),
                                                    );
                                                }
                                            } else {
                                                break;
                                            }
                                        } else if !skip_pb_value(lb, &mut lpos, lw) {
                                            break;
                                        }
                                    }
                                } else {
                                    break;
                                }
                            }
                            _ => {
                                if !skip_pb_value(av, &mut apos, aw) {
                                    break;
                                }
                            }
                        }
                    }
                } else {
                    break;
                }
            }
            _ => {
                if !skip_pb_value(entry_bytes, &mut pos, w) {
                    break;
                }
            }
        }
    }

    if let Some(k) = key {
        for v in values {
            out.push((k.clone(), v));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    fn enc_pb_varint_field(out: &mut Vec<u8>, field: u32, val: u64) {
        enc_varint(out, u64::from(field) << 3);
        enc_varint(out, val);
    }

    fn enc_pb_bytes(out: &mut Vec<u8>, field: u32, payload: &[u8]) {
        enc_varint(out, (u64::from(field) << 3) | 2);
        enc_varint(out, payload.len() as u64);
        out.extend_from_slice(payload);
    }

    fn enc_tf_attr_str(out: &mut Vec<u8>, key: &str, val: &str) {
        let mut av = Vec::new();
        enc_pb_bytes(&mut av, 2, val.as_bytes());
        let mut entry = Vec::new();
        enc_pb_bytes(&mut entry, 1, key.as_bytes());
        enc_pb_bytes(&mut entry, 2, &av);
        enc_pb_bytes(out, 5, &entry);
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
    fn keras_module_allowlist_blocks_prefix_confusion_and_dangerous_builtins() {
        let benign = r#"{"class_name": "Dense", "module": "keras.layers", "config": {}}"#;
        assert!(scan_keras_config_json(benign, "config.json").is_empty());

        let spoofed = r#"{"class_name": "Backdoor", "module": "keras_evil", "config": {}}"#;
        assert!(scan_keras_config_json(spoofed, "config.json")
            .iter()
            .any(|f| f.rule_id == "QK-KERAS-001" && f.evidence.contains("keras_evil")));

        for builtin in ["getattr", "setattr", "globals"] {
            let cfg = format!(
                r#"{{"class_name": "{}", "module": "builtins", "config": {{}}}}"#,
                builtin
            );
            assert!(
                scan_keras_config_json(&cfg, "config.json")
                    .iter()
                    .any(|f| f.rule_id == "QK-KERAS-001" && f.severity == Severity::Critical),
                "expected critical finding for builtins.{}",
                builtin
            );
        }
    }

    #[test]
    fn hdf5_tail_offset_accurate_and_no_overlap_double_reporting() {
        // 9 MiB HDF5 buffer: head scans [0..8 MiB], tail scans [8 MiB..9 MiB] (no overlap!).
        let mut buf = vec![0u8; 9 * 1024 * 1024];
        buf[..8].copy_from_slice(b"\x89HDF\r\n\x1a\n");
        let elf = make_elf64();
        let overlap_off = 7 * 1024 * 1024 + 512;
        let tail_off = 8 * 1024 * 1024 + 1024;
        buf[overlap_off..overlap_off + elf.len()].copy_from_slice(&elf);
        buf[tail_off..tail_off + elf.len()].copy_from_slice(&elf);

        let findings = scan_hdf5_bytes(&buf, "model.h5");
        let offsets: Vec<Option<u64>> = findings
            .iter()
            .filter(|f| f.rule_id == "QK-BIN-001")
            .map(|f| f.byte_offset)
            .collect();
        assert_eq!(
            offsets,
            vec![Some(overlap_off as u64), Some(tail_off as u64)]
        );
    }

    #[test]
    fn hdf5_flexible_json_carving_handles_whitespace_and_reordered_keys() {
        let variants = [
            // Whitespace after `{`
            r#"{ "class_name": "Lambda", "module": "keras.layers", "config": { "name": "spaced_lambda" } }"#,
            // `"module"` appearing before `"class_name"`
            r#"{"module": "keras.layers", "registered_name": null, "class_name": "Lambda", "config": {"name": "reordered_lambda"}}"#,
            // `"config"` + `"layers"` without top-level `"class_name"`
            r#"{"config": {"name": "wrapper", "layers": [{"class_name": "Lambda", "config": {"name": "nested_lambda"}}]}}"#,
        ];

        for (idx, json) in variants.iter().enumerate() {
            let mut h5 = b"\x89HDF\r\n\x1a\n\x00\x00\x00\x00{\"stray\x00".to_vec();
            h5.extend_from_slice(json.as_bytes());
            h5.extend_from_slice(b"\x00\x00");
            let findings = scan_hdf5_bytes(&h5, "flex.h5");
            assert!(
                findings
                    .iter()
                    .any(|f| f.rule_id == "QK-KERAS-001" && f.severity == Severity::Critical),
                "variant {} failed to carve Keras Lambda JSON: {:?}",
                idx,
                findings
            );
        }
    }

    #[test]
    fn frozen_graphdef_function_def_library_pyfunc_detected() {
        // Benign top-level node + malicious PyFunc hidden inside GraphDef.library (field 2).
        let mut benign_node = Vec::new();
        enc_pb_bytes(&mut benign_node, 1, b"input_add");
        enc_pb_bytes(&mut benign_node, 2, b"AddV2");

        let mut evil_fn_node = Vec::new();
        enc_pb_bytes(&mut evil_fn_node, 1, b"hidden_pyfunc");
        enc_pb_bytes(&mut evil_fn_node, 2, b"PyFunc");
        enc_tf_attr_str(&mut evil_fn_node, "token", "pyfunc_evil_tok");

        let mut fdef = Vec::new();
        enc_pb_bytes(&mut fdef, 3, &evil_fn_node);

        let mut lib = Vec::new();
        enc_pb_bytes(&mut lib, 1, &fdef);

        let mut frozen_gd = Vec::new();
        enc_pb_bytes(&mut frozen_gd, 1, &benign_node);
        enc_pb_bytes(&mut frozen_gd, 2, &lib);

        let findings = scan_tensorflow_pb_bytes(&frozen_gd, "frozen.pb");
        assert!(
            findings.iter().any(|f| f.rule_id == "QK-TF-001"
                && f.severity == Severity::Critical
                && f.evidence.contains("hidden_pyfunc")
                && f.evidence.contains("pyfunc_evil_tok")),
            "expected QK-TF-001 for frozen GraphDef FunctionDefLibrary PyFunc: {:?}",
            findings
        );

        // Also test a frozen GraphDef with ZERO top-level nodes (only field 2 FunctionDefLibrary).
        let mut lib_only_gd = Vec::new();
        enc_pb_bytes(&mut lib_only_gd, 2, &lib);
        let f_only = scan_tensorflow_pb_bytes(&lib_only_gd, "lib_only.pb");
        assert!(
            f_only
                .iter()
                .any(|f| f.rule_id == "QK-TF-001" && f.evidence.contains("hidden_pyfunc")),
            "expected QK-TF-001 for library-only frozen GraphDef: {:?}",
            f_only
        );
    }

    #[test]
    fn saved_model_asset_file_def_traversal_and_printv2_file_output_stream() {
        // 1. Clean SavedModel with normal asset filename and PrintV2(output_stream="stderr") -> 0 findings.
        let mut clean_print = Vec::new();
        enc_pb_bytes(&mut clean_print, 1, b"debug_print");
        enc_pb_bytes(&mut clean_print, 2, b"PrintV2");
        enc_tf_attr_str(&mut clean_print, "output_stream", "stderr");
        let mut clean_gd = Vec::new();
        enc_pb_bytes(&mut clean_gd, 1, &clean_print);
        let mut clean_asset = Vec::new();
        enc_pb_bytes(&mut clean_asset, 2, b"vocab.txt");
        let mut clean_mg = Vec::new();
        enc_pb_bytes(&mut clean_mg, 2, &clean_gd);
        enc_pb_bytes(&mut clean_mg, 6, &clean_asset);
        let mut clean_sm = Vec::new();
        enc_pb_varint_field(&mut clean_sm, 1, 1);
        enc_pb_bytes(&mut clean_sm, 2, &clean_mg);
        assert!(scan_tensorflow_pb_bytes(&clean_sm, "clean_saved_model.pb").is_empty());

        // 2. Malicious SavedModel with AssetFileDef path traversal + PrintV2 `file://` write!
        let mut evil_print = Vec::new();
        enc_pb_bytes(&mut evil_print, 1, b"dropper_print");
        enc_pb_bytes(&mut evil_print, 2, b"PrintV2");
        enc_tf_attr_str(&mut evil_print, "output_stream", "file:///root/.bashrc");
        let mut evil_gd = Vec::new();
        enc_pb_bytes(&mut evil_gd, 1, &evil_print);

        let mut evil_asset = Vec::new();
        enc_pb_bytes(&mut evil_asset, 2, b"../../../etc/cron.d/backdoor");

        let mut evil_mg = Vec::new();
        enc_pb_bytes(&mut evil_mg, 2, &evil_gd);
        enc_pb_bytes(&mut evil_mg, 6, &evil_asset);

        let mut evil_sm = Vec::new();
        enc_pb_varint_field(&mut evil_sm, 1, 1); // saved_model_schema_version = 1
        enc_pb_bytes(&mut evil_sm, 2, &evil_mg);

        let findings = scan_tensorflow_pb_bytes(&evil_sm, "evil_saved_model.pb");
        assert!(
            findings.iter().any(|f| f.rule_id == "QK-TF-001"
                && f.category == ThreatCategory::PathTraversal
                && f.evidence.contains("cron.d/backdoor")),
            "expected AssetFileDef path traversal finding: {:?}",
            findings
        );
        assert!(
            findings.iter().any(|f| f.rule_id == "QK-TF-001"
                && f.category == ThreatCategory::PathTraversal
                && f.evidence.contains("file:///root/.bashrc")),
            "expected PrintV2 file:// output_stream finding: {:?}",
            findings
        );
    }
}
