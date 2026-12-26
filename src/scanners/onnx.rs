//! Pure-Rust Protobuf wire-format security scanner for ONNX (`ModelProto`) models.
//!
//! ONNX models are serialized Protocol Buffers (`onnx.proto3`) that can harbor several distinct
//! attack surfaces even before tensor arithmetic runs:
//! - **External tensor data path traversal (`QK-ONNX-001`)**: `TensorProto.external_data`
//!   (`key = "location"`) entries pointing to `../`, absolute paths, Windows drive letters, or
//!   URI schemes can trick ONNX Runtime into reading arbitrary host files as tensor bytes.
//! - **Custom operator domains & dangerous ops (`QK-ONNX-002`)**: non-standard
//!   `OperatorSetIdProto.domain` / `NodeProto.domain` declarations or dangerous `op_type` names
//!   (`PyFunc`, `Shell`, `Exec`, `ReadFile`, etc.) require loading untrusted native C++/Python
//!   runtime extensions. Subgraphs inside `If`/`Loop`/`Scan` control-flow nodes (`AttributeProto`
//!   fields 5, 6, 10, and 11) are recursively audited up to a maximum depth of 32.
//! - **Metadata payloads (`QK-ONNX-003`) & trailing polyglots (`QK-BIN-001`)**: `metadata_props`
//!   key-value pairs and trailing bytes past the end of the protobuf stream are scanned for
//!   commands, stealth Unicode, and appended executables/archives.
//!
//! The low-level protobuf wire helpers (`read_varint`, `read_pb_key`, `read_pb_bytes`,
//! `skip_pb_value`, `parse_single_string_field`) are shared with the TensorFlow SavedModel
//! scanner in [`crate::scanners::keras_tf`].

use crate::io_util::{is_unsafe_relative_path, mmap_readonly};
use crate::scanners::binary::{scan_magic_signatures, scan_metadata_string};
use crate::types::{Confidence, Finding, Severity, ThreatCategory};
use std::collections::HashSet;
use std::path::Path;

/// Maximum subgraph recursion depth while descending `NodeProto` -> `AttributeProto` -> `GraphProto`
/// to prevent stack overflow on adversarially nested protobuf messages.
const MAX_PB_DEPTH: usize = 32;

/// Memory-maps an ONNX `.onnx` file read-only and scans its `ModelProto` wire structure.
pub fn scan_onnx_file(path: &Path, display_loc: &str) -> Vec<Finding> {
    let Ok(mmap) = mmap_readonly(path) else {
        return Vec::new();
    };
    scan_onnx_bytes(&mmap, display_loc)
}

/// Scans an in-memory ONNX `ModelProto` byte slice for external-data path traversal,
/// custom/dangerous operator domains, suspicious metadata properties, and trailing polyglots.
pub fn scan_onnx_bytes(data: &[u8], display_loc: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    let mut custom_domains = HashSet::new();
    let mut pos = 0usize;

    // `onnx.ModelProto` field numbers:
    //   7  (wire 2): GraphProto graph
    //   8  (wire 2): repeated OperatorSetIdProto opset_import
    //   14 (wire 2): repeated StringStringEntryProto metadata_props
    while let Some((field_num, wire_type)) = read_pb_key(data, &mut pos) {
        match (field_num, wire_type) {
            (7, 2) => {
                if let Some(graph_bytes) = read_pb_bytes(data, &mut pos) {
                    parse_onnx_graph(
                        graph_bytes,
                        display_loc,
                        &mut custom_domains,
                        &mut findings,
                        0,
                    );
                } else {
                    break;
                }
            }
            (8, 2) => {
                if let Some(opset_bytes) = read_pb_bytes(data, &mut pos) {
                    // `OperatorSetIdProto`: field 1 = string domain
                    if let Some(dom) = parse_single_string_field(opset_bytes, 1) {
                        check_onnx_domain(&dom, display_loc, &mut custom_domains, &mut findings);
                    }
                } else {
                    break;
                }
            }
            (14, 2) => {
                if let Some(kv_bytes) = read_pb_bytes(data, &mut pos) {
                    // `StringStringEntryProto`: field 1 = key, field 2 = value
                    if let (Some(k), Some(v)) = (
                        parse_single_string_field(kv_bytes, 1),
                        parse_single_string_field(kv_bytes, 2),
                    ) {
                        findings.extend(scan_metadata_string(
                            &k,
                            &v,
                            &format!("{}::metadata[{}]", display_loc, k),
                            "QK-ONNX-003",
                        ));
                    }
                } else {
                    break;
                }
            }
            _ => {
                if !skip_pb_value(data, &mut pos, wire_type) {
                    break;
                }
            }
        }
    }

    // Check trailing bytes appended past the valid end of the ONNX protobuf stream.
    if pos > 0 && pos + 32 < data.len() {
        let tail_end = data.len().min(pos.saturating_add(2 * 1024 * 1024));
        for h in scan_magic_signatures(&data[pos..tail_end], pos as u64) {
            findings.push(
                Finding::new(
                    "QK-BIN-001",
                    format!("Trailing Polyglot {} After ONNX Protobuf", h.kind),
                    Severity::Critical,
                    Confidence::Deterministic,
                    ThreatCategory::PolyglotPayload,
                    display_loc,
                    "Executable or archive signature found after the ONNX protobuf stream.",
                    h.detail,
                    "Quarantine and re-export the ONNX model from clean weights.",
                )
                .with_offset(pos.saturating_add(h.offset) as u64),
            );
        }
    }

    findings
}

fn parse_onnx_graph(
    data: &[u8],
    display_loc: &str,
    custom_domains: &mut HashSet<String>,
    findings: &mut Vec<Finding>,
    depth: usize,
) {
    if depth > MAX_PB_DEPTH {
        return;
    }
    let mut pos = 0usize;
    // `onnx.GraphProto` field numbers:
    //   1 (wire 2): repeated NodeProto node
    //   5 (wire 2): repeated TensorProto initializer
    while let Some((field_num, wire_type)) = read_pb_key(data, &mut pos) {
        match (field_num, wire_type) {
            (1, 2) => {
                if let Some(node_bytes) = read_pb_bytes(data, &mut pos) {
                    parse_onnx_node(node_bytes, display_loc, custom_domains, findings, depth);
                } else {
                    break;
                }
            }
            (5, 2) => {
                if let Some(tensor_bytes) = read_pb_bytes(data, &mut pos) {
                    parse_onnx_tensor(tensor_bytes, display_loc, findings);
                } else {
                    break;
                }
            }
            _ => {
                if !skip_pb_value(data, &mut pos, wire_type) {
                    break;
                }
            }
        }
    }
}

fn parse_onnx_node(
    data: &[u8],
    display_loc: &str,
    custom_domains: &mut HashSet<String>,
    findings: &mut Vec<Finding>,
    depth: usize,
) {
    let mut pos = 0usize;
    let mut node_name = String::new();
    let mut op_type = String::new();
    let mut domain = String::new();

    // `onnx.NodeProto` field numbers:
    //   3 (wire 2): string name
    //   4 (wire 2): string op_type
    //   5 (wire 2): repeated AttributeProto attribute
    //   7 (wire 2): string domain
    while let Some((field_num, wire_type)) = read_pb_key(data, &mut pos) {
        match (field_num, wire_type) {
            (3, 2) => {
                if let Some(b) = read_pb_bytes(data, &mut pos) {
                    node_name = String::from_utf8_lossy(b).into_owned();
                } else {
                    break;
                }
            }
            (4, 2) => {
                if let Some(b) = read_pb_bytes(data, &mut pos) {
                    op_type = String::from_utf8_lossy(b).into_owned();
                } else {
                    break;
                }
            }
            (7, 2) => {
                if let Some(b) = read_pb_bytes(data, &mut pos) {
                    domain = String::from_utf8_lossy(b).into_owned();
                } else {
                    break;
                }
            }
            (5, 2) => {
                // `onnx.AttributeProto` nested tensor & subgraph fields:
                //   5  (wire 2): TensorProto t
                //   6  (wire 2): GraphProto g (e.g., If/Loop single subgraph)
                //   10 (wire 2): repeated TensorProto tensors
                //   11 (wire 2): repeated GraphProto graphs (multiple control-flow subgraphs)
                if let Some(attr_bytes) = read_pb_bytes(data, &mut pos) {
                    let mut apos = 0usize;
                    while let Some((af, aw)) = read_pb_key(attr_bytes, &mut apos) {
                        match (af, aw) {
                            (5 | 10, 2) => {
                                if let Some(tb) = read_pb_bytes(attr_bytes, &mut apos) {
                                    parse_onnx_tensor(tb, display_loc, findings);
                                } else {
                                    break;
                                }
                            }
                            (6 | 11, 2) => {
                                if let Some(gb) = read_pb_bytes(attr_bytes, &mut apos) {
                                    parse_onnx_graph(
                                        gb,
                                        display_loc,
                                        custom_domains,
                                        findings,
                                        depth + 1,
                                    );
                                } else {
                                    break;
                                }
                            }
                            _ => {
                                if !skip_pb_value(attr_bytes, &mut apos, aw) {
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
                if !skip_pb_value(data, &mut pos, wire_type) {
                    break;
                }
            }
        }
    }

    if !domain.is_empty() {
        check_onnx_domain(&domain, display_loc, custom_domains, findings);
    }

    let op_lower = op_type.to_lowercase();
    if matches!(
        op_lower.as_str(),
        "pyfunc"
            | "pyop"
            | "shell"
            | "exec"
            | "eval"
            | "system"
            | "download"
            | "readfile"
            | "writefile"
    ) {
        findings.push(Finding::new(
            "QK-ONNX-002",
            format!(
                "Dangerous ONNX Operator '{}' (node '{}')",
                op_type, node_name
            ),
            Severity::Critical,
            Confidence::Deterministic,
            ThreatCategory::ArbitraryCodeExecution,
            display_loc,
            "ONNX graph invokes an operator associated with arbitrary Python/native execution or host file access.",
            format!(
                "Node '{}' uses op_type='{}' domain='{}'",
                node_name, op_type, domain
            ),
            "Do not run this ONNX graph with custom op libraries enabled.",
        ));
    }
}

fn parse_onnx_tensor(data: &[u8], display_loc: &str, findings: &mut Vec<Finding>) {
    let mut pos = 0usize;
    let mut tensor_name = String::new();
    // Collect EVERY `external_data` entry with `key == "location"` so a benign trailing duplicate
    // cannot shadow an earlier traversal path.
    let mut ext_locations: Vec<String> = Vec::new();

    // `onnx.TensorProto` field numbers:
    //   8  (wire 2): string name
    //   13 (wire 2): repeated StringStringEntryProto external_data
    while let Some((field_num, wire_type)) = read_pb_key(data, &mut pos) {
        match (field_num, wire_type) {
            (8, 2) => {
                if let Some(b) = read_pb_bytes(data, &mut pos) {
                    tensor_name = String::from_utf8_lossy(b).into_owned();
                } else {
                    break;
                }
            }
            (13, 2) => {
                if let Some(kv) = read_pb_bytes(data, &mut pos) {
                    if let (Some(k), Some(v)) = (
                        parse_single_string_field(kv, 1),
                        parse_single_string_field(kv, 2),
                    ) {
                        if k == "location" {
                            ext_locations.push(v);
                        }
                    }
                } else {
                    break;
                }
            }
            _ => {
                if !skip_pb_value(data, &mut pos, wire_type) {
                    break;
                }
            }
        }
    }

    for loc in ext_locations {
        if is_unsafe_relative_path(&loc) {
            findings.push(
                Finding::new(
                    "QK-ONNX-001",
                    format!("ONNX External Data Path Traversal ('{}')", loc),
                    Severity::Critical,
                    Confidence::Deterministic,
                    ThreatCategory::PathTraversal,
                    display_loc,
                    "ONNX TensorProto external_data location escapes the model directory (arbitrary host file read / exfiltration vulnerability in ONNX Runtime loaders).",
                    format!("Tensor '{}' external_data.location = '{}'", tensor_name, loc),
                    "Do NOT load this ONNX model. Reject external_data paths containing '..' or absolute paths.",
                )
                .with_tensor(tensor_name.clone()),
            );
        }
    }
}

fn check_onnx_domain(
    domain: &str,
    display_loc: &str,
    seen: &mut HashSet<String>,
    findings: &mut Vec<Finding>,
) {
    let standard = matches!(
        domain,
        "" | "ai.onnx"
            | "ai.onnx.ml"
            | "ai.onnx.preview.training"
            | "ai.onnx.training"
            | "com.microsoft"
            | "com.microsoft.nchwc"
            | "com.microsoft.dml"
            | "com.microsoft.experimental"
            | "org.pytorch.aten"
    );
    if !standard && seen.insert(domain.to_string()) {
        findings.push(Finding::new(
            "QK-ONNX-002",
            format!("Non-Standard ONNX Custom Operator Domain ('{}')", domain),
            Severity::High,
            Confidence::Deterministic,
            ThreatCategory::ArbitraryCodeExecution,
            display_loc,
            "ONNX model declares a non-standard operator domain, which requires loading third-party custom C++/Python runtime extensions.",
            format!("Custom operator domain: '{}'", domain),
            "Audit any custom operator library required by this ONNX model before running inference.",
        ));
    }
}

/// Decodes a base-128 Protobuf unsigned varint starting at `*pos`, advancing `*pos` past the
/// encoded bytes. Returns `None` on truncated input or varints exceeding 64 bits.
pub fn read_varint(data: &[u8], pos: &mut usize) -> Option<u64> {
    let mut result = 0u64;
    let mut shift = 0u32;
    while *pos < data.len() && shift < 64 {
        let b = data[*pos];
        *pos += 1;
        result |= ((b & 0x7F) as u64) << shift;
        if (b & 0x80) == 0 {
            return Some(result);
        }
        shift += 7;
    }
    None
}

/// Decodes a Protobuf field tag varint at `*pos` into `(field_number, wire_type)`.
/// Returns `None` at end-of-buffer, on malformed varints, or when `field_number == 0`.
pub fn read_pb_key(data: &[u8], pos: &mut usize) -> Option<(u32, u8)> {
    if *pos >= data.len() {
        return None;
    }
    let key = read_varint(data, pos)?;
    let wire_type = (key & 0x07) as u8;
    let field_num = (key >> 3) as u32;
    if field_num == 0 {
        return None;
    }
    Some((field_num, wire_type))
}

/// Reads a Protobuf length-delimited field (wire type 2) starting at `*pos` with overflow-safe
/// bounds checking, advancing `*pos` past the payload slice.
pub fn read_pb_bytes<'a>(data: &'a [u8], pos: &mut usize) -> Option<&'a [u8]> {
    let raw_len = read_varint(data, pos)?;
    let len = usize::try_from(raw_len).ok()?;
    let end = pos.checked_add(len)?;
    if end > data.len() {
        return None;
    }
    let slice = &data[*pos..end];
    *pos = end;
    Some(slice)
}

/// Advances `*pos` past an uninterested Protobuf field value according to `wire_type`
/// (`0` = varint, `1` = 64-bit fixed, `2` = length-delimited, `5` = 32-bit fixed).
/// Returns `false` if the wire type is unsupported or the field extends past `data`.
pub fn skip_pb_value(data: &[u8], pos: &mut usize, wire_type: u8) -> bool {
    match wire_type {
        0 => read_varint(data, pos).is_some(),
        1 => {
            let Some(end) = pos.checked_add(8) else {
                return false;
            };
            if end > data.len() {
                return false;
            }
            *pos = end;
            true
        }
        2 => read_pb_bytes(data, pos).is_some(),
        5 => {
            let Some(end) = pos.checked_add(4) else {
                return false;
            };
            if end > data.len() {
                return false;
            }
            *pos = end;
            true
        }
        _ => false,
    }
}

/// Scans a serialized Protobuf message `data` for the first length-delimited UTF-8 string at
/// `target_field`, skipping unrelated fields along the way.
pub fn parse_single_string_field(data: &[u8], target_field: u32) -> Option<String> {
    let mut pos = 0usize;
    while let Some((f, w)) = read_pb_key(data, &mut pos) {
        if f == target_field && w == 2 {
            let b = read_pb_bytes(data, &mut pos)?;
            return Some(String::from_utf8_lossy(b).into_owned());
        }
        if !skip_pb_value(data, &mut pos, w) {
            break;
        }
    }
    None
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

    fn enc_bytes(out: &mut Vec<u8>, field: u32, payload: &[u8]) {
        enc_varint(out, ((field as u64) << 3) | 2);
        enc_varint(out, payload.len() as u64);
        out.extend_from_slice(payload);
    }

    #[test]
    fn onnx_checks_every_external_data_location_and_repeated_attr_subgraphs() {
        // TensorProto with two `location` entries: first malicious, second benign shadowing decoy.
        let mut kv_bad = Vec::new();
        enc_bytes(&mut kv_bad, 1, b"location");
        enc_bytes(&mut kv_bad, 2, b"../../etc/shadow");
        let mut kv_decoy = Vec::new();
        enc_bytes(&mut kv_decoy, 1, b"location");
        enc_bytes(&mut kv_decoy, 2, b"weights.bin");
        let mut bad_tensor = Vec::new();
        enc_bytes(&mut bad_tensor, 8, b"shadowed_tensor");
        enc_bytes(&mut bad_tensor, 13, &kv_bad);
        enc_bytes(&mut bad_tensor, 13, &kv_decoy);

        // Nested subgraph inside AttributeProto.graphs (field 11) containing PyFunc
        // AND AttributeProto.tensors (field 10) containing the shadowed traversal tensor.
        let mut inner_node = Vec::new();
        enc_bytes(&mut inner_node, 3, b"nested_pwn");
        enc_bytes(&mut inner_node, 4, b"PyFunc");
        let mut inner_graph = Vec::new();
        enc_bytes(&mut inner_graph, 1, &inner_node);

        let mut attr = Vec::new();
        enc_bytes(&mut attr, 10, &bad_tensor);
        enc_bytes(&mut attr, 11, &inner_graph);

        let mut if_node = Vec::new();
        enc_bytes(&mut if_node, 3, b"branch_if");
        enc_bytes(&mut if_node, 4, b"If");
        enc_bytes(&mut if_node, 5, &attr);

        let mut root_graph = Vec::new();
        enc_bytes(&mut root_graph, 1, &if_node);
        let mut model = Vec::new();
        enc_bytes(&mut model, 7, &root_graph);

        let findings = scan_onnx_bytes(&model, "nested.onnx");
        assert!(
            findings.iter().any(|f| f.rule_id == "QK-ONNX-001"),
            "expected QK-ONNX-001 from first external_data location in AttributeProto.tensors: {:?}",
            findings
        );
        assert!(
            findings
                .iter()
                .any(|f| f.rule_id == "QK-ONNX-002" && f.title.contains("PyFunc")),
            "expected QK-ONNX-002 from AttributeProto.graphs subgraph: {:?}",
            findings
        );
    }
}
