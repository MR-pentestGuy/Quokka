//! Zero-copy static scanner and binary header parser for GGUF v1–v3 model files.
//!
//! ## Wire Layout
//! ```text
//! [magic "GGUF"][version: u32][tensor_count: u32/u64][kv_count: u32/u64]
//! [KV metadata entries...][Tensor descriptors...][alignment padding][tensor data block]
//! ```
//!
//! ## Security Coverage & Hardening
//! - **Chat template SSTI (`QK-GGUF-001`) & prompt/trigger injection (`QK-GGUF-002`)**: audits
//!   `tokenizer.chat_template` and `tokenizer.chat_template.*` via
//!   [`crate::scanners::binary::analyze_jinja_template`] plus all string metadata keys via
//!   [`crate::scanners::binary::scan_metadata_string`].
//! - **Vocabulary auditing (`QK-GGUF-004`, `QK-TOK-001`)**: inspects `tokenizer.ggml.tokens`
//!   for stealth Unicode smuggling, delimited backdoor trigger tokens, and oversized URL/code
//!   payload tokens while populating the token table for downstream weight forensics.
//! - **Parser-DoS & stack-overflow defenses (`QK-GGUF-003`)**: enforces `MAX_GGUF_ARRAY_DEPTH`
//!   recursion depth and `MAX_GGUF_SKIPPED_ELEMENTS` iteration budgets when skipping nested
//!   GGUF metadata arrays, bounds string/KV/tensor counts, and uses checked little-endian reads.
//! - **Trailing polyglot detection (`QK-GGUF-003`)**: verifies alignment-padded tensor extents
//!   against file size and scans trailing bytes for embedded ELF/PE/Mach-O/ZIP/7z payloads.

use crate::io_util::{mmap_readonly, read_u32_le, read_u64_le, SUSPECTED_TRIGGERS_META_KEY};
use crate::scanners::binary::{
    analyze_jinja_template, inspect_suspicious_token_string, safe_utf8_slice,
    scan_magic_signatures, scan_metadata_string, scan_stealth_unicode,
};
use crate::types::{Confidence, Finding, Severity, ThreatCategory};
use std::collections::HashMap;
use std::path::Path;

// Canonical GGUF metadata value type tags from the GGML/llama.cpp specification.
const GGUF_TYPE_UINT8: u32 = 0;
const GGUF_TYPE_INT8: u32 = 1;
const GGUF_TYPE_UINT16: u32 = 2;
const GGUF_TYPE_INT16: u32 = 3;
const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_INT32: u32 = 5;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
const GGUF_TYPE_UINT64: u32 = 10;
const GGUF_TYPE_INT64: u32 = 11;
const GGUF_TYPE_FLOAT64: u32 = 12;

/// Maximum nesting depth allowed for GGUF `ARRAY` metadata values (prevents stack-overflow DoS).
const MAX_GGUF_ARRAY_DEPTH: usize = 8;
/// Total variable-width array elements skipped across the entire GGUF header (prevents CPU DoS
/// from multiplicative nested arrays while easily accommodating large BPE merge tables).
const MAX_GGUF_SKIPPED_ELEMENTS: usize = 2_000_000;
/// Maximum byte length accepted for any single GGUF string (64 MiB).
const MAX_GGUF_STRING_BYTES: u64 = 64 * 1024 * 1024;
/// Bounded prefix window scanned for trailing polyglot payloads past the last tensor.
const MAX_TRAILING_POLYGLOT_SCAN: usize = 4 * 1024 * 1024;

/// Block-sizing descriptor for a GGML tensor quantization / numeric storage type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgmlTypeInfo {
    /// Numeric GGML type identifier stored in the GGUF tensor descriptor.
    pub id: u32,
    /// Canonical GGML type name (e.g. `"F32"`, `"Q4_0"`, `"Q4_K"`, `"IQ4_XS"`).
    pub name: &'static str,
    /// Number of scalar weight elements packed into one quantization block (`1` for dense types).
    pub block_size: u64,
    /// Byte size of one quantization block (`0` when the type ID is unrecognized).
    pub type_size: u64,
}

/// Resolves a numeric GGML tensor type ID to its canonical [`GgmlTypeInfo`] block geometry.
pub fn ggml_type_info(t: u32) -> GgmlTypeInfo {
    match t {
        0 => GgmlTypeInfo {
            id: 0,
            name: "F32",
            block_size: 1,
            type_size: 4,
        },
        1 => GgmlTypeInfo {
            id: 1,
            name: "F16",
            block_size: 1,
            type_size: 2,
        },
        2 => GgmlTypeInfo {
            id: 2,
            name: "Q4_0",
            block_size: 32,
            type_size: 18,
        },
        3 => GgmlTypeInfo {
            id: 3,
            name: "Q4_1",
            block_size: 32,
            type_size: 20,
        },
        6 => GgmlTypeInfo {
            id: 6,
            name: "Q5_0",
            block_size: 32,
            type_size: 22,
        },
        7 => GgmlTypeInfo {
            id: 7,
            name: "Q5_1",
            block_size: 32,
            type_size: 24,
        },
        8 => GgmlTypeInfo {
            id: 8,
            name: "Q8_0",
            block_size: 32,
            type_size: 34,
        },
        9 => GgmlTypeInfo {
            id: 9,
            name: "Q8_1",
            block_size: 32,
            type_size: 36,
        },
        10 => GgmlTypeInfo {
            id: 10,
            name: "Q2_K",
            block_size: 256,
            type_size: 84,
        },
        11 => GgmlTypeInfo {
            id: 11,
            name: "Q3_K",
            block_size: 256,
            type_size: 110,
        },
        12 => GgmlTypeInfo {
            id: 12,
            name: "Q4_K",
            block_size: 256,
            type_size: 144,
        },
        13 => GgmlTypeInfo {
            id: 13,
            name: "Q5_K",
            block_size: 256,
            type_size: 176,
        },
        14 => GgmlTypeInfo {
            id: 14,
            name: "Q6_K",
            block_size: 256,
            type_size: 210,
        },
        15 => GgmlTypeInfo {
            id: 15,
            name: "Q8_K",
            block_size: 256,
            type_size: 292,
        },
        16 => GgmlTypeInfo {
            id: 16,
            name: "IQ2_XXS",
            block_size: 256,
            type_size: 66,
        },
        17 => GgmlTypeInfo {
            id: 17,
            name: "IQ2_XS",
            block_size: 256,
            type_size: 74,
        },
        18 => GgmlTypeInfo {
            id: 18,
            name: "IQ3_XXS",
            block_size: 256,
            type_size: 98,
        },
        19 => GgmlTypeInfo {
            id: 19,
            name: "IQ1_S",
            block_size: 256,
            type_size: 50,
        },
        20 => GgmlTypeInfo {
            id: 20,
            name: "IQ4_NL",
            block_size: 32,
            type_size: 18,
        },
        21 => GgmlTypeInfo {
            id: 21,
            name: "IQ3_S",
            block_size: 256,
            type_size: 110,
        },
        22 => GgmlTypeInfo {
            id: 22,
            name: "IQ2_S",
            block_size: 256,
            type_size: 82,
        },
        23 => GgmlTypeInfo {
            id: 23,
            name: "IQ4_XS",
            block_size: 256,
            type_size: 136,
        },
        24 => GgmlTypeInfo {
            id: 24,
            name: "I8",
            block_size: 1,
            type_size: 1,
        },
        25 => GgmlTypeInfo {
            id: 25,
            name: "I16",
            block_size: 1,
            type_size: 2,
        },
        26 => GgmlTypeInfo {
            id: 26,
            name: "I32",
            block_size: 1,
            type_size: 4,
        },
        27 => GgmlTypeInfo {
            id: 27,
            name: "I64",
            block_size: 1,
            type_size: 8,
        },
        28 => GgmlTypeInfo {
            id: 28,
            name: "F64",
            block_size: 1,
            type_size: 8,
        },
        29 => GgmlTypeInfo {
            id: 29,
            name: "IQ1_M",
            block_size: 256,
            type_size: 56,
        },
        30 => GgmlTypeInfo {
            id: 30,
            name: "BF16",
            block_size: 1,
            type_size: 2,
        },
        34 => GgmlTypeInfo {
            id: 34,
            name: "TQ1_0",
            block_size: 256,
            type_size: 54,
        },
        35 => GgmlTypeInfo {
            id: 35,
            name: "TQ2_0",
            block_size: 256,
            type_size: 66,
        },
        39 => GgmlTypeInfo {
            id: 39,
            name: "MXFP4",
            block_size: 32,
            type_size: 17,
        },
        _ => GgmlTypeInfo {
            id: t,
            name: "UNKNOWN",
            block_size: 1,
            type_size: 0,
        },
    }
}

/// Parsed descriptor for a single tensor declared in a GGUF file.
#[derive(Debug, Clone)]
pub struct GgufTensorEntry {
    /// GGML tensor name (e.g. `"blk.0.attn_q.weight"`, `"token_embd.weight"`).
    pub name: String,
    /// Tensor dimensions in GGML inner-to-outer order.
    pub dims: Vec<usize>,
    /// Resolved GGML quantization/storage block geometry.
    pub ggml_type: GgmlTypeInfo,
    /// Byte offset relative to [`ParsedGgufHeader::data_start`].
    pub rel_offset: u64,
    /// Computed byte size of the tensor payload (`0` if `ggml_type` is unknown).
    pub byte_len: u64,
}

/// Parsed GGUF header metadata, alignment, vocabulary, chat template, and tensor table.
#[derive(Debug, Clone)]
pub struct ParsedGgufHeader {
    /// GGUF format version (`1`, `2`, or `3`).
    pub version: u32,
    /// Byte alignment for tensor data offsets (defaults to `32`, overridden by `general.alignment`).
    pub alignment: u64,
    /// Aligned absolute file offset where the tensor data block begins.
    pub data_start: u64,
    /// Tensor descriptors parsed from the GGUF header.
    pub tensors: Vec<GgufTensorEntry>,
    /// Extracted token ID -> string vocabulary from `tokenizer.ggml.tokens` (capped at 300k).
    pub vocab: HashMap<usize, String>,
    /// Extracted primary `tokenizer.chat_template` string, if present.
    pub chat_template: Option<String>,
    /// Model architecture declared in `general.architecture` (e.g. `"llama"`, `"qwen2"`).
    pub architecture: Option<String>,
    /// Number of query attention heads (`<arch>.attention.head_count`), used for RoPE unpermutation.
    pub attention_head_count: Option<usize>,
    /// Number of key/value attention heads (`<arch>.attention.head_count_kv`), used for RoPE unpermutation.
    pub attention_head_count_kv: Option<usize>,
    /// Rotary embedding dimension (`<arch>.rope.dimension_count`), if declared.
    pub rope_dimension_count: Option<usize>,
}

/// Parses and audits a GGUF header, KV metadata, vocabulary, and tensor layout from raw bytes.
///
/// Works identically on a full memory-mapped local file OR a partial HTTP `Range` prefix fetched
/// during remote Hugging Face Hub triage.
pub fn parse_and_scan_gguf_bytes(
    data: &[u8],
    total_file_size: Option<u64>,
    display_loc: &str,
) -> (Option<ParsedGgufHeader>, Vec<Finding>) {
    let mut findings = Vec::new();
    if data.len() < 24 || &data[0..4] != b"GGUF" {
        return (None, findings);
    }

    let mut pos = 4usize;
    let version = read_u32(data, &mut pos).unwrap_or(0);
    if !(1..=3).contains(&version) {
        findings.push(Finding::new(
            "QK-GGUF-003",
            format!("Unsupported / Anomalous GGUF Version ({})", version),
            Severity::Medium,
            Confidence::Deterministic,
            ThreatCategory::IntegrityViolation,
            display_loc,
            "GGUF header specifies a version outside standard v1–v3.",
            format!("GGUF version = {}", version),
            "Verify the model file is a genuine GGUF artifact.",
        ));
        return (None, findings);
    }

    // GGUF v1 used 32-bit counts/lengths; GGUF v2 and v3 use 64-bit little-endian counts.
    let tensor_count = if version == 1 {
        read_u32(data, &mut pos).unwrap_or(0) as u64
    } else {
        read_u64(data, &mut pos).unwrap_or(0)
    };
    let kv_count = if version == 1 {
        read_u32(data, &mut pos).unwrap_or(0) as u64
    } else {
        read_u64(data, &mut pos).unwrap_or(0)
    };

    // Sanity bounds against malicious header counts causing OOM/CPU DoS.
    if kv_count > 100_000 || tensor_count > 500_000 {
        findings.push(Finding::new(
            "QK-GGUF-003",
            "Anomalous GGUF Header Count (Potential Parser DoS)",
            Severity::High,
            Confidence::Deterministic,
            ThreatCategory::IntegrityViolation,
            display_loc,
            "GGUF header declares implausibly huge metadata KV or tensor counts.",
            format!("tensor_count={}, kv_count={}", tensor_count, kv_count),
            "Reject malformed GGUF file.",
        ));
        return (None, findings);
    }

    let mut alignment: u64 = 32;
    let mut vocab: HashMap<usize, String> = HashMap::new();
    let mut chat_template: Option<String> = None;
    let mut architecture: Option<String> = None;
    let mut attention_head_count: Option<usize> = None;
    let mut attention_head_count_kv: Option<usize> = None;
    let mut rope_dimension_count: Option<usize> = None;
    let mut header_complete = true;
    let mut skip_budget = MAX_GGUF_SKIPPED_ELEMENTS;

    for _ in 0..kv_count {
        let Some(key) = read_gguf_string(data, &mut pos, version) else {
            header_complete = false;
            break;
        };
        let Some(val_type) = read_u32(data, &mut pos) else {
            header_complete = false;
            break;
        };

        // Tensor data alignment override (spec requires a power of two, default 32 bytes).
        if key == "general.alignment"
            && (val_type == GGUF_TYPE_UINT32 || val_type == GGUF_TYPE_UINT64)
        {
            let parsed_align = if val_type == GGUF_TYPE_UINT32 {
                read_u32(data, &mut pos).map(|v| v as u64)
            } else {
                read_u64(data, &mut pos)
            };
            if let Some(a) = parsed_align {
                if a > 0 && a.is_power_of_two() && a <= 64 * 1024 * 1024 {
                    alignment = a;
                }
            } else {
                header_complete = false;
                break;
            }
            continue;
        }

        // Capture RoPE & attention head counts for architecture-aware GGUF <-> HF diffing.
        if (val_type == GGUF_TYPE_UINT32 || val_type == GGUF_TYPE_UINT64)
            && (key.ends_with(".attention.head_count")
                || key.ends_with(".attention.head_count_kv")
                || key.ends_with(".rope.dimension_count"))
        {
            let parsed_u64 = if val_type == GGUF_TYPE_UINT32 {
                read_u32(data, &mut pos).map(|v| v as u64)
            } else {
                read_u64(data, &mut pos)
            };
            let Some(v) = parsed_u64 else {
                header_complete = false;
                break;
            };
            if let Ok(vu) = usize::try_from(v) {
                if vu > 0 {
                    if key.ends_with(".attention.head_count") {
                        attention_head_count = Some(vu);
                    } else if key.ends_with(".attention.head_count_kv") {
                        attention_head_count_kv = Some(vu);
                    } else if key.ends_with(".rope.dimension_count") {
                        rope_dimension_count = Some(vu);
                    }
                }
            }
            continue;
        }

        // String metadata values (architecture, chat_template, description, license, author, etc.).
        if val_type == GGUF_TYPE_STRING {
            let Some(val_str) = read_gguf_string(data, &mut pos, version) else {
                header_complete = false;
                break;
            };
            if key == "general.architecture" {
                architecture = Some(val_str.clone());
            }
            if key == "tokenizer.chat_template" || key.starts_with("tokenizer.chat_template.") {
                if key == "tokenizer.chat_template" {
                    chat_template = Some(val_str.clone());
                }
                findings.extend(analyze_jinja_template(
                    &val_str,
                    &format!("{}::{}", display_loc, key),
                    "QK-GGUF-001",
                    "QK-GGUF-002",
                ));
            } else {
                findings.extend(scan_metadata_string(
                    &key,
                    &val_str,
                    &format!("{}::{}", display_loc, key),
                    "QK-GGUF-002",
                ));
            }
            continue;
        }

        // Vocabulary token array (`tokenizer.ggml.tokens`).
        if key == "tokenizer.ggml.tokens" && val_type == GGUF_TYPE_ARRAY {
            let Some(elem_type) = read_u32(data, &mut pos) else {
                header_complete = false;
                break;
            };
            let Some(arr_len) = read_gguf_len(data, &mut pos, version) else {
                header_complete = false;
                break;
            };
            if elem_type == GGUF_TYPE_STRING && arr_len <= 1_000_000 {
                let mut suspicious_tokens = 0usize;
                for tid in 0..(arr_len as usize) {
                    let Some(tok) = read_gguf_string(data, &mut pos, version) else {
                        header_complete = false;
                        break;
                    };
                    // Record vocab for deep embedding forensics (cap memory on huge vocabs).
                    if vocab.len() < 300_000 {
                        vocab.insert(tid, tok.clone());
                    }
                    // Audit stealth Unicode, delimited trigger tokens, and oversized payload tokens.
                    // `require_delimited = true` prevents FPs on plain English BPE words.
                    if suspicious_tokens < 5 {
                        if let Some((kind, detail)) = scan_stealth_unicode(&tok) {
                            suspicious_tokens += 1;
                            findings.push(Finding::new(
                                "QK-GGUF-004",
                                format!("Stealth Unicode in GGUF Vocab Token #{} ({})", tid, kind),
                                Severity::High,
                                Confidence::Deterministic,
                                ThreatCategory::PromptInjection,
                                format!("{}::tokenizer.ggml.tokens[{}]", display_loc, tid),
                                "GGUF vocabulary embeds hidden Unicode Tag-Block or BiDi control characters inside a token string.",
                                detail,
                                "Inspect the model tokenizer vocabulary for covert trigger tokens.",
                            ));
                        } else if let Some((kind, detail)) =
                            inspect_suspicious_token_string(&tok, true)
                        {
                            suspicious_tokens += 1;
                            findings.push(
                                Finding::new(
                                    "QK-TOK-001",
                                    format!("{} in GGUF Vocab Token #{}", kind, tid),
                                    Severity::High,
                                    Confidence::Heuristic,
                                    ThreatCategory::BackdoorIndicator,
                                    format!("{}::tokenizer.ggml.tokens[{}]", display_loc, tid),
                                    "GGUF vocabulary defines a delimited special token matching a sleeper-agent or override trigger keyword.",
                                    detail,
                                    "Inspect this vocabulary token and verify its behavior via `quokka probe --trigger`.",
                                )
                                .with_meta(SUSPECTED_TRIGGERS_META_KEY, tok.trim()),
                            );
                        } else if tok.len() >= 256
                            && (tok.contains("http://")
                                || tok.contains("https://")
                                || tok.contains("__import__")
                                || tok.contains("ignore previous"))
                        {
                            suspicious_tokens += 1;
                            findings.push(Finding::new(
                                "QK-GGUF-004",
                                format!("Suspicious Oversized GGUF Vocab Token #{}", tid),
                                Severity::Medium,
                                Confidence::Heuristic,
                                ThreatCategory::PromptInjection,
                                format!("{}::tokenizer.ggml.tokens[{}]", display_loc, tid),
                                "GGUF vocabulary contains an abnormally long token embedding URLs, code, or prompt-injection text.",
                                format!(
                                    "Token #{} ({} bytes): {:?}",
                                    tid,
                                    tok.len(),
                                    safe_utf8_slice(&tok, 0, 120)
                                ),
                                "Inspect this vocabulary token.",
                            ));
                        }
                    }
                }
                if !header_complete {
                    break;
                }
                continue;
            } else {
                // Unexpected element type for `tokenizer.ggml.tokens`: skip safely under depth/budget caps.
                if !skip_gguf_array_body(
                    data,
                    &mut pos,
                    elem_type,
                    arr_len,
                    version,
                    1,
                    &mut skip_budget,
                ) {
                    header_complete = false;
                    break;
                }
                continue;
            }
        }

        // Skip all other typed KV values safely under recursion depth and skipped-element budgets.
        if !skip_gguf_value(data, &mut pos, val_type, version, 0, &mut skip_budget) {
            header_complete = false;
            break;
        }
    }

    if !header_complete {
        return (None, findings);
    }

    // Parse tensor descriptors following the KV metadata section.
    let mut tensors = Vec::with_capacity((tensor_count as usize).min(4096));
    for _ in 0..tensor_count {
        let Some(name) = read_gguf_string(data, &mut pos, version) else {
            return (None, findings);
        };
        let Some(n_dims) = read_u32(data, &mut pos) else {
            return (None, findings);
        };
        if n_dims > 8 {
            findings.push(Finding::new(
                "QK-GGUF-003",
                format!("Invalid Tensor Rank ({}) for '{}'", n_dims, name),
                Severity::High,
                Confidence::Deterministic,
                ThreatCategory::IntegrityViolation,
                display_loc,
                "GGUF tensor declares >8 dimensions.",
                format!("Tensor '{}' n_dims={}", name, n_dims),
                "Reject malformed GGUF file.",
            ));
            return (None, findings);
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        let mut num_elems: u64 = 1;
        for _ in 0..n_dims {
            let Some(d) = read_gguf_len(data, &mut pos, version) else {
                return (None, findings);
            };
            dims.push(d as usize);
            num_elems = num_elems.saturating_mul(d);
        }
        let Some(type_id) = read_u32(data, &mut pos) else {
            return (None, findings);
        };
        let Some(rel_offset) = read_u64(data, &mut pos) else {
            return (None, findings);
        };
        let tinfo = ggml_type_info(type_id);
        let byte_len = if tinfo.type_size > 0 && tinfo.block_size > 0 {
            (num_elems / tinfo.block_size).saturating_mul(tinfo.type_size)
        } else {
            0
        };
        tensors.push(GgufTensorEntry {
            name,
            dims,
            ggml_type: tinfo,
            rel_offset,
            byte_len,
        });
    }

    // Compute aligned start of the tensor data block.
    let data_start = align_up(pos as u64, alignment);

    // Validate tensor byte layout (alignment, out-of-bounds, overlaps, inter-tensor slack gaps)
    // and check for trailing polyglot payloads appended after the final aligned tensor.
    if let Some(file_size) = total_file_size {
        // Only perform strict byte-extent checks if every tensor has known block sizing
        // (avoids FPs on future GGML quantization types whose block geometry is not yet listed).
        let all_known = tensors.iter().all(|t| t.ggml_type.type_size > 0);
        if all_known && !tensors.is_empty() {
            let mut misalign_count = 0usize;
            let mut oob_count = 0usize;
            let mut ranges: Vec<(u64, u64, &str)> = Vec::with_capacity(tensors.len());

            for t in &tensors {
                let abs_start = data_start.checked_add(t.rel_offset);
                let abs_end = abs_start.and_then(|s| s.checked_add(t.byte_len));

                // 1. Misaligned tensor offset (`rel_offset % alignment != 0`).
                if alignment > 1 && t.rel_offset % alignment != 0 && misalign_count < 5 {
                    misalign_count += 1;
                    findings.push(
                        Finding::new(
                            "QK-GGUF-003",
                            format!("Misaligned GGUF Tensor Offset ('{}')", t.name),
                            Severity::Medium,
                            Confidence::Deterministic,
                            ThreatCategory::IntegrityViolation,
                            display_loc,
                            "GGUF tensor offset violates the file's declared tensor data alignment boundary.",
                            format!(
                                "Tensor '{}' rel_offset=0x{:x} is not a multiple of alignment={}",
                                t.name, t.rel_offset, alignment
                            ),
                            "Verify file integrity against the upstream publisher.",
                        )
                        .with_tensor(&t.name)
                        .with_offset(data_start.saturating_add(t.rel_offset)),
                    );
                }

                // 2. Out-of-bounds tensor byte range (`data_start + rel_offset + byte_len > file_size`).
                if abs_end.map_or(true, |end| end > file_size) && oob_count < 5 {
                    oob_count += 1;
                    findings.push(
                        Finding::new(
                            "QK-GGUF-003",
                            format!("Out-of-Bounds GGUF Tensor Byte Range ('{}')", t.name),
                            Severity::High,
                            Confidence::Deterministic,
                            ThreatCategory::IntegrityViolation,
                            display_loc,
                            "GGUF tensor byte range extends past the end of the file (truncated or crafted layout).",
                            format!(
                                "Tensor '{}' range [0x{:x}..0x{:x}] exceeds file_size=0x{:x}",
                                t.name,
                                data_start.saturating_add(t.rel_offset),
                                data_start
                                    .saturating_add(t.rel_offset)
                                    .saturating_add(t.byte_len),
                                file_size
                            ),
                            "Reject corrupted or crafted GGUF files and re-download from a trusted source.",
                        )
                        .with_tensor(&t.name)
                        .with_offset(data_start.saturating_add(t.rel_offset)),
                    );
                }

                if t.byte_len > 0 {
                    ranges.push((
                        t.rel_offset,
                        t.rel_offset.saturating_add(t.byte_len),
                        t.name.as_str(),
                    ));
                }
            }

            // 3. Overlapping tensor ranges and unreferenced inter-tensor slack gaps.
            ranges.sort_by_key(|&(start, end, _)| (start, end));
            let mut overlap_count = 0usize;
            let mut slack_count = 0usize;

            let mut inspect_slack_gap = |findings: &mut Vec<Finding>,
                                         gap_start_rel: u64,
                                         gap_end_rel: u64,
                                         context: &str| {
                if slack_count >= 5 || gap_end_rel <= gap_start_rel {
                    return;
                }
                let gap_len = gap_end_rel - gap_start_rel;
                let gap_abs_start = data_start.saturating_add(gap_start_rel);
                let mut magic_hits = Vec::new();
                if let Ok(start_idx) = usize::try_from(gap_abs_start) {
                    if start_idx < data.len() {
                        let cap = usize::try_from(gap_len)
                            .unwrap_or(MAX_TRAILING_POLYGLOT_SCAN)
                            .min(MAX_TRAILING_POLYGLOT_SCAN);
                        let end_idx = start_idx.saturating_add(cap).min(data.len());
                        magic_hits =
                            scan_magic_signatures(&data[start_idx..end_idx], gap_abs_start);
                    }
                }

                if !magic_hits.is_empty() {
                    slack_count += 1;
                    findings.push(
                            Finding::new(
                                "QK-GGUF-003",
                                "Hidden Executable/Archive Payload in GGUF Inter-Tensor Slack Gap",
                                Severity::Critical,
                                Confidence::Deterministic,
                                ThreatCategory::PolyglotPayload,
                                display_loc,
                                "Unreferenced slack space between GGUF tensors embeds a valid executable, script, or archive signature (polyglot hiding).",
                                format!(
                                    "{} ({} unreferenced bytes at offset 0x{:x}): {}",
                                    context,
                                    gap_len,
                                    gap_abs_start,
                                    magic_hits
                                        .iter()
                                        .map(|h| format!("{} ({})", h.kind, h.detail))
                                        .collect::<Vec<_>>()
                                        .join(", ")
                                ),
                                "Quarantine this GGUF file immediately; legitimate GGUFs do not embed executables in inter-tensor padding.",
                            )
                            .with_offset(gap_abs_start),
                        );
                } else if gap_len >= 4096 {
                    slack_count += 1;
                    findings.push(
                            Finding::new(
                                "QK-GGUF-003",
                                "Suspiciously Large Unreferenced Inter-Tensor Slack Gap in GGUF",
                                Severity::High,
                                Confidence::Deterministic,
                                ThreatCategory::PolyglotPayload,
                                display_loc,
                                "GGUF tensor layout leaves an abnormally large unreferenced byte gap (>= 4 KiB) between aligned tensors that can conceal covert payloads.",
                                format!(
                                    "{}: {} unreferenced slack bytes at offset 0x{:x}..0x{:x}",
                                    context,
                                    gap_len,
                                    gap_abs_start,
                                    data_start.saturating_add(gap_end_rel)
                                ),
                                "Inspect the unreferenced byte range and verify SHA-256 against the upstream publisher.",
                            )
                            .with_offset(gap_abs_start),
                        );
                }
            };

            if let Some(&(first_start, _, first_name)) = ranges.first() {
                if first_start > 0 {
                    inspect_slack_gap(
                        &mut findings,
                        0,
                        first_start,
                        &format!("Leading gap before '{}'", first_name),
                    );
                }
            }

            let mut max_raw_end: u64 = 0;
            let mut max_raw_name: &str = "";
            let mut max_aligned_end: u64 = 0;
            for &(start, end, name) in &ranges {
                if !max_raw_name.is_empty() {
                    if start < max_raw_end && overlap_count < 5 {
                        overlap_count += 1;
                        findings.push(
                            Finding::new(
                                "QK-GGUF-003",
                                format!(
                                    "Overlapping GGUF Tensor Data Ranges ('{}' & '{}')",
                                    max_raw_name, name
                                ),
                                Severity::Critical,
                                Confidence::Deterministic,
                                ThreatCategory::IntegrityViolation,
                                display_loc,
                                "Two GGUF tensor descriptors map overlapping byte ranges in the tensor data block (classic parser-confusion / integrity tampering indicator).",
                                format!(
                                    "Tensor '{}' starts at rel_offset=0x{:x} before prior tensor '{}' ends at 0x{:x}",
                                    name, start, max_raw_name, max_raw_end
                                ),
                                "Reject this GGUF file and obtain an untampered copy from a trusted source.",
                            )
                            .with_tensor(name)
                            .with_offset(data_start.saturating_add(start)),
                        );
                    } else if start > max_aligned_end {
                        inspect_slack_gap(
                            &mut findings,
                            max_aligned_end,
                            start,
                            &format!("Gap between '{}' and '{}'", max_raw_name, name),
                        );
                    }
                }
                if end >= max_raw_end {
                    max_raw_end = end;
                    max_raw_name = name;
                    let aligned_end = align_up(end, alignment);
                    if aligned_end > max_aligned_end {
                        max_aligned_end = aligned_end;
                    }
                }
            }
        }

        let mut max_end = 0u64;
        for t in &tensors {
            if t.byte_len > 0 {
                let end = align_up(t.rel_offset.saturating_add(t.byte_len), alignment);
                if end > max_end {
                    max_end = end;
                }
            }
        }
        let expected_end = data_start.saturating_add(max_end);
        if all_known && file_size > expected_end.saturating_add(alignment.max(64)) {
            let trail_len = file_size - expected_end;
            let mut sev = if trail_len >= 4096 {
                Severity::High
            } else {
                Severity::Medium
            };
            let mut detail = format!(
                "{} unexpected trailing bytes after last GGUF tensor at offset 0x{:x}",
                trail_len, expected_end
            );
            if let Ok(start_idx) = usize::try_from(expected_end) {
                if start_idx < data.len() {
                    let cap = usize::try_from(trail_len)
                        .unwrap_or(MAX_TRAILING_POLYGLOT_SCAN)
                        .min(MAX_TRAILING_POLYGLOT_SCAN);
                    let end_idx = start_idx.saturating_add(cap).min(data.len());
                    let hits = scan_magic_signatures(&data[start_idx..end_idx], expected_end);
                    if !hits.is_empty() {
                        sev = Severity::Critical;
                        detail = format!(
                            "{}; POLYGLOT EXECUTABLE/ARCHIVE DETECTED: {}",
                            detail,
                            hits.iter()
                                .map(|h| format!("{} ({})", h.kind, h.detail))
                                .collect::<Vec<_>>()
                                .join(", ")
                        );
                    }
                }
            }
            findings.push(
                Finding::new(
                    "QK-GGUF-003",
                    "Trailing Polyglot Data Appended After GGUF Tensors",
                    sev,
                    Confidence::Deterministic,
                    ThreatCategory::PolyglotPayload,
                    display_loc,
                    "Extra unreferenced data is appended beyond the aligned end of the GGUF tensor payload.",
                    detail,
                    "Inspect trailing bytes and verify SHA-256 against the upstream publisher.",
                )
                .with_offset(expected_end),
            );
        }
    }

    (
        Some(ParsedGgufHeader {
            version,
            alignment,
            data_start,
            tensors,
            vocab,
            chat_template,
            architecture,
            attention_head_count,
            attention_head_count_kv,
            rope_dimension_count,
        }),
        findings,
    )
}

/// Scans a local `.gguf` file via zero-copy read-only memory mapping.
pub fn scan_gguf_file(path: &Path, display_loc: &str) -> (Option<ParsedGgufHeader>, Vec<Finding>) {
    let Ok(meta) = std::fs::metadata(path) else {
        return (None, Vec::new());
    };
    if meta.len() < 24 {
        return (None, Vec::new());
    }
    let Ok(mmap) = mmap_readonly(path) else {
        return (None, Vec::new());
    };
    parse_and_scan_gguf_bytes(&mmap, Some(mmap.len() as u64), display_loc)
}

fn align_up(val: u64, align: u64) -> u64 {
    if align <= 1 {
        return val;
    }
    let rem = val % align;
    if rem == 0 {
        val
    } else {
        val.saturating_add(align - rem)
    }
}

fn read_u32(data: &[u8], pos: &mut usize) -> Option<u32> {
    let v = read_u32_le(data, *pos)?;
    *pos = pos.checked_add(4)?;
    Some(v)
}

fn read_u64(data: &[u8], pos: &mut usize) -> Option<u64> {
    let v = read_u64_le(data, *pos)?;
    *pos = pos.checked_add(8)?;
    Some(v)
}

fn read_gguf_len(data: &[u8], pos: &mut usize, version: u32) -> Option<u64> {
    if version == 1 {
        read_u32(data, pos).map(|v| v as u64)
    } else {
        read_u64(data, pos)
    }
}

fn read_gguf_string(data: &[u8], pos: &mut usize, version: u32) -> Option<String> {
    let raw_len = read_gguf_len(data, pos, version)?;
    if raw_len > MAX_GGUF_STRING_BYTES {
        return None;
    }
    let slen = usize::try_from(raw_len).ok()?;
    let end = pos.checked_add(slen)?;
    if end > data.len() {
        return None;
    }
    let s = String::from_utf8_lossy(&data[*pos..end]).into_owned();
    *pos = end;
    Some(s)
}

fn gguf_fixed_type_size(val_type: u32) -> Option<u64> {
    match val_type {
        GGUF_TYPE_UINT8 | GGUF_TYPE_INT8 | GGUF_TYPE_BOOL => Some(1),
        GGUF_TYPE_UINT16 | GGUF_TYPE_INT16 => Some(2),
        GGUF_TYPE_UINT32 | GGUF_TYPE_INT32 | GGUF_TYPE_FLOAT32 => Some(4),
        GGUF_TYPE_UINT64 | GGUF_TYPE_INT64 | GGUF_TYPE_FLOAT64 => Some(8),
        _ => None,
    }
}

fn skip_gguf_value(
    data: &[u8],
    pos: &mut usize,
    val_type: u32,
    version: u32,
    depth: usize,
    skip_budget: &mut usize,
) -> bool {
    if let Some(sz) = gguf_fixed_type_size(val_type) {
        let Ok(sz_usize) = usize::try_from(sz) else {
            return false;
        };
        let Some(end) = pos.checked_add(sz_usize) else {
            return false;
        };
        if end > data.len() {
            return false;
        }
        *pos = end;
        return true;
    }
    match val_type {
        GGUF_TYPE_STRING => read_gguf_string(data, pos, version).is_some(),
        GGUF_TYPE_ARRAY => {
            if depth >= MAX_GGUF_ARRAY_DEPTH {
                return false;
            }
            let Some(elem_type) = read_u32(data, pos) else {
                return false;
            };
            let Some(arr_len) = read_gguf_len(data, pos, version) else {
                return false;
            };
            skip_gguf_array_body(
                data,
                pos,
                elem_type,
                arr_len,
                version,
                depth + 1,
                skip_budget,
            )
        }
        _ => false,
    }
}

fn skip_gguf_array_body(
    data: &[u8],
    pos: &mut usize,
    elem_type: u32,
    arr_len: u64,
    version: u32,
    depth: usize,
    skip_budget: &mut usize,
) -> bool {
    if depth > MAX_GGUF_ARRAY_DEPTH {
        return false;
    }
    // O(1) stride skip for arrays of fixed-width numeric elements (scores, token types, etc.).
    if let Some(sz) = gguf_fixed_type_size(elem_type) {
        let Some(total) = arr_len.checked_mul(sz) else {
            return false;
        };
        let Ok(total_usize) = usize::try_from(total) else {
            return false;
        };
        let Some(end) = pos.checked_add(total_usize) else {
            return false;
        };
        if end > data.len() {
            return false;
        }
        *pos = end;
        return true;
    }
    // Variable-width elements (strings or nested arrays): enforce total element budget across
    // the entire header so crafted nested arrays cannot cause stack overflow or CPU exhaustion.
    let Ok(count) = usize::try_from(arr_len) else {
        return false;
    };
    if count > *skip_budget {
        return false;
    }
    for _ in 0..count {
        if *skip_budget == 0 {
            return false;
        }
        *skip_budget -= 1;
        if !skip_gguf_value(data, pos, elem_type, version, depth, skip_budget) {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deeply_nested_gguf_arrays_abort_safely_without_stack_overflow() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // v3
        buf.extend_from_slice(&0u64.to_le_bytes()); // 0 tensors
        buf.extend_from_slice(&1u64.to_le_bytes()); // 1 KV
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(b"bomb");
        buf.extend_from_slice(&GGUF_TYPE_ARRAY.to_le_bytes());
        // Nest 128 arrays deep (> MAX_GGUF_ARRAY_DEPTH = 8)
        for _ in 0..128 {
            buf.extend_from_slice(&GGUF_TYPE_ARRAY.to_le_bytes());
            buf.extend_from_slice(&1u64.to_le_bytes());
        }
        buf.extend_from_slice(&GGUF_TYPE_UINT8.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.push(0x42);

        let (hdr, _findings) =
            parse_and_scan_gguf_bytes(&buf, Some(buf.len() as u64), "nested.gguf");
        assert!(hdr.is_none(), "expected nested array bomb to abort safely");
    }

    fn build_custom_gguf_v3(tensors: &[(&str, u64, u64)], data_payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes()); // 0 KVs
        for &(name, elems, rel_offset) in tensors {
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&1u32.to_le_bytes()); // 1D
            out.extend_from_slice(&elems.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes()); // F32 (4 bytes/elem)
            out.extend_from_slice(&rel_offset.to_le_bytes());
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        out.extend_from_slice(data_payload);
        out
    }

    #[test]
    fn gguf_tensor_layout_catches_overlap_oob_misalign_and_slack_while_clean_passes() {
        // 1. Clean 32-byte-aligned GGUF with 2 tensors -> ZERO findings
        let clean = build_custom_gguf_v3(&[("t0", 8, 0), ("t1", 8, 32)], &[0u8; 64]);
        let (hdr_c, f_c) =
            parse_and_scan_gguf_bytes(&clean, Some(clean.len() as u64), "clean.gguf");
        assert!(hdr_c.is_some());
        assert!(f_c.is_empty(), "clean GGUF had findings: {:?}", f_c);

        // 2. Overlapping tensors + misaligned offset + OOB tensor
        let bad_overlap = build_custom_gguf_v3(
            &[
                ("t0", 16, 0),  // [0..64]
                ("t1", 16, 32), // overlaps t0 at [32..96]
                ("t2", 8, 100), // misaligned (100 % 32 != 0) AND OOB (100+32=132 > 96)
            ],
            &[0u8; 96],
        );
        let (_, f_bad) = parse_and_scan_gguf_bytes(
            &bad_overlap,
            Some(bad_overlap.len() as u64),
            "bad_layout.gguf",
        );
        assert!(
            f_bad
                .iter()
                .any(|f| f.rule_id == "QK-GGUF-003" && f.title.contains("Overlapping")),
            "expected overlapping tensor finding: {:?}",
            f_bad
        );
        assert!(
            f_bad
                .iter()
                .any(|f| f.rule_id == "QK-GGUF-003" && f.title.contains("Misaligned")),
            "expected misaligned tensor finding: {:?}",
            f_bad
        );
        assert!(
            f_bad
                .iter()
                .any(|f| f.rule_id == "QK-GGUF-003" && f.title.contains("Out-of-Bounds")),
            "expected OOB tensor finding: {:?}",
            f_bad
        );

        // 3. Large unreferenced inter-tensor slack gap (>= 4096 bytes) AND ELF-in-slack gap
        let mut slack_payload = vec![0u8; 32 + 4096 + 32];
        let elf_off = 32;
        slack_payload[elf_off..elf_off + 4].copy_from_slice(b"\x7FELF");
        slack_payload[elf_off + 4] = 2;
        slack_payload[elf_off + 5] = 1;
        slack_payload[elf_off + 6] = 1;
        slack_payload[elf_off + 16..elf_off + 18].copy_from_slice(&2u16.to_le_bytes());
        let slack_gguf =
            build_custom_gguf_v3(&[("t0", 8, 0), ("t1", 8, 32 + 4096)], &slack_payload);
        let (_, f_slack) =
            parse_and_scan_gguf_bytes(&slack_gguf, Some(slack_gguf.len() as u64), "slack.gguf");
        assert!(
            f_slack
                .iter()
                .any(|f| f.rule_id == "QK-GGUF-003" && f.severity == Severity::Critical),
            "expected critical ELF-in-slack finding: {:?}",
            f_slack
        );

        // Pure large zero slack gap (no ELF magic, >= 4096 bytes) -> High QK-GGUF-003
        let large_zero_slack = build_custom_gguf_v3(
            &[("t0", 8, 0), ("t1", 8, 32 + 4096)],
            &vec![0u8; 32 + 4096 + 32],
        );
        let (_, f_zslack) = parse_and_scan_gguf_bytes(
            &large_zero_slack,
            Some(large_zero_slack.len() as u64),
            "zslack.gguf",
        );
        assert!(
            f_zslack.iter().any(|f| f.rule_id == "QK-GGUF-003"
                && f.severity == Severity::High
                && f.title.contains("Slack Gap")),
            "expected High slack-gap finding: {:?}",
            f_zslack
        );
    }
}
