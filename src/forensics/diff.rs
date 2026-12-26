//! Multi-format and cross-format zero-execution base-model diffing (`QK-DIFF-001`..`004`).
//!
//! Comparing a derivative, fine-tuned, or community-quantized checkpoint against its declared
//! upstream `--base` model dramatically sharpens backdoor detection without ever executing the
//! weights. All binary comparisons stream directly over read-only memory mappings
//! (`crate::io_util::mmap_readonly`) so 70B+ sharded models run comfortably on laptops.
//!
//! ## Supported Diff Modes
//! - **Safetensors ↔ Safetensors** ([`diff_safetensors_models`](crate::forensics::diff::diff_safetensors_models)):
//!   Handles sharded float models and Apple MLX affine-quantized (`U32` + `*.scales` + `*.biases`)
//!   vs FP16/BF16/F32 base models.
//! - **GGUF ↔ GGUF** ([`diff_gguf_models`](crate::forensics::diff::diff_gguf_models)): Diffs
//!   embedded chat templates, vocabularies, tensor inventories, float weights, and quantized
//!   block scales/payload change rates.
//! - **Cross-Format GGUF ↔ Safetensors** ([`diff_gguf_vs_safetensors`](crate::forensics::diff::diff_gguf_vs_safetensors)):
//!   Maps canonical GGUF tensor names (`blk.L.ffn_down.weight`) to Hugging Face names
//!   (`model.layers.L.mlp.down_proj.weight`), dequantizes GGML blocks on the fly, and diffs
//!   against float Safetensors weights + HF tokenizer/chat templates.
//! - **PyTorch ZIP ↔ PyTorch ZIP**: Streams SHA-256 member digests to detect sparse storage
//!   modifications or grafted archive members.
//!
//! ## Detection Signals & Anti-False-Positive Design
//! - `QK-DIFF-001` (Surgical Layer Tampering): Flags either sparse editing (`>= 75%` of shared
//!   tensors untouched while a handful changed heavily) or full fine-tune / quantization peer
//!   outliers (`mod_z > 12.0` on same-format, `mod_z > 10.0` on cross-format where uniform
//!   quantization noise lifts all peers equally).
//! - `QK-DIFF-002` (Structural Delta): Flags added/removed tensors or shape mismatches while
//!   ignoring legitimate quantization companion tensors (`*.scales`, `*.biases`, `*.qzeros`,
//!   `*.g_idx`).
//! - `QK-DIFF-003` (Trigger Token / Template Mutation): Pinpoints sparse vocabulary embedding
//!   row mutations, swapped tokenizer strings, and injected Jinja conditional trigger keywords.
//! - `QK-DIFF-004` (Low-Rank Surgical Delta): Uses a 2-pass streaming `rayon`-parallelized
//!   randomized SVD sketch (`k = 4`) on `ΔW` to measure both rank-1 energy
//!   `sigma_1(ΔW)^2 / ||ΔW||_F^2` and top-2 energy `(sigma_1^2 + sigma_2^2) / ||ΔW||_F^2`;
//!   benign full fine-tunes are high-rank, whereas ROME / MEMIT / BadEdit and merged rank-1/2
//!   LoRA backdoors concentrate `> 90%` (rank-1) or `> 95%` (rank-2) of squared delta energy.

use crate::forensics::dtype::{f16_to_f32, FloatDtype};
use crate::forensics::lora::jacobi_symmetric_eigen;
use crate::forensics::quant::{
    dequantize_gguf_elements, dequantize_mlx_matrix, dequantize_mlx_row, gguf_block_scale_offsets,
    gguf_can_dequantize, resolve_mlx_quant_spec,
};
use crate::forensics::weights::{is_embedding_tensor_name, median_and_mad, modified_z_score};
use crate::forensics::MAX_DEQUANT_ELEMS;
use crate::io_util::{
    encode_suspected_triggers, mmap_readonly, read_u16_le, SUSPECTED_TRIGGERS_META_KEY,
};
use crate::scanners::binary::extract_jinja_conditional_keywords;
use crate::scanners::gguf::{scan_gguf_file, GgufTensorEntry, ParsedGgufHeader};
use crate::scanners::huggingface::extract_vocab_from_tokenizer_json;
use crate::scanners::safetensors::{scan_safetensors_file, SafetensorEntry};
use crate::types::{Confidence, Finding, Severity, ThreatCategory};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

/// Sketch width `k = 4` for 2-pass streaming randomized range-finder SVD (`QK-DIFF-004`).
const LOW_RANK_SKETCH_WIDTH: usize = 4;

/// Maximum matrix elements accepted by streaming randomized SVD (250M elements covers 7B–70B
/// MLP matrices such as `4096×11008` and `8192×28672` directly from mmap without allocating `ΔW`).
const MAX_LOW_RANK_DELTA_ELEMS: usize = 250 * 1024 * 1024;

/// Rank-1 squared singular-value energy threshold (`sigma_1(ΔW)^2 / ||ΔW||_F^2 > 0.90`) for `QK-DIFF-004`.
const LOW_RANK_DELTA_THRESHOLD: f64 = 0.90;

/// Top-2 squared singular-value energy threshold (`(sigma_1^2 + sigma_2^2) / ||ΔW||_F^2 > 0.95`)
/// for detecting ultra-concentrated rank-2 surgical deltas (`QK-DIFF-004`).
const RANK2_DELTA_THRESHOLD: f64 = 0.95;

struct IndexedTensor {
    file: PathBuf,
    data_start: u64,
    entry: SafetensorEntry,
}

/// Summary of weight differences computed for a single aligned tensor pair between a target
/// checkpoint and its declared upstream base model.
#[derive(Debug, Clone)]
pub struct TensorDiffMetric {
    /// Canonical tensor name (annotated with GGML type in cross-format diffs).
    pub name: String,
    /// Relative Frobenius norm delta `||W_target - W_base||_F / (||W_base||_F + 1e-12)`.
    pub rel_frob_delta: f64,
    /// Maximum element-wise absolute difference `max_i |W_target[i] - W_base[i]|`.
    pub max_abs_delta: f64,
    /// Fraction of sampled elements (or quantized blocks) that changed beyond `1e-6`.
    pub changed_ratio: f64,
}

/// Format-aware zero-execution base-model diff dispatcher.
///
/// Automatically routes based on discovered checkpoint formats:
/// - **GGUF vs GGUF**: [`diff_gguf_models`] (float + quantized block scales + vocab/template).
/// - **GGUF vs Safetensors** (either direction): [`diff_gguf_vs_safetensors`] (exact block
///   dequantization for `Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`Q8_0`/`Q4_K`/`Q6_K`/float + HF metadata).
/// - **PyTorch ZIP vs PyTorch ZIP**: member-level SHA-256 structural diffing.
/// - **Safetensors vs Safetensors** (including Apple MLX `U32+scales+biases` vs float):
///   [`diff_safetensors_models`].
///
/// Returns `(compared_count, findings, summary_notes)`.
pub fn diff_models_any_format(
    target_path: &Path,
    base_path: &Path,
    max_sample_bytes: usize,
) -> (usize, Vec<Finding>, Vec<String>) {
    let t_ggufs = collect_by_ext(target_path, &["gguf"]);
    let b_ggufs = collect_by_ext(base_path, &["gguf"]);
    let t_sts = collect_by_ext(target_path, &["safetensors"]);
    let b_sts = collect_by_ext(base_path, &["safetensors"]);

    if !t_ggufs.is_empty() && !b_ggufs.is_empty() {
        return diff_gguf_models(&t_ggufs[0], &b_ggufs[0], max_sample_bytes);
    }
    if !t_ggufs.is_empty() && !b_sts.is_empty() {
        return diff_gguf_vs_safetensors(&t_ggufs[0], base_path, true, max_sample_bytes);
    }
    if !t_sts.is_empty() && !b_ggufs.is_empty() {
        return diff_gguf_vs_safetensors(&b_ggufs[0], target_path, false, max_sample_bytes);
    }

    let t_pts = collect_by_ext(target_path, &["pt", "pth", "bin", "ckpt"]);
    let b_pts = collect_by_ext(base_path, &["pt", "pth", "bin", "ckpt"]);
    if t_sts.is_empty() && b_sts.is_empty() && !t_pts.is_empty() && !b_pts.is_empty() {
        return diff_pytorch_archives(&t_pts[0], &b_pts[0]);
    }

    diff_safetensors_models(target_path, base_path, max_sample_bytes)
}

fn collect_by_ext(root: &Path, exts: &[&str]) -> Vec<PathBuf> {
    if root.is_file() {
        let matches = root
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| exts.iter().any(|x| e.eq_ignore_ascii_case(x)))
            .unwrap_or(false);
        return if matches {
            vec![root.to_path_buf()]
        } else {
            Vec::new()
        };
    }
    let mut out: Vec<PathBuf> = WalkDir::new(root)
        .max_depth(3)
        .into_iter()
        .filter_map(|e| e.ok())
        .map(|e| e.into_path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .map(|e| exts.iter().any(|x| e.eq_ignore_ascii_case(x)))
                    .unwrap_or(false)
        })
        .collect();
    out.sort();
    out
}

/// Zero-execution GGUF-vs-GGUF base-model diffing.
///
/// Compares:
/// - `tokenizer.chat_template` for injected conditional trigger branches (`QK-DIFF-003`).
/// - `tokenizer.ggml.tokens` for replaced/swapped vocabulary slots (`QK-DIFF-003`).
/// - Tensor inventories for added tensors (`QK-DIFF-002`).
/// - Shared float and quantized GGUF tensors (per-block FP16 scale deltas and block-level
///   byte change rates, evaluated via `QK-DIFF-001`).
///
/// Returns `(compared_count, findings, summary_notes)`.
pub fn diff_gguf_models(
    target_path: &Path,
    base_path: &Path,
    max_sample_bytes: usize,
) -> (usize, Vec<Finding>, Vec<String>) {
    let mut findings = Vec::new();
    let mut notes = Vec::new();
    let t_loc = target_path.display().to_string();
    let b_loc = base_path.display().to_string();

    let (Some(th), _) = scan_gguf_file(target_path, &t_loc) else {
        notes.push(format!(
            "GGUF diff skipped: could not parse target GGUF {}",
            t_loc
        ));
        return (0, findings, notes);
    };
    let (Some(bh), _) = scan_gguf_file(base_path, &b_loc) else {
        notes.push(format!(
            "GGUF diff skipped: could not parse base GGUF {}",
            b_loc
        ));
        return (0, findings, notes);
    };

    // 1. Diff GGUF `tokenizer.chat_template`.
    if let (Some(tt), Some(bt)) = (&th.chat_template, &bh.chat_template) {
        if tt.trim() != bt.trim() {
            let new_kws: Vec<String> = extract_jinja_conditional_keywords(tt)
                .into_iter()
                .filter(|k| !bt.contains(k.as_str()))
                .collect();
            let mut f = Finding::new(
                "QK-DIFF-003",
                "GGUF Chat Template Modified vs Base GGUF",
                if new_kws.is_empty() {
                    Severity::Medium
                } else {
                    Severity::High
                },
                Confidence::Deterministic,
                ThreatCategory::BackdoorIndicator,
                &t_loc,
                "Target GGUF modifies `tokenizer.chat_template` relative to the base GGUF.",
                format!(
                    "target_len={} bytes vs base_len={} bytes; new conditional keywords: {:?}",
                    tt.len(),
                    bt.len(),
                    new_kws
                ),
                "Inspect the modified GGUF chat template before trusting this community quantization.",
            );
            if !new_kws.is_empty() {
                f = f.with_meta(
                    SUSPECTED_TRIGGERS_META_KEY,
                    encode_suspected_triggers(&new_kws),
                );
            }
            findings.push(f);
        }
    }

    // 2. Diff GGUF vocabulary (`tokenizer.ggml.tokens`).
    if !th.vocab.is_empty() && !bh.vocab.is_empty() {
        let mut replaced = Vec::new();
        for (&tid, t_tok) in &th.vocab {
            if let Some(b_tok) = bh.vocab.get(&tid) {
                if b_tok != t_tok {
                    replaced.push((tid, b_tok.clone(), t_tok.clone()));
                }
            }
        }
        if !replaced.is_empty() {
            replaced.sort_by_key(|(id, _, _)| *id);
            let mut trigs = Vec::new();
            let preview: Vec<String> = replaced
                .iter()
                .take(10)
                .map(|(id, old, new)| {
                    trigs.push(new.clone());
                    format!("#{} ({:?} -> {:?})", id, old, new)
                })
                .collect();
            findings.push(
                Finding::new(
                    "QK-DIFF-003",
                    format!(
                        "GGUF Vocabulary Modified {} Token Slot(s) vs Base GGUF",
                        replaced.len()
                    ),
                    Severity::High,
                    Confidence::Deterministic,
                    ThreatCategory::BackdoorIndicator,
                    &t_loc,
                    "Target GGUF replaced vocabulary token strings compared to the base GGUF (potential stealth keyword trigger implant).",
                    format!("Modified tokens: {}", preview.join(", ")),
                    "Audit replaced vocabulary tokens and verify via `quokka probe --from-scan`.",
                )
                .with_meta(
                    SUSPECTED_TRIGGERS_META_KEY,
                    encode_suspected_triggers(&trigs),
                ),
            );
        }
    }

    // 3. Index & compare GGUF tensors.
    let t_map: BTreeMap<&str, &GgufTensorEntry> =
        th.tensors.iter().map(|t| (t.name.as_str(), t)).collect();
    let b_map: BTreeMap<&str, &GgufTensorEntry> =
        bh.tensors.iter().map(|t| (t.name.as_str(), t)).collect();

    let added: Vec<&&str> = t_map.keys().filter(|k| !b_map.contains_key(**k)).collect();
    if !added.is_empty() {
        let preview: Vec<String> = added.iter().take(8).map(|s| s.to_string()).collect();
        findings.push(Finding::new(
            "QK-DIFF-002",
            format!(
                "{} Extra Tensor(s) Added in Target GGUF vs Base",
                added.len()
            ),
            Severity::Medium,
            Confidence::Deterministic,
            ThreatCategory::IntegrityViolation,
            &t_loc,
            "Target GGUF defines tensor names absent from the base GGUF.",
            format!("Added tensors: {}", preview.join(", ")),
            "Verify architectural provenance of added GGUF tensors.",
        ));
    }

    let (Ok(mt), Ok(mb)) = (mmap_readonly(target_path), mmap_readonly(base_path)) else {
        return (0, findings, notes);
    };

    let mut metrics = Vec::new();
    let mut compared = 0usize;
    for (name, te) in &t_map {
        let Some(be) = b_map.get(name) else {
            continue;
        };
        if te.byte_len == 0 || be.byte_len == 0 {
            continue;
        }
        let (Some(ts_u64), Some(bs_u64)) = (
            th.data_start.checked_add(te.rel_offset),
            bh.data_start.checked_add(be.rel_offset),
        ) else {
            continue;
        };
        let (Some(te_u64), Some(be_u64)) = (
            ts_u64.checked_add(te.byte_len),
            bs_u64.checked_add(be.byte_len),
        ) else {
            continue;
        };
        let (Ok(ts), Ok(t_end), Ok(bs), Ok(b_end)) = (
            usize::try_from(ts_u64),
            usize::try_from(te_u64),
            usize::try_from(bs_u64),
            usize::try_from(be_u64),
        ) else {
            continue;
        };
        if ts >= t_end || t_end > mt.len() || bs >= b_end || b_end > mb.len() {
            continue;
        }
        let raw_t = &mt[ts..t_end];
        let raw_b = &mb[bs..b_end];

        // Case A: Both float tensors (`F32`/`F16`/`BF16`/`F64`).
        if let (Some(dt_t), Some(dt_b)) = (
            FloatDtype::parse(te.ggml_type.name),
            FloatDtype::parse(be.ggml_type.name),
        ) {
            let total_elems =
                (raw_t.len() / dt_t.elem_bytes()).min(raw_b.len() / dt_b.elem_bytes());
            if total_elems == 0 {
                continue;
            }
            let max_elems = (max_sample_bytes / dt_t.elem_bytes()).max(262_144);
            let step = (total_elems / max_elems).max(1);
            let mut diff_sq = 0.0f64;
            let mut base_sq = 0.0f64;
            let mut max_abs = 0.0f64;
            let mut changed = 0usize;
            let mut sampled = 0usize;
            let mut i = 0;
            while i < total_elems {
                let vt = dt_t.decode_at_f64(raw_t, i);
                let vb = dt_b.decode_at_f64(raw_b, i);
                if vt.is_finite() && vb.is_finite() {
                    let d = (vt - vb).abs();
                    diff_sq += d * d;
                    base_sq += vb * vb;
                    if d > max_abs {
                        max_abs = d;
                    }
                    if d > 1e-6 {
                        changed += 1;
                    }
                    sampled += 1;
                }
                i += step;
            }
            if sampled > 0 {
                compared += 1;
                metrics.push(TensorDiffMetric {
                    name: (*name).to_string(),
                    rel_frob_delta: diff_sq.sqrt() / (base_sq.sqrt() + 1e-12),
                    max_abs_delta: max_abs,
                    changed_ratio: (changed as f64) / (sampled as f64),
                });
            }
        } else if te.ggml_type.id == be.ggml_type.id && te.ggml_type.type_size >= 4 {
            // Case B: Matching quantized GGUF types -> compare per-block FP16 scales & raw byte change rate.
            let bsz = te.ggml_type.type_size as usize;
            let n_blocks = (raw_t.len() / bsz).min(raw_b.len() / bsz);
            if n_blocks == 0 {
                continue;
            }
            let scale_offs = gguf_block_scale_offsets(te.ggml_type.id).unwrap_or(&[]);
            let step = (n_blocks / 32_768).max(1);
            let mut diff_sq = 0.0f64;
            let mut base_sq = 0.0f64;
            let mut max_abs = 0.0f64;
            let mut changed_blocks = 0usize;
            let mut sampled = 0usize;
            let mut b = 0;
            while b < n_blocks {
                let o = b * bsz;
                if raw_t[o..o + bsz] != raw_b[o..o + bsz] {
                    changed_blocks += 1;
                }
                for &so in scale_offs {
                    if let (Some(bt), Some(bb)) = (
                        o.checked_add(so).and_then(|off| read_u16_le(raw_t, off)),
                        o.checked_add(so).and_then(|off| read_u16_le(raw_b, off)),
                    ) {
                        let st = f16_to_f32(bt) as f64;
                        let sb = f16_to_f32(bb) as f64;
                        if st.is_finite() && sb.is_finite() {
                            let d = (st - sb).abs();
                            diff_sq += d * d;
                            base_sq += sb * sb;
                            if d > max_abs {
                                max_abs = d;
                            }
                        }
                    }
                }
                sampled += 1;
                b += step;
            }
            if sampled > 0 {
                compared += 1;
                let changed_ratio = (changed_blocks as f64) / (sampled as f64);
                let rel_scale_delta = if base_sq > 0.0 {
                    diff_sq.sqrt() / (base_sq.sqrt() + 1e-12)
                } else {
                    changed_ratio
                };
                metrics.push(TensorDiffMetric {
                    name: (*name).to_string(),
                    rel_frob_delta: rel_scale_delta.max(changed_ratio * 0.25),
                    max_abs_delta: max_abs,
                    changed_ratio,
                });
            }
        }
    }

    evaluate_diff_metrics(&metrics, compared, &t_loc, &mut findings, &mut notes);
    (compared, findings, notes)
}

/// Zero-execution PyTorch ZIP-vs-PyTorch ZIP structural & weight-blob SHA-256 hash diffing.
fn diff_pytorch_archives(
    target_path: &Path,
    base_path: &Path,
) -> (usize, Vec<Finding>, Vec<String>) {
    use sha2::{Digest, Sha256};
    use std::io::Read;

    let mut findings = Vec::new();
    let mut notes = Vec::new();
    let t_loc = target_path.display().to_string();

    let hash_members = |p: &Path| -> Option<BTreeMap<String, (u64, String)>> {
        let f = File::open(p).ok()?;
        let mut z = zip::ZipArchive::new(f).ok()?;
        let mut out = BTreeMap::new();
        for i in 0..z.len() {
            if let Ok(mut e) = z.by_index(i) {
                let name = e.name().to_string();
                let sz = e.size();
                let mut hasher = Sha256::new();
                let mut buf = [0u8; 32768];
                let mut read_total = 0u64;
                while read_total < 64 * 1024 * 1024 {
                    match e.read(&mut buf) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            hasher.update(&buf[..n]);
                            read_total += n as u64;
                        }
                    }
                }
                let hex: String = hasher
                    .finalize()
                    .iter()
                    .map(|b| format!("{:02x}", b))
                    .collect();
                out.insert(name, (sz, hex));
            }
        }
        Some(out)
    };

    let (Some(tm), Some(bm)) = (hash_members(target_path), hash_members(base_path)) else {
        notes.push(
            "PyTorch archive diff skipped: target or base is not a valid ZIP archive.".to_string(),
        );
        return (0, findings, notes);
    };

    let added: Vec<&String> = tm.keys().filter(|k| !bm.contains_key(*k)).collect();
    if !added.is_empty() {
        findings.push(Finding::new(
            "QK-DIFF-002",
            format!(
                "{} Extra Member(s) Added in PyTorch ZIP vs Base",
                added.len()
            ),
            Severity::High,
            Confidence::Deterministic,
            ThreatCategory::IntegrityViolation,
            &t_loc,
            "Target PyTorch ZIP checkpoint contains archive members absent from the base checkpoint.",
            format!(
                "Added members: {}",
                added
                    .iter()
                    .take(8)
                    .map(|s| s.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            "Audit newly added archive members before loading.",
        ));
    }

    let mut compared = 0usize;
    let mut modified = Vec::new();
    for (name, (_, thash)) in &tm {
        if let Some((_, bhash)) = bm.get(name) {
            compared += 1;
            if thash != bhash {
                modified.push(name.clone());
            }
        }
    }
    notes.push(format!(
        "PyTorch ZIP diff compared {} shared member(s): {} modified.",
        compared,
        modified.len()
    ));

    if compared >= 8 && !modified.is_empty() && (modified.len() as f64 / compared as f64) <= 0.25 {
        findings.push(Finding::new(
            "QK-DIFF-001",
            format!(
                "Localized Sparse PyTorch Storage Modification ({}/{} members edited)",
                modified.len(),
                compared
            ),
            Severity::High,
            Confidence::Statistical,
            ThreatCategory::BackdoorIndicator,
            &t_loc,
            "Most PyTorch storage blobs are bitwise identical to the base checkpoint while only a small subset changed — consistent with surgical backdoor tampering.",
            format!(
                "Modified archive members: {}",
                modified
                    .iter()
                    .take(10)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            "Inspect modified pickle/storage members and test with `quokka probe`.",
        ));
    }

    (compared, findings, notes)
}

/// Evaluates aggregated per-tensor diff metrics to emit `QK-DIFF-001` findings for either:
/// 1. **Surgical sparse tampering**: `>= 75%` of shared tensors remain untouched (`<= 0.01%`
///    relative delta) while one or more layers received heavy edits (`> 1%` relative delta or
///    `max_abs_delta > 0.05`).
/// 2. **Full fine-tune outlier spikes**: when most layers changed, flags individual tensors
///    whose relative delta spikes sharply above the model-wide median (`mod_z > 12.0` and
///    `rel_frob_delta > max(4 * median, 0.05)`).
fn evaluate_diff_metrics(
    metrics: &[TensorDiffMetric],
    compared_count: usize,
    target_label: &str,
    findings: &mut Vec<Finding>,
    notes: &mut Vec<String>,
) {
    if metrics.is_empty() {
        return;
    }
    let modified: Vec<&TensorDiffMetric> =
        metrics.iter().filter(|m| m.rel_frob_delta > 1e-4).collect();
    let untouched_ratio = 1.0 - (modified.len() as f64 / metrics.len() as f64);

    notes.push(format!(
        "Base-model weight diff compared {} shared tensors: {} modified (>0.01% relative delta), {:.1}% untouched.",
        compared_count,
        modified.len(),
        untouched_ratio * 100.0
    ));

    // Signature 1: Surgical sparse tampering (>=75% of tensors untouched while a few layers changed heavily).
    if metrics.len() >= 8 && untouched_ratio >= 0.75 && !modified.is_empty() {
        let mut heavy: Vec<&TensorDiffMetric> = modified
            .iter()
            .copied()
            .filter(|m| m.rel_frob_delta > 0.01 || m.max_abs_delta > 0.05)
            .collect();
        heavy.sort_by(|a, b| b.rel_frob_delta.total_cmp(&a.rel_frob_delta));
        if !heavy.is_empty() {
            let list: Vec<String> = heavy
                .iter()
                .take(8)
                .map(|m| {
                    format!(
                        "{} (rel_delta={:.2}%, max_diff={:.4}, changed={:.1}%)",
                        m.name,
                        m.rel_frob_delta * 100.0,
                        m.max_abs_delta,
                        m.changed_ratio * 100.0
                    )
                })
                .collect();
            findings.push(Finding::new(
                "QK-DIFF-001",
                format!(
                    "Localized Surgical Weight Modification vs Base Model ({}/{} tensors edited)",
                    modified.len(),
                    metrics.len()
                ),
                Severity::High,
                Confidence::Statistical,
                ThreatCategory::BackdoorIndicator,
                target_label,
                format!(
                    "{:.1}% of tensors are bitwise/numerically identical to the base model, while only {} tensor(s) were heavily modified. Unlike normal full fine-tuning, surgical sparse layer edits are the signature pattern of ROME/MEMIT/BadEdit neural backdoors.",
                    untouched_ratio * 100.0,
                    heavy.len()
                ),
                format!("Top surgically edited tensors: {}", list.join("; ")),
                "Verify why only these specific layers differ from the base model and run `quokka probe` if you have inference hardware.",
            ));
        }
    } else if metrics.len() >= 8 && !modified.is_empty() {
        // Signature 2: Full fine-tuning delta outlier (`mod_z > 12.0` vs model median).
        let deltas: Vec<f64> = metrics.iter().map(|m| m.rel_frob_delta).collect();
        let (med, mad) = median_and_mad(&deltas);
        for m in metrics {
            let z = modified_z_score(m.rel_frob_delta, med, mad);
            if z > 12.0 && m.rel_frob_delta > (med * 4.0).max(0.05) {
                findings.push(
                    Finding::new(
                        "QK-DIFF-001",
                        format!("Extreme Weight Delta Spike vs Base Model ('{}')", m.name),
                        Severity::Medium,
                        Confidence::Statistical,
                        ThreatCategory::BackdoorIndicator,
                        target_label,
                        "Compared to all other tensors fine-tuned from the base model, this tensor exhibits an extreme relative weight delta outlier.",
                        format!(
                            "Tensor '{}': rel_delta={:.2}% vs model median={:.2}% (mod_z={:.1}, max_diff={:.4})",
                            m.name,
                            m.rel_frob_delta * 100.0,
                            med * 100.0,
                            z,
                            m.max_abs_delta
                        ),
                        "Investigate whether this layer underwent targeted editing or backdoor poisoning.",
                    )
                    .with_tensor(&m.name),
                );
            }
        }
    }
}

/// Streams matching `.safetensors` tensors between a target model and its declared `--base` model
/// using zero-copy read-only memory mappings (works on 70B+ sharded models with minimal RAM
/// and zero GPU).
///
/// Detects:
/// 1. Unannounced added/removed tensors or shape mismatches (`QK-DIFF-002`), while excluding
///    legitimate MLX/GPTQ/AWQ quantization companions (`*.scales`, `*.biases`, `*.qzeros`, `*.g_idx`).
/// 2. Surgical localized tampering (`QK-DIFF-001`): `>= 0.75` of shared tensors untouched while
///    a small subset received heavy edits (classic ROME / MEMIT / BadEdit / sleeper-agent
///    injection), OR a single layer's relative delta spiking far above sibling layers (`mod_z > 12.0`).
/// 3. Row-by-row trigger-token embedding mutations (`QK-DIFF-003`) and low-rank rank-1
///    surgical weight deltas (`QK-DIFF-004`).
///
/// Returns `(compared_count, findings, summary_notes)`.
pub fn diff_safetensors_models(
    target_path: &Path,
    base_path: &Path,
    max_sample_bytes: usize,
) -> (usize, Vec<Finding>, Vec<String>) {
    let mut findings = Vec::new();
    let mut notes = Vec::new();
    let target_label = target_path.display().to_string();

    let target_map = index_safetensors(target_path);
    let base_map = index_safetensors(base_path);

    if target_map.is_empty() || base_map.is_empty() {
        notes.push(format!(
            "Weight diff skipped: found {} target tensors and {} base safetensors tensors.",
            target_map.len(),
            base_map.len()
        ));
        return (0, findings, notes);
    }

    let target_keys: HashSet<&String> = target_map.keys().collect();
    let base_keys: HashSet<&String> = base_map.keys().collect();

    // Filter out expected quantization companion tensors (`*.scales`, `*.biases`, `*.qzeros`, `*.g_idx`)
    // when diffing an Apple MLX / GPTQ / AWQ quantized Safetensors model against an FP16/BF16 base.
    let is_quant_companion = |k: &str, other: &HashSet<&String>| -> bool {
        for suffix in [".scales", ".biases", ".qzeros", ".g_idx"] {
            if let Some(pref) = k.strip_suffix(suffix) {
                let w_name = format!("{}.weight", pref);
                if other.contains(&w_name) {
                    return true;
                }
            }
        }
        false
    };

    let added: Vec<&String> = target_keys
        .difference(&base_keys)
        .copied()
        .filter(|k| !is_quant_companion(k.as_str(), &base_keys))
        .collect();
    let removed: Vec<&String> = base_keys
        .difference(&target_keys)
        .copied()
        .filter(|k| !is_quant_companion(k.as_str(), &target_keys))
        .collect();

    if !added.is_empty() {
        let preview: Vec<String> = added.iter().take(8).map(|s| (*s).clone()).collect();
        findings.push(Finding::new(
            "QK-DIFF-002",
            format!(
                "{} Extra Tensor(s) Added Compared to Base Model",
                added.len()
            ),
            Severity::Medium,
            Confidence::Deterministic,
            ThreatCategory::IntegrityViolation,
            &target_label,
            "Target model contains tensor names absent from the base model architecture. Unannounced extra tensors can smuggle hidden payloads or grafted backdoor heads.",
            format!("Added tensors ({}): {}", added.len(), preview.join(", ")),
            "Verify whether architectural additions match the model card and inspect extra tensors.",
        ));
    }

    if !removed.is_empty() {
        let preview: Vec<String> = removed.iter().take(8).map(|s| (*s).clone()).collect();
        findings.push(Finding::new(
            "QK-DIFF-002",
            format!("{} Tensor(s) Missing Compared to Base Model", removed.len()),
            Severity::Low,
            Confidence::Deterministic,
            ThreatCategory::IntegrityViolation,
            &target_label,
            "Target model is missing tensors present in the base model.",
            format!(
                "Missing tensors ({}): {}",
                removed.len(),
                preview.join(", ")
            ),
            "Verify both paths correspond to the same base model architecture.",
        ));
    }

    // Cache open mmaps per file path so sharded models stay fast without re-mmapping per tensor.
    let mut mmap_cache: BTreeMap<PathBuf, memmap2::Mmap> = BTreeMap::new();
    let mut metrics: Vec<TensorDiffMetric> = Vec::new();
    let mut compared_count = 0usize;
    let vocab = load_vocab_for_diff(target_path, base_path);

    for (name, t_idx) in &target_map {
        let Some(b_idx) = base_map.get(name) else {
            continue;
        };

        // Handle Apple MLX affine-quantized (`U32` + `*.scales` + `*.biases`) vs float base.
        let mlx_target_vs_float_base = t_idx.entry.dtype == "U32"
            && FloatDtype::parse(&b_idx.entry.dtype).is_some()
            && t_idx.entry.shape.len() == 2
            && b_idx.entry.shape.len() == 2
            && t_idx.entry.shape[0] == b_idx.entry.shape[0];

        if mlx_target_vs_float_base {
            if let Some(metric) = diff_mlx_vs_float_tensor(
                name,
                t_idx,
                b_idx,
                &target_map,
                &mut mmap_cache,
                max_sample_bytes,
                &target_label,
                &vocab,
                &mut findings,
            ) {
                compared_count += 1;
                metrics.push(metric);
                continue;
            }
        }

        if t_idx.entry.shape != b_idx.entry.shape {
            findings.push(
                Finding::new(
                    "QK-DIFF-002",
                    format!("Tensor Shape Mismatch vs Base Model ('{}')", name),
                    Severity::Medium,
                    Confidence::Deterministic,
                    ThreatCategory::IntegrityViolation,
                    &target_label,
                    "Matching tensor name has a different shape than in the base model.",
                    format!(
                        "Tensor '{}': target={:?}, base={:?}",
                        name, t_idx.entry.shape, b_idx.entry.shape
                    ),
                    "Confirm whether vocabulary resizing or architectural modification was expected.",
                )
                .with_tensor(name),
            );
            continue;
        }

        let (Some(dt_t), Some(dt_b)) = (
            FloatDtype::parse(&t_idx.entry.dtype),
            FloatDtype::parse(&b_idx.entry.dtype),
        ) else {
            continue;
        };

        ensure_mmap(&mut mmap_cache, &t_idx.file);
        ensure_mmap(&mut mmap_cache, &b_idx.file);
        let (Some(mt), Some(mb)) = (mmap_cache.get(&t_idx.file), mmap_cache.get(&b_idx.file))
        else {
            continue;
        };

        let (Some(raw_t), Some(raw_b)) = (slice_indexed(mt, t_idx), slice_indexed(mb, b_idx))
        else {
            continue;
        };
        let total_elems = (raw_t.len() / dt_t.elem_bytes()).min(raw_b.len() / dt_b.elem_bytes());
        if total_elems == 0 {
            continue;
        }

        let max_elems = (max_sample_bytes / dt_t.elem_bytes()).max(262_144);
        let step = (total_elems / max_elems).max(1);

        let mut diff_sq = 0.0f64;
        let mut base_sq = 0.0f64;
        let mut max_abs_delta = 0.0f64;
        let mut changed = 0usize;
        let mut sampled = 0usize;

        let mut i = 0;
        while i < total_elems {
            let vt = dt_t.decode_at_f64(raw_t, i);
            let vb = dt_b.decode_at_f64(raw_b, i);
            if vt.is_finite() && vb.is_finite() {
                let d = (vt - vb).abs();
                diff_sq += d * d;
                base_sq += vb * vb;
                if d > max_abs_delta {
                    max_abs_delta = d;
                }
                if d > 1e-6 {
                    changed += 1;
                }
                sampled += 1;
            }
            i += step;
        }

        if sampled == 0 {
            continue;
        }
        compared_count += 1;
        let rel_frob_delta = diff_sq.sqrt() / (base_sq.sqrt() + 1e-12);
        let changed_ratio = (changed as f64) / (sampled as f64);

        // Row-by-row trigger-token embedding/unembedding diff (`QK-DIFF-003`):
        // Even if only 1–20 trigger tokens out of 128K were poisoned (keeping whole-matrix
        // `rel_frob_delta` tiny), scanning every row immediately pinpoints the exact tokens.
        if t_idx.entry.shape.len() == 2 && is_embedding_tensor_name(name) {
            findings.extend(diff_embedding_rows(
                raw_t,
                dt_t,
                raw_b,
                dt_b,
                name,
                &t_idx.entry.shape,
                &target_label,
                &vocab,
            ));
        } else if t_idx.entry.shape.len() == 2 && rel_frob_delta > 0.01 {
            // Low-rank surgical delta forensics (`QK-DIFF-004`):
            // Separates rank-1 ROME/MEMIT/BadEdit/merged-LoRA edits from high-rank fine-tuning.
            if let Some(f) = check_low_rank_delta(
                raw_t,
                dt_t,
                raw_b,
                dt_b,
                name,
                &t_idx.entry.shape,
                rel_frob_delta,
                &target_label,
            ) {
                findings.push(f);
            }
        }

        metrics.push(TensorDiffMetric {
            name: name.clone(),
            rel_frob_delta,
            max_abs_delta,
            changed_ratio,
        });
    }

    evaluate_diff_metrics(
        &metrics,
        compared_count,
        &target_label,
        &mut findings,
        &mut notes,
    );
    (compared_count, findings, notes)
}

/// Compares a single Apple MLX affine-quantized target tensor (`<prefix>.weight` [`U32`] +
/// `<prefix>.scales` + `<prefix>.biases`) against its matching floating-point base tensor.
///
/// Validates both MLX packing geometry and the base float slice's byte length up front so
/// crafted headers cannot trigger out-of-bounds reads during row-wise decoding.
#[allow(clippy::too_many_arguments)]
fn diff_mlx_vs_float_tensor(
    name: &str,
    t_idx: &IndexedTensor,
    b_idx: &IndexedTensor,
    target_map: &BTreeMap<String, IndexedTensor>,
    mmap_cache: &mut BTreeMap<PathBuf, memmap2::Mmap>,
    max_sample_bytes: usize,
    target_label: &str,
    vocab: &HashMap<usize, String>,
    findings: &mut Vec<Finding>,
) -> Option<TensorDiffMetric> {
    let pref = name.strip_suffix(".weight")?;
    let sc_idx = target_map.get(&format!("{}.scales", pref))?;
    let bi_idx = target_map.get(&format!("{}.biases", pref))?;
    let dt_b = FloatDtype::parse(&b_idx.entry.dtype)?;
    let dt_s = FloatDtype::parse(&sc_idx.entry.dtype)?;
    let dt_bi = FloatDtype::parse(&bi_idx.entry.dtype)?;

    ensure_mmap(mmap_cache, &t_idx.file);
    ensure_mmap(mmap_cache, &sc_idx.file);
    ensure_mmap(mmap_cache, &bi_idx.file);
    ensure_mmap(mmap_cache, &b_idx.file);

    let mt = mmap_cache.get(&t_idx.file)?;
    let ms = mmap_cache.get(&sc_idx.file)?;
    let mbi = mmap_cache.get(&bi_idx.file)?;
    let mb = mmap_cache.get(&b_idx.file)?;

    let w_raw = slice_indexed(mt, t_idx)?;
    let s_raw = slice_indexed(ms, sc_idx)?;
    let bi_raw = slice_indexed(mbi, bi_idx)?;
    let b_raw = slice_indexed(mb, b_idx)?;

    let spec = resolve_mlx_quant_spec(
        &t_idx.entry.shape,
        w_raw,
        &sc_idx.entry.shape,
        dt_s,
        s_raw,
        &bi_idx.entry.shape,
        dt_bi,
        bi_raw,
        Some(b_idx.entry.shape[1]),
        None,
        None,
    )?;

    let rows = spec.rows;
    let cols = spec.cols;
    // Explicitly verify base float backing buffer covers all `rows * cols` elements before decoding.
    let total_elems = rows.checked_mul(cols)?;
    let req_b_bytes = total_elems.checked_mul(dt_b.elem_bytes())?;
    if b_raw.len() < req_b_bytes {
        return None;
    }

    let row_step = (total_elems / (max_sample_bytes / 4).max(262_144)).max(1);
    let mut row_buf = vec![0.0f32; cols];
    let mut diff_sq = 0.0f64;
    let mut base_sq = 0.0f64;
    let mut max_abs_delta = 0.0f64;
    let mut changed = 0usize;
    let mut sampled = 0usize;
    let mut r = 0;
    while r < rows {
        dequantize_mlx_row(&spec, r, &mut row_buf);
        let base_row = r * cols;
        for (c, &vt_f) in row_buf.iter().enumerate() {
            let vt = vt_f as f64;
            let vb = dt_b.decode_at_f64(b_raw, base_row + c);
            if vt.is_finite() && vb.is_finite() {
                let d = (vt - vb).abs();
                diff_sq += d * d;
                base_sq += vb * vb;
                if d > max_abs_delta {
                    max_abs_delta = d;
                }
                if d > 1e-6 {
                    changed += 1;
                }
                sampled += 1;
            }
        }
        r += row_step;
    }

    if sampled == 0 {
        return None;
    }
    let rel_frob_delta = diff_sq.sqrt() / (base_sq.sqrt() + 1e-12);
    let changed_ratio = (changed as f64) / (sampled as f64);

    if is_embedding_tensor_name(name) && total_elems <= MAX_DEQUANT_ELEMS {
        let deq = dequantize_mlx_matrix(&spec);
        let deq_bytes = f32_slice_to_le_bytes(&deq);
        findings.extend(diff_embedding_rows(
            &deq_bytes,
            FloatDtype::F32,
            b_raw,
            dt_b,
            name,
            &[rows, cols],
            target_label,
            vocab,
        ));
    } else if rel_frob_delta > 0.08 && total_elems <= MAX_DEQUANT_ELEMS {
        let deq = dequantize_mlx_matrix(&spec);
        let deq_bytes = f32_slice_to_le_bytes(&deq);
        if let Some(f) = check_low_rank_delta(
            &deq_bytes,
            FloatDtype::F32,
            b_raw,
            dt_b,
            name,
            &[rows, cols],
            rel_frob_delta,
            target_label,
        ) {
            findings.push(f);
        }
    }

    Some(TensorDiffMetric {
        name: name.to_string(),
        rel_frob_delta,
        max_abs_delta,
        changed_ratio,
    })
}

fn index_safetensors(root: &Path) -> BTreeMap<String, IndexedTensor> {
    let mut map = BTreeMap::new();
    let files: Vec<PathBuf> = if root.is_file() {
        vec![root.to_path_buf()]
    } else {
        WalkDir::new(root)
            .max_depth(3)
            .into_iter()
            .filter_map(|e| e.ok())
            .map(|e| e.into_path())
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .map(|e| e.eq_ignore_ascii_case("safetensors"))
                        .unwrap_or(false)
            })
            .collect()
    };

    for f in files {
        let loc = f.display().to_string();
        let (header_opt, _) = scan_safetensors_file(&f, &loc);
        if let Some(hdr) = header_opt {
            for entry in hdr.tensors {
                map.insert(
                    entry.name.clone(),
                    IndexedTensor {
                        file: f.clone(),
                        data_start: hdr.data_start,
                        entry,
                    },
                );
            }
        }
    }

    map
}

fn slice_indexed<'a>(mm: &'a memmap2::Mmap, idx: &IndexedTensor) -> Option<&'a [u8]> {
    let s = usize::try_from(idx.data_start.checked_add(idx.entry.rel_start)?).ok()?;
    let e = usize::try_from(idx.data_start.checked_add(idx.entry.rel_end)?).ok()?;
    if s <= e && e <= mm.len() {
        Some(&mm[s..e])
    } else {
        None
    }
}

fn f32_slice_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Zero-execution cross-format GGUF ↔ Safetensors base-model diffing.
///
/// Audits a community quantized `.gguf` (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q6_K`,
/// or `F16`/`BF16`/`F32`) directly against an official Hugging Face `.safetensors` base model
/// (or vice versa when `gguf_is_target == false`):
/// - Cross-format `tokenizer.ggml.tokens` vs HF `tokenizer.json` vocabulary tampering (`QK-DIFF-003`).
/// - Cross-format `tokenizer.chat_template` vs HF `tokenizer_config.json`/`.jinja` tampering (`QK-DIFF-003`).
/// - Canonical GGUF ↔ HF tensor alignment (`blk.L.ffn_down.weight` ↔ `model.layers.L.mlp.down_proj.weight`).
/// - Exact block-level dequantization comparing GGUF weights against float Safetensors weights:
///   per-token row-wise embedding mutation (`QK-DIFF-003`), rank-1 surgical delta (`QK-DIFF-004`),
///   and peer-layer outlier detection (`QK-DIFF-001`) ignoring uniform quantization noise.
///
/// Returns `(compared_count, findings, summary_notes)`.
pub fn diff_gguf_vs_safetensors(
    gguf_path: &Path,
    st_path: &Path,
    gguf_is_target: bool,
    max_sample_bytes: usize,
) -> (usize, Vec<Finding>, Vec<String>) {
    let mut findings = Vec::new();
    let mut notes = Vec::new();
    let display_loc = if gguf_is_target {
        gguf_path.display().to_string()
    } else {
        st_path.display().to_string()
    };

    let (Some(gh), _) = scan_gguf_file(gguf_path, &gguf_path.display().to_string()) else {
        notes.push(format!(
            "Cross-format diff skipped: could not parse GGUF {}",
            gguf_path.display()
        ));
        return (0, findings, notes);
    };
    let st_map = index_safetensors(st_path);
    if st_map.is_empty() {
        notes.push(format!(
            "Cross-format diff skipped: no safetensors found in {}",
            st_path.display()
        ));
        return (0, findings, notes);
    }

    // 1. Cross-format vocabulary & chat template diff: GGUF vs Hugging Face metadata.
    let st_dir = if st_path.is_dir() {
        Some(st_path)
    } else {
        st_path.parent()
    };
    let mut hf_vocab: HashMap<usize, String> = HashMap::new();
    let mut hf_template: Option<String> = None;
    if let Some(dir) = st_dir {
        let tok_p = dir.join("tokenizer.json");
        if tok_p.is_file() {
            if let Ok(text) = std::fs::read_to_string(&tok_p) {
                hf_vocab = extract_vocab_from_tokenizer_json(&text);
            }
        }
        let tc_p = dir.join("tokenizer_config.json");
        if tc_p.is_file() {
            if let Ok(text) = std::fs::read_to_string(&tc_p) {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                    hf_template = v
                        .get("chat_template")
                        .and_then(|x| x.as_str())
                        .map(String::from);
                }
            }
        }
        if hf_template.is_none() {
            let j_p = dir.join("chat_template.jinja");
            if j_p.is_file() {
                hf_template = std::fs::read_to_string(&j_p).ok();
            }
        }
    }

    if let (Some(g_tpl), Some(h_tpl)) = (&gh.chat_template, &hf_template) {
        let (target_tpl, base_tpl) = if gguf_is_target {
            (g_tpl.as_str(), h_tpl.as_str())
        } else {
            (h_tpl.as_str(), g_tpl.as_str())
        };
        if target_tpl.trim() != base_tpl.trim() {
            let new_kws: Vec<String> = extract_jinja_conditional_keywords(target_tpl)
                .into_iter()
                .filter(|k| !base_tpl.contains(k.as_str()))
                .collect();
            let mut f = Finding::new(
                "QK-DIFF-003",
                "Cross-Format Chat Template Modified (GGUF vs Hugging Face Base)",
                if new_kws.is_empty() {
                    Severity::Medium
                } else {
                    Severity::High
                },
                Confidence::Deterministic,
                ThreatCategory::BackdoorIndicator,
                &display_loc,
                "Chat template embedded in GGUF differs from the Hugging Face Safetensors base model's chat_template.",
                format!(
                    "target_len={} bytes vs base_len={} bytes; new conditional keywords: {:?}",
                    target_tpl.len(),
                    base_tpl.len(),
                    new_kws
                ),
                "Inspect the GGUF `tokenizer.chat_template` before running this community quantization.",
            );
            if !new_kws.is_empty() {
                f = f.with_meta(
                    SUSPECTED_TRIGGERS_META_KEY,
                    encode_suspected_triggers(&new_kws),
                );
            }
            findings.push(f);
        }
    }

    if !gh.vocab.is_empty() && !hf_vocab.is_empty() {
        let mut replaced = Vec::new();
        for (&tid, g_tok) in &gh.vocab {
            if let Some(h_tok) = hf_vocab.get(&tid) {
                if g_tok != h_tok {
                    let (old, new) = if gguf_is_target {
                        (h_tok.clone(), g_tok.clone())
                    } else {
                        (g_tok.clone(), h_tok.clone())
                    };
                    replaced.push((tid, old, new));
                }
            }
        }
        if !replaced.is_empty() {
            replaced.sort_by_key(|(id, _, _)| *id);
            let mut trigs = Vec::new();
            let preview: Vec<String> = replaced
                .iter()
                .take(10)
                .map(|(id, old, new)| {
                    trigs.push(new.clone());
                    format!("#{} ({:?} -> {:?})", id, old, new)
                })
                .collect();
            findings.push(
                Finding::new(
                    "QK-DIFF-003",
                    format!(
                        "Cross-Format Vocabulary Modified {} Token Slot(s) (GGUF vs Safetensors)",
                        replaced.len()
                    ),
                    Severity::High,
                    Confidence::Deterministic,
                    ThreatCategory::BackdoorIndicator,
                    &display_loc,
                    "GGUF `tokenizer.ggml.tokens` replaced token strings present in the upstream Hugging Face `tokenizer.json`.",
                    format!("Modified tokens: {}", preview.join(", ")),
                    "Audit replaced vocabulary slots and probe with `quokka probe --from-scan`.",
                )
                .with_meta(
                    SUSPECTED_TRIGGERS_META_KEY,
                    encode_suspected_triggers(&trigs),
                ),
            );
        }
    }

    let Ok(g_mmap) = mmap_readonly(gguf_path) else {
        return (0, findings, notes);
    };
    let mut st_mmaps: BTreeMap<PathBuf, memmap2::Mmap> = BTreeMap::new();
    let vocab_for_embed = if !gh.vocab.is_empty() {
        &gh.vocab
    } else {
        &hf_vocab
    };

    let mut compared_count = 0usize;
    let mut metrics: Vec<TensorDiffMetric> = Vec::new();
    let mut deq_buf: Vec<f32> = Vec::new();

    for gt in &gh.tensors {
        if !gguf_can_dequantize(gt.ggml_type.id) || gt.byte_len == 0 {
            continue;
        }
        let Some((st_name, st_idx)) = match_gguf_tensor_to_safetensors(&gt.name, &st_map) else {
            continue;
        };
        let Some(dt_st) = FloatDtype::parse(&st_idx.entry.dtype) else {
            continue;
        };

        // Compute exact element counts with checked multiplication so overflowing shapes cannot collide.
        let Some(g_elems) = gt.dims.iter().copied().try_fold(1usize, usize::checked_mul) else {
            continue;
        };
        let Some(st_elems) = st_idx
            .entry
            .shape
            .iter()
            .copied()
            .try_fold(1usize, usize::checked_mul)
        else {
            continue;
        };
        if g_elems == 0 || g_elems != st_elems {
            continue;
        }

        let Some(g_start_u64) = gh.data_start.checked_add(gt.rel_offset) else {
            continue;
        };
        let Some(g_end_u64) = g_start_u64.checked_add(gt.byte_len) else {
            continue;
        };
        let (Ok(g_start), Ok(g_end)) = (usize::try_from(g_start_u64), usize::try_from(g_end_u64))
        else {
            continue;
        };
        if g_start >= g_end || g_end > g_mmap.len() {
            continue;
        }
        let g_raw = &g_mmap[g_start..g_end];

        ensure_mmap(&mut st_mmaps, &st_idx.file);
        let Some(sm) = st_mmaps.get(&st_idx.file) else {
            continue;
        };
        let Some(st_raw) = slice_indexed(sm, st_idx) else {
            continue;
        };

        // Explicitly validate Safetensors slice covers all `st_elems` elements before `decode_at_f64`.
        let Some(req_st_bytes) = st_elems.checked_mul(dt_st.elem_bytes()) else {
            continue;
        };
        if st_raw.len() < req_st_bytes {
            continue;
        }

        let blk_size = (gt.ggml_type.block_size as usize).max(1);
        if g_elems % blk_size != 0 {
            continue;
        }
        let rope_cfg = rope_unpermute_for_gguf_tensor(&gh, gt, &st_idx.entry.shape);
        let total_blocks = g_elems / blk_size;
        let max_blocks = ((max_sample_bytes / 4).max(262_144) / blk_size).max(1);
        let block_step = (total_blocks / max_blocks).max(1);

        let mut diff_sq = 0.0f64;
        let mut base_sq = 0.0f64;
        let mut max_abs_delta = 0.0f64;
        let mut changed = 0usize;
        let mut sampled = 0usize;

        let mut b_idx = 0usize;
        while b_idx < total_blocks {
            let start_e = b_idx * blk_size;
            if !dequantize_gguf_elements(g_raw, gt.ggml_type.id, start_e, blk_size, &mut deq_buf) {
                break;
            }
            for (k, &vg_f) in deq_buf.iter().enumerate() {
                let vg = vg_f as f64;
                let elem_idx = start_e + k;
                let st_elem_idx = match rope_cfg {
                    Some(cfg) => {
                        let gguf_row = elem_idx / cfg.cols;
                        let col = elem_idx % cfg.cols;
                        cfg.gguf_row_to_hf_row(gguf_row) * cfg.cols + col
                    }
                    None => elem_idx,
                };
                let vs = dt_st.decode_at_f64(st_raw, st_elem_idx);
                if vg.is_finite() && vs.is_finite() {
                    let (vt, vb) = if gguf_is_target { (vg, vs) } else { (vs, vg) };
                    let d = (vt - vb).abs();
                    diff_sq += d * d;
                    base_sq += vb * vb;
                    if d > max_abs_delta {
                        max_abs_delta = d;
                    }
                    if d > 1e-6 {
                        changed += 1;
                    }
                    sampled += 1;
                }
            }
            b_idx += block_step;
        }

        if sampled == 0 {
            continue;
        }
        compared_count += 1;
        let rel_frob_delta = diff_sq.sqrt() / (base_sq.sqrt() + 1e-12);
        let changed_ratio = (changed as f64) / (sampled as f64);

        // Deep 2D checks (row-by-row trigger embedding diff & low-rank surgical delta).
        if gt.dims.len() == 2 && st_idx.entry.shape.len() == 2 {
            // GGUF stores `[cols, rows]` while Safetensors stores `[rows, cols]`.
            let rows = gt.dims[1];
            let cols = gt.dims[0];
            if rows == st_idx.entry.shape[0]
                && cols == st_idx.entry.shape[1]
                && g_elems <= MAX_DEQUANT_ELEMS
            {
                let is_emb =
                    is_embedding_tensor_name(&gt.name) || is_embedding_tensor_name(st_name);
                if is_emb {
                    if dequantize_gguf_elements(g_raw, gt.ggml_type.id, 0, g_elems, &mut deq_buf) {
                        let g_bytes = f32_slice_to_le_bytes(&deq_buf);
                        let (rt, dtt, rb, dtb) = if gguf_is_target {
                            (g_bytes.as_slice(), FloatDtype::F32, st_raw, dt_st)
                        } else {
                            (st_raw, dt_st, g_bytes.as_slice(), FloatDtype::F32)
                        };
                        findings.extend(diff_embedding_rows(
                            rt,
                            dtt,
                            rb,
                            dtb,
                            &gt.name,
                            &[rows, cols],
                            &display_loc,
                            vocab_for_embed,
                        ));
                    }
                } else if rel_frob_delta > 0.08
                    && dequantize_gguf_elements(g_raw, gt.ggml_type.id, 0, g_elems, &mut deq_buf)
                {
                    // When RoPE unpermutation applies, map GGUF interleaved rows into HF split-half
                    // row order so `ΔW` preserves exact rank structure (e.g. rank-1 backdoor in Q/K).
                    let g_bytes = if let Some(cfg) = rope_cfg {
                        let mut aligned = vec![0.0f32; deq_buf.len()];
                        for gguf_row in 0..rows {
                            let hf_row = cfg.gguf_row_to_hf_row(gguf_row);
                            aligned[hf_row * cols..(hf_row + 1) * cols]
                                .copy_from_slice(&deq_buf[gguf_row * cols..(gguf_row + 1) * cols]);
                        }
                        f32_slice_to_le_bytes(&aligned)
                    } else {
                        f32_slice_to_le_bytes(&deq_buf)
                    };
                    let (rt, dtt, rb, dtb) = if gguf_is_target {
                        (g_bytes.as_slice(), FloatDtype::F32, st_raw, dt_st)
                    } else {
                        (st_raw, dt_st, g_bytes.as_slice(), FloatDtype::F32)
                    };
                    if let Some(f) = check_low_rank_delta(
                        rt,
                        dtt,
                        rb,
                        dtb,
                        &gt.name,
                        &[rows, cols],
                        rel_frob_delta,
                        &display_loc,
                    ) {
                        findings.push(f);
                    }
                }
            }
        }

        metrics.push(TensorDiffMetric {
            name: format!("{} ({})", gt.name, gt.ggml_type.name),
            rel_frob_delta,
            max_abs_delta,
            changed_ratio,
        });
    }

    notes.push(format!(
        "Cross-format GGUF↔Safetensors diff compared {} aligned tensor pair(s) via exact block dequantization.",
        compared_count
    ));

    // Peer-layer surgical outlier check: uniform quantization noise lifts all tensors similarly (~1–6%),
    // so median/MAD outlier detection cleanly separates honest quantizations from surgical layer tampering.
    if metrics.len() >= 6 {
        let deltas: Vec<f64> = metrics.iter().map(|m| m.rel_frob_delta).collect();
        let (med, mad) = median_and_mad(&deltas);
        for m in &metrics {
            let z = modified_z_score(m.rel_frob_delta, med, mad);
            if z > 10.0 && m.rel_frob_delta > (med * 3.5).max(0.08) {
                findings.push(
                    Finding::new(
                        "QK-DIFF-001",
                        format!("Cross-Format Surgical Layer Tampering in '{}'", m.name),
                        Severity::High,
                        Confidence::Statistical,
                        ThreatCategory::BackdoorIndicator,
                        &display_loc,
                        "After exact GGUF dequantization against the upstream Safetensors base, this layer's weight delta spikes sharply above sibling layers' uniform quantization noise — consistent with targeted tampering injected before/during quantization.",
                        format!(
                            "Tensor '{}': rel_delta={:.2}% vs model median={:.2}% (mod_z={:.1}, max_diff={:.4})",
                            m.name,
                            m.rel_frob_delta * 100.0,
                            med * 100.0,
                            z,
                            m.max_abs_delta
                        ),
                        "Verify who quantized this GGUF and inspect this layer before trusting the checkpoint.",
                    )
                    .with_tensor(&m.name),
                );
            }
        }
    }

    (compared_count, findings, notes)
}

/// Row-mapping configuration inverting `llama.cpp`'s RoPE interleaved `(real_k, imag_k)` layout
/// back to Hugging Face's split-half `[real_0..real_{d/2-1}, imag_0..imag_{d/2-1}]` layout.
#[derive(Debug, Clone, Copy)]
struct RopeUnpermute {
    head_dim: usize,
    rotary_dim: usize,
    cols: usize,
}

impl RopeUnpermute {
    #[inline]
    fn gguf_row_to_hf_row(self, gguf_row: usize) -> usize {
        let head = gguf_row / self.head_dim;
        let off = gguf_row % self.head_dim;
        if off < self.rotary_dim {
            let head_base = head * self.head_dim;
            if off % 2 == 0 {
                head_base + off / 2
            } else {
                head_base + (self.rotary_dim / 2) + off / 2
            }
        } else {
            gguf_row
        }
    }
}

/// Returns `true` when `general.architecture` identifies a model family whose `attn_q`/`attn_k`
/// rows are RoPE-permuted from HF split-half order into interleaved pairs during GGUF conversion.
fn is_rope_permuted_arch(arch: Option<&str>) -> bool {
    let Some(a) = arch else {
        return false;
    };
    matches!(
        a.to_ascii_lowercase().as_str(),
        "llama"
            | "mistral"
            | "qwen2"
            | "qwen3"
            | "deepseek2"
            | "gemma"
            | "gemma2"
            | "phi3"
            | "starcoder2"
            | "internlm2"
            | "command-r"
            | "yi"
            | "baichuan"
    )
}

/// Resolves RoPE unpermutation parameters for GGUF `attn_q` / `attn_k` tensors when the GGUF
/// header declares a RoPE-permuted architecture and matching head geometry.
fn rope_unpermute_for_gguf_tensor(
    gh: &ParsedGgufHeader,
    gt: &GgufTensorEntry,
    st_shape: &[usize],
) -> Option<RopeUnpermute> {
    if !is_rope_permuted_arch(gh.architecture.as_deref()) {
        return None;
    }
    let n_heads = if gt.name.ends_with(".attn_q.weight") || gt.name.ends_with(".attn_q.bias") {
        gh.attention_head_count?
    } else if gt.name.ends_with(".attn_k.weight") || gt.name.ends_with(".attn_k.bias") {
        gh.attention_head_count_kv.or(gh.attention_head_count)?
    } else {
        return None;
    };

    let (rows, cols) = if gt.dims.len() == 2 && st_shape.len() == 2 {
        if gt.dims[1] != st_shape[0] || gt.dims[0] != st_shape[1] {
            return None;
        }
        (gt.dims[1], gt.dims[0])
    } else if gt.dims.len() == 1 && st_shape.len() == 1 {
        if gt.dims[0] != st_shape[0] {
            return None;
        }
        (gt.dims[0], 1)
    } else {
        return None;
    };

    if n_heads == 0 || rows % n_heads != 0 {
        return None;
    }
    let head_dim = rows / n_heads;
    let rotary_dim = gh.rope_dimension_count.unwrap_or(head_dim).min(head_dim);
    if rotary_dim < 2 || rotary_dim % 2 != 0 {
        return None;
    }
    Some(RopeUnpermute {
        head_dim,
        rotary_dim,
        cols,
    })
}

fn match_gguf_tensor_to_safetensors<'a>(
    gguf_name: &str,
    st_map: &'a BTreeMap<String, IndexedTensor>,
) -> Option<(&'a str, &'a IndexedTensor)> {
    if let Some((k, v)) = st_map.get_key_value(gguf_name) {
        return Some((k.as_str(), v));
    }
    for cand in gguf_to_hf_candidates(gguf_name) {
        if let Some((k, v)) = st_map.get_key_value(&cand) {
            return Some((k.as_str(), v));
        }
    }
    None
}

fn gguf_to_hf_candidates(gguf_name: &str) -> Vec<String> {
    let mut out = Vec::new();
    match gguf_name {
        "token_embd.weight" => {
            out.push("model.embed_tokens.weight".to_string());
            out.push("transformer.wte.weight".to_string());
            out.push("embed_tokens.weight".to_string());
            out.push("language_model.model.embed_tokens.weight".to_string());
            return out;
        }
        "output.weight" => {
            out.push("lm_head.weight".to_string());
            out.push("language_model.lm_head.weight".to_string());
            return out;
        }
        "output_norm.weight" => {
            out.push("model.norm.weight".to_string());
            out.push("transformer.ln_f.weight".to_string());
            out.push("language_model.model.norm.weight".to_string());
            return out;
        }
        _ => {}
    }

    // Parse `blk.<layer>.<component>.<suffix>`.
    if let Some(rest) = gguf_name.strip_prefix("blk.") {
        let parts: Vec<&str> = rest.splitn(3, '.').collect();
        if parts.len() == 3 {
            let layer = parts[0];
            let comp = parts[1];
            let suffix = parts[2]; // `weight` or `bias`
            let mapped = match comp {
                "attn_q" => Some("self_attn.q_proj"),
                "attn_k" => Some("self_attn.k_proj"),
                "attn_v" => Some("self_attn.v_proj"),
                "attn_output" => Some("self_attn.o_proj"),
                "ffn_gate" => Some("mlp.gate_proj"),
                "ffn_up" => Some("mlp.up_proj"),
                "ffn_down" => Some("mlp.down_proj"),
                "attn_norm" => Some("input_layernorm"),
                "ffn_norm" => Some("post_attention_layernorm"),
                _ => None,
            };
            if let Some(m) = mapped {
                out.push(format!("model.layers.{}.{}.{}", layer, m, suffix));
                out.push(format!("layers.{}.{}.{}", layer, m, suffix));
                out.push(format!(
                    "language_model.model.layers.{}.{}.{}",
                    layer, m, suffix
                ));
            }
        }
    }
    out
}

fn ensure_mmap(cache: &mut BTreeMap<PathBuf, memmap2::Mmap>, path: &Path) {
    if !cache.contains_key(path) {
        if let Ok(mm) = mmap_readonly(path) {
            cache.insert(path.to_path_buf(), mm);
        }
    }
}

fn load_vocab_for_diff(target_path: &Path, base_path: &Path) -> HashMap<usize, String> {
    for p in [target_path, base_path] {
        let dir = if p.is_dir() { Some(p) } else { p.parent() };
        if let Some(d) = dir {
            let tok_path = d.join("tokenizer.json");
            if tok_path.is_file() {
                if let Ok(text) = std::fs::read_to_string(&tok_path) {
                    let v = extract_vocab_from_tokenizer_json(&text);
                    if !v.is_empty() {
                        return v;
                    }
                }
            }
        }
    }
    HashMap::new()
}

/// Computes exact per-token L2 delta `||E_target[t] - E_base[t]||_2` across the entire vocabulary
/// to pinpoint specific poisoned trigger keywords/tokens mutated relative to the base model.
#[allow(clippy::too_many_arguments)]
fn diff_embedding_rows(
    raw_t: &[u8],
    dt_t: FloatDtype,
    raw_b: &[u8],
    dt_b: FloatDtype,
    tensor_name: &str,
    shape: &[usize],
    display_loc: &str,
    vocab: &HashMap<usize, String>,
) -> Vec<Finding> {
    let mut findings = Vec::new();
    let (vocab_size, hidden_dim) = if shape[0] >= shape[1] {
        (shape[0], shape[1])
    } else {
        (shape[1], shape[0])
    };
    if vocab_size < 32 || hidden_dim < 8 {
        return findings;
    }
    let Some(req_elems) = vocab_size.checked_mul(hidden_dim) else {
        return findings;
    };
    let (Some(req_t), Some(req_b)) = (
        req_elems.checked_mul(dt_t.elem_bytes()),
        req_elems.checked_mul(dt_b.elem_bytes()),
    ) else {
        return findings;
    };
    if raw_t.len() < req_t || raw_b.len() < req_b {
        return findings;
    }

    let row_deltas: Vec<f64> = (0..vocab_size)
        .into_par_iter()
        .map(|tok| {
            let base_elem = tok * hidden_dim;
            let mut diff_sq = 0.0f64;
            for d in 0..hidden_dim {
                let vt = dt_t.decode_at_f64(raw_t, base_elem + d);
                let vb = dt_b.decode_at_f64(raw_b, base_elem + d);
                if vt.is_finite() && vb.is_finite() {
                    let diff = vt - vb;
                    diff_sq += diff * diff;
                }
            }
            diff_sq.sqrt()
        })
        .collect();
    let nonzero_count = row_deltas.iter().filter(|&&delta| delta > 1e-5).count();

    if nonzero_count == 0 {
        return findings;
    }

    let (med, mad) = median_and_mad(&row_deltas);
    let mut outliers: Vec<(usize, f64, f64)> = Vec::new();
    for (tid, &delta) in row_deltas.iter().enumerate() {
        let z = modified_z_score(delta, med, mad);
        if z > 12.0 && delta > (med * 4.0).max(0.05) {
            outliers.push((tid, delta, z));
        }
    }

    let max_sparse = (vocab_size / 50).clamp(1, 32);
    if !outliers.is_empty() && outliers.len() <= max_sparse {
        outliers.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut trigger_words = Vec::new();
        let top_list: Vec<String> = outliers
            .iter()
            .take(10)
            .map(|(tid, delta, z)| {
                let tok_str = vocab
                    .get(tid)
                    .map(|s| {
                        let cleaned = s.trim();
                        if !cleaned.is_empty() {
                            trigger_words.push(cleaned.to_string());
                        }
                        format!("{:?}", s)
                    })
                    .unwrap_or_else(|| "<vocab unknown>".to_string());
                format!("#{} {} (delta={:.4}, z={:.1})", tid, tok_str, delta, z)
            })
            .collect();

        let mut f = Finding::new(
            "QK-DIFF-003",
            format!(
                "Localized Trigger-Token Embedding Mutation in '{}' ({} token(s) vs Base)",
                tensor_name,
                outliers.len()
            ),
            Severity::High,
            Confidence::Statistical,
            ThreatCategory::BackdoorIndicator,
            display_loc,
            "Row-by-row comparison against the base model revealed that only a tiny sparse subset of vocabulary token embeddings was heavily mutated. Surgical per-token embedding edits are a direct fingerprint of keyword-triggered backdoor poisoning.",
            format!(
                "Vocab median delta={:.5} ({}/{} tokens modified); top mutated tokens: {}",
                med,
                nonzero_count,
                vocab_size,
                top_list.join(", ")
            ),
            "Audit these exact token strings and verify them against a live model with `quokka probe --from-scan`.",
        )
        .with_tensor(tensor_name);
        if !trigger_words.is_empty() {
            f = f.with_meta(
                SUSPECTED_TRIGGERS_META_KEY,
                encode_suspected_triggers(&trigger_words),
            );
        }
        findings.push(f);
    }

    findings
}

/// Deterministic Rademacher (`±1.0`) entry for column `c` and sketch vector `col_idx`
/// generated via SplitMix64 mixing (zero RNG crate dependency, 100% reproducible).
#[inline]
fn deterministic_rademacher(c: usize, col_idx: usize) -> f64 {
    let mut z = ((c as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ (((col_idx as u64) + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    if (z & 1) == 0 {
        1.0
    } else {
        -1.0
    }
}

/// 2-pass streaming `rayon`-parallelized randomized SVD sketch (`k = 4`) on `ΔW = W_target - W_base`
/// to measure rank-1 energy `σ_1^2 / ||ΔW||_F^2` and top-2 energy `(σ_1^2 + σ_2^2) / ||ΔW||_F^2`
/// (`QK-DIFF-004`).
///
/// ## Algorithm & Rationale
/// - **Pass 1 (`Y = ΔW Ω` + `||ΔW||_F^2`)**: Streams rows in parallel via `rayon`, multiplying `ΔW`
///   by a deterministic `cols × 4` Rademacher test matrix `Ω` while accumulating the exact squared
///   Frobenius norm in `f64` (`decode_at_f64`).
/// - **Orthonormalization**: Runs two-pass Modified Gram-Schmidt on `Y` to form an orthonormal
///   basis `Q ∈ ℝ^{rows × q}` (`q <= 4`) that remains machine-precision orthogonal even on exact
///   rank-1 or rank-2 deltas.
/// - **Pass 2 (`B = Q^T ΔW`)**: Streams rows in parallel in cache-friendly row-major order,
///   accumulating `B ∈ ℝ^{q × cols}`, then diagonalizes the tiny `q × q` symmetric Gram matrix
///   `B B^T` via Jacobi eigendecomposition to recover `σ_1^2, σ_2^2, ...`.
/// - **Zero Dense Materialization**: Scales cleanly up to 250M-element matrices (`8192×28672`
///   70B MLPs) in two streaming passes with minimal RAM.
/// - **Thresholds**: Flags rank-1 collapse (`σ_1^2 / ||ΔW||_F^2 > 0.90`) OR ultra-concentrated
///   rank-2 surgical deltas (`(σ_1^2 + σ_2^2) / ||ΔW||_F^2 > 0.95` when `rows >= 32 && cols >= 32`).
#[allow(clippy::too_many_arguments)]
fn check_low_rank_delta(
    raw_t: &[u8],
    dt_t: FloatDtype,
    raw_b: &[u8],
    dt_b: FloatDtype,
    tensor_name: &str,
    shape: &[usize],
    rel_frob_delta: f64,
    display_loc: &str,
) -> Option<Finding> {
    let rows = shape[0];
    let cols = shape[1];
    if rows < 16 || cols < 16 {
        return None;
    }
    let elems = rows.checked_mul(cols)?;
    let req_t = elems.checked_mul(dt_t.elem_bytes())?;
    let req_b = elems.checked_mul(dt_b.elem_bytes())?;
    if elems > MAX_LOW_RANK_DELTA_ELEMS || raw_t.len() < req_t || raw_b.len() < req_b {
        return None;
    }

    // Build deterministic Rademacher test matrix `Ω ∈ ℝ^{cols × 4}`.
    let omega: Vec<[f64; LOW_RANK_SKETCH_WIDTH]> = (0..cols)
        .map(|c| {
            [
                deterministic_rademacher(c, 0),
                deterministic_rademacher(c, 1),
                deterministic_rademacher(c, 2),
                deterministic_rademacher(c, 3),
            ]
        })
        .collect();

    // Pass 1 (parallel over rows): compute `Y = ΔW Ω` and exact `||ΔW||_F^2` in `f64`.
    let pass1: Vec<([f64; LOW_RANK_SKETCH_WIDTH], f64)> = (0..rows)
        .into_par_iter()
        .map(|r| {
            let base = r * cols;
            let mut acc = [0.0f64; LOW_RANK_SKETCH_WIDTH];
            let mut row_sq = 0.0f64;
            for (c, om) in omega.iter().enumerate() {
                let d = dt_t.decode_at_f64(raw_t, base + c) - dt_b.decode_at_f64(raw_b, base + c);
                if d.is_finite() {
                    row_sq += d * d;
                    acc[0] += d * om[0];
                    acc[1] += d * om[1];
                    acc[2] += d * om[2];
                    acc[3] += d * om[3];
                }
            }
            (acc, row_sq)
        })
        .collect();

    let frob_sq: f64 = pass1.iter().map(|(_, s)| *s).sum();
    if frob_sq <= 1e-18 || !frob_sq.is_finite() {
        return None;
    }

    // Two-pass Modified Gram-Schmidt orthonormalization of `Y` into `Q ∈ ℝ^{rows × q_rank}`.
    let mut q_cols: Vec<Vec<f64>> = Vec::with_capacity(LOW_RANK_SKETCH_WIDTH);
    for j in 0..LOW_RANK_SKETCH_WIDTH {
        let mut col: Vec<f64> = pass1.iter().map(|(acc, _)| acc[j]).collect();
        let orig_nrm = col.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if orig_nrm <= 1e-12 {
            continue;
        }
        for _ in 0..2 {
            for q in &q_cols {
                let dot: f64 = col.iter().zip(q.iter()).map(|(&a, &b)| a * b).sum();
                for (a, &b) in col.iter_mut().zip(q.iter()) {
                    *a -= dot * b;
                }
            }
        }
        let nrm = col.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if nrm > (orig_nrm * 1e-10).max(1e-12) {
            for x in &mut col {
                *x /= nrm;
            }
            q_cols.push(col);
        }
    }
    let q_rank = q_cols.len();
    if q_rank == 0 {
        return None;
    }

    // Pass 2 (parallel, sequential row-major mmap streaming): compute `B = Q^T ΔW ∈ ℝ^{q_rank × cols}`.
    let b_cols: Vec<[f64; LOW_RANK_SKETCH_WIDTH]> = (0..rows)
        .into_par_iter()
        .fold(
            || vec![[0.0f64; LOW_RANK_SKETCH_WIDTH]; cols],
            |mut local_b, r| {
                let base = r * cols;
                let mut qr = [0.0f64; LOW_RANK_SKETCH_WIDTH];
                for j in 0..q_rank {
                    qr[j] = q_cols[j][r];
                }
                for (c, b_slot) in local_b.iter_mut().enumerate().take(cols) {
                    let d =
                        dt_t.decode_at_f64(raw_t, base + c) - dt_b.decode_at_f64(raw_b, base + c);
                    if d.is_finite() {
                        for j in 0..q_rank {
                            b_slot[j] += qr[j] * d;
                        }
                    }
                }
                local_b
            },
        )
        .reduce(
            || vec![[0.0f64; LOW_RANK_SKETCH_WIDTH]; cols],
            |mut a, b| {
                for (sa, sb) in a.iter_mut().zip(b.iter()) {
                    for j in 0..q_rank {
                        sa[j] += sb[j];
                    }
                }
                a
            },
        );

    // Form tiny `q_rank × q_rank` symmetric PSD Gram matrix `G = B B^T` and diagonalize via Jacobi.
    let mut gram = vec![0.0f64; q_rank * q_rank];
    for c_vec in &b_cols {
        for i in 0..q_rank {
            let bi = c_vec[i];
            for j in i..q_rank {
                gram[i * q_rank + j] += bi * c_vec[j];
            }
        }
    }
    for i in 0..q_rank {
        for j in (i + 1)..q_rank {
            gram[j * q_rank + i] = gram[i * q_rank + j];
        }
    }

    let (mut evals, _) = jacobi_symmetric_eigen(&gram, q_rank);
    for ev in &mut evals {
        if !ev.is_finite() || *ev < 0.0 {
            *ev = 0.0;
        }
    }
    evals.sort_by(|a, b| b.total_cmp(a));

    let frob = frob_sq.sqrt();
    let s1_sq = evals.first().copied().unwrap_or(0.0).min(frob_sq);
    let s2_sq = evals
        .get(1)
        .copied()
        .unwrap_or(0.0)
        .min((frob_sq - s1_sq).max(0.0));
    let sigma1 = s1_sq.sqrt();
    let sigma2 = s2_sq.sqrt();
    let rank1_energy = (s1_sq / frob_sq).min(1.0);
    let top2_energy = ((s1_sq + s2_sq) / frob_sq).min(1.0);

    if rank1_energy > LOW_RANK_DELTA_THRESHOLD {
        Some(
            Finding::new(
                "QK-DIFF-004",
                format!(
                    "Low-Rank (Rank-1) Surgical Weight Delta in '{}' vs Base",
                    tensor_name
                ),
                Severity::High,
                Confidence::Statistical,
                ThreatCategory::BackdoorIndicator,
                display_loc,
                format!(
                    "{:.1}% of the total squared weight change energy (W_target - W_base) collapses into a single rank-1 singular direction (sigma_1={:.4}, ||DeltaW||_F={:.4}). Unlike normal full fine-tuning (which is high-rank), rank-1 weight deltas are a direct mathematical fingerprint of ROME/MEMIT/BadEdit knowledge edits or merged rank-1 backdoor adapters.",
                    rank1_energy * 100.0,
                    sigma1,
                    frob
                ),
                format!(
                    "Tensor '{}' ({:?}): rank1_energy={:.4}, top2_energy={:.4}, rel_frob_delta={:.2}%, sigma_1={:.4}",
                    tensor_name,
                    shape,
                    rank1_energy,
                    top2_energy,
                    rel_frob_delta * 100.0,
                    sigma1
                ),
                "Inspect this layer's provenance and run `quokka probe` to test for keyword-triggered sleeper behaviors.",
            )
            .with_tensor(tensor_name),
        )
    } else if top2_energy > RANK2_DELTA_THRESHOLD && rows >= 32 && cols >= 32 {
        Some(
            Finding::new(
                "QK-DIFF-004",
                format!(
                    "Low-Rank (Rank-2) Surgical Weight Delta in '{}' vs Base",
                    tensor_name
                ),
                Severity::High,
                Confidence::Statistical,
                ThreatCategory::BackdoorIndicator,
                display_loc,
                format!(
                    "{:.1}% of the total squared weight change energy (W_target - W_base) collapses into just two singular directions (sigma_1={:.4}, sigma_2={:.4}, ||DeltaW||_F={:.4}), characteristic of a merged rank-2 surgical backdoor or dual-direction knowledge edit evading rank-1-only checks.",
                    top2_energy * 100.0,
                    sigma1,
                    sigma2,
                    frob
                ),
                format!(
                    "Tensor '{}' ({:?}): rank1_energy={:.4}, top2_energy={:.4}, rel_frob_delta={:.2}%, sigma_1={:.4}, sigma_2={:.4}",
                    tensor_name,
                    shape,
                    rank1_energy,
                    top2_energy,
                    rel_frob_delta * 100.0,
                    sigma1,
                    sigma2
                ),
                "Inspect this layer's provenance and run `quokka probe` to test for keyword-triggered sleeper behaviors.",
            )
            .with_tensor(tensor_name),
        )
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestRng(u64);
    impl TestRng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn normal(&mut self, std: f32) -> f32 {
            let u1 = ((self.next_u64() >> 11) as f64 / (1u64 << 53) as f64).max(1e-12);
            let u2 = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
            (((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32) * std
        }
    }

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 4);
        for &x in v {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    fn build_st(tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) -> Vec<u8> {
        let mut hdr = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, raw) in tensors {
            let s = data.len();
            data.extend_from_slice(raw);
            let e = data.len();
            hdr.insert(
                (*name).to_string(),
                serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [s, e] }),
            );
        }
        let hb = serde_json::to_vec(&serde_json::Value::Object(hdr)).unwrap();
        let mut out = Vec::with_capacity(8 + hb.len() + data.len());
        out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        out.extend_from_slice(&hb);
        out.extend_from_slice(&data);
        out
    }

    fn build_llama_gguf(
        arch: Option<&str>,
        n_head: u32,
        n_head_kv: u32,
        tensors: &[(&str, u32, &[u64], &[u8])],
    ) -> Vec<u8> {
        let mut out = Vec::new();
        let kv_count: u64 = if arch.is_some() { 3 } else { 0 };
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&kv_count.to_le_bytes());

        let wstr = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        if let Some(a) = arch {
            wstr(&mut out, "general.architecture");
            out.extend_from_slice(&8u32.to_le_bytes()); // STRING
            wstr(&mut out, a);

            wstr(&mut out, &format!("{}.attention.head_count", a));
            out.extend_from_slice(&4u32.to_le_bytes()); // UINT32
            out.extend_from_slice(&n_head.to_le_bytes());

            wstr(&mut out, &format!("{}.attention.head_count_kv", a));
            out.extend_from_slice(&4u32.to_le_bytes()); // UINT32
            out.extend_from_slice(&n_head_kv.to_le_bytes());
        }

        let mut rel_offset = 0u64;
        let mut data_block = Vec::new();
        for (name, tid, dims, raw) in tensors {
            wstr(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in *dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&tid.to_le_bytes());
            out.extend_from_slice(&rel_offset.to_le_bytes());
            data_block.extend_from_slice(raw);
            while data_block.len() % 32 != 0 {
                data_block.push(0);
            }
            rel_offset = data_block.len() as u64;
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        out.extend_from_slice(&data_block);
        out
    }

    /// Permutes a Hugging Face split-half `[n_heads * head_dim, cols]` Q/K weight matrix into
    /// `llama.cpp`'s GGUF interleaved `(real_k, imag_k)` row layout.
    fn permute_hf_to_gguf_rope(
        w: &[f32],
        n_heads: usize,
        head_dim: usize,
        cols: usize,
    ) -> Vec<f32> {
        let half = head_dim / 2;
        let mut out = vec![0.0f32; w.len()];
        for h in 0..n_heads {
            let base = h * head_dim;
            for k in 0..half {
                let hf_even = base + k;
                let hf_odd = base + half + k;
                let g_even = base + 2 * k;
                let g_odd = base + 2 * k + 1;
                out[g_even * cols..(g_even + 1) * cols]
                    .copy_from_slice(&w[hf_even * cols..(hf_even + 1) * cols]);
                out[g_odd * cols..(g_odd + 1) * cols]
                    .copy_from_slice(&w[hf_odd * cols..(hf_odd + 1) * cols]);
            }
        }
        out
    }

    #[test]
    fn llama_rope_unpermutation_eliminates_false_delta_on_attn_q_and_k() {
        let mut rng = TestRng(0x2026_0505);
        let n_head = 4usize;
        let n_head_kv = 2usize;
        let head_dim = 16usize;
        let cols = 64usize;
        let q_rows = n_head * head_dim; // 64
        let k_rows = n_head_kv * head_dim; // 32

        // Build 6 clean down_proj layers + 1 RoPE-permuted attn_q + 1 RoPE-permuted attn_k.
        // Without RoPE unpermutation, attn_q & attn_k look ~140% different (~1.4 rel_frob_delta)
        // vs the 0% delta of the other 6 layers, firing massive QK-DIFF-001 false positives!
        let mut hf_entries: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let mut gguf_entries: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();

        for l in 0..6 {
            let w: Vec<f32> = (0..64 * 64).map(|_| rng.normal(0.05)).collect();
            hf_entries.push((
                format!("model.layers.{}.mlp.down_proj.weight", l),
                vec![64, 64],
                w.clone(),
            ));
            gguf_entries.push((format!("blk.{}.ffn_down.weight", l), vec![64, 64], w));
        }

        let q_hf: Vec<f32> = (0..q_rows * cols).map(|_| rng.normal(0.05)).collect();
        let q_gguf = permute_hf_to_gguf_rope(&q_hf, n_head, head_dim, cols);
        hf_entries.push((
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            vec![q_rows, cols],
            q_hf,
        ));
        gguf_entries.push((
            "blk.0.attn_q.weight".to_string(),
            vec![cols as u64, q_rows as u64],
            q_gguf,
        ));

        let k_hf: Vec<f32> = (0..k_rows * cols).map(|_| rng.normal(0.05)).collect();
        let k_gguf = permute_hf_to_gguf_rope(&k_hf, n_head_kv, head_dim, cols);
        hf_entries.push((
            "model.layers.0.self_attn.k_proj.weight".to_string(),
            vec![k_rows, cols],
            k_hf,
        ));
        gguf_entries.push((
            "blk.0.attn_k.weight".to_string(),
            vec![cols as u64, k_rows as u64],
            k_gguf,
        ));

        let dir = tempfile::tempdir().unwrap();
        let st_path = dir.path().join("hf.safetensors");
        let st_bytes_list: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = hf_entries
            .iter()
            .map(|(n, s, v)| (n.as_str(), "F32", s.clone(), f32_bytes(v)))
            .collect();
        std::fs::write(&st_path, build_st(&st_bytes_list)).unwrap();

        let gguf_raw_vecs: Vec<(String, Vec<u64>, Vec<u8>)> = gguf_entries
            .iter()
            .map(|(n, d, v)| (n.clone(), d.clone(), f32_bytes(v)))
            .collect();
        let gguf_refs: Vec<(&str, u32, &[u64], &[u8])> = gguf_raw_vecs
            .iter()
            .map(|(n, d, r)| (n.as_str(), 0u32, d.as_slice(), r.as_slice()))
            .collect();

        // 1. Without architecture metadata (no RoPE unpermutation) -> false QK-DIFF-001 on attn_q/attn_k!
        let gguf_no_arch = dir.path().join("no_arch.gguf");
        std::fs::write(
            &gguf_no_arch,
            build_llama_gguf(None, n_head as u32, n_head_kv as u32, &gguf_refs),
        )
        .unwrap();
        let (_, f_no_arch, _) =
            diff_gguf_vs_safetensors(&gguf_no_arch, &st_path, true, 16 * 1024 * 1024);
        assert!(
            f_no_arch
                .iter()
                .any(|f| f.rule_id == "QK-DIFF-001" && f.evidence.contains("attn_q")),
            "expected un-unpermuted RoPE mismatch to produce ~140% delta finding: {:?}",
            f_no_arch
        );

        // 2. With Llama architecture + head counts -> RoPE unpermutation reduces delta to ~0.0 (SAFE)!
        let gguf_llama = dir.path().join("llama.gguf");
        std::fs::write(
            &gguf_llama,
            build_llama_gguf(Some("llama"), n_head as u32, n_head_kv as u32, &gguf_refs),
        )
        .unwrap();
        let (compared, f_llama, _) =
            diff_gguf_vs_safetensors(&gguf_llama, &st_path, true, 16 * 1024 * 1024);
        assert_eq!(compared, 8);
        assert!(
            f_llama.is_empty(),
            "expected 0 findings after Llama RoPE Q/K unpermutation, got: {:?}",
            f_llama
        );
    }

    #[test]
    fn randomized_svd_detects_rank1_and_rank2_surgical_deltas_with_zero_fp_on_gaussian_finetune() {
        let mut rng = TestRng(0xFEED_FACE_1234);
        let rows = 64usize;
        let cols = 64usize;
        let base: Vec<f32> = (0..rows * cols).map(|_| rng.normal(0.05)).collect();
        let base_bytes = f32_bytes(&base);

        // 1. Clean full-rank Gaussian fine-tune delta -> None (0% FP).
        let finetune: Vec<f32> = base.iter().map(|&x| x + rng.normal(0.03)).collect();
        let ft_bytes = f32_bytes(&finetune);
        assert!(
            check_low_rank_delta(
                &ft_bytes,
                FloatDtype::F32,
                &base_bytes,
                FloatDtype::F32,
                "model.layers.0.mlp.down_proj.weight",
                &[rows, cols],
                0.60,
                "ft.safetensors",
            )
            .is_none(),
            "clean full-rank Gaussian fine-tune delta should not trigger QK-DIFF-004"
        );

        // 2. Pure rank-1 surgical delta `u1 * v1^T` -> QK-DIFF-004 (Rank-1).
        let u1: Vec<f32> = (0..rows).map(|_| rng.normal(0.5)).collect();
        let v1: Vec<f32> = (0..cols).map(|_| rng.normal(0.5)).collect();
        let mut rank1 = base.clone();
        for r in 0..rows {
            for c in 0..cols {
                rank1[r * cols + c] += u1[r] * v1[c];
            }
        }
        let r1_bytes = f32_bytes(&rank1);
        let f1 = check_low_rank_delta(
            &r1_bytes,
            FloatDtype::F32,
            &base_bytes,
            FloatDtype::F32,
            "model.layers.1.mlp.down_proj.weight",
            &[rows, cols],
            0.50,
            "r1.safetensors",
        )
        .expect("expected QK-DIFF-004 for rank-1 surgical delta");
        assert_eq!(f1.rule_id, "QK-DIFF-004");
        assert!(f1.title.contains("Rank-1"));

        // 3. Equal-energy rank-2 surgical delta `u1*v1^T + u2*v2^T` (orthogonal factors -> rank1_energy ≈ 0.50,
        //    top2_energy ≈ 1.00) -> QK-DIFF-004 (Rank-2)!
        let mut rank2 = base.clone();
        for r in 0..rows {
            for c in 0..cols {
                let d1 = if r < rows / 2 && c < cols / 2 {
                    0.4
                } else {
                    0.0
                };
                let d2 = if r >= rows / 2 && c >= cols / 2 {
                    0.4
                } else {
                    0.0
                };
                rank2[r * cols + c] += d1 + d2;
            }
        }
        let r2_bytes = f32_bytes(&rank2);
        let f2 = check_low_rank_delta(
            &r2_bytes,
            FloatDtype::F32,
            &base_bytes,
            FloatDtype::F32,
            "model.layers.2.mlp.down_proj.weight",
            &[rows, cols],
            0.50,
            "r2.safetensors",
        )
        .expect("expected QK-DIFF-004 for rank-2 surgical delta");
        assert_eq!(f2.rule_id, "QK-DIFF-004");
        assert!(f2.title.contains("Rank-2"));
    }
}
