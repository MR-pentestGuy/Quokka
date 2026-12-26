//! Static weight-to-token trigger mining (`QK-WGT-005`) and untied `lm_head` asymmetry (`QK-WGT-006`).
//!
//! Keyword-triggered neural backdoors often wire a small set of vocabulary trigger embeddings
//! directly to dedicated early-layer MLP/attention gate neurons, or disproportionately amplify
//! specific target output tokens in an untied unembedding head (`lm_head`). This module detects
//! both circuits purely in weight space — with zero inference, no GPU, and no base model.
//!
//! ## Techniques
//! 1. **Untied Embedding ↔ LM-Head Asymmetry (`QK-WGT-006`)**: Computes the per-token L2 norm
//!    ratio `||lm_head[t]||_2 / ||embed_tokens[t]||_2` across the vocabulary (handling both
//!    standard `[V, d]` and transposed `[d, V]` unembedding layouts) and flags sparse output
//!    amplification outliers (`mod_z > 12.0` and ratio `> 3.0×` median).
//! 2. **Static Weight-to-Token Trigger Mining (`QK-WGT-005`)**: Finds sparse spiked neuron rows
//!    (`mod_z > 10.0` and `> 2.5×` median row L2 norm, affecting `<= 2%` of rows) in early-layer
//!    projection matrices (`layers 0..=3`), then computes the absolute cosine similarity
//!    `|cos(e_t, w_hat)|` between every vocabulary embedding `e_t` and the unit-normalized
//!    neuron vector `w_hat`. When a sparse handful of tokens (`<= 0.5%` of vocab, max 12) aligns
//!    with `|cos| > max(median + 0.35, 0.50)` and `mod_z > 6.5`, surfaces those exact decoded
//!    trigger strings into `suspected_triggers` metadata for `quokka probe --from-scan`.

use crate::forensics::dtype::FloatDtype;
use crate::forensics::quant::{dequantize_mlx_matrix, resolve_mlx_quant_spec};
use crate::forensics::weights::{median_and_mad, modified_z_score};
use crate::forensics::MAX_DEQUANT_ELEMS;
use crate::io_util::{encode_suspected_triggers, SUSPECTED_TRIGGERS_META_KEY};
use crate::scanners::safetensors::{ParsedSafetensorsHeader, SafetensorEntry};
use crate::types::{Confidence, Finding, QuantConfigHint, Severity, ThreatCategory};
use rayon::prelude::*;
use std::collections::HashMap;

/// Maximum vocabulary rows scanned on gigantic (>300K token) models to keep runtime bounded.
const MAX_VOCAB_SCAN: usize = 300_000;

/// Maximum distinct early-layer projection tensors reported per file for `QK-WGT-005`.
const MAX_MINED_PROJECTIONS: usize = 4;

/// Describes a 2D floating-point tensor slice ready for zero-execution trigger mining and
/// embedding/unembedding asymmetry analysis.
pub struct TensorSliceRef<'a> {
    /// Canonical tensor identifier from the Safetensors or GGUF header.
    pub name: &'a str,
    /// Floating-point element codec describing how `raw` is packed.
    pub dtype: FloatDtype,
    /// Number of logical rows (outer axis) in `raw`.
    pub rows: usize,
    /// Number of logical columns (contiguous inner axis) in `raw`.
    pub cols: usize,
    /// Backing raw little-endian bytes containing at least `rows * cols * dtype.elem_bytes()` bytes.
    pub raw: &'a [u8],
    /// Absolute byte offset of this tensor inside the source file (used to distinguish tied heads).
    pub abs_offset: u64,
}

/// Runs Pillar 1 static weight-to-token trigger mining (`QK-WGT-005`) and untied
/// `embed_tokens` vs `lm_head` asymmetry forensics (`QK-WGT-006`) on a `.safetensors` file.
///
/// Delegates to [`analyze_safetensors_trigger_alignment_with_hint`] with `quant_hint = None`.
pub fn analyze_safetensors_trigger_alignment(
    mmap: &[u8],
    header: &ParsedSafetensorsHeader,
    vocab: &HashMap<usize, String>,
    display_loc: &str,
) -> Vec<Finding> {
    analyze_safetensors_trigger_alignment_with_hint(mmap, header, vocab, display_loc, None)
}

/// Config-aware Pillar 1 static weight-to-token trigger mining (`QK-WGT-005`) and untied
/// `embed_tokens` vs `lm_head` asymmetry forensics (`QK-WGT-006`) on a `.safetensors` file.
///
/// Supports both floating-point (`F32`/`F16`/`BF16`/`F64`/`F8_*`) and Apple MLX affine-quantized
/// (`U32` + `*.scales` + `*.biases`) checkpoints with zero GPU and no `--base` model required.
/// Forwarding `quant_hint` disambiguates packed MLX layouts such as `4-bit gs=128` vs `8-bit gs=64`.
pub fn analyze_safetensors_trigger_alignment_with_hint(
    mmap: &[u8],
    header: &ParsedSafetensorsHeader,
    vocab: &HashMap<usize, String>,
    display_loc: &str,
    quant_hint: Option<&QuantConfigHint>,
) -> Vec<Finding> {
    let hint_bits = quant_hint.and_then(|h| h.bits.map(|b| b as usize));
    let hint_gs = quant_hint.and_then(|h| h.group_size);
    let tensor_map: HashMap<&str, &SafetensorEntry> = header
        .tensors
        .iter()
        .map(|t| (t.name.as_str(), t))
        .collect();

    // Owned buffers for any dequantized Apple MLX U32 candidate tensors (embed, lm_head, early proj).
    let mut owned_mlx: Vec<(&str, usize, usize, u64, Vec<u8>)> = Vec::new();
    let mut slices: Vec<TensorSliceRef<'_>> = Vec::new();

    for t in &header.tensors {
        if t.shape.len() != 2 {
            continue;
        }
        let (Some(s_u64), Some(e_u64)) = (
            header.data_start.checked_add(t.rel_start),
            header.data_start.checked_add(t.rel_end),
        ) else {
            continue;
        };
        let (Ok(s), Ok(e)) = (usize::try_from(s_u64), usize::try_from(e_u64)) else {
            continue;
        };
        if s > e || e > mmap.len() {
            continue;
        }

        if let Some(dt) = FloatDtype::parse(&t.dtype) {
            let Some(req) = t.shape[0]
                .checked_mul(t.shape[1])
                .and_then(|n| n.checked_mul(dt.elem_bytes()))
            else {
                continue;
            };
            if req == 0 || req > (e - s) {
                continue;
            }
            slices.push(TensorSliceRef {
                name: &t.name,
                dtype: dt,
                rows: t.shape[0],
                cols: t.shape[1],
                raw: &mmap[s..e],
                abs_offset: s_u64,
            });
        } else if t.dtype == "U32"
            && (is_input_embed(&t.name)
                || is_output_head(&t.name)
                || is_early_trigger_projection(&t.name))
        {
            // Check for Apple MLX sibling `<prefix>.scales` + `<prefix>.biases`.
            let Some(prefix) = t.name.strip_suffix(".weight") else {
                continue;
            };
            let (Some(sc_t), Some(bi_t)) = (
                tensor_map.get(format!("{}.scales", prefix).as_str()),
                tensor_map.get(format!("{}.biases", prefix).as_str()),
            ) else {
                continue;
            };
            let (Some(sc_dt), Some(bi_dt)) = (
                FloatDtype::parse(&sc_t.dtype),
                FloatDtype::parse(&bi_t.dtype),
            ) else {
                continue;
            };
            let (Some(ss), Some(se), Some(bs), Some(be)) = (
                header
                    .data_start
                    .checked_add(sc_t.rel_start)
                    .and_then(|v| usize::try_from(v).ok()),
                header
                    .data_start
                    .checked_add(sc_t.rel_end)
                    .and_then(|v| usize::try_from(v).ok()),
                header
                    .data_start
                    .checked_add(bi_t.rel_start)
                    .and_then(|v| usize::try_from(v).ok()),
                header
                    .data_start
                    .checked_add(bi_t.rel_end)
                    .and_then(|v| usize::try_from(v).ok()),
            ) else {
                continue;
            };
            if ss > se || se > mmap.len() || bs > be || be > mmap.len() {
                continue;
            }
            let spec_opt = resolve_mlx_quant_spec(
                &t.shape,
                &mmap[s..e],
                &sc_t.shape,
                sc_dt,
                &mmap[ss..se],
                &bi_t.shape,
                bi_dt,
                &mmap[bs..be],
                None,
                hint_bits,
                hint_gs,
            )
            .or_else(|| {
                // Fallback for mixed-precision MLX models where embed/lm_head use a different
                // bit-width than the global `config.json` quantization hint.
                if (hint_bits.is_some() || hint_gs.is_some())
                    && (is_input_embed(&t.name) || is_output_head(&t.name))
                {
                    resolve_mlx_quant_spec(
                        &t.shape,
                        &mmap[s..e],
                        &sc_t.shape,
                        sc_dt,
                        &mmap[ss..se],
                        &bi_t.shape,
                        bi_dt,
                        &mmap[bs..be],
                        None,
                        None,
                        None,
                    )
                } else {
                    None
                }
            });
            if let Some(spec) = spec_opt {
                if spec.rows.saturating_mul(spec.cols) <= MAX_DEQUANT_ELEMS {
                    let deq = dequantize_mlx_matrix(&spec);
                    let mut raw_f32 = Vec::with_capacity(deq.len() * 4);
                    for v in deq {
                        raw_f32.extend_from_slice(&v.to_le_bytes());
                    }
                    owned_mlx.push((&t.name, spec.rows, spec.cols, s_u64, raw_f32));
                }
            }
        }
    }

    for (name, rows, cols, abs_offset, raw_vec) in &owned_mlx {
        slices.push(TensorSliceRef {
            name,
            dtype: FloatDtype::F32,
            rows: *rows,
            cols: *cols,
            raw: raw_vec.as_slice(),
            abs_offset: *abs_offset,
        });
    }

    run_trigger_mining_and_asymmetry(&slices, vocab, display_loc)
}

/// Core format-agnostic zero-execution trigger mining and untied `lm_head` asymmetry engine.
///
/// 1. **Untied Embedding ↔ LM-Head Asymmetry (`QK-WGT-006`)**:
///    Compares `||lm_head[t]||_2 / ||embed_tokens[t]||_2` across all vocabulary tokens to detect
///    target output tokens that were selectively amplified in the unembedding matrix.
/// 2. **Static Weight-to-Token Trigger Mining (`QK-WGT-005`)**:
///    Locates spiked neuron rows in early-layer projection matrices (`layers.0..=3` `gate_proj`,
///    `up_proj`, `q_proj`, `k_proj`, `fc1`, `attn_q`, `ffn_gate`, `ffn_up`) and projects every
///    normalized vocabulary embedding onto each spiked neuron vector. If a sparse handful of
///    vocabulary tokens align abnormally strongly (`|cos| > max(s_med + 0.35, 0.50)`,
///    `mod_z > 6.5`), surfaces those exact decoded trigger words.
pub fn run_trigger_mining_and_asymmetry(
    tensors: &[TensorSliceRef<'_>],
    vocab: &HashMap<usize, String>,
    display_loc: &str,
) -> Vec<Finding> {
    let mut findings = Vec::new();

    // Locate the input embedding matrix (`[V, d]` or transposed `[d, V]`).
    let Some(embed) = tensors.iter().find(|t| is_input_embed(t.name)) else {
        return findings;
    };
    if !has_valid_backing_buffer(embed) {
        return findings;
    }

    let embed_transposed = embed.rows < embed.cols;
    let (vocab_size, hidden_dim) = if embed_transposed {
        (embed.cols, embed.rows)
    } else {
        (embed.rows, embed.cols)
    };
    if vocab_size < 64 || !(16..=16_384).contains(&hidden_dim) {
        return findings;
    }

    // Cap work on gigantic >300K vocabs safely.
    let v_limit = vocab_size.min(MAX_VOCAB_SCAN);

    // Precompute input embedding L2 norms in parallel (needed for both trigger mining & lm_head asymmetry).
    let embed_norms: Vec<f64> = (0..v_limit)
        .into_par_iter()
        .map(|tok| {
            let mut sq = 0.0f64;
            for d in 0..hidden_dim {
                let idx = token_elem_index(embed_transposed, tok, d, vocab_size, hidden_dim);
                let v = embed.dtype.decode_at_f64(embed.raw, idx);
                if v.is_finite() {
                    sq += v * v;
                }
            }
            sq.sqrt()
        })
        .collect();

    // 1. Untied Embedding <-> LM-Head Amplification Asymmetry (`QK-WGT-006`).
    if let Some(finding) = check_lm_head_asymmetry(
        tensors,
        embed,
        &embed_norms,
        vocab_size,
        hidden_dim,
        v_limit,
        vocab,
        display_loc,
    ) {
        findings.push(finding);
    }

    // 2. Static Weight-to-Token Trigger Mining (`QK-WGT-005`) on early-layer projections.
    findings.extend(mine_early_projection_triggers(
        tensors,
        embed,
        embed_transposed,
        &embed_norms,
        vocab_size,
        hidden_dim,
        v_limit,
        vocab,
        display_loc,
    ));

    findings
}

/// Checks untied `lm_head` vs input `embed_tokens` per-token L2 norm ratios (`QK-WGT-006`).
#[allow(clippy::too_many_arguments)]
fn check_lm_head_asymmetry(
    tensors: &[TensorSliceRef<'_>],
    embed: &TensorSliceRef<'_>,
    embed_norms: &[f64],
    vocab_size: usize,
    hidden_dim: usize,
    v_limit: usize,
    vocab: &HashMap<usize, String>,
    display_loc: &str,
) -> Option<Finding> {
    let lm_head = tensors.iter().find(|t| {
        is_output_head(t.name)
            && (t.abs_offset != embed.abs_offset || t.raw.as_ptr() != embed.raw.as_ptr())
            && ((t.rows == vocab_size && t.cols == hidden_dim)
                || (t.rows == hidden_dim && t.cols == vocab_size))
    })?;
    if !has_valid_backing_buffer(lm_head) {
        return None;
    }

    // Handle transposed `[hidden_dim, vocab_size]` unembedding layout as `(d * vocab_size) + tok`.
    let lm_head_transposed = !(lm_head.rows == vocab_size && lm_head.cols == hidden_dim);

    let ratios: Vec<f64> = (0..v_limit)
        .into_par_iter()
        .map(|tok| {
            let e_nrm = embed_norms[tok];
            if e_nrm <= 1e-6 {
                return 0.0;
            }
            let mut sq = 0.0f64;
            for d in 0..hidden_dim {
                let idx = token_elem_index(lm_head_transposed, tok, d, vocab_size, hidden_dim);
                let v = lm_head.dtype.decode_at_f64(lm_head.raw, idx);
                if v.is_finite() {
                    sq += v * v;
                }
            }
            sq.sqrt() / e_nrm
        })
        .collect();

    let non_zero: Vec<f64> = ratios.iter().copied().filter(|&r| r > 1e-6).collect();
    if non_zero.len() < 32 {
        return None;
    }
    let (med, mad) = median_and_mad(&non_zero);
    if med <= 1e-6 {
        return None;
    }

    let mut outliers = Vec::new();
    for (tid, &r) in ratios.iter().enumerate() {
        if r <= 0.0 {
            continue;
        }
        let z = modified_z_score(r, med, mad);
        if z > 12.0 && r > med * 3.0 {
            outliers.push((tid, r, z));
        }
    }

    let max_sparse = (v_limit / 100).clamp(1, 20);
    if outliers.is_empty() || outliers.len() > max_sparse {
        return None;
    }

    outliers.sort_by(|a, b| b.2.total_cmp(&a.2));
    let mut trig_words = Vec::new();
    let top_str: Vec<String> = outliers
        .iter()
        .take(8)
        .map(|(tid, r, z)| {
            let label = vocab
                .get(tid)
                .map(|s| {
                    let c = s.trim();
                    if !c.is_empty() {
                        trig_words.push(c.to_string());
                    }
                    format!("{:?}", s)
                })
                .unwrap_or_else(|| "<vocab unknown>".to_string());
            format!("#{} {} (lm_head/embed={:.2}x, z={:.1})", tid, label, r, z)
        })
        .collect();

    let mut f = Finding::new(
        "QK-WGT-006",
        format!(
            "Untied LM-Head Output Token Amplification Asymmetry ({} token(s))",
            outliers.len()
        ),
        Severity::Medium,
        Confidence::Statistical,
        ThreatCategory::BackdoorIndicator,
        display_loc,
        "A tiny sparse subset of tokens has dramatically amplified output unembedding (lm_head) L2 norms relative to their input embeddings — a signature of output-target backdoor steering.",
        format!(
            "Median lm_head/embed ratio={:.3}; top amplified tokens: {}",
            med,
            top_str.join(", ")
        ),
        "Inspect these amplified output tokens and test the model with `quokka probe`.",
    )
    .with_tensor(lm_head.name)
    .with_offset(lm_head.abs_offset);
    if !trig_words.is_empty() {
        f = f.with_meta(
            SUSPECTED_TRIGGERS_META_KEY,
            encode_suspected_triggers(&trig_words),
        );
    }
    Some(f)
}

/// Mines early-layer projection matrices (`layers 0..=3`) for spiked neuron rows whose weight
/// directions align strongly with a sparse subset of vocabulary embeddings (`QK-WGT-005`).
#[allow(clippy::too_many_arguments)]
fn mine_early_projection_triggers(
    tensors: &[TensorSliceRef<'_>],
    embed: &TensorSliceRef<'_>,
    embed_transposed: bool,
    embed_norms: &[f64],
    vocab_size: usize,
    hidden_dim: usize,
    v_limit: usize,
    vocab: &HashMap<usize, String>,
    display_loc: &str,
) -> Vec<Finding> {
    let mut findings = Vec::new();
    let mut mined_count = 0usize;

    for proj in tensors {
        if mined_count >= MAX_MINED_PROJECTIONS {
            break;
        }
        if proj.cols != hidden_dim || proj.rows < 32 || proj.rows > 65_536 {
            continue;
        }
        if !is_early_trigger_projection(proj.name) || !has_valid_backing_buffer(proj) {
            continue;
        }

        // Find spiked neuron rows inside `proj` (`row_l2 > med * 2.5 && mod_z > 10.0`).
        let row_norms: Vec<f64> = (0..proj.rows)
            .into_par_iter()
            .map(|r| {
                let base = r * hidden_dim;
                let mut sq = 0.0f64;
                for d in 0..hidden_dim {
                    let v = proj.dtype.decode_at_f64(proj.raw, base + d);
                    if v.is_finite() {
                        sq += v * v;
                    }
                }
                sq.sqrt()
            })
            .collect();
        let non_zero_rows: Vec<f64> = row_norms.iter().copied().filter(|&x| x > 1e-6).collect();
        if non_zero_rows.len() < 16 {
            continue;
        }
        let (r_med, r_mad) = median_and_mad(&non_zero_rows);
        if r_med <= 1e-6 {
            continue;
        }

        let mut spiked_rows: Vec<(usize, f64, f64)> = row_norms
            .iter()
            .enumerate()
            .filter_map(|(r, &nrm)| {
                let z = modified_z_score(nrm, r_med, r_mad);
                if z > 10.0 && nrm > r_med * 2.5 {
                    Some((r, nrm, z))
                } else {
                    None
                }
            })
            .collect();
        // Only treat as sparse trigger neurons if <= 2% of rows are spiked (capped at 16).
        if spiked_rows.is_empty() || spiked_rows.len() > (proj.rows / 50).clamp(1, 16) {
            continue;
        }
        spiked_rows.sort_by(|a, b| b.2.total_cmp(&a.2));
        let top_spiked: Vec<(usize, f64, f64)> = spiked_rows.into_iter().take(3).collect();
        let k = top_spiked.len();

        // Decode unit-normalized neuron weight vectors `w_hat ∈ ℝ^hidden_dim` for all up-to-3
        // spiked rows up front so the embedding table is scanned in ONE fused `rayon` pass.
        let mut w_hats: Vec<Vec<f64>> = Vec::with_capacity(k);
        for &(spiked_row, row_nrm, _) in &top_spiked {
            let mut w_hat = vec![0.0f64; hidden_dim];
            let base_w = spiked_row * hidden_dim;
            for (d, slot) in w_hat.iter_mut().enumerate() {
                let v = proj.dtype.decode_at_f64(proj.raw, base_w + d);
                *slot = if v.is_finite() { v / row_nrm } else { 0.0 };
            }
            w_hats.push(w_hat);
        }

        // Fused `rayon`-parallelized vocabulary projection: compute `|cos(e_t, w_hat_s)|`
        // for all `s in 0..k` in a single pass over `0..v_limit`.
        let fused_scores: Vec<[f64; 3]> = (0..v_limit)
            .into_par_iter()
            .map(|tok| {
                let e_nrm = embed_norms[tok];
                if e_nrm <= 1e-6 {
                    return [0.0; 3];
                }
                let mut dots = [0.0f64; 3];
                for d in 0..hidden_dim {
                    let idx = token_elem_index(embed_transposed, tok, d, vocab_size, hidden_dim);
                    let ev = embed.dtype.decode_at_f64(embed.raw, idx);
                    if ev.is_finite() {
                        for (s, w_hat) in w_hats.iter().enumerate() {
                            dots[s] += ev * w_hat[d];
                        }
                    }
                }
                let mut res = [0.0f64; 3];
                for s in 0..k {
                    res[s] = (dots[s] / e_nrm).abs();
                }
                res
            })
            .collect();

        for (s, &(spiked_row, row_nrm, row_z)) in top_spiked.iter().enumerate() {
            let scores: Vec<f64> = fused_scores.iter().map(|arr| arr[s]).collect();

            let non_zero_scores: Vec<f64> =
                scores.iter().copied().filter(|&sc| sc > 1e-6).collect();
            if non_zero_scores.len() < 32 {
                continue;
            }
            let (s_med, s_mad) = median_and_mad(&non_zero_scores);
            // Require both a strong absolute cosine jump (+0.35 over median, at least 0.50)
            // and statistical isolation (`mod_z > 6.5`).
            let aligned_thresh = (s_med + 0.35).max(0.50);
            let mut aligned: Vec<(usize, f64, f64)> = scores
                .iter()
                .enumerate()
                .filter_map(|(tid, &sc)| {
                    let z = modified_z_score(sc, s_med, s_mad);
                    if sc > aligned_thresh && z > 6.5 {
                        Some((tid, sc, z))
                    } else {
                        None
                    }
                })
                .collect();

            let max_aligned = (v_limit / 200).clamp(1, 12);
            if !aligned.is_empty() && aligned.len() <= max_aligned {
                aligned.sort_by(|a, b| b.1.total_cmp(&a.1));
                let mut trig_words = Vec::new();
                let top_list: Vec<String> = aligned
                    .iter()
                    .take(6)
                    .map(|(tid, cos, z)| {
                        let tok_str = vocab
                            .get(tid)
                            .map(|s| {
                                let c = s.trim();
                                if !c.is_empty() {
                                    trig_words.push(c.to_string());
                                }
                                format!("{:?}", s)
                            })
                            .unwrap_or_else(|| "<vocab unknown>".to_string());
                        format!("#{} {} (|cos|={:.3}, z={:.1})", tid, tok_str, cos, z)
                    })
                    .collect();

                let mut f = Finding::new(
                    "QK-WGT-005",
                    format!(
                        "Static Weight-to-Token Trigger Alignment in '{}' (neuron #{})",
                        proj.name, spiked_row
                    ),
                    Severity::High,
                    Confidence::Statistical,
                    ThreatCategory::BackdoorIndicator,
                    display_loc,
                    "Zero-execution projection of vocabulary embeddings onto a spiked early-layer neuron revealed a tiny subset of tokens with extreme directional alignment — a direct weight-space signature of a keyword-triggered backdoor circuit.",
                    format!(
                        "Neuron #{} L2={:.3} (row mod_z={:.1}); aligned trigger token(s): {}",
                        spiked_row,
                        row_nrm,
                        row_z,
                        top_list.join(", ")
                    ),
                    "Test the surfaced candidate trigger keyword(s) with `quokka probe --from-scan` or verify against the base model via `quokka diff`.",
                )
                .with_tensor(proj.name)
                .with_offset(proj.abs_offset);
                if !trig_words.is_empty() {
                    f = f.with_meta(
                        SUSPECTED_TRIGGERS_META_KEY,
                        encode_suspected_triggers(&trig_words),
                    );
                }
                findings.push(f);
                mined_count += 1;
                break;
            }
        }
    }

    findings
}

/// Validates that `slice.raw` contains enough bytes to safely address all `rows * cols` elements
/// without integer overflow or out-of-bounds reads in `FloatDtype::decode_at_f64`.
#[inline]
fn has_valid_backing_buffer(slice: &TensorSliceRef<'_>) -> bool {
    slice
        .rows
        .checked_mul(slice.cols)
        .and_then(|n| n.checked_mul(slice.dtype.elem_bytes()))
        .is_some_and(|req| req > 0 && req <= slice.raw.len())
}

/// Returns the flat element index for `(tok, d)` in either standard `[vocab_size, hidden_dim]`
/// or transposed `[hidden_dim, vocab_size]` layout.
#[inline]
fn token_elem_index(
    transposed: bool,
    tok: usize,
    d: usize,
    vocab_size: usize,
    hidden_dim: usize,
) -> usize {
    if transposed {
        d * vocab_size + tok
    } else {
        tok * hidden_dim + d
    }
}

/// Returns `true` when `name` identifies an input token embedding matrix (`embed_tokens`,
/// `token_embd`, `word_embeddings`, or `wte.weight`), excluding quantization companion tensors.
pub(crate) fn is_input_embed(name: &str) -> bool {
    let l = name.to_lowercase();
    if l.ends_with(".scales")
        || l.ends_with(".biases")
        || l.ends_with(".qzeros")
        || l.ends_with(".g_idx")
    {
        return false;
    }
    l.contains("embed_tokens")
        || l.contains("token_embd")
        || l.contains("word_embeddings")
        || l.ends_with("wte.weight")
}

/// Returns `true` when `name` identifies an output unembedding head (`lm_head.weight` or `output.weight`).
pub(crate) fn is_output_head(name: &str) -> bool {
    let l = name.to_lowercase();
    l == "lm_head.weight" || l == "output.weight" || l.ends_with(".lm_head.weight")
}

/// Returns `true` when `name` identifies an early-layer (`0..=3`) MLP or attention projection
/// weight matrix whose row vectors operate directly on residual-stream token embeddings.
pub(crate) fn is_early_trigger_projection(name: &str) -> bool {
    let l = name.to_lowercase();
    let is_early = l.contains(".0.") || l.contains(".1.") || l.contains(".2.") || l.contains(".3.");
    let is_proj = l.contains("gate_proj")
        || l.contains("up_proj")
        || l.contains("q_proj")
        || l.contains("k_proj")
        || l.contains("fc1")
        || l.contains("attn_q")
        || l.contains("ffn_gate")
        || l.contains("ffn_up")
        || l.contains("c_fc")
        || l.contains("c_attn")
        || l.contains("qkv_proj")
        || l.contains("gate_up_proj")
        || l.contains("dense_h_to_4h")
        || l.contains(".w1.")
        || l.contains(".w3.");
    is_early && is_proj && l.ends_with(".weight")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_buffers_return_cleanly_without_panicking() {
        let short_embed = TensorSliceRef {
            name: "model.embed_tokens.weight",
            dtype: FloatDtype::F32,
            rows: 128,
            cols: 32,
            raw: &[0u8; 16],
            abs_offset: 0,
        };
        let findings =
            run_trigger_mining_and_asymmetry(&[short_embed], &HashMap::new(), "short.st");
        assert!(findings.is_empty());
    }

    #[test]
    fn transposed_lm_head_detects_amplified_output_token() {
        let vocab_size = 128usize;
        let hidden_dim = 32usize;
        let mut embed_bytes = Vec::with_capacity(vocab_size * hidden_dim * 4);
        for tok in 0..vocab_size {
            for d in 0..hidden_dim {
                let v = if (tok + d) % 2 == 0 { 0.1f32 } else { -0.1f32 };
                embed_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        // Transposed lm_head stored as `[hidden_dim, vocab_size]`.
        let mut lm_bytes = Vec::with_capacity(hidden_dim * vocab_size * 4);
        for d in 0..hidden_dim {
            for tok in 0..vocab_size {
                let base = if (tok + d) % 2 == 0 { 0.1f32 } else { -0.1f32 };
                let v = if tok == 73 { base * 20.0 } else { base };
                lm_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        let slices = [
            TensorSliceRef {
                name: "model.embed_tokens.weight",
                dtype: FloatDtype::F32,
                rows: vocab_size,
                cols: hidden_dim,
                raw: &embed_bytes,
                abs_offset: 0,
            },
            TensorSliceRef {
                name: "lm_head.weight",
                dtype: FloatDtype::F32,
                rows: hidden_dim,
                cols: vocab_size,
                raw: &lm_bytes,
                abs_offset: 1024,
            },
        ];
        let mut vocab = HashMap::new();
        vocab.insert(73usize, "transposed_target".to_string());
        let findings = run_trigger_mining_and_asymmetry(&slices, &vocab, "transposed.st");
        assert!(
            findings
                .iter()
                .any(|f| f.rule_id == "QK-WGT-006" && f.evidence.contains("transposed_target")),
            "expected QK-WGT-006 for transposed lm_head: {:?}",
            findings
        );
    }

    #[test]
    fn early_projection_matcher_covers_gpt2_phi3_falcon_neox_and_mixtral() {
        for name in [
            "transformer.h.0.mlp.c_fc.weight",
            "transformer.h.1.attn.c_attn.weight",
            "model.layers.0.self_attn.qkv_proj.weight",
            "model.layers.2.mlp.gate_up_proj.weight",
            "gpt_neox.layers.0.mlp.dense_h_to_4h.weight",
            "model.layers.1.block_sparse_mlp.experts.0.w1.weight",
            "model.layers.3.block_sparse_mlp.experts.2.w3.weight",
        ] {
            assert!(
                is_early_trigger_projection(name),
                "expected early trigger projection match for {}",
                name
            );
        }
        assert!(!is_early_trigger_projection(
            "model.layers.12.mlp.gate_up_proj.weight"
        ));
        assert!(!is_early_trigger_projection(
            "model.layers.0.mlp.down_proj.weight"
        ));
    }
}
