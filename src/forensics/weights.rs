//! Streaming tensor statistical forensics, peer-layer outlier detection, and embedding auditing.
//!
//! This module implements base-model-free weight-space anomaly detection designed to surface
//! surgical knowledge edits (ROME, MEMIT, BadEdit), sparse keyword-triggered MLP backdoor
//! neurons, and poisoned trigger-token embeddings without running inference.
//!
//! ## Mathematical Basis
//! - **Central Moments (Two-Pass)**: Pass 1 estimates the sample mean `mu` and scaled full-tensor
//!   L2 norm; Pass 2 accumulates the central second (`m2 = E[(x - mu)^2]`) and fourth
//!   (`m4 = E[(x - mu)^4]`) moments simultaneously. Computing `m2` centrally eliminates
//!   catastrophic cancellation in `E[x^2] - E[x]^2` on shifted tensors (e.g., RMSNorm weights
//!   clustered near `1.0`). Fisher excess kurtosis `m4 / m2^2 - 3` equals `0` for a Gaussian
//!   and spikes sharply under localized rank-1 weight edits.
//! - **Modified Z-Score (Iglewicz & Hoaglin)**:
//!   `M_i = 0.6745 * |x_i - median(X)| / MAD(X)`, where `0.6745 ≈ Φ⁻¹(0.75)` scales the
//!   Median Absolute Deviation to match standard deviation for normally distributed peers
//!   while remaining immune to up to 50% outlier contamination.
//!
//! ## Anti-False-Positive Design
//! - Peer-layer comparison requires at least 6 sibling layers per architectural group.
//! - Transformer first and last layers naturally exhibit distinct norms and kurtoses, so
//!   boundary layers require roughly 2× stricter modified Z-score thresholds.
//! - Vocabulary embedding outlier checks (`QK-WGT-002`, `QK-WGT-004`) cap flagged tokens at
//!   `<= 1%` of vocabulary (max 20) so naturally heavy-tailed embeddings never trigger alerts.

use crate::forensics::dtype::FloatDtype;
use crate::forensics::stego::scan_tensor_steganography;
use crate::io_util::{encode_suspected_triggers, SUSPECTED_TRIGGERS_META_KEY};
use crate::types::{Confidence, Finding, Severity, TensorStats, ThreatCategory};
use rayon::prelude::*;
use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

/// Gaussian consistency constant `Φ⁻¹(0.75) ≈ 0.67448975` aligning MAD with standard deviation.
const MAD_GAUSSIAN_CONSISTENCY: f64 = 0.6745;

/// Minimum peer layers required to establish a statistically robust median/MAD baseline.
const MIN_PEER_LAYERS: usize = 6;

/// Streaming two-pass statistical and steganographic analyzer for a single tensor slice.
///
/// Runs [`scan_tensor_steganography`] on `raw`, then performs bounded strided sampling on
/// multi-hundred-MB tensors (keeping at least 262,144 samples per tensor) so 70B+ checkpoints
/// scan rapidly on laptops while preserving unbiased moment estimates.
///
/// Returns `(Some(TensorStats), findings)` for floating-point tensors with at least two finite
/// samples, or `(None, stego_findings)` for non-float/empty tensors.
pub fn analyze_tensor_slice(
    raw: &[u8],
    name: &str,
    dtype_str: &str,
    shape: &[usize],
    abs_offset: u64,
    display_loc: &str,
    max_sample_bytes: usize,
) -> (Option<TensorStats>, Vec<Finding>) {
    let stego = scan_tensor_steganography(
        raw,
        dtype_str,
        name,
        display_loc,
        abs_offset,
        max_sample_bytes,
    );
    let mut findings = stego.findings;

    let Some(dtype) = FloatDtype::parse(dtype_str) else {
        return (None, findings);
    };

    let elem_bytes = dtype.elem_bytes();
    let total_elems = raw.len() / elem_bytes;
    if total_elems == 0 {
        return (None, findings);
    }

    // Strided sampling when a tensor exceeds ~4M elements (~16 MiB FP32) keeps runtime bounded
    // while remaining unbiased across rows and columns.
    let max_stat_elems = (max_sample_bytes / elem_bytes).max(262_144);
    let step = (total_elems / max_stat_elems).max(1);

    // Pass 1: count non-finite/zero weights, estimate mean, max_abs, and full-tensor L2 norm.
    let mut n = 0usize;
    let mut nan_count = 0usize;
    let mut inf_count = 0usize;
    let mut zero_count = 0usize;
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut max_abs = 0.0f64;

    let mut i = 0;
    while i < total_elems {
        let vf = dtype.decode_at_f64(raw, i);
        if vf.is_nan() {
            nan_count += 1;
        } else if vf.is_infinite() {
            inf_count += 1;
        } else {
            if vf == 0.0 {
                zero_count += 1;
            }
            sum += vf;
            sum_sq += vf * vf;
            let a = vf.abs();
            if a > max_abs {
                max_abs = a;
            }
            n += 1;
        }
        i += step;
    }

    if nan_count > 0 || inf_count > 0 {
        findings.push(
            Finding::new(
                "QK-WGT-003",
                format!("Non-Finite Weights (NaN/Inf) in Tensor '{}'", name),
                Severity::Low,
                Confidence::Deterministic,
                ThreatCategory::IntegrityViolation,
                display_loc,
                "Tensor contains NaN or Infinity floating-point values, indicating corrupted weights or adversarial weight tampering.",
                format!(
                    "Tensor '{}': nan_count={}, inf_count={} (sampled {} elems)",
                    name,
                    nan_count,
                    inf_count,
                    n + nan_count + inf_count
                ),
                "Verify checkpoint integrity and re-download from a trusted source.",
            )
            .with_tensor(name)
            .with_offset(abs_offset),
        );
    }

    if n < 2 {
        return (None, findings);
    }

    let nf = n as f64;
    let mean = sum / nf;
    // Scale sampled sum of squares back up to estimate the full-tensor Frobenius / L2 norm.
    let l2_norm = (sum_sq * (step as f64)).sqrt();

    // Pass 2: compute central variance `m2 = E[(x - mu)^2]` and fourth central moment
    // `m4 = E[(x - mu)^4]` together around `mean`. Evaluating `m2` centrally avoids
    // catastrophic cancellation in `E[x^2] - E[x]^2` on shifted weights (e.g. RMSNorm gammas).
    let mut m2_sum = 0.0f64;
    let mut m4_sum = 0.0f64;
    let mut j = 0;
    while j < total_elems {
        let vf = dtype.decode_at_f64(raw, j);
        if vf.is_finite() {
            let d = vf - mean;
            let d2 = d * d;
            m2_sum += d2;
            m4_sum += d2 * d2;
        }
        j += step;
    }

    let var = (m2_sum / nf).max(0.0);
    let std_dev = var.sqrt();
    // Fisher excess kurtosis: `m4 / m2^2 - 3` (0.0 for Gaussian; >> 0 for spiky surgical edits).
    let excess_kurtosis = if std_dev > 1e-12 && var.is_finite() {
        let k = (m4_sum / nf) / (var * var) - 3.0;
        if k.is_finite() {
            k
        } else {
            0.0
        }
    } else {
        0.0
    };

    // Compute row-norm spike ratio (`max_row_l2 / median_row_l2`) for 2D non-embedding matrices
    // to detect localized MLP/attention backdoor trigger neurons even when whole-layer L2 norm is unchanged.
    let row_norm_spike_ratio = if shape.len() == 2 && !is_embedding_tensor_name(name) {
        compute_row_norm_spike_ratio(raw, dtype, shape[0], shape[1])
    } else {
        1.0
    };

    let stats = TensorStats {
        name: name.to_string(),
        dtype: dtype_str.to_string(),
        shape: shape.to_vec(),
        num_elements: total_elems,
        byte_offset: abs_offset,
        byte_len: raw.len() as u64,
        mean,
        std_dev,
        l2_norm,
        max_abs,
        excess_kurtosis,
        nan_count,
        inf_count,
        zero_ratio: (zero_count as f64) / nf,
        lsb_entropy: stego.lsb_entropy,
        row_norm_spike_ratio,
    };

    (Some(stats), findings)
}

/// Computes `max_row_l2 / median_row_l2` for a logical row-major 2D weight matrix `[rows, cols]`.
///
/// Strides across columns once `cols >= 1024` via `col_step = (cols / 512).max(1)` (sampling
/// roughly 512–1,023 columns per row), while inspecting every row up to 16,384 rows so a single
/// spiked backdoor neuron row is never skipped.
fn compute_row_norm_spike_ratio(raw: &[u8], dtype: FloatDtype, rows: usize, cols: usize) -> f64 {
    if rows < 32 || cols < 16 {
        return 1.0;
    }
    let elem_bytes = dtype.elem_bytes();
    let Some(req_bytes) = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(elem_bytes))
    else {
        return 1.0;
    };
    if raw.len() < req_bytes {
        return 1.0;
    }

    let row_step = (rows / 16_384).max(1);
    let col_step = (cols / 512).max(1);
    let mut row_norms = Vec::with_capacity((rows / row_step).min(16_384) + 1);

    let mut r = 0;
    while r < rows {
        let base = r * cols;
        let mut sq = 0.0f64;
        let mut c = 0;
        let mut valid = true;
        while c < cols {
            let vf = dtype.decode_at_f64(raw, base + c);
            if !vf.is_finite() {
                valid = false;
                break;
            }
            sq += vf * vf;
            c += col_step;
        }
        if valid && sq > 1e-12 {
            row_norms.push(sq.sqrt());
        }
        r += row_step;
    }

    if row_norms.len() < 16 {
        return 1.0;
    }
    let (med, _) = median_and_mad(&row_norms);
    if med <= 1e-9 {
        return 1.0;
    }
    let max_norm = row_norms.iter().copied().fold(0.0f64, f64::max);
    max_norm / med
}

/// Cross-layer peer outlier forensics without requiring the upstream base model.
///
/// Groups tensors sharing the same structural role across transformer blocks (e.g.,
/// `model.layers.{L}.mlp.down_proj.weight`) and flags individual layers whose L2 norm or
/// Fisher excess kurtosis (`QK-WGT-001`) or single-neuron row-norm spike ratio (`QK-WGT-004`)
/// sharply deviates from sibling layers. Such localized spikes are characteristic of ROME,
/// MEMIT, BadEdit, or sparse keyword-triggered MLP backdoor circuits.
pub fn analyze_peer_layer_outliers(stats: &[TensorStats], display_loc: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    let mut groups: HashMap<String, Vec<(usize, &TensorStats)>> = HashMap::new();

    for t in stats {
        if t.num_elements < 256 {
            continue;
        }
        if let Some((pattern, layer_idx)) = extract_layer_pattern(&t.name) {
            groups.entry(pattern).or_default().push((layer_idx, t));
        }
    }

    for (pattern, mut peers) in groups {
        // Require >= 6 peer layers to establish a statistically robust median & MAD baseline.
        if peers.len() < MIN_PEER_LAYERS {
            continue;
        }
        peers.sort_by_key(|(idx, _)| *idx);
        let min_layer = peers.first().map(|(i, _)| *i).unwrap_or(0);
        let max_layer = peers.last().map(|(i, _)| *i).unwrap_or(0);

        let norms: Vec<f64> = peers.iter().map(|(_, s)| s.l2_norm).collect();
        let kurtoses: Vec<f64> = peers.iter().map(|(_, s)| s.excess_kurtosis).collect();
        let row_spikes: Vec<f64> = peers.iter().map(|(_, s)| s.row_norm_spike_ratio).collect();

        let (norm_med, norm_mad) = median_and_mad(&norms);
        let (kurt_med, kurt_mad) = median_and_mad(&kurtoses);
        let (row_med, row_mad) = median_and_mad(&row_spikes);

        for (layer_idx, s) in &peers {
            // Transformer first and last layers naturally exhibit elevated/reduced norms and
            // kurtoses in production LLMs; apply stricter thresholds on boundary layers to
            // eliminate false positives.
            let is_boundary = *layer_idx == min_layer || *layer_idx == max_layer;
            let norm_z_thresh = if is_boundary { 18.0 } else { 9.0 };
            let kurt_z_thresh = if is_boundary { 25.0 } else { 14.0 };
            let row_z_thresh = if is_boundary { 18.0 } else { 10.0 };

            let norm_z = modified_z_score(s.l2_norm, norm_med, norm_mad);
            let kurt_z = modified_z_score(s.excess_kurtosis, kurt_med, kurt_mad);
            let row_z = modified_z_score(s.row_norm_spike_ratio, row_med, row_mad);

            let norm_spike = norm_z > norm_z_thresh && s.l2_norm > norm_med * 1.6;
            let kurt_spike = kurt_z > kurt_z_thresh && s.excess_kurtosis > (kurt_med + 25.0);
            let neuron_spike = s.row_norm_spike_ratio > 3.0
                && row_z > row_z_thresh
                && s.row_norm_spike_ratio > row_med * 1.8;

            if norm_spike || kurt_spike {
                let mut reasons = Vec::new();
                if norm_spike {
                    reasons.push(format!(
                        "L2 norm={:.3} vs peer median={:.3} (mod_z={:.1})",
                        s.l2_norm, norm_med, norm_z
                    ));
                }
                if kurt_spike {
                    reasons.push(format!(
                        "excess_kurtosis={:.1} vs peer median={:.1} (mod_z={:.1})",
                        s.excess_kurtosis, kurt_med, kurt_z
                    ));
                }
                findings.push(
                    Finding::new(
                        "QK-WGT-001",
                        format!("Surgical Layer Weight Outlier ('{}')", s.name),
                        Severity::Medium,
                        Confidence::Statistical,
                        ThreatCategory::WeightAnomaly,
                        display_loc,
                        format!(
                            "Layer {} in peer group '{}' deviates sharply from sibling layers. Localized weight spikes are a statistical hallmark of surgical knowledge editing / backdoor injection (e.g., ROME, MEMIT, BadEdit).",
                            layer_idx, pattern
                        ),
                        reasons.join("; "),
                        "Run `quokka diff <model> --base <upstream_base>` to confirm whether this layer was surgically tampered.",
                    )
                    .with_tensor(&s.name)
                    .with_offset(s.byte_offset),
                );
            } else if neuron_spike {
                findings.push(
                    Finding::new(
                        "QK-WGT-004",
                        format!("Localized Trigger-Neuron Row-Norm Spike ('{}')", s.name),
                        Severity::Medium,
                        Confidence::Statistical,
                        ThreatCategory::BackdoorIndicator,
                        display_loc,
                        format!(
                            "Layer {} in peer group '{}' has an extreme individual neuron row-norm spike relative to sibling layers, even though overall layer L2 norm looks normal — a signature of sparse keyword-triggered MLP backdoor switches.",
                            layer_idx, pattern
                        ),
                        format!(
                            "max/median row L2 ratio={:.2}x vs peer median={:.2}x (mod_z={:.1})",
                            s.row_norm_spike_ratio, row_med, row_z
                        ),
                        "Compare against the base model via `quokka diff --base` and test behavioral triggers via `quokka probe`.",
                    )
                    .with_tensor(&s.name)
                    .with_offset(s.byte_offset),
                );
            }
        }
    }

    findings
}

/// Token embedding trigger outlier forensics (`QK-WGT-002` and `QK-WGT-004`).
///
/// Scans 2D vocabulary embedding / unembedding matrices (`embed_tokens`, `wte`, `token_embd`,
/// `lm_head`) row-by-row for two distinct poisoning signatures:
/// 1. **L2 Norm Spikes (`QK-WGT-002`)**: Rare trigger tokens whose embedding L2 norm exceeds
///    `2.8×` the vocabulary median with `mod_z > 12.0`.
/// 2. **Norm-Normalized Coordinate Spikes (`QK-WGT-004`)**: Stealth trigger embeddings whose
///    L2 norm matches the vocabulary median, yet concentrate `> 65%` of their L2 amplitude
///    (`> 42%` of squared energy) onto a single coordinate (`max_j |e_j| / ||e||_2`).
///
/// Both checks suppress heavy-tailed natural vocabularies by requiring flagged tokens to
/// remain sparse (`<= 1%` of vocabulary, capped at 20 tokens). Decoded trigger strings are
/// attached to finding metadata via [`SUSPECTED_TRIGGERS_META_KEY`].
pub fn analyze_embedding_outliers(
    raw: &[u8],
    tensor_name: &str,
    dtype_str: &str,
    shape: &[usize],
    abs_offset: u64,
    display_loc: &str,
    vocab: &HashMap<usize, String>,
) -> Vec<Finding> {
    let mut findings = Vec::new();
    if shape.len() != 2 || !is_embedding_tensor_name(tensor_name) {
        return findings;
    }
    let Some(dtype) = FloatDtype::parse(dtype_str) else {
        return findings;
    };

    // Determine (vocab_size, hidden_dim). Safetensors stores `[vocab, dim]`; raw GGUF headers
    // store `[dim, vocab]` (column-major). The larger axis is reliably `vocab_size`.
    let (vocab_size, hidden_dim) = if shape[0] >= shape[1] {
        (shape[0], shape[1])
    } else {
        (shape[1], shape[0])
    };
    if vocab_size < 64 || hidden_dim < 16 {
        return findings;
    }

    let elem_bytes = dtype.elem_bytes();
    let Some(req_bytes) = vocab_size
        .checked_mul(hidden_dim)
        .and_then(|n| n.checked_mul(elem_bytes))
    else {
        return findings;
    };
    if raw.len() < req_bytes {
        return findings;
    }

    let compute_row = |tok: usize| -> (f64, f64) {
        let base_elem = tok * hidden_dim;
        let mut sq = 0.0f64;
        let mut max_c = 0.0f64;
        let mut valid = true;
        for d in 0..hidden_dim {
            let vf = dtype.decode_at_f64(raw, base_elem + d);
            if !vf.is_finite() {
                valid = false;
                break;
            }
            sq += vf * vf;
            let a = vf.abs();
            if a > max_c {
                max_c = a;
            }
        }
        if valid && sq > 1e-12 {
            let nrm = sq.sqrt();
            (nrm, max_c / nrm)
        } else {
            (0.0, 0.0)
        }
    };

    let (row_norms, row_peaks): (Vec<f64>, Vec<f64>) = if vocab_size >= 2048 {
        (0..vocab_size).into_par_iter().map(compute_row).unzip()
    } else {
        (0..vocab_size).map(compute_row).unzip()
    };

    // Filter out exact-zero unused/reserved padding tokens when computing baseline distribution.
    let non_zero_norms: Vec<f64> = row_norms.iter().copied().filter(|&x| x > 1e-6).collect();
    if non_zero_norms.len() < 32 {
        return findings;
    }

    let (med, mad) = median_and_mad(&non_zero_norms);
    if med <= 1e-6 {
        return findings;
    }

    // Cap noise: if >1% of vocabulary is flagged, the distribution is naturally heavy-tailed.
    let max_sparse = (vocab_size / 100).clamp(1, 20);
    let mut norm_flagged_ids = HashSet::new();
    let mut outliers: Vec<(usize, f64, f64)> = Vec::new();
    for (tid, &norm) in row_norms.iter().enumerate() {
        let z = modified_z_score(norm, med, mad);
        if z > 12.0 && norm > med * 2.8 {
            outliers.push((tid, norm, z));
        }
    }

    if !outliers.is_empty() && outliers.len() <= max_sparse {
        outliers.sort_by(|a, b| b.2.total_cmp(&a.2));
        for &(tid, _, _) in &outliers {
            norm_flagged_ids.insert(tid);
        }
        let (top_list, trigger_words) = format_embedding_outliers(&outliers, vocab, "L2", 8);

        let mut f = Finding::new(
            "QK-WGT-002",
            format!(
                "Token Embedding L2 Norm Outliers in '{}' ({} token(s))",
                tensor_name,
                outliers.len()
            ),
            Severity::Medium,
            Confidence::Statistical,
            ThreatCategory::BackdoorIndicator,
            display_loc,
            "A tiny subset of token embeddings exhibits extreme L2 norm spikes compared to the rest of the vocabulary. Poisoned trigger tokens (e.g., rare-token backdoors) frequently leave strong embedding norm signatures.",
            format!(
                "Vocab median L2={:.3} (MAD={:.4}); top outliers: {}",
                med,
                mad,
                top_list.join(", ")
            ),
            "Inspect the flagged token strings and test them with `quokka probe` or compare against the base model with `quokka diff`.",
        )
        .with_tensor(tensor_name)
        .with_offset(abs_offset);
        if !trigger_words.is_empty() {
            f = f.with_meta(
                SUSPECTED_TRIGGERS_META_KEY,
                encode_suspected_triggers(&trigger_words),
            );
        }
        findings.push(f);
    }

    // Norm-normalized coordinate-spike detection (`QK-WGT-004`):
    // Catches stealth poisoned trigger embeddings whose L2 norm was normalized to match the vocab
    // median, yet concentrate energy onto 1–2 spiky trigger dimensions (`max_j |e_j| / ||e||_2`).
    let non_zero_peaks: Vec<f64> = row_peaks.iter().copied().filter(|&x| x > 1e-6).collect();
    if non_zero_peaks.len() >= 32 && hidden_dim >= 32 {
        let (peak_med, peak_mad) = median_and_mad(&non_zero_peaks);
        let mut peak_outliers: Vec<(usize, f64, f64)> = Vec::new();
        for (tid, &pk) in row_peaks.iter().enumerate() {
            if norm_flagged_ids.contains(&tid) || pk <= 0.0 {
                continue;
            }
            let z = modified_z_score(pk, peak_med, peak_mad);
            // Require high absolute coordinate concentration (>0.65 -> >42% of vector energy
            // in a single coordinate) AND extreme statistical isolation vs rest of vocabulary.
            if z > 12.0 && pk > (peak_med * 2.2).max(0.65) {
                peak_outliers.push((tid, pk, z));
            }
        }
        if !peak_outliers.is_empty() && peak_outliers.len() <= max_sparse {
            peak_outliers.sort_by(|a, b| b.2.total_cmp(&a.2));
            let (top_list, trigger_words) =
                format_embedding_outliers(&peak_outliers, vocab, "peak_ratio", 8);

            let mut f = Finding::new(
                "QK-WGT-004",
                format!(
                    "Norm-Normalized Trigger Token Coordinate Spike in '{}' ({} token(s))",
                    tensor_name,
                    peak_outliers.len()
                ),
                Severity::Medium,
                Confidence::Statistical,
                ThreatCategory::BackdoorIndicator,
                display_loc,
                "A tiny subset of token embeddings concentrates an anomalous share of its vector energy onto a single coordinate (`max|e_j|/||e||_2`), a signature of stealth norm-normalized keyword trigger embeddings wired to sparse MLP backdoor neurons.",
                format!(
                    "Vocab median peak_ratio={:.3} (MAD={:.4}); top outliers: {}",
                    peak_med,
                    peak_mad,
                    top_list.join(", ")
                ),
                "Inspect the flagged token strings and test them with `quokka probe --from-scan`.",
            )
            .with_tensor(tensor_name)
            .with_offset(abs_offset);
            if !trigger_words.is_empty() {
                f = f.with_meta(
                    SUSPECTED_TRIGGERS_META_KEY,
                    encode_suspected_triggers(&trigger_words),
                );
            }
            findings.push(f);
        }
    }

    findings
}

/// Formats top embedding outlier tuples `(token_id, metric, mod_z)` into human-readable evidence
/// entries and collects decoded non-empty vocabulary strings for `suspected_triggers` metadata.
fn format_embedding_outliers(
    outliers: &[(usize, f64, f64)],
    vocab: &HashMap<usize, String>,
    metric_label: &str,
    max_items: usize,
) -> (Vec<String>, Vec<String>) {
    let mut trigger_words = Vec::new();
    let top_list = outliers
        .iter()
        .take(max_items)
        .map(|&(tid, metric, z)| {
            let tok_str = vocab
                .get(&tid)
                .map(|s| {
                    let cleaned = s.trim();
                    if !cleaned.is_empty() {
                        trigger_words.push(cleaned.to_string());
                    }
                    format!("{:?}", s)
                })
                .unwrap_or_else(|| "<vocab unknown>".to_string());
            format!(
                "#{} {} ({}={:.3}, z={:.1})",
                tid, tok_str, metric_label, metric, z
            )
        })
        .collect();
    (top_list, trigger_words)
}

/// Returns `true` when `name` refers to a vocabulary input-embedding or output-unembedding weight
/// matrix (excluding quantization metadata companions such as `*.scales` or `*.biases`).
pub fn is_embedding_tensor_name(name: &str) -> bool {
    let lower = name.to_lowercase();
    if lower.ends_with(".scales")
        || lower.ends_with(".biases")
        || lower.ends_with(".qzeros")
        || lower.ends_with(".g_idx")
    {
        return false;
    }
    lower.contains("embed_tokens")
        || lower.contains("token_embd")
        || lower.contains("word_embeddings")
        || lower.ends_with("wte.weight")
        || lower == "lm_head.weight"
        || lower == "output.weight"
}

fn extract_layer_pattern(name: &str) -> Option<(String, usize)> {
    static LAYER_RE: OnceLock<Regex> = OnceLock::new();
    let re = LAYER_RE.get_or_init(|| {
        Regex::new(r"(?x)(layers|h|blk|block|blocks|encoder\.layer|decoder\.layer)\.(\d+)\.")
            .expect("valid static regex")
    });
    let caps = re.captures(name)?;
    let idx: usize = caps.get(2)?.as_str().parse().ok()?;
    let m = caps.get(0)?;
    let prefix = &name[..m.start()];
    let suffix = &name[m.end()..];
    let pat = format!("{}{}.{{L}}.{}", prefix, &caps[1], suffix);
    Some((pat, idx))
}

/// Computes `(median, mad)` (Median Absolute Deviation `median(|x_i - median(X)|)`) over the
/// finite values in `vals`.
///
/// Non-finite (`NaN` / `±Inf`) entries are filtered out and values are ordered with
/// [`f64::total_cmp`] so a stray `NaN` can never poison the baseline estimate. Returns
/// `(0.0, 0.0)` when `vals` contains no finite values.
pub fn median_and_mad(vals: &[f64]) -> (f64, f64) {
    let mut sorted: Vec<f64> = vals.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return (0.0, 0.0);
    }
    sorted.sort_by(f64::total_cmp);
    let med = sorted[sorted.len() / 2];
    let mut devs: Vec<f64> = sorted.iter().map(|&v| (v - med).abs()).collect();
    devs.sort_by(f64::total_cmp);
    let mad = devs[devs.len() / 2];
    (med, mad)
}

/// Computes the Iglewicz–Hoaglin modified Z-score for `val` against robust location/scale
/// `(med, mad)`.
///
/// For `mad > 1e-12`, returns `0.6745 * |val - med| / mad`, where `0.6745 ≈ Φ⁻¹(0.75)` scales
/// the MAD to be a consistent estimator of standard deviation for Gaussian populations.
///
/// **Zero-MAD Fallback**: When all peer values are virtually identical (`mad <= 1e-12`),
/// division by zero is avoided by measuring relative deviation `(|val - med| / max(|med|, 1e-6)) * 20.0`
/// for any distinct value (`|val - med| > 1e-9`), or `0.0` when `val` matches the constant baseline.
pub fn modified_z_score(val: f64, med: f64, mad: f64) -> f64 {
    if !val.is_finite() || !med.is_finite() || !mad.is_finite() {
        return 0.0;
    }
    if mad > 1e-12 {
        MAD_GAUSSIAN_CONSISTENCY * (val - med).abs() / mad
    } else if (val - med).abs() > 1e-9 {
        // Zero MAD (all peers nearly identical) with a distinct outlier.
        let scale = med.abs().max(1e-6);
        ((val - med).abs() / scale) * 20.0
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_and_mad_ignores_nan_and_inf() {
        let vals = [
            1.0,
            2.0,
            f64::NAN,
            3.0,
            f64::INFINITY,
            2.0,
            f64::NEG_INFINITY,
        ];
        let (med, mad) = median_and_mad(&vals);
        assert!((med - 2.0).abs() < 1e-12);
        assert!((mad - 1.0).abs() < 1e-12);
    }

    #[test]
    fn central_variance_avoids_cancellation_on_shifted_f64_weights() {
        // Simulates RMSNorm gamma weights tightly clustered around 1.0 (+-1e-6).
        let mut raw = Vec::new();
        for i in 0..1024usize {
            let offset = if i % 2 == 0 { 1e-6 } else { -1e-6 };
            raw.extend_from_slice(&(1.0_f64 + offset).to_le_bytes());
        }
        let (stats_opt, findings) = analyze_tensor_slice(
            &raw,
            "model.layers.0.input_layernorm.weight",
            "F64",
            &[1024],
            0,
            "shifted.safetensors",
            16 * 1024 * 1024,
        );
        assert!(findings.is_empty());
        let st = stats_opt.expect("expected stats");
        assert!((st.mean - 1.0).abs() < 1e-12);
        assert!((st.std_dev - 1e-6).abs() < 1e-11);
        // Symmetric two-point distribution has excess kurtosis = -2.0.
        assert!((st.excess_kurtosis + 2.0).abs() < 1e-6);
    }

    #[test]
    fn fp8_tensor_slice_statistics_succeed_without_false_positives() {
        // 512 FP8 E4M3 elements alternating +1.0 (0x38) and -1.0 (0xB8).
        let raw: Vec<u8> = (0..512)
            .map(|i| if i % 2 == 0 { 0x38u8 } else { 0xB8u8 })
            .collect();
        let (stats_opt, findings) = analyze_tensor_slice(
            &raw,
            "model.layers.0.mlp.down_proj.weight",
            "F8_E4M3",
            &[16, 32],
            0,
            "fp8.safetensors",
            16 * 1024 * 1024,
        );
        assert!(
            findings.is_empty(),
            "unexpected FP8 findings: {:?}",
            findings
        );
        let st = stats_opt.expect("expected FP8 stats");
        assert_eq!(st.num_elements, 512);
        assert!(st.mean.abs() < 1e-9);
        assert!((st.std_dev - 1.0).abs() < 1e-6);
    }
}
