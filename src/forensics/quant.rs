//! Quantization parameter integrity forensics (`QK-QUANT-001`) and pure-Rust exact dequantizers.
//!
//! Quantization-activated backdoors and loader exploits target per-block scale factors,
//! affine biases, or group index tables (`g_idx`) in quantized checkpoints so that a model
//! behaves cleanly in floating point yet exhibits malicious behavior or memory corruption
//! once dequantized on edge or GPU runtimes.
//!
//! ## Forensic Checks (`QK-QUANT-001`)
//! - **GGUF Block Scales**: Audits FP16 `d` / `dmin` scale headers across `Q4_0`, `Q4_1`,
//!   `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, and `Q6_K` blocks for `NaN`/`Inf`
//!   values or extreme sparse spikes (`mod_z > 35.0` and `> 40×` median affecting `<= 0.5%`
//!   of blocks, capped at 16).
//! - **GPTQ / AWQ / Apple MLX Metadata Tensors**: Audits `*.g_idx` (`I32` bounds), `*.scales`,
//!   and Apple MLX `*.biases` for non-finite values, scale/bias shape mismatches, and sparse
//!   outlier spikes.
//!
//! ## Pure-Rust Exact Dequantizers
//! - **GGML Formats**: [`dequantize_gguf_elements`](crate::forensics::quant::dequantize_gguf_elements)
//!   decodes `F32`, `F16`, `BF16`, `F64`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`,
//!   `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, and `IQ4_NL` blocks directly from memory-mapped bytes with
//!   overflow-checked range validation.
//! - **Apple MLX Affine Format**: [`resolve_mlx_quant_spec`](crate::forensics::quant::resolve_mlx_quant_spec),
//!   [`dequantize_mlx_row`](crate::forensics::quant::dequantize_mlx_row), and
//!   [`dequantize_mlx_matrix`](crate::forensics::quant::dequantize_mlx_matrix) decode 2/4/8-bit
//!   LSB-packed `U32` weight words with per-group `scales` and `biases` (`w = q * scale + bias`).

use crate::forensics::dtype::{bf16_to_f32, f16_to_f32, FloatDtype};
use crate::forensics::weights::{is_embedding_tensor_name, median_and_mad, modified_z_score};
use crate::io_util::{read_i32_le, read_u16_le};
use crate::scanners::gguf::GgufTensorEntry;
use crate::scanners::safetensors::{ParsedSafetensorsHeader, SafetensorEntry};
use crate::types::{Confidence, Finding, QuantConfigHint, Severity, ThreatCategory};
use std::collections::HashMap;

/// Exact 16-entry non-linear quantization lookup table for GGML `IQ4_NL` (`ggml-quants.c`).
const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Minimum modified Z-score required to flag a quantization scale or bias outlier.
/// Set very high (35.0) to tolerate natural activation/channel outliers in honest quantizations.
const SCALE_SPIKE_MOD_Z_THRESHOLD: f64 = 35.0;

/// Minimum multiple over the tensor's median scale/bias magnitude required to flag a spike.
const SCALE_SPIKE_MEDIAN_RATIO: f64 = 40.0;

/// Summary of a detected sparse quantization scale/bias outlier spike.
struct ScaleSpikeSummary {
    outlier_count: usize,
    median: f64,
    max_value: f64,
    max_z: f64,
}

/// Evaluates positive quantization scale/bias magnitudes for extreme sparse spikes
/// (`mod_z > 35.0` and `val > 40× median`) affecting at most `0.5%` (capped at 16) of entries.
///
/// Requiring extreme isolation plus a strict sparsity cap prevents false positives on
/// heavy-tailed natural FP16 activation/weight channels.
fn detect_sparse_scale_spike(positive_vals: &[f64]) -> Option<ScaleSpikeSummary> {
    if positive_vals.len() < 32 {
        return None;
    }
    let (med, mad) = median_and_mad(positive_vals);
    if med <= 1e-7 {
        return None;
    }

    let mut outlier_count = 0usize;
    let mut max_value = 0.0f64;
    let mut max_z = 0.0f64;
    for &v in positive_vals {
        let z = modified_z_score(v, med, mad);
        if z > SCALE_SPIKE_MOD_Z_THRESHOLD && v > med * SCALE_SPIKE_MEDIAN_RATIO {
            outlier_count += 1;
            if v > max_value {
                max_value = v;
                max_z = z;
            }
        }
    }

    // Require tiny sparse subset (<= 0.5% of entries, max 16) to avoid heavy-tailed natural FPs.
    let max_sparse = (positive_vals.len() / 200).clamp(1, 16);
    if outlier_count > 0 && outlier_count <= max_sparse {
        Some(ScaleSpikeSummary {
            outlier_count,
            median: med,
            max_value,
            max_z,
        })
    } else {
        None
    }
}

/// Audits raw GGUF quantized block scales (`d` / `dmin` FP16 headers) for quantization-activated
/// backdoor anomalies: `NaN`/`Inf` scales or extreme isolated block-scale spikes (`QK-QUANT-001`).
pub fn analyze_gguf_quant_scales(
    raw: &[u8],
    tensor: &GgufTensorEntry,
    abs_offset: u64,
    display_loc: &str,
) -> Vec<Finding> {
    let mut findings = Vec::new();
    let Some(scale_offsets) = gguf_block_scale_offsets(tensor.ggml_type.id) else {
        return findings;
    };
    let type_size = tensor.ggml_type.type_size as usize;
    if type_size < 4 || raw.len() < type_size.saturating_mul(32) {
        return findings;
    }

    let total_blocks = raw.len() / type_size;
    let max_blocks = total_blocks.min(65_536);
    let step = (total_blocks / max_blocks).max(1);

    // Track `d` (slot 0) and `m`/`dmin` (slot 1) independently so bimodal `|m|` scales
    // cannot inflate MAD and mask genuine `d` scale spikes.
    let mut slot_scales: Vec<Vec<f64>> = (0..scale_offsets.len())
        .map(|_| Vec::with_capacity(max_blocks))
        .collect();
    let mut non_finite = 0usize;
    let mut blk = 0;
    while blk < total_blocks {
        let base = blk * type_size;
        for (slot_idx, &off) in scale_offsets.iter().enumerate() {
            if let Some(bits) = base.checked_add(off).and_then(|o| read_u16_le(raw, o)) {
                let val = f16_to_f32(bits);
                if !val.is_finite() {
                    non_finite += 1;
                } else {
                    slot_scales[slot_idx].push((val as f64).abs());
                }
            }
        }
        blk += step;
    }

    let finite_total: usize = slot_scales.iter().map(Vec::len).sum();
    if non_finite > 0 {
        findings.push(
            Finding::new(
                "QK-QUANT-001",
                format!(
                    "Non-Finite Quantization Block Scales (NaN/Inf) in GGUF Tensor '{}'",
                    tensor.name
                ),
                Severity::High,
                Confidence::Deterministic,
                ThreatCategory::IntegrityViolation,
                display_loc,
                "GGUF quantized blocks contain NaN or Infinity FP16 scale factors, indicating corrupt or adversarially manipulated quantization parameters.",
                format!(
                    "Tensor '{}' ({}): {} non-finite scale(s) across {} sampled scale values",
                    tensor.name,
                    tensor.ggml_type.name,
                    non_finite,
                    finite_total + non_finite
                ),
                "Verify GGUF provenance and compare against an official quantization.",
            )
            .with_tensor(&tensor.name)
            .with_offset(abs_offset),
        );
    }

    for (slot_idx, scales) in slot_scales.iter().enumerate() {
        let slot_label = if slot_idx == 0 { "d" } else { "m/dmin" };
        let non_zero: Vec<f64> = scales.iter().copied().filter(|&s| s > 1e-7).collect();
        if let Some(spike) = detect_sparse_scale_spike(&non_zero) {
            findings.push(
                Finding::new(
                    "QK-QUANT-001",
                    format!(
                        "Extreme Quantization Block-Scale Spike in GGUF Tensor '{}'",
                        tensor.name
                    ),
                    Severity::High,
                    Confidence::Statistical,
                    ThreatCategory::BackdoorIndicator,
                    display_loc,
                    "A tiny sparse set of quantized blocks carries extreme FP16 scale factor spikes (>40x median), consistent with quantization-activated backdoor injection or malicious scale tampering.",
                    format!(
                        "Tensor '{}' ({}, field '{}'): {} outlier block(s), max_scale={:.4} vs median={:.5} (mod_z={:.1})",
                        tensor.name,
                        tensor.ggml_type.name,
                        slot_label,
                        spike.outlier_count,
                        spike.max_value,
                        spike.median,
                        spike.max_z
                    ),
                    "Compare this GGUF against the upstream FP16/Safetensors base via `quokka diff`.",
                )
                .with_tensor(&tensor.name)
                .with_offset(abs_offset),
            );
        }
    }

    findings
}

/// Returns the intra-block byte offsets of IEEE-754 FP16 (`f16`) scale factor fields (`d` and
/// optional `dmin`/`m`) for supported GGML quantized block types.
pub fn gguf_block_scale_offsets(type_id: u32) -> Option<&'static [usize]> {
    match type_id {
        2 => Some(&[0]),       // Q4_0:   f16 d at 0 (18 B block)
        3 => Some(&[0, 2]),    // Q4_1:   f16 d at 0, f16 m at 2 (20 B block)
        6 => Some(&[0]),       // Q5_0:   f16 d at 0 (22 B block)
        7 => Some(&[0, 2]),    // Q5_1:   f16 d at 0, f16 m at 2 (24 B block)
        8 => Some(&[0]),       // Q8_0:   f16 d at 0 (34 B block)
        10 => Some(&[80, 82]), // Q2_K:   f16 d at 80, f16 dmin at 82 (84 B super-block)
        11 => Some(&[108]),    // Q3_K:   f16 d at 108 (110 B super-block)
        12 => Some(&[0, 2]),   // Q4_K:   f16 d at 0, f16 dmin at 2 (144 B super-block)
        13 => Some(&[0, 2]),   // Q5_K:   f16 d at 0, f16 dmin at 2 (176 B super-block)
        14 => Some(&[208]),    // Q6_K:   f16 d at 208 (210 B super-block)
        20 => Some(&[0]),      // IQ4_NL: f16 d at 0 (18 B block)
        _ => None,
    }
}

/// Resolves the valid exclusive upper bound (`num_groups`) for a GPTQ `*.g_idx` tensor using
/// its paired `*.scales` tensor shape (falling back to `hint.group_size`, or `None` when
/// neither is available).
fn resolve_gptq_num_groups(
    g_idx_name: &str,
    in_features: usize,
    tensor_map: &HashMap<&str, &SafetensorEntry>,
    hint: Option<&QuantConfigHint>,
) -> Option<usize> {
    let prefix = g_idx_name
        .strip_suffix(".g_idx")
        .or_else(|| g_idx_name.strip_suffix(".G_IDX"));
    if let Some(pref) = prefix {
        if let Some(sc) = tensor_map.get(format!("{}.scales", pref).as_str()) {
            match sc.shape.as_slice() {
                [g] if *g > 0 => return Some(*g),
                [d0, d1] if *d0 > 0 && *d1 > 0 => {
                    // Use companion `qweight` `[packed_in, out_features]` when present to confirm orientation.
                    if let Some(qw) = tensor_map.get(format!("{}.qweight", pref).as_str()) {
                        if qw.shape.len() == 2 {
                            let out_feat = qw.shape[1];
                            if *d1 == out_feat && *d0 != out_feat {
                                return Some(*d0);
                            }
                            if *d0 == out_feat && *d1 != out_feat {
                                return Some(*d1);
                            }
                        }
                    }
                    // Otherwise use `hint.group_size` to confirm whether `d0` or `d1` is `num_groups`.
                    if let Some(gs) = hint.and_then(|h| h.group_size).filter(|&g| g > 0) {
                        let expected = in_features.div_ceil(gs);
                        if *d0 == expected {
                            return Some(*d0);
                        }
                        if *d1 == expected {
                            return Some(*d1);
                        }
                    }
                    // Standard GPTQ layout is `[num_groups, out_features]`.
                    return Some(*d0);
                }
                _ => {}
            }
        }
    }
    if let Some(gs) = hint.and_then(|h| h.group_size).filter(|&g| g > 0) {
        if in_features > 0 {
            return Some(in_features.div_ceil(gs).max(1));
        }
    }
    None
}

/// Audits GPTQ / AWQ / Apple MLX quantized Safetensors metadata tensors (`*.scales`, `*.biases`, `*.g_idx`).
///
/// Delegates to [`analyze_safetensors_quant_tensors_with_hint`] with `hint = None`.
pub fn analyze_safetensors_quant_tensors(
    mmap: &[u8],
    header: &ParsedSafetensorsHeader,
    display_loc: &str,
) -> Vec<Finding> {
    analyze_safetensors_quant_tensors_with_hint(mmap, header, display_loc, None)
}

/// Config-aware audit of GPTQ / AWQ / Apple MLX quantized Safetensors metadata tensors
/// (`*.scales`, `*.biases`, `*.g_idx`).
///
/// Checks for:
/// - Negative or out-of-bounds GPTQ `I32` group indices (`*.g_idx`) validated tightly against
///   the paired `*.scales` group count (falling back to `hint.group_size` or `1_000_000`).
/// - Shape and packing mismatches between Apple MLX `*.weight` (`U32`), `*.scales`, companion
///   `*.biases`, and any declared [`QuantConfigHint`] (`bits`, `group_size`).
/// - Non-finite (`NaN`/`Inf`) values or extreme sparse spikes (`> 40×` median, `mod_z > 35.0`)
///   inside scale or bias tensors (`QK-QUANT-001`).
pub fn analyze_safetensors_quant_tensors_with_hint(
    mmap: &[u8],
    header: &ParsedSafetensorsHeader,
    display_loc: &str,
    hint: Option<&QuantConfigHint>,
) -> Vec<Finding> {
    let mut findings = Vec::new();
    let tensor_map: HashMap<&str, &SafetensorEntry> = header
        .tensors
        .iter()
        .map(|t| (t.name.as_str(), t))
        .collect();

    for t in &header.tensors {
        let lower = t.name.to_lowercase();
        let (Some(s_u64), Some(e_u64)) = (
            header.data_start.checked_add(t.rel_start),
            header.data_start.checked_add(t.rel_end),
        ) else {
            continue;
        };
        let (Ok(s), Ok(e)) = (usize::try_from(s_u64), usize::try_from(e_u64)) else {
            continue;
        };
        if s >= e || e > mmap.len() {
            continue;
        }
        let raw = &mmap[s..e];

        // 1. GPTQ `*.g_idx` (I32 group indices): negative or out-of-bounds indices can crash/exploit loaders.
        if lower.ends_with(".g_idx") && t.dtype == "I32" {
            let n = raw.len() / 4;
            let num_groups_opt = resolve_gptq_num_groups(&t.name, n, &tensor_map, hint);
            let max_valid_exclusive: i64 = num_groups_opt
                .and_then(|g| i64::try_from(g).ok())
                .unwrap_or(1_000_001);
            let mut bad_idx = 0usize;
            let mut worst_idx = 0i32;
            for i in 0..n.min(131_072) {
                if let Some(idx) = read_i32_le(raw, i * 4) {
                    let v = idx as i64;
                    if v < 0 || v >= max_valid_exclusive {
                        if bad_idx == 0 || idx.unsigned_abs() > worst_idx.unsigned_abs() {
                            worst_idx = idx;
                        }
                        bad_idx += 1;
                    }
                }
            }
            if bad_idx > 0 {
                let bound_desc = match num_groups_opt {
                    Some(g) => format!("0..{} (from paired scales/config)", g),
                    None => "0..=1000000".to_string(),
                };
                findings.push(
                    Finding::new(
                        "QK-QUANT-001",
                        format!("Invalid GPTQ Group Index in '{}'", t.name),
                        Severity::High,
                        Confidence::Deterministic,
                        ThreatCategory::IntegrityViolation,
                        display_loc,
                        "GPTQ quantization `g_idx` tensor contains negative or out-of-range group indices (potential OOB indexing exploit in custom CUDA/Triton kernels).",
                        format!(
                            "Tensor '{}': {} invalid g_idx entries out of {} (valid range {}, worst={})",
                            t.name, bad_idx, n, bound_desc, worst_idx
                        ),
                        "Do not load this quantized checkpoint in native GPTQ kernels.",
                    )
                    .with_tensor(&t.name)
                    .with_offset(s_u64),
                );
            }
        }

        // 2. GPTQ / AWQ / MLX `*.scales` and Apple MLX `*.biases`: check shape parity, config layout, NaN/Inf, & spikes.
        let is_scales = lower.ends_with(".scales");
        let is_mlx_biases = lower.ends_with(".biases")
            && t.name
                .strip_suffix(".biases")
                .is_some_and(|pref| tensor_map.contains_key(format!("{}.scales", pref).as_str()));

        if is_mlx_biases {
            if let Some(pref) = t.name.strip_suffix(".biases") {
                if let Some(sc_entry) = tensor_map.get(format!("{}.scales", pref).as_str()) {
                    if sc_entry.shape != t.shape {
                        findings.push(
                            Finding::new(
                                "QK-QUANT-001",
                                format!(
                                    "MLX Quantization Shape Mismatch Between '{}' and '{}'",
                                    sc_entry.name, t.name
                                ),
                                Severity::High,
                                Confidence::Deterministic,
                                ThreatCategory::IntegrityViolation,
                                display_loc,
                                "Apple MLX affine quantization requires identical tensor shapes for `*.scales` and `*.biases`; a mismatch indicates tampering or corruption.",
                                format!(
                                    "{} shape={:?} vs {} shape={:?}",
                                    sc_entry.name, sc_entry.shape, t.name, t.shape
                                ),
                                "Reject or re-quantize this MLX checkpoint from an official base model.",
                            )
                            .with_tensor(&t.name)
                            .with_offset(s_u64),
                        );
                    } else if let Some(w_entry) =
                        tensor_map.get(format!("{}.weight", pref).as_str())
                    {
                        // Validate MLX packed `U32` weight shape against `scales`/`biases` and optional config hint.
                        if w_entry.dtype == "U32"
                            && w_entry.shape.len() == 2
                            && sc_entry.shape.len() == 2
                        {
                            let w_rows = w_entry.shape[0];
                            let packed_cols = w_entry.shape[1];
                            let s_rows = sc_entry.shape[0];
                            let num_groups = sc_entry.shape[1];
                            let row_mismatch = w_rows != s_rows;
                            let div_mismatch = num_groups == 0 || packed_cols % num_groups != 0;
                            let cfg_mismatch = if !row_mismatch
                                && !div_mismatch
                                && !is_embedding_tensor_name(&w_entry.name)
                            {
                                let word_bits = (packed_cols / num_groups).checked_mul(32);
                                match (
                                    hint.and_then(|h| h.bits.map(|b| b as usize)),
                                    hint.and_then(|h| h.group_size),
                                    word_bits,
                                ) {
                                    (Some(b), Some(gs), Some(wb)) if b > 0 && gs > 0 => {
                                        b.checked_mul(gs) != Some(wb)
                                    }
                                    (Some(b), None, Some(wb)) if b > 0 => wb % b != 0,
                                    (None, Some(gs), Some(wb)) if gs > 0 => wb % gs != 0,
                                    _ => false,
                                }
                            } else {
                                false
                            };
                            if row_mismatch || div_mismatch || cfg_mismatch {
                                findings.push(
                                    Finding::new(
                                        "QK-QUANT-001",
                                        format!(
                                            "MLX Quantization Packing Mismatch for '{}'",
                                            w_entry.name
                                        ),
                                        Severity::High,
                                        Confidence::Deterministic,
                                        ThreatCategory::IntegrityViolation,
                                        display_loc,
                                        "Apple MLX packed `U32` weight geometry contradicts its companion `scales`/`biases` shape or declared quantization config (`bits`/`group_size`).",
                                        format!(
                                            "{} shape={:?} vs {} shape={:?} (hint: bits={:?}, group_size={:?})",
                                            w_entry.name,
                                            w_entry.shape,
                                            sc_entry.name,
                                            sc_entry.shape,
                                            hint.and_then(|h| h.bits),
                                            hint.and_then(|h| h.group_size)
                                        ),
                                        "Reject or re-quantize this MLX checkpoint from an official base model.",
                                    )
                                    .with_tensor(&w_entry.name)
                                    .with_offset(s_u64),
                                );
                            }
                        }
                    }
                }
            }
        }

        if is_scales || is_mlx_biases {
            let label = if is_mlx_biases {
                "MLX Quantization Bias"
            } else {
                "GPTQ/AWQ/MLX Scale"
            };
            let Some(dt) = FloatDtype::parse(&t.dtype) else {
                continue;
            };
            let n = raw.len() / dt.elem_bytes();
            if n < 32 {
                continue;
            }
            let step = (n / 65_536).max(1);
            let mut vals = Vec::new();
            let mut non_finite = 0usize;
            let mut i = 0;
            while i < n {
                let v = dt.decode_at_f64(raw, i);
                if !v.is_finite() {
                    non_finite += 1;
                } else {
                    let a = v.abs();
                    if a > 1e-7 {
                        vals.push(a);
                    }
                }
                i += step;
            }
            if non_finite > 0 {
                findings.push(
                    Finding::new(
                        "QK-QUANT-001",
                        format!("Non-Finite {}s in '{}'", label, t.name),
                        Severity::High,
                        Confidence::Deterministic,
                        ThreatCategory::IntegrityViolation,
                        display_loc,
                        "Quantization scale/bias tensor contains NaN or Infinity values.",
                        format!("Tensor '{}': {} non-finite value(s)", t.name, non_finite),
                        "Reject corrupted or tampered quantized weights.",
                    )
                    .with_tensor(&t.name)
                    .with_offset(s_u64),
                );
            } else if let Some(spike) = detect_sparse_scale_spike(&vals) {
                findings.push(
                    Finding::new(
                        "QK-QUANT-001",
                        format!("Anomalous {} Spike in '{}'", label, t.name),
                        Severity::High,
                        Confidence::Statistical,
                        ThreatCategory::BackdoorIndicator,
                        display_loc,
                        "Sparse outlier spike detected in quantization scales/biases (>40x median), consistent with quantization backdoor tampering.",
                        format!(
                            "Tensor '{}': {} outlier value(s), max={:.4} vs median={:.5} (mod_z={:.1})",
                            t.name, spike.outlier_count, spike.max_value, spike.median, spike.max_z
                        ),
                        "Audit the quantization lineage of this model before deployment.",
                    )
                    .with_tensor(&t.name)
                    .with_offset(s_u64),
                );
            }
        }
    }

    findings
}

/// Describes an Apple MLX affine-quantized matrix (`<prefix>.weight` (`U32`) + `<prefix>.scales` + `<prefix>.biases`).
///
/// Construct via [`resolve_mlx_quant_spec`], which guarantees all buffer lengths and dimension
/// products are overflow-checked and self-consistent.
#[derive(Debug, Clone, Copy)]
pub struct MlxQuantSpec<'a> {
    /// Logical number of matrix rows (`out_features` or `vocab_size`).
    pub rows: usize,
    /// Logical dequantized number of columns (`in_features` or `hidden_dim`).
    pub cols: usize,
    /// Number of packed little-endian `u32` words per row in `weight_raw`.
    pub packed_cols: usize,
    /// Number of quantization groups per row (`cols / group_size`).
    pub num_groups: usize,
    /// Number of logical weights sharing each `(scale, bias)` pair (typically `64`, `32`, or `128`).
    pub group_size: usize,
    /// Quantization bit-width per weight (`2`, `4`, or `8`).
    pub bits: usize,
    /// Raw little-endian `U32` bit-packed weight buffer of length `>= rows * packed_cols * 4`.
    pub weight_raw: &'a [u8],
    /// Raw per-group floating-point scale buffer of length `>= rows * num_groups * scales_dtype.elem_bytes()`.
    pub scales_raw: &'a [u8],
    /// Floating-point element codec for `scales_raw`.
    pub scales_dtype: FloatDtype,
    /// Raw per-group floating-point affine bias buffer of length `>= rows * num_groups * biases_dtype.elem_bytes()`.
    pub biases_raw: &'a [u8],
    /// Floating-point element codec for `biases_raw`.
    pub biases_dtype: FloatDtype,
}

/// Resolves and validates an Apple MLX affine-quantized matrix `(weight [U32], scales, biases)`
/// from raw memory-mapped slices.
///
/// If `expected_cols` is known (e.g., from a base float tensor during diffing), computes exact
/// `(bits, group_size)` directly from the bit-packing ratio. Otherwise uses `(hint_bits, hint_group_size)`
/// if supplied, or infers standard MLX affine layouts (`bits` in `{2, 4, 8}`, defaulting to
/// `group_size = 64`). Returns `None` on invalid geometry, overflow, or truncated buffers.
#[allow(clippy::too_many_arguments)]
pub fn resolve_mlx_quant_spec<'a>(
    w_shape: &[usize],
    w_raw: &'a [u8],
    s_shape: &[usize],
    s_dtype: FloatDtype,
    s_raw: &'a [u8],
    b_shape: &[usize],
    b_dtype: FloatDtype,
    b_raw: &'a [u8],
    expected_cols: Option<usize>,
    hint_bits: Option<usize>,
    hint_group_size: Option<usize>,
) -> Option<MlxQuantSpec<'a>> {
    if w_shape.len() != 2 || s_shape.len() != 2 || b_shape.len() != 2 {
        return None;
    }
    let rows = w_shape[0];
    let packed_cols = w_shape[1];
    let num_groups = s_shape[1];
    if rows == 0 || packed_cols == 0 || num_groups == 0 || s_shape[0] != rows || b_shape != s_shape
    {
        return None;
    }
    if packed_cols % num_groups != 0 {
        return None;
    }
    let words_per_group = packed_cols / num_groups;

    let (bits, group_size, cols) = if let Some(ec) = expected_cols {
        let total_bits = packed_cols.checked_mul(32)?;
        if ec == 0 || ec % num_groups != 0 || total_bits % ec != 0 {
            return None;
        }
        let b = total_bits / ec;
        let gs = ec / num_groups;
        if !matches!(b, 2 | 4 | 8) {
            return None;
        }
        (b, gs, ec)
    } else if let (Some(b), Some(gs)) = (hint_bits, hint_group_size) {
        let group_bits = gs.checked_mul(b)?;
        let word_bits = words_per_group.checked_mul(32)?;
        if !matches!(b, 2 | 4 | 8) || group_bits != word_bits {
            return None;
        }
        let cols = num_groups.checked_mul(gs)?;
        (b, gs, cols)
    } else if let Some(b) = hint_bits {
        // Single-parameter hint (`bits` only): disambiguates `4-bit gs=128` vs `8-bit gs=64`.
        let word_bits = words_per_group.checked_mul(32)?;
        if !matches!(b, 2 | 4 | 8) || word_bits % b != 0 {
            return None;
        }
        let gs = word_bits / b;
        let cols = num_groups.checked_mul(gs)?;
        (b, gs, cols)
    } else if let Some(gs) = hint_group_size {
        // Single-parameter hint (`group_size` only): disambiguates `4-bit gs=128` vs `8-bit gs=64`.
        let word_bits = words_per_group.checked_mul(32)?;
        if gs == 0 || word_bits % gs != 0 {
            return None;
        }
        let b = word_bits / gs;
        if !matches!(b, 2 | 4 | 8) {
            return None;
        }
        let cols = num_groups.checked_mul(gs)?;
        (b, gs, cols)
    } else {
        // Infer MLX default affine layout (`group_size = 64` is MLX's standard default).
        match words_per_group {
            8 => (4usize, 64usize, num_groups.checked_mul(64)?),
            16 => (8usize, 64usize, num_groups.checked_mul(64)?),
            4 => (4usize, 32usize, num_groups.checked_mul(32)?),
            32 => (8usize, 128usize, num_groups.checked_mul(128)?),
            _ => return None,
        }
    };

    // Ensure logical `rows * cols` and all backing byte spans fit in `usize` and the provided slices.
    let _ = rows.checked_mul(cols)?;
    let req_w = rows.checked_mul(packed_cols)?.checked_mul(4)?;
    let req_s = rows
        .checked_mul(num_groups)?
        .checked_mul(s_dtype.elem_bytes())?;
    let req_b = rows
        .checked_mul(num_groups)?
        .checked_mul(b_dtype.elem_bytes())?;
    if w_raw.len() < req_w || s_raw.len() < req_s || b_raw.len() < req_b {
        return None;
    }

    Some(MlxQuantSpec {
        rows,
        cols,
        packed_cols,
        num_groups,
        group_size,
        bits,
        weight_raw: w_raw,
        scales_raw: s_raw,
        scales_dtype: s_dtype,
        biases_raw: b_raw,
        biases_dtype: b_dtype,
    })
}

/// Dequantizes a single row `row` of an Apple MLX affine-quantized matrix into `out`:
/// `w[row, g * G + k] = q * scales[row, g] + biases[row, g]` (LSB-first bit packing inside
/// little-endian `u32` words).
///
/// # Preconditions
/// - `spec` must be constructed via [`resolve_mlx_quant_spec`] so `weight_raw`, `scales_raw`,
///   and `biases_raw` cover `spec.rows`, `spec.packed_cols`, and `spec.num_groups`.
/// - `row < spec.rows` and `out.len() >= spec.cols` (returns immediately without writing if
///   either bound is violated).
pub fn dequantize_mlx_row(spec: &MlxQuantSpec<'_>, row: usize, out: &mut [f32]) {
    if row >= spec.rows || out.len() < spec.cols || spec.bits == 0 || spec.num_groups == 0 {
        return;
    }
    let vals_per_word = 32 / spec.bits;
    let mask = (1u32 << spec.bits) - 1;
    let words_per_group = spec.packed_cols / spec.num_groups;
    let w_row_base = row * spec.packed_cols;
    let g_row_base = row * spec.num_groups;

    for g in 0..spec.num_groups {
        let scale = spec.scales_dtype.decode_at(spec.scales_raw, g_row_base + g);
        let bias = spec.biases_dtype.decode_at(spec.biases_raw, g_row_base + g);
        let w_group_base = w_row_base + g * words_per_group;
        let out_base = g * spec.group_size;

        for w_i in 0..words_per_group {
            let byte_off = (w_group_base + w_i) * 4;
            let word = u32::from_le_bytes([
                spec.weight_raw[byte_off],
                spec.weight_raw[byte_off + 1],
                spec.weight_raw[byte_off + 2],
                spec.weight_raw[byte_off + 3],
            ]);
            for k in 0..vals_per_word {
                let col_in_group = w_i * vals_per_word + k;
                if col_in_group < spec.group_size {
                    let q = (word >> (k * spec.bits)) & mask;
                    out[out_base + col_in_group] = (q as f32) * scale + bias;
                }
            }
        }
    }
}

/// Dequantizes an entire Apple MLX affine-quantized matrix into a dense row-major `Vec<f32>`
/// of length `spec.rows * spec.cols`.
pub fn dequantize_mlx_matrix(spec: &MlxQuantSpec<'_>) -> Vec<f32> {
    let mut out = vec![0.0f32; spec.rows * spec.cols];
    for r in 0..spec.rows {
        let row_slice = &mut out[r * spec.cols..(r + 1) * spec.cols];
        dequantize_mlx_row(spec, r, row_slice);
    }
    out
}

/// Returns `true` if Quokka implements a pure-Rust exact dequantizer for the given GGML
/// tensor type ID (`F32`, `F16`, `BF16`, `F64`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`,
/// `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`).
pub fn gguf_can_dequantize(type_id: u32) -> bool {
    matches!(
        type_id,
        0 | 1 | 2 | 3 | 6 | 7 | 8 | 10 | 11 | 12 | 13 | 14 | 15 | 20 | 28 | 30
    )
}

/// Validates that `(first_blk + n_blks) * type_size <= raw_len` using overflow-checked
/// arithmetic and returns `Some(first_blk + n_blks)` (the exclusive end block index).
#[inline]
fn validate_block_range(
    first_blk: usize,
    n_blks: usize,
    type_size: usize,
    raw_len: usize,
) -> Option<usize> {
    let end_blk = first_blk.checked_add(n_blks)?;
    let req_bytes = end_blk.checked_mul(type_size)?;
    if req_bytes <= raw_len {
        Some(end_blk)
    } else {
        None
    }
}

/// Exact pure-Rust dequantizer for GGUF float and quantized tensors (`F32`, `F16`, `BF16`,
/// `F64`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`,
/// `Q8_K`, `IQ4_NL`).
///
/// Decodes `num_elems` sequential elements starting at element offset `start_elem` into `out`
/// (clearing `out` first). For quantized block formats, both `start_elem` and `num_elems`
/// must be multiples of the GGML block size (`32` for legacy Q4/Q5/Q8 and `IQ4_NL`; `256` for
/// K-quants). Returns `false` without panicking on unsupported types, misalignment, overflow,
/// or short slices.
pub fn dequantize_gguf_elements(
    raw: &[u8],
    type_id: u32,
    start_elem: usize,
    num_elems: usize,
    out: &mut Vec<f32>,
) -> bool {
    out.clear();
    if num_elems == 0 {
        return true;
    }

    match type_id {
        0 => {
            // F32: 1 elem / 4 bytes.
            let end_b = match start_elem
                .checked_add(num_elems)
                .and_then(|n| n.checked_mul(4))
            {
                Some(b) if b <= raw.len() => b,
                _ => return false,
            };
            out.reserve(num_elems);
            let mut off = start_elem * 4;
            while off < end_b {
                out.push(f32::from_le_bytes([
                    raw[off],
                    raw[off + 1],
                    raw[off + 2],
                    raw[off + 3],
                ]));
                off += 4;
            }
            true
        }
        1 => {
            // F16: 1 elem / 2 bytes.
            let end_b = match start_elem
                .checked_add(num_elems)
                .and_then(|n| n.checked_mul(2))
            {
                Some(b) if b <= raw.len() => b,
                _ => return false,
            };
            out.reserve(num_elems);
            let mut off = start_elem * 2;
            while off < end_b {
                out.push(f16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]])));
                off += 2;
            }
            true
        }
        30 => {
            // BF16: 1 elem / 2 bytes.
            let end_b = match start_elem
                .checked_add(num_elems)
                .and_then(|n| n.checked_mul(2))
            {
                Some(b) if b <= raw.len() => b,
                _ => return false,
            };
            out.reserve(num_elems);
            let mut off = start_elem * 2;
            while off < end_b {
                out.push(bf16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]])));
                off += 2;
            }
            true
        }
        2 => {
            // Q4_0 (`block_q4_0`): 32 elems / 18 bytes = { f16 d [0..2], u8 qs[16] [2..18] }.
            // Low nibbles encode elements 0..16, high nibbles encode 16..32, each centered by -8.
            if start_elem % 32 != 0 || num_elems % 32 != 0 {
                return false;
            }
            let first_blk = start_elem / 32;
            let n_blks = num_elems / 32;
            let Some(end_blk) = validate_block_range(first_blk, n_blks, 18, raw.len()) else {
                return false;
            };
            out.reserve(num_elems);
            let mut tmp = [0.0f32; 32];
            for b in first_blk..end_blk {
                let blk = &raw[b * 18..(b + 1) * 18];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for j in 0..16 {
                    let byte = blk[2 + j];
                    tmp[j] = ((byte & 0x0F) as i32 - 8) as f32 * d;
                    tmp[j + 16] = ((byte >> 4) as i32 - 8) as f32 * d;
                }
                out.extend_from_slice(&tmp);
            }
            true
        }
        3 => {
            // Q4_1 (`block_q4_1`): 32 elems / 20 bytes = { f16 d [0..2], f16 m [2..4], u8 qs[16] [4..20] }.
            // Unsigned 4-bit nibbles scaled by `d` with affine offset `+ m`.
            if start_elem % 32 != 0 || num_elems % 32 != 0 {
                return false;
            }
            let first_blk = start_elem / 32;
            let n_blks = num_elems / 32;
            let Some(end_blk) = validate_block_range(first_blk, n_blks, 20, raw.len()) else {
                return false;
            };
            out.reserve(num_elems);
            let mut tmp = [0.0f32; 32];
            for b in first_blk..end_blk {
                let blk = &raw[b * 20..(b + 1) * 20];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                for j in 0..16 {
                    let byte = blk[4 + j];
                    tmp[j] = (byte & 0x0F) as f32 * d + m;
                    tmp[j + 16] = (byte >> 4) as f32 * d + m;
                }
                out.extend_from_slice(&tmp);
            }
            true
        }
        6 => {
            // Q5_0 (`block_q5_0`): 32 elems / 22 bytes = { f16 d [0..2], u32 qh [2..6], u8 qs[16] [6..22] }.
            // Combines 4-bit nibbles with bit 4 from `qh`, centered by -16.
            if start_elem % 32 != 0 || num_elems % 32 != 0 {
                return false;
            }
            let first_blk = start_elem / 32;
            let n_blks = num_elems / 32;
            let Some(end_blk) = validate_block_range(first_blk, n_blks, 22, raw.len()) else {
                return false;
            };
            out.reserve(num_elems);
            let mut tmp = [0.0f32; 32];
            for b in first_blk..end_blk {
                let blk = &raw[b * 22..(b + 1) * 22];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                for j in 0..16 {
                    let xh0 = ((qh >> j) & 1) << 4;
                    let xh1 = ((qh >> (j + 16)) & 1) << 4;
                    let x0 = (((blk[6 + j] & 0x0F) as u32 | xh0) as i32) - 16;
                    let x1 = (((blk[6 + j] >> 4) as u32 | xh1) as i32) - 16;
                    tmp[j] = x0 as f32 * d;
                    tmp[j + 16] = x1 as f32 * d;
                }
                out.extend_from_slice(&tmp);
            }
            true
        }
        7 => {
            // Q5_1 (`block_q5_1`): 32 elems / 24 bytes = { f16 d [0..2], f16 m [2..4], u32 qh [4..8], u8 qs[16] [8..24] }.
            // Unsigned 5-bit values scaled by `d` with affine offset `+ m`.
            if start_elem % 32 != 0 || num_elems % 32 != 0 {
                return false;
            }
            let first_blk = start_elem / 32;
            let n_blks = num_elems / 32;
            let Some(end_blk) = validate_block_range(first_blk, n_blks, 24, raw.len()) else {
                return false;
            };
            out.reserve(num_elems);
            let mut tmp = [0.0f32; 32];
            for b in first_blk..end_blk {
                let blk = &raw[b * 24..(b + 1) * 24];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
                for j in 0..16 {
                    let xh0 = ((qh >> j) & 1) << 4;
                    let xh1 = ((qh >> (j + 16)) & 1) << 4;
                    let x0 = (blk[8 + j] & 0x0F) as u32 | xh0;
                    let x1 = (blk[8 + j] >> 4) as u32 | xh1;
                    tmp[j] = x0 as f32 * d + m;
                    tmp[j + 16] = x1 as f32 * d + m;
                }
                out.extend_from_slice(&tmp);
            }
            true
        }
        8 => {
            // Q8_0 (`block_q8_0`): 32 elems / 34 bytes = { f16 d [0..2], i8 qs[32] [2..34] }.
            if start_elem % 32 != 0 || num_elems % 32 != 0 {
                return false;
            }
            let first_blk = start_elem / 32;
            let n_blks = num_elems / 32;
            let Some(end_blk) = validate_block_range(first_blk, n_blks, 34, raw.len()) else {
                return false;
            };
            out.reserve(num_elems);
            for b in first_blk..end_blk {
                let blk = &raw[b * 34..(b + 1) * 34];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for &q in &blk[2..34] {
                    out.push((q as i8) as f32 * d);
                }
            }
            true
        }
        10 => {
            // Q2_K (`block_q2_K`, super-block of 256 elems / 84 bytes):
            //   [0..16]  u8 scales[16] - 16 sub-blocks of 16: low nibble = 4-bit scale, high nibble = 4-bit min
            //   [16..80] u8 qs[64]     - 2-bit unsigned quants (2 halves × 32 bytes × 4 shifts)
            //   [80..82] f16 d         - super-block scale for quantized scales
            //   [82..84] f16 dmin      - super-block scale for quantized mins
            if start_elem % 256 != 0 || num_elems % 256 != 0 {
                return false;
            }
            let first_blk = start_elem / 256;
            let n_blks = num_elems / 256;
            let Some(end_blk) = validate_block_range(first_blk, n_blks, 84, raw.len()) else {
                return false;
            };
            out.reserve(num_elems);
            for b in first_blk..end_blk {
                let blk = &raw[b * 84..(b + 1) * 84];
                let scales = &blk[0..16];
                let qs = &blk[16..80];
                let d = f16_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
                for half in 0..2 {
                    let q = &qs[half * 32..(half + 1) * 32];
                    for j in 0..4 {
                        let shift = j * 2;
                        let is = half * 8 + j * 2;
                        let sc0 = scales[is];
                        let dl0 = d * (sc0 & 0x0F) as f32;
                        let ml0 = dmin * (sc0 >> 4) as f32;
                        for &qb in &q[0..16] {
                            out.push(dl0 * ((qb >> shift) & 3) as f32 - ml0);
                        }
                        let sc1 = scales[is + 1];
                        let dl1 = d * (sc1 & 0x0F) as f32;
                        let ml1 = dmin * (sc1 >> 4) as f32;
                        for &qb in &q[16..32] {
                            out.push(dl1 * ((qb >> shift) & 3) as f32 - ml1);
                        }
                    }
                }
            }
            true
        }
        11 => {
            // Q3_K (`block_q3_K`, super-block of 256 elems / 110 bytes):
            //   [0..32]    u8 hmask[32]  - high bit of each 3-bit quant (bit cleared -> -4)
            //   [32..96]   u8 qs[64]     - low 2 bits of each 3-bit quant (2 halves × 32 bytes)
            //   [96..108]  u8 scales[12] - 16 × 6-bit signed scales (`sc - 32`)
            //   [108..110] f16 d         - super-block scale
            if start_elem % 256 != 0 || num_elems % 256 != 0 {
                return false;
            }
            let first_blk = start_elem / 256;
            let n_blks = num_elems / 256;
            let Some(end_blk) = validate_block_range(first_blk, n_blks, 110, raw.len()) else {
                return false;
            };
            const KMASK1: u32 = 0x0303_0303;
            const KMASK2: u32 = 0x0f0f_0f0f;
            out.reserve(num_elems);
            for b in first_blk..end_blk {
                let blk = &raw[b * 110..(b + 1) * 110];
                let hm = &blk[0..32];
                let qs = &blk[32..96];
                let sc_raw = &blk[96..108];
                let d_all = f16_to_f32(u16::from_le_bytes([blk[108], blk[109]]));

                let s0 = u32::from_le_bytes([sc_raw[0], sc_raw[1], sc_raw[2], sc_raw[3]]);
                let s1 = u32::from_le_bytes([sc_raw[4], sc_raw[5], sc_raw[6], sc_raw[7]]);
                let s2 = u32::from_le_bytes([sc_raw[8], sc_raw[9], sc_raw[10], sc_raw[11]]);

                let a0 = (s0 & KMASK2) | ((s2 & KMASK1) << 4);
                let a1 = (s1 & KMASK2) | (((s2 >> 2) & KMASK1) << 4);
                let a2 = ((s0 >> 4) & KMASK2) | (((s2 >> 4) & KMASK1) << 4);
                let a3 = ((s1 >> 4) & KMASK2) | (((s2 >> 6) & KMASK1) << 4);

                let mut scales = [0u8; 16];
                scales[0..4].copy_from_slice(&a0.to_le_bytes());
                scales[4..8].copy_from_slice(&a1.to_le_bytes());
                scales[8..12].copy_from_slice(&a2.to_le_bytes());
                scales[12..16].copy_from_slice(&a3.to_le_bytes());

                for half in 0..2 {
                    let q = &qs[half * 32..(half + 1) * 32];
                    for j in 0..4 {
                        let shift = j * 2;
                        let m = 1u8 << (half * 4 + j);
                        let is = half * 8 + j * 2;
                        let dl0 = d_all * (scales[is] as i32 - 32) as f32;
                        for l in 0..16 {
                            let q3 =
                                ((q[l] >> shift) & 3) as i32 - if (hm[l] & m) != 0 { 0 } else { 4 };
                            out.push(dl0 * q3 as f32);
                        }
                        let dl1 = d_all * (scales[is + 1] as i32 - 32) as f32;
                        for l in 0..16 {
                            let q3 = ((q[l + 16] >> shift) & 3) as i32
                                - if (hm[l + 16] & m) != 0 { 0 } else { 4 };
                            out.push(dl1 * q3 as f32);
                        }
                    }
                }
            }
            true
        }
        12 => {
            // Q4_K (`block_q4_K`, super-block of 256 elems / 144 bytes):
            //   [0..2]   f16 d          - super-block scale for quantized sub-block scales
            //   [2..4]   f16 dmin       - super-block scale for quantized sub-block mins
            //   [4..16]  u8 scales[12]  - 8 × 6-bit sub-block scales + 8 × 6-bit sub-block mins
            //   [16..144] u8 qs[128]    - 4 chunks × 32 bytes (low nibbles = 32 weights w/ sc1/m1;
            //                             high nibbles = next 32 weights w/ sc2/m2)
            if start_elem % 256 != 0 || num_elems % 256 != 0 {
                return false;
            }
            let first_blk = start_elem / 256;
            let n_blks = num_elems / 256;
            let Some(end_blk) = validate_block_range(first_blk, n_blks, 144, raw.len()) else {
                return false;
            };
            out.reserve(num_elems);
            for b in first_blk..end_blk {
                let blk = &raw[b * 144..(b + 1) * 144];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let sc = &blk[4..16];
                let qs = &blk[16..144];
                for chunk in 0..4 {
                    let is = chunk * 2;
                    let (sc1, m1) = get_scale_min_k4(is, sc);
                    let (sc2, m2) = get_scale_min_k4(is + 1, sc);
                    let d1 = d * sc1 as f32;
                    let min1 = dmin * m1 as f32;
                    let d2 = d * sc2 as f32;
                    let min2 = dmin * m2 as f32;
                    let q_slice = &qs[chunk * 32..(chunk + 1) * 32];
                    for &qb in q_slice {
                        out.push(d1 * (qb & 0x0F) as f32 - min1);
                    }
                    for &qb in q_slice {
                        out.push(d2 * (qb >> 4) as f32 - min2);
                    }
                }
            }
            true
        }
        13 => {
            // Q5_K (`block_q5_K`, super-block of 256 elems / 176 bytes):
            //   [0..2]   f16 d          - super-block scale for quantized sub-block scales
            //   [2..4]   f16 dmin       - super-block scale for quantized sub-block mins
            //   [4..16]  u8 scales[12]  - 8 × 6-bit sub-block scales + 8 × 6-bit sub-block mins
            //   [16..48] u8 qh[32]      - high bit of each 5-bit quant (2 bits per 64-elem chunk)
            //   [48..176] u8 qs[128]    - low 4 bits of each 5-bit quant (4 chunks × 32 bytes)
            if start_elem % 256 != 0 || num_elems % 256 != 0 {
                return false;
            }
            let first_blk = start_elem / 256;
            let n_blks = num_elems / 256;
            let Some(end_blk) = validate_block_range(first_blk, n_blks, 176, raw.len()) else {
                return false;
            };
            out.reserve(num_elems);
            for b in first_blk..end_blk {
                let blk = &raw[b * 176..(b + 1) * 176];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let sc = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                for chunk in 0..4 {
                    let is = chunk * 2;
                    let u1 = 1u8 << (chunk * 2);
                    let u2 = 1u8 << (chunk * 2 + 1);
                    let (sc1, m1) = get_scale_min_k4(is, sc);
                    let (sc2, m2) = get_scale_min_k4(is + 1, sc);
                    let d1 = d * sc1 as f32;
                    let min1 = dmin * m1 as f32;
                    let d2 = d * sc2 as f32;
                    let min2 = dmin * m2 as f32;
                    let ql = &qs[chunk * 32..(chunk + 1) * 32];
                    for l in 0..32 {
                        let q = (ql[l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                        out.push(d1 * q as f32 - min1);
                    }
                    for l in 0..32 {
                        let q = (ql[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                        out.push(d2 * q as f32 - min2);
                    }
                }
            }
            true
        }
        14 => {
            // Q6_K (`block_q6_K`, super-block of 256 elems / 210 bytes):
            //   [0..128]   u8 ql[128]    - lower 4 bits of each 6-bit quant (2 halves × 64 B)
            //   [128..192] u8 qh[64]     - upper 2 bits of each 6-bit quant (4 packed per byte)
            //   [192..208] i8 scales[16] - signed 8-bit sub-block scales (1 per 16 weights)
            //   [208..210] f16 d         - super-block scale
            // Each weight is `d * scales[sub] * (q6 - 32)`.
            if start_elem % 256 != 0 || num_elems % 256 != 0 {
                return false;
            }
            let first_blk = start_elem / 256;
            let n_blks = num_elems / 256;
            let Some(end_blk) = validate_block_range(first_blk, n_blks, 210, raw.len()) else {
                return false;
            };
            out.reserve(num_elems);
            let mut tmp = [0.0f32; 256];
            for b in first_blk..end_blk {
                let blk = &raw[b * 210..(b + 1) * 210];
                let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
                for half in 0..2 {
                    let ql = &blk[half * 64..(half + 1) * 64];
                    let qh = &blk[128 + half * 32..128 + (half + 1) * 32];
                    let sc = &blk[192 + half * 8..192 + (half + 1) * 8];
                    let base = half * 128;
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) as i32) - 32;
                        let q2 = (((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32) - 32;
                        let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32) - 32;
                        let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32) - 32;
                        tmp[base + l] = d * (sc[is] as i8) as f32 * q1 as f32;
                        tmp[base + l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                        tmp[base + l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                        tmp[base + l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                    }
                }
                out.extend_from_slice(&tmp);
            }
            true
        }
        15 => {
            // Q8_K (`block_q8_K`, super-block of 256 elems / 292 bytes):
            //   [0..4]    f32 d          - super-block scale
            //   [4..260]  i8 qs[256]     - signed 8-bit quants
            //   [260..292] i16 bsums[16] - group sums (dot-product cache, unused in dequant)
            if start_elem % 256 != 0 || num_elems % 256 != 0 {
                return false;
            }
            let first_blk = start_elem / 256;
            let n_blks = num_elems / 256;
            let Some(end_blk) = validate_block_range(first_blk, n_blks, 292, raw.len()) else {
                return false;
            };
            out.reserve(num_elems);
            for b in first_blk..end_blk {
                let blk = &raw[b * 292..(b + 1) * 292];
                let d = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
                for &q in &blk[4..260] {
                    out.push(d * (q as i8) as f32);
                }
            }
            true
        }
        20 => {
            // IQ4_NL (`block_iq4_nl`, 32 elems / 18 bytes):
            //   [0..2]  f16 d       - block scale
            //   [2..18] u8 qs[16]   - 4-bit nibbles indexed into `KVALUES_IQ4NL`
            // Low nibbles encode elements 0..16, high nibbles encode 16..32.
            if start_elem % 32 != 0 || num_elems % 32 != 0 {
                return false;
            }
            let first_blk = start_elem / 32;
            let n_blks = num_elems / 32;
            let Some(end_blk) = validate_block_range(first_blk, n_blks, 18, raw.len()) else {
                return false;
            };
            out.reserve(num_elems);
            let mut tmp = [0.0f32; 32];
            for b in first_blk..end_blk {
                let blk = &raw[b * 18..(b + 1) * 18];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for j in 0..16 {
                    let byte = blk[2 + j];
                    tmp[j] = d * KVALUES_IQ4NL[(byte & 0x0F) as usize] as f32;
                    tmp[j + 16] = d * KVALUES_IQ4NL[(byte >> 4) as usize] as f32;
                }
                out.extend_from_slice(&tmp);
            }
            true
        }
        28 => {
            // F64: 1 elem / 8 bytes.
            let end_b = match start_elem
                .checked_add(num_elems)
                .and_then(|n| n.checked_mul(8))
            {
                Some(b) if b <= raw.len() => b,
                _ => return false,
            };
            out.reserve(num_elems);
            let mut off = start_elem * 8;
            while off < end_b {
                out.push(f64::from_le_bytes([
                    raw[off],
                    raw[off + 1],
                    raw[off + 2],
                    raw[off + 3],
                    raw[off + 4],
                    raw[off + 5],
                    raw[off + 6],
                    raw[off + 7],
                ]) as f32);
                off += 8;
            }
            true
        }
        _ => false,
    }
}

/// Unpacks the 6-bit `(scale, min)` pair for sub-block `j` (`0..8`) from a 12-byte GGML `Q4_K`
/// `scales` array: sub-blocks `0..4` occupy the lower 6 bits of `q[0..4]` and `q[4..8]`, while
/// sub-blocks `4..8` combine the low/high nibbles of `q[8..12]` with the top 2 bits of `q[0..8]`.
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scanners::gguf::ggml_type_info;
    use crate::scanners::safetensors::parse_safetensors_header;

    fn encode_f16(val: f32) -> u16 {
        let bits = val.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let frac = bits & 0x007F_FFFF;
        if exp == 0xFF {
            return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
        }
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            return sign | 0x7C00;
        }
        if new_exp <= 0 {
            if new_exp < -10 {
                return sign;
            }
            let mant = (frac | 0x0080_0000) >> (14 - new_exp);
            return sign | (mant as u16);
        }
        sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16)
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

    #[test]
    fn dequantize_gguf_rejects_overflowing_ranges_without_panicking() {
        let tiny = [0u8; 320];
        let mut out = Vec::new();
        for type_id in [2u32, 3, 6, 7, 8, 10, 11, 12, 13, 14, 15, 20] {
            assert!(gguf_can_dequantize(type_id));
            let blk = if (10..=15).contains(&type_id) {
                256
            } else {
                32
            };
            let huge_start = (usize::MAX / blk) * blk;
            assert!(!dequantize_gguf_elements(
                &tiny, type_id, huge_start, blk, &mut out
            ));
            assert!(!dequantize_gguf_elements(
                &tiny, type_id, 0, huge_start, &mut out
            ));
            assert!(out.is_empty());
        }
    }

    #[test]
    fn exact_dequantizers_for_q2k_q3k_q5k_q8k_iq4nl_and_f64() {
        let mut out = Vec::new();

        // 1. Q2_K (type 10, 256 elems, 84 bytes):
        //    scales[0] = (min=2 << 4) | (sc=3) => d1 = 0.5*3 = 1.5, ml1 = 0.25*2 = 0.5.
        //    qs[0] = 0b00_00_00_10 => shift=0 elem 0 has q=2 => 1.5*2 - 0.5 = 2.5.
        let mut q2k = [0u8; 84];
        q2k[0] = (2 << 4) | 3;
        q2k[1] = (1 << 4) | 4; // sub-block 1 (elems 16..32): dl=2.0, ml=0.25
        q2k[16] = 0x02; // elem 0 -> q=2
        q2k[32] = 0x03; // elem 16 -> q=3 -> 2.0*3 - 0.25 = 5.75
        q2k[80..82].copy_from_slice(&encode_f16(0.5).to_le_bytes());
        q2k[82..84].copy_from_slice(&encode_f16(0.25).to_le_bytes());
        assert!(dequantize_gguf_elements(&q2k, 10, 0, 256, &mut out));
        assert_eq!(out.len(), 256);
        assert!((out[0] - 2.5).abs() < 1e-4, "q2k[0]={}", out[0]);
        assert!((out[16] - 5.75).abs() < 1e-4, "q2k[16]={}", out[16]);

        // 2. Q3_K (type 11, 256 elems, 110 bytes):
        //    Set sub-block 0 scale to 35 (signed sc - 32 = +3) -> low nibble=3 in scales[0], top bits=2 in scales[8] -> 3 | (2<<4) = 35.
        //    Set d = 0.5 -> dl0 = 1.5.
        //    elem 0: qs[0] low 2 bits = 2, hmask[0] bit 0 = 1 -> q3 = 2 - 0 = +2 -> 1.5 * 2 = 3.0.
        //    elem 1: qs[1] low 2 bits = 1, hmask[1] bit 0 = 0 -> q3 = 1 - 4 = -3 -> 1.5 * -3 = -4.5.
        let mut q3k = [0u8; 110];
        q3k[0] = 0x01; // hmask[0] bit 0 set
        q3k[32] = 0x02; // qs[0] = 2
        q3k[33] = 0x01; // qs[1] = 1
        q3k[96] = 0x03; // scales[0] low nibble = 3
        q3k[104] = 0x02; // scales[8] bits 0..1 = 2 -> 3 + 32 = 35 -> 35 - 32 = +3
        q3k[108..110].copy_from_slice(&encode_f16(0.5).to_le_bytes());
        assert!(dequantize_gguf_elements(&q3k, 11, 0, 256, &mut out));
        assert_eq!(out.len(), 256);
        assert!((out[0] - 3.0).abs() < 1e-4, "q3k[0]={}", out[0]);
        assert!((out[1] + 4.5).abs() < 1e-4, "q3k[1]={}", out[1]);

        // 3. Q5_K (type 13, 256 elems, 176 bytes):
        //    d = 0.5, dmin = 0.25, scales[0] = 4 (sc1=4 -> d1=2.0), scales[4] = 2 (m1=2 -> min1=0.5).
        //    scales[1] = 2 (sc2=2 -> d2=1.0), scales[5] = 0 (min2=0.0).
        //    qh[0] = 0x03 (bit 0 set for elem 0, bit 1 set for elem 32).
        //    qs[0] = 0x53 (low nibble = 3 -> q=3+16=19 -> 2.0*19 - 0.5 = 37.5;
        //                  high nibble = 5 -> q=5+16=21 -> 1.0*21 - 0.0 = 21.0).
        let mut q5k = [0u8; 176];
        q5k[0..2].copy_from_slice(&encode_f16(0.5).to_le_bytes());
        q5k[2..4].copy_from_slice(&encode_f16(0.25).to_le_bytes());
        q5k[4] = 4;
        q5k[5] = 2;
        q5k[8] = 2;
        q5k[16] = 0x03;
        q5k[48] = 0x53;
        assert!(dequantize_gguf_elements(&q5k, 13, 0, 256, &mut out));
        assert_eq!(out.len(), 256);
        assert!((out[0] - 37.5).abs() < 1e-4, "q5k[0]={}", out[0]);
        assert!((out[32] - 21.0).abs() < 1e-4, "q5k[32]={}", out[32]);

        // 4. Q8_K (type 15, 256 elems, 292 bytes): d=0.25f32, qs[0]=12, qs[1]=-8.
        let mut q8k = [0u8; 292];
        q8k[0..4].copy_from_slice(&0.25f32.to_le_bytes());
        q8k[4] = 12u8;
        q8k[5] = (-8i8) as u8;
        assert!(dequantize_gguf_elements(&q8k, 15, 0, 256, &mut out));
        assert_eq!(out.len(), 256);
        assert!((out[0] - 3.0).abs() < 1e-6);
        assert!((out[1] + 2.0).abs() < 1e-6);

        // 5. IQ4_NL (type 20, 32 elems, 18 bytes): d=0.5, qs[0]=0xF0 (lo=0 -> -127*0.5=-63.5, hi=15 -> 113*0.5=56.5).
        let mut iq4 = [0u8; 18];
        iq4[0..2].copy_from_slice(&encode_f16(0.5).to_le_bytes());
        iq4[2] = 0xF0;
        assert!(dequantize_gguf_elements(&iq4, 20, 0, 32, &mut out));
        assert_eq!(out.len(), 32);
        assert!((out[0] + 63.5).abs() < 1e-4);
        assert!((out[16] - 56.5).abs() < 1e-4);

        // 6. F64 (type 28, 1 elem, 8 bytes).
        assert!(gguf_can_dequantize(28));
        let mut f64_raw = Vec::new();
        f64_raw.extend_from_slice(&3.5f64.to_le_bytes());
        f64_raw.extend_from_slice(&(-7.25f64).to_le_bytes());
        assert!(dequantize_gguf_elements(&f64_raw, 28, 0, 2, &mut out));
        assert_eq!(out, vec![3.5f32, -7.25f32]);
    }

    #[test]
    fn separate_gguf_d_and_m_distributions_catch_d_spike_masked_by_large_m() {
        // Construct 128 Q4_1 blocks (20 bytes each):
        // - `d` is ~0.01 everywhere EXCEPT block 50 where `d` spikes to 1.0 (100x median `d`!).
        // - `m` is ~1.0 everywhere (so pooling `d` and `m` together yields median ~0.5, MAD ~0.49,
        //   completely masking `d = 1.0`!). Separate MAD per slot MUST catch it!
        let mut q4_1 = vec![0u8; 128 * 20];
        let d_normal = encode_f16(0.01);
        let d_spike = encode_f16(1.0);
        let m_large = encode_f16(1.0);
        for blk in 0..128 {
            let d = if blk == 50 { d_spike } else { d_normal };
            q4_1[blk * 20..blk * 20 + 2].copy_from_slice(&d.to_le_bytes());
            q4_1[blk * 20 + 2..blk * 20 + 4].copy_from_slice(&m_large.to_le_bytes());
        }
        let entry = GgufTensorEntry {
            name: "blk.2.ffn_up.weight".to_string(),
            dims: vec![128 * 32],
            ggml_type: ggml_type_info(3), // Q4_1
            rel_offset: 0,
            byte_len: q4_1.len() as u64,
        };
        let findings = analyze_gguf_quant_scales(&q4_1, &entry, 0, "bimodal.gguf");
        assert!(
            findings
                .iter()
                .any(|f| f.rule_id == "QK-QUANT-001" && f.evidence.contains("field 'd'")),
            "expected separated `d` slot spike finding despite large `m`: {:?}",
            findings
        );
    }

    #[test]
    fn tight_gptq_g_idx_validation_against_paired_scales_and_mlx_hint_disambiguation() {
        // 1. GPTQ `scales` has shape [4, 64] -> valid group indices are 0..4 (0..=3).
        //    Clean `g_idx` in 0..4 -> 0 findings; `g_idx` containing 4 (OOB!) -> QK-QUANT-001!
        let scales = vec![0.05f32; 4 * 64];
        let mut scales_b = Vec::with_capacity(scales.len() * 4);
        for s in scales {
            scales_b.extend_from_slice(&s.to_le_bytes());
        }

        let mut clean_gidx = Vec::new();
        let mut bad_gidx = Vec::new();
        for i in 0..128i32 {
            clean_gidx.extend_from_slice(&(i % 4).to_le_bytes());
            let v = if i == 99 { 4 } else { i % 4 };
            bad_gidx.extend_from_slice(&v.to_le_bytes());
        }

        let clean_st = build_st(&[
            (
                "model.layers.0.mlp.down_proj.scales",
                "F32",
                vec![4, 64],
                scales_b.clone(),
            ),
            (
                "model.layers.0.mlp.down_proj.g_idx",
                "I32",
                vec![128],
                clean_gidx,
            ),
        ]);
        let (ch, _) = parse_safetensors_header(&clean_st, Some(clean_st.len() as u64), "c.st");
        assert!(
            analyze_safetensors_quant_tensors_with_hint(&clean_st, &ch.unwrap(), "c.st", None)
                .is_empty()
        );

        let bad_st = build_st(&[
            (
                "model.layers.0.mlp.down_proj.scales",
                "F32",
                vec![4, 64],
                scales_b,
            ),
            (
                "model.layers.0.mlp.down_proj.g_idx",
                "I32",
                vec![128],
                bad_gidx,
            ),
        ]);
        let (bh, _) = parse_safetensors_header(&bad_st, Some(bad_st.len() as u64), "b.st");
        let f_bad =
            analyze_safetensors_quant_tensors_with_hint(&bad_st, &bh.unwrap(), "b.st", None);
        assert!(
            f_bad
                .iter()
                .any(|f| f.rule_id == "QK-QUANT-001" && f.evidence.contains("0..4")),
            "expected tight GPTQ g_idx bound check 0..4: {:?}",
            f_bad
        );

        // 2. MLX disambiguation: `words_per_group = 16` is ambiguous between `8-bit gs=64`
        //    and `4-bit gs=128`; providing `hint_bits = Some(4)` or `hint_group_size = Some(128)`
        //    MUST resolve cleanly to `(bits=4, group_size=128, cols=256)`!
        let w_raw = vec![0u8; 4 * 32 * 4]; // rows=4, packed_cols=32, num_groups=2 -> words_per_group=16
        let s_raw = vec![0u8; 4 * 2 * 4];
        let b_raw = vec![0u8; 4 * 2 * 4];
        let spec_default = resolve_mlx_quant_spec(
            &[4, 32],
            &w_raw,
            &[4, 2],
            FloatDtype::F32,
            &s_raw,
            &[4, 2],
            FloatDtype::F32,
            &b_raw,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            (
                spec_default.bits,
                spec_default.group_size,
                spec_default.cols
            ),
            (8, 64, 128)
        );

        let spec_hint_bits = resolve_mlx_quant_spec(
            &[4, 32],
            &w_raw,
            &[4, 2],
            FloatDtype::F32,
            &s_raw,
            &[4, 2],
            FloatDtype::F32,
            &b_raw,
            None,
            Some(4),
            None,
        )
        .unwrap();
        assert_eq!(
            (
                spec_hint_bits.bits,
                spec_hint_bits.group_size,
                spec_hint_bits.cols
            ),
            (4, 128, 256)
        );
    }

    #[test]
    fn resolve_mlx_quant_spec_rejects_overflowing_shapes() {
        let empty = [0u8; 0];
        assert!(resolve_mlx_quant_spec(
            &[usize::MAX, 8],
            &empty,
            &[usize::MAX, 1],
            FloatDtype::F32,
            &empty,
            &[usize::MAX, 1],
            FloatDtype::F32,
            &empty,
            None,
            None,
            None,
        )
        .is_none());
    }
}
