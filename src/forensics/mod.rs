//! Deep zero-execution weight-space forensics for open-weight AI models.
//!
//! All analyzers in this module inspect raw tensor bytes directly via read-only memory
//! mapping (`crate::io_util::mmap_readonly`) without loading weights into a Python runtime,
//! executing model code, or requiring a GPU.
//!
//! ## Forensics Pipeline
//! - [`dtype`]: Zero-copy IEEE-754 (`F32`, `F16`, `F64`), `BF16`, and OCP FP8 (`F8_E4M3`,
//!   `F8_E5M2`) element codecs.
//! - [`stego`]: Multi-window mantissa LSB steganography extraction (`QK-STEG-001`),
//!   Shannon entropy collapse, and 1-bit LSB transition autocorrelation (`QK-STEG-002`).
//! - [`weights`]: Streaming tensor moment estimation, cross-layer peer-group MAD outlier
//!   analysis (`QK-WGT-001`), row-norm trigger-neuron spikes (`QK-WGT-004`), and vocabulary
//!   embedding norm/coordinate-spike detection (`QK-WGT-002`, `QK-WGT-004`).
//! - [`trigger_mining`]: Static weight-to-token trigger alignment (`QK-WGT-005`) and untied
//!   `embed_tokens` vs `lm_head` amplification asymmetry (`QK-WGT-006`), including across
//!   sharded Safetensors checkpoints via [`cross_shard_safetensors_forensics`].
//! - [`quant`]: GGUF block-scale (separated `d` vs `m`/`dmin`), GPTQ/AWQ `g_idx`/`scales`,
//!   and Apple MLX affine `scales`/`biases` integrity checks (`QK-QUANT-001`), plus pure-Rust
//!   exact dequantizers across all major GGML K-quants, `IQ4_NL`, and MLX formats.
//! - [`lora`]: Factored Gram-matrix spectral dominance, Shannon effective rank, DoRA
//!   magnitude-vector, and per-module cross-layer norm forensics (`QK-LORA-001`).
//! - [`diff`]: Multi-format and cross-format (`Safetensors`, `GGUF`, `MLX`, `PyTorch ZIP`)
//!   base-model surgical diffing (`QK-DIFF-001`..`004`) with architecture-aware RoPE Q/K
//!   unpermutation and streaming randomized SVD sketching.
//!
//! ## Anti-False-Positive Design
//! Every statistical detector relies on robust location/scale estimators (median and MAD
//! modified Z-scores), sparsity caps (ensuring natural heavy-tailed weight distributions are
//! never flagged as targeted backdoors), and boundary-layer tolerance for transformer input
//! and output layers.

/// Multi-format and cross-format zero-execution base-model diffing (`QK-DIFF-001`..`004`).
pub mod diff;
/// Pure-Rust IEEE-754 (`F32`, `F16`, `F64`), `BF16`, and OCP FP8 zero-copy floating-point codecs.
pub mod dtype;
/// Factored Gram-matrix spectral dominance, Shannon effective rank, and DoRA forensics (`QK-LORA-001`).
pub mod lora;
/// Quantization parameter integrity checks (`QK-QUANT-001`) and exact GGUF / Apple MLX dequantizers.
pub mod quant;
/// Mantissa LSB steganography (`QK-STEG-001`) and entropy/transition anomaly (`QK-STEG-002`) detectors.
pub mod stego;
/// Static weight-to-token trigger mining (`QK-WGT-005`) and untied `lm_head` asymmetry (`QK-WGT-006`).
pub mod trigger_mining;
/// Streaming tensor statistics, peer-layer outliers (`QK-WGT-001`), and embedding outliers (`QK-WGT-002`/`004`).
pub mod weights;

use crate::forensics::dtype::FloatDtype;
use crate::forensics::lora::analyze_lora_safetensors;
use crate::forensics::quant::{
    analyze_gguf_quant_scales, analyze_safetensors_quant_tensors_with_hint,
    dequantize_gguf_elements, dequantize_mlx_matrix, gguf_can_dequantize, resolve_mlx_quant_spec,
};
use crate::forensics::trigger_mining::{
    analyze_safetensors_trigger_alignment_with_hint, is_early_trigger_projection, is_input_embed,
    is_output_head, run_trigger_mining_and_asymmetry, TensorSliceRef,
};
use crate::forensics::weights::{
    analyze_embedding_outliers, analyze_peer_layer_outliers, analyze_tensor_slice,
};
use crate::io_util::mmap_readonly;
use crate::scanners::gguf::ParsedGgufHeader;
use crate::scanners::safetensors::{ParsedSafetensorsHeader, SafetensorEntry};
use crate::types::{Finding, QuantConfigHint, TensorStats};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// Maximum number of elements dequantized into a dense `f32` buffer for a single quantized
/// tensor (~64 MiB in FP32) to prevent excessive memory consumption on 70B+ checkpoints.
pub(crate) const MAX_DEQUANT_ELEMS: usize = 16 * 1024 * 1024;

/// Runs deep zero-execution forensics on a `.safetensors` file via parallel read-only memory mapping.
///
/// Delegates to [`deep_scan_safetensors_with_hint`] with `quant_hint = None`.
pub fn deep_scan_safetensors(
    path: &Path,
    header: &ParsedSafetensorsHeader,
    display_loc: &str,
    max_sample_bytes: usize,
    vocab: &HashMap<usize, String>,
    adapter_config_path: Option<&Path>,
) -> (usize, Vec<TensorStats>, Vec<Finding>) {
    deep_scan_safetensors_with_hint(
        path,
        header,
        display_loc,
        max_sample_bytes,
        vocab,
        adapter_config_path,
        None,
    )
}

/// Config-aware deep zero-execution forensics on a `.safetensors` file via parallel read-only
/// memory mapping.
///
/// Executes per-tensor steganography, streaming distribution statistics, and embedding outlier
/// detection in parallel across all tensors, followed by LoRA/DoRA spectral forensics,
/// config-aware static weight-to-token trigger mining, and GPTQ/AWQ/MLX quantization parameter
/// auditing.
///
/// Returns `(tensors_analyzed, tensor_stats, findings)`. Callers scanning sharded directories
/// should collect `tensor_stats` across all shards for [`weights::analyze_peer_layer_outliers`]
/// and invoke [`cross_shard_safetensors_forensics`] for cross-shard trigger/head alignment.
#[allow(clippy::too_many_arguments)]
pub fn deep_scan_safetensors_with_hint(
    path: &Path,
    header: &ParsedSafetensorsHeader,
    display_loc: &str,
    max_sample_bytes: usize,
    vocab: &HashMap<usize, String>,
    adapter_config_path: Option<&Path>,
    quant_hint: Option<&QuantConfigHint>,
) -> (usize, Vec<TensorStats>, Vec<Finding>) {
    let Ok(mmap) = mmap_readonly(path) else {
        return (0, Vec::new(), Vec::new());
    };

    // Parallel per-tensor streaming steganography, statistics, and embedding trigger forensics.
    let per_tensor: Vec<(Option<TensorStats>, Vec<Finding>)> = header
        .tensors
        .par_iter()
        .map(|t| {
            let (Some(abs_start), Some(abs_end)) = (
                header.data_start.checked_add(t.rel_start),
                header.data_start.checked_add(t.rel_end),
            ) else {
                return (None, Vec::new());
            };
            let (Ok(start_idx), Ok(end_idx)) =
                (usize::try_from(abs_start), usize::try_from(abs_end))
            else {
                return (None, Vec::new());
            };
            if end_idx > mmap.len() || end_idx <= start_idx {
                return (None, Vec::new());
            }
            let slice = &mmap[start_idx..end_idx];
            let (stats, mut f) = analyze_tensor_slice(
                slice,
                &t.name,
                &t.dtype,
                &t.shape,
                abs_start,
                display_loc,
                max_sample_bytes,
            );
            f.extend(analyze_embedding_outliers(
                slice,
                &t.name,
                &t.dtype,
                &t.shape,
                abs_start,
                display_loc,
                vocab,
            ));
            (stats, f)
        })
        .collect();

    let mut all_stats = Vec::with_capacity(per_tensor.len());
    let mut findings = Vec::new();
    for (st, f) in per_tensor {
        if let Some(s) = st {
            all_stats.push(s);
        }
        findings.extend(f);
    }

    // LoRA / PEFT / Kohya / DoRA spectral dominance forensics (if this file holds adapter weights).
    findings.extend(analyze_lora_safetensors(
        &mmap,
        header,
        adapter_config_path,
        display_loc,
    ));

    // Static weight-to-token trigger mining (QK-WGT-005) & untied lm_head asymmetry (QK-WGT-006).
    findings.extend(analyze_safetensors_trigger_alignment_with_hint(
        &mmap,
        header,
        vocab,
        display_loc,
        quant_hint,
    ));

    // GPTQ / AWQ / MLX quantization scale, bias, & g_idx forensics (QK-QUANT-001).
    findings.extend(analyze_safetensors_quant_tensors_with_hint(
        &mmap,
        header,
        display_loc,
        quant_hint,
    ));

    // Peer-layer outlier detection can also run across sharded files at the directory level,
    // so return `all_stats` for the caller to aggregate across shards.
    (header.tensors.len(), all_stats, findings)
}

/// Runs cross-shard static weight-to-token trigger mining (`QK-WGT-005`) and untied
/// `embed_tokens` vs `lm_head` amplification asymmetry forensics (`QK-WGT-006`) across a
/// sharded `.safetensors` checkpoint.
///
/// In multi-shard 7B–70B checkpoints, `model.embed_tokens.weight` commonly resides in shard 1
/// while early-layer projections or untied `lm_head.weight` reside in shards `2..N`. This
/// function scans headers across all shards, maps **only** the shards containing `embed_tokens`
/// and cross-shard targets (plus any Apple MLX `scales`/`biases` companions) via
/// [`mmap_readonly`], and runs [`run_trigger_mining_and_asymmetry`] exclusively on targets that
/// live on a different shard than `embed_tokens` (avoiding duplicate findings already reported
/// by per-shard [`deep_scan_safetensors_with_hint`]).
pub fn cross_shard_safetensors_forensics(
    shard_paths: &[(PathBuf, ParsedSafetensorsHeader)],
    vocab: &HashMap<usize, String>,
    quant_hint: Option<&QuantConfigHint>,
    display_root: &str,
) -> Vec<Finding> {
    if shard_paths.len() < 2 {
        return Vec::new();
    }

    // Build global index of `(shard_idx, tensor_idx)` by tensor name so MLX companions resolve
    // even if a shard split separates a weight from its scales/biases.
    let mut global_index: HashMap<&str, (usize, usize)> = HashMap::new();
    let mut embed_loc: Option<(usize, usize)> = None;

    for (s_idx, (_, hdr)) in shard_paths.iter().enumerate() {
        for (t_idx, t) in hdr.tensors.iter().enumerate() {
            global_index.insert(t.name.as_str(), (s_idx, t_idx));
            if embed_loc.is_none()
                && t.shape.len() == 2
                && is_input_embed(&t.name)
                && (FloatDtype::parse(&t.dtype).is_some() || t.dtype == "U32")
            {
                embed_loc = Some((s_idx, t_idx));
            }
        }
    }

    let Some((embed_shard_idx, embed_t_idx)) = embed_loc else {
        return Vec::new();
    };

    // Collect `lm_head` and early-layer projection targets living on DIFFERENT shards than `embed`.
    let mut target_locs: Vec<(usize, usize)> = Vec::new();
    for (s_idx, (_, hdr)) in shard_paths.iter().enumerate() {
        if s_idx == embed_shard_idx {
            continue;
        }
        for (t_idx, t) in hdr.tensors.iter().enumerate() {
            if t.shape.len() != 2 {
                continue;
            }
            if (is_output_head(&t.name) || is_early_trigger_projection(&t.name))
                && (FloatDtype::parse(&t.dtype).is_some() || t.dtype == "U32")
            {
                target_locs.push((s_idx, t_idx));
            }
        }
    }

    if target_locs.is_empty() {
        return Vec::new();
    }

    // Determine minimal set of shards to memory-map.
    let mut selected_locs = Vec::with_capacity(1 + target_locs.len());
    selected_locs.push((embed_shard_idx, embed_t_idx));
    selected_locs.extend(target_locs);

    let mut needed_shards: HashSet<usize> = HashSet::new();
    for &(s_idx, t_idx) in &selected_locs {
        needed_shards.insert(s_idx);
        let t = &shard_paths[s_idx].1.tensors[t_idx];
        if t.dtype == "U32" {
            if let Some(prefix) = t.name.strip_suffix(".weight") {
                if let Some(&(sc_s, _)) = global_index.get(format!("{}.scales", prefix).as_str()) {
                    needed_shards.insert(sc_s);
                }
                if let Some(&(bi_s, _)) = global_index.get(format!("{}.biases", prefix).as_str()) {
                    needed_shards.insert(bi_s);
                }
            }
        }
    }

    let mut mmaps: HashMap<usize, memmap2::Mmap> = HashMap::with_capacity(needed_shards.len());
    for s_idx in needed_shards {
        if let Ok(mm) = mmap_readonly(&shard_paths[s_idx].0) {
            mmaps.insert(s_idx, mm);
        }
    }

    let slice_entry = |s_idx: usize, entry: &SafetensorEntry| -> Option<(u64, &[u8])> {
        let mm = mmaps.get(&s_idx)?;
        let hdr = &shard_paths[s_idx].1;
        let s_u64 = hdr.data_start.checked_add(entry.rel_start)?;
        let e_u64 = hdr.data_start.checked_add(entry.rel_end)?;
        let s = usize::try_from(s_u64).ok()?;
        let e = usize::try_from(e_u64).ok()?;
        if s < e && e <= mm.len() {
            Some((s_u64, &mm[s..e]))
        } else {
            None
        }
    };

    let hint_bits = quant_hint.and_then(|h| h.bits.map(|b| b as usize));
    let hint_gs = quant_hint.and_then(|h| h.group_size);

    let mut owned_mlx: Vec<(&str, usize, usize, u64, Vec<u8>)> = Vec::new();
    let mut slices: Vec<TensorSliceRef<'_>> = Vec::with_capacity(selected_locs.len());

    for &(s_idx, t_idx) in &selected_locs {
        let t = &shard_paths[s_idx].1.tensors[t_idx];
        let Some((abs_offset, raw)) = slice_entry(s_idx, t) else {
            continue;
        };

        if let Some(dt) = FloatDtype::parse(&t.dtype) {
            let Some(req) = t.shape[0]
                .checked_mul(t.shape[1])
                .and_then(|n| n.checked_mul(dt.elem_bytes()))
            else {
                continue;
            };
            if req == 0 || req > raw.len() {
                continue;
            }
            slices.push(TensorSliceRef {
                name: &t.name,
                dtype: dt,
                rows: t.shape[0],
                cols: t.shape[1],
                raw,
                abs_offset,
            });
        } else if t.dtype == "U32" {
            let Some(prefix) = t.name.strip_suffix(".weight") else {
                continue;
            };
            let (Some(&(sc_s, sc_ti)), Some(&(bi_s, bi_ti))) = (
                global_index.get(format!("{}.scales", prefix).as_str()),
                global_index.get(format!("{}.biases", prefix).as_str()),
            ) else {
                continue;
            };
            let sc_t = &shard_paths[sc_s].1.tensors[sc_ti];
            let bi_t = &shard_paths[bi_s].1.tensors[bi_ti];
            let (Some(sc_dt), Some(bi_dt)) = (
                FloatDtype::parse(&sc_t.dtype),
                FloatDtype::parse(&bi_t.dtype),
            ) else {
                continue;
            };
            let (Some((_, sc_raw)), Some((_, bi_raw))) =
                (slice_entry(sc_s, sc_t), slice_entry(bi_s, bi_t))
            else {
                continue;
            };
            let spec_opt = resolve_mlx_quant_spec(
                &t.shape,
                raw,
                &sc_t.shape,
                sc_dt,
                sc_raw,
                &bi_t.shape,
                bi_dt,
                bi_raw,
                None,
                hint_bits,
                hint_gs,
            )
            .or_else(|| {
                if (hint_bits.is_some() || hint_gs.is_some())
                    && (is_input_embed(&t.name) || is_output_head(&t.name))
                {
                    resolve_mlx_quant_spec(
                        &t.shape,
                        raw,
                        &sc_t.shape,
                        sc_dt,
                        sc_raw,
                        &bi_t.shape,
                        bi_dt,
                        bi_raw,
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
                    owned_mlx.push((&t.name, spec.rows, spec.cols, abs_offset, raw_f32));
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

    if slices.len() < 2 {
        return Vec::new();
    }

    run_trigger_mining_and_asymmetry(&slices, vocab, display_root)
}

/// Runs deep zero-execution forensics on a `.gguf` file via parallel read-only memory mapping.
///
/// Executes per-tensor steganography, streaming statistics, embedding outlier checks, and GGUF
/// quantized block-scale auditing in parallel, followed by cross-layer peer outlier analysis
/// and static trigger mining / untied `lm_head` asymmetry checks across both floating-point
/// and dequantizable GGML tensors.
///
/// Returns `(tensors_analyzed, findings)`.
pub fn deep_scan_gguf(
    path: &Path,
    header: &ParsedGgufHeader,
    display_loc: &str,
    max_sample_bytes: usize,
) -> (usize, Vec<Finding>) {
    let Ok(mmap) = mmap_readonly(path) else {
        return (0, Vec::new());
    };

    let per_tensor: Vec<(Option<TensorStats>, Vec<Finding>)> = header
        .tensors
        .par_iter()
        .map(|t| {
            let Some(abs_start) = header.data_start.checked_add(t.rel_offset) else {
                return (None, Vec::new());
            };
            let Some(abs_end) = abs_start.checked_add(t.byte_len) else {
                return (None, Vec::new());
            };
            let (Ok(start_idx), Ok(end_idx)) =
                (usize::try_from(abs_start), usize::try_from(abs_end))
            else {
                return (None, Vec::new());
            };
            if t.byte_len == 0 || end_idx > mmap.len() || start_idx >= end_idx {
                return (None, Vec::new());
            }
            let slice = &mmap[start_idx..end_idx];

            // GGUF records 2D tensor dimensions in column-major order `[cols, rows]`
            // (contiguous inner axis first). Reverse to logical row-major `[rows, cols]`
            // so per-row norm spike analysis inspects true neuron/embedding rows.
            let logical_shape: Vec<usize> = if t.dims.len() == 2 {
                vec![t.dims[1], t.dims[0]]
            } else {
                t.dims.clone()
            };

            let (stats, mut f) = analyze_tensor_slice(
                slice,
                &t.name,
                t.ggml_type.name,
                &logical_shape,
                abs_start,
                display_loc,
                max_sample_bytes,
            );
            f.extend(analyze_embedding_outliers(
                slice,
                &t.name,
                t.ggml_type.name,
                &logical_shape,
                abs_start,
                display_loc,
                &header.vocab,
            ));
            f.extend(analyze_gguf_quant_scales(slice, t, abs_start, display_loc));
            (stats, f)
        })
        .collect();

    let mut all_stats = Vec::with_capacity(per_tensor.len());
    let mut findings = Vec::new();
    for (st, f) in per_tensor {
        if let Some(s) = st {
            all_stats.push(s);
        }
        findings.extend(f);
    }

    findings.extend(analyze_peer_layer_outliers(&all_stats, display_loc));

    // Static trigger mining & untied lm_head asymmetry on both float and quantized GGUF tensors.
    let mut gguf_slices: Vec<TensorSliceRef<'_>> = Vec::new();
    let mut gguf_deq: Vec<(&str, usize, usize, u64, Vec<u8>)> = Vec::new();
    for t in &header.tensors {
        if t.dims.len() != 2 || t.byte_len == 0 {
            continue;
        }
        let Some(abs_start) = header.data_start.checked_add(t.rel_offset) else {
            continue;
        };
        let Some(abs_end) = abs_start.checked_add(t.byte_len) else {
            continue;
        };
        let (Ok(start_idx), Ok(end_idx)) = (usize::try_from(abs_start), usize::try_from(abs_end))
        else {
            continue;
        };
        if end_idx > mmap.len() || start_idx >= end_idx {
            continue;
        }
        let slice = &mmap[start_idx..end_idx];
        // In GGUF, `dims[0]` is the contiguous inner dimension (`cols`) and `dims[1]` is `rows`.
        let rows = t.dims[1];
        let cols = t.dims[0];
        if let Some(dt) = FloatDtype::parse(t.ggml_type.name) {
            gguf_slices.push(TensorSliceRef {
                name: &t.name,
                dtype: dt,
                rows,
                cols,
                raw: slice,
                abs_offset: abs_start,
            });
        } else if gguf_can_dequantize(t.ggml_type.id)
            && (is_input_embed(&t.name)
                || is_output_head(&t.name)
                || is_early_trigger_projection(&t.name))
        {
            let Some(total_elems) = rows.checked_mul(cols) else {
                continue;
            };
            if total_elems > 0 && total_elems <= MAX_DEQUANT_ELEMS {
                let mut vals = Vec::new();
                if dequantize_gguf_elements(slice, t.ggml_type.id, 0, total_elems, &mut vals) {
                    let mut raw_f32 = Vec::with_capacity(vals.len() * 4);
                    for v in vals {
                        raw_f32.extend_from_slice(&v.to_le_bytes());
                    }
                    gguf_deq.push((&t.name, rows, cols, abs_start, raw_f32));
                }
            }
        }
    }
    for (name, rows, cols, abs_offset, raw_vec) in &gguf_deq {
        gguf_slices.push(TensorSliceRef {
            name,
            dtype: FloatDtype::F32,
            rows: *rows,
            cols: *cols,
            raw: raw_vec.as_slice(),
            abs_offset: *abs_offset,
        });
    }
    if !gguf_slices.is_empty() {
        findings.extend(run_trigger_mining_and_asymmetry(
            &gguf_slices,
            &header.vocab,
            display_loc,
        ));
    }

    (header.tensors.len(), findings)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scanners::safetensors::parse_safetensors_header;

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

    #[test]
    fn cross_shard_forensics_detects_lm_head_asymmetry_and_early_proj_trigger_across_shards() {
        let mut rng = TestRng(0xCAFE_1337_9001);
        let vocab_size = 256usize;
        let hidden_dim = 32usize;

        let mut emb: Vec<f32> = (0..vocab_size * hidden_dim)
            .map(|_| rng.normal(0.05))
            .collect();
        let mut lm_head: Vec<f32> = (0..vocab_size * hidden_dim)
            .map(|_| rng.normal(0.05))
            .collect();
        let mut gate: Vec<f32> = (0..64 * hidden_dim).map(|_| rng.normal(0.05)).collect();

        // Wire token #91 ("shard_trigger_kw") to early-layer neuron #10 in shard 2.
        for d in 0..hidden_dim {
            let dir = if d % 2 == 0 { 0.4 } else { -0.4 };
            emb[91 * hidden_dim + d] = dir;
            gate[10 * hidden_dim + d] = dir * 2.5;
        }
        // Amplify output token #150 ("shard_pwn_target") in untied lm_head in shard 2.
        for d in 0..hidden_dim {
            lm_head[150 * hidden_dim + d] = 1.6;
        }

        let dir = tempfile::tempdir().unwrap();
        let shard1_path = dir.path().join("model-00001-of-00002.safetensors");
        let shard2_path = dir.path().join("model-00002-of-00002.safetensors");

        let shard1_bytes = build_st(&[(
            "model.embed_tokens.weight",
            "F32",
            vec![vocab_size, hidden_dim],
            f32_bytes(&emb),
        )]);
        let shard2_bytes = build_st(&[
            (
                "lm_head.weight",
                "F32",
                vec![vocab_size, hidden_dim],
                f32_bytes(&lm_head),
            ),
            (
                "model.layers.0.mlp.gate_proj.weight",
                "F32",
                vec![64, hidden_dim],
                f32_bytes(&gate),
            ),
        ]);

        std::fs::write(&shard1_path, &shard1_bytes).unwrap();
        std::fs::write(&shard2_path, &shard2_bytes).unwrap();

        let (h1, _) = parse_safetensors_header(
            &shard1_bytes,
            Some(shard1_bytes.len() as u64),
            "shard1.safetensors",
        );
        let (h2, _) = parse_safetensors_header(
            &shard2_bytes,
            Some(shard2_bytes.len() as u64),
            "shard2.safetensors",
        );

        let mut vocab = HashMap::new();
        vocab.insert(91usize, "shard_trigger_kw".to_string());
        vocab.insert(150usize, "shard_pwn_target".to_string());

        let shards = vec![
            (shard1_path, h1.expect("shard1 header")),
            (shard2_path, h2.expect("shard2 header")),
        ];
        let findings = cross_shard_safetensors_forensics(&shards, &vocab, None, "sharded_model");
        assert!(
            findings
                .iter()
                .any(|f| f.rule_id == "QK-WGT-006" && f.evidence.contains("shard_pwn_target")),
            "expected cross-shard QK-WGT-006 lm_head finding: {:?}",
            findings
        );
        assert!(
            findings
                .iter()
                .any(|f| f.rule_id == "QK-WGT-005" && f.evidence.contains("shard_trigger_kw")),
            "expected cross-shard QK-WGT-005 trigger alignment finding: {:?}",
            findings
        );
    }
}
