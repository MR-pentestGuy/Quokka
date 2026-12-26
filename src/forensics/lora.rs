//! Factored Gram-matrix spectral dominance, Shannon effective-rank, and DoRA forensics (`QK-LORA-001`).
//!
//! Low-Rank Adaptation (LoRA) updates a frozen linear layer `W ∈ ℝ^{d_out × d_in}` via
//! `ΔW = s · B A`, where `A ∈ ℝ^{r × d_in}`, `B ∈ ℝ^{d_out × r}`, and `s` is the adapter
//! scaling factor (`lora_alpha / r` for standard LoRA, or `lora_alpha / sqrt(r)` for
//! Rank-Stabilized LoRA / rsLoRA).
//!
//! ## Mathematical Basis (Zero Dense Materialization)
//! Forming `B A` explicitly would allocate `d_out × d_in` floats per layer (tens of megabytes
//! on 70B models). Instead, this module computes the tiny `r × r` symmetric Gram matrices
//! `G_A = A A^T` and `G_B = B^T B` in a single streaming pass over `A` and `B`:
//! - **Exact Frobenius norm**:
//!   `||B A||_F^2 = tr((B A)^T (B A)) = tr(A^T B^T B A) = tr(G_B G_A) = sum_{i,j} G_B[i,j] * G_A[i,j]`,
//!   using cyclic invariance of the trace and symmetry of `G_A`, `G_B`.
//! - **Full exact singular-value spectrum (for `r <= 128`)**:
//!   By Sylvester's cyclic eigenvalue identity, the non-zero squared singular values of `B A`
//!   equal the eigenvalues of `G_A G_B`, which are identical to the eigenvalues of the symmetric
//!   positive-semidefinite matrix `S = G_B^{1/2} G_A G_B^{1/2}`. Diagonalizing `G_B = V_B D V_B^T`
//!   via Jacobi rotations and then diagonalizing the orthogonally similar symmetric matrix
//!   `M = D^{1/2} V_B^T G_A V_B D^{1/2}` recovers the complete monotonic spectrum
//!   `λ_1 >= λ_2 >= ... >= λ_r >= 0` (`λ_i = σ_i(B A)^2`) in under a millisecond, enabling
//!   exact **Shannon spectral effective rank** `r_eff = exp(-sum p_i ln p_i)` where
//!   `p_i = λ_i / sum λ_j`. For `r > 128`, power iteration recovers `σ_1`.
//!
//! ## Coverage & Anti-False-Positive Design
//! - Supports PEFT (`*.lora_A.weight` / `*.lora_A.<adapter>.weight`), Diffusers / Kohya
//!   (`*.lora_down.weight` / `*.lora_up.weight`), and DoRA (`*.lora_magnitude_vector`) adapters.
//! - Rank-1 collapse alerts require declared rank `r >= 8`, dominance ratio
//!   `sigma_1 / ||B A||_F > 0.94`, and meaningful effective spectral norm `effective_sigma_1 > 0.5`.
//! - Low-effective-rank (e.g., rank-2) backdoor collapse requires `r >= 8`, `r_eff <= 2.2`,
//!   `top2_energy > 0.96`, and `effective_sigma_1 > 0.5`.
//! - Cross-layer spectral norm spikes group peer adapters by module suffix (`q_proj`, `v_proj`,
//!   `down_proj`, etc. when `>= 4` peers exist, falling back to the global pool when `>= 6`),
//!   requiring both `mod_z > 9.0` and `effective_sigma_1 > 2.5 × median`.

use crate::forensics::dtype::FloatDtype;
use crate::forensics::weights::{median_and_mad, modified_z_score};
use crate::scanners::safetensors::ParsedSafetensorsHeader;
use crate::types::{Confidence, Finding, Severity, ThreatCategory};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

/// Maximum LoRA rank `r` accepted for Gram-matrix spectral analysis (caps stack/heap work).
const MAX_LORA_RANK: usize = 512;

/// Maximum rank for full `r × r` symmetric Jacobi eigendecomposition (above this, power iteration runs).
const MAX_JACOBI_RANK: usize = 128;

/// Maximum elements permitted in either factor matrix (`A` or `B`) to prevent OOM/DoS on hostile headers.
const MAX_LORA_MATRIX_ELEMS: usize = 64 * 1024 * 1024;

/// Maximum elements scanned in a single DoRA `lora_magnitude_vector` tensor.
const MAX_DORA_MAG_ELEMS: usize = 1_048_576;

/// Number of `r × r` power-iteration steps used to converge on `lambda_max(G_A G_B)` when `r > 128`.
const POWER_ITERS: usize = 40;

/// Minimum declared rank before evaluating spectral collapse (`r < 8` can naturally concentrate).
const MIN_RANK_FOR_COLLAPSE: usize = 8;

/// Fraction of Frobenius norm concentrated in `sigma_1` above which a multi-rank adapter is flagged.
const RANK1_DOMINANCE_THRESHOLD: f64 = 0.94;

/// Maximum Shannon spectral effective rank `r_eff` to flag multi-direction (e.g. rank-2) collapse.
const EFFECTIVE_RANK_COLLAPSE_THRESHOLD: f64 = 2.2;

/// Minimum top-2 squared singular-value energy `(λ_1 + λ_2) / ||BA||_F^2` for effective-rank collapse.
const TOP2_ENERGY_COLLAPSE_THRESHOLD: f64 = 0.96;

/// Minimum scaled top singular value (`scaling * sigma_1`) required to flag spectral collapse.
const RANK1_MIN_EFFECTIVE_SIGMA1: f64 = 0.5;

/// Minimum peer layers sharing a module suffix before running suffix-grouped peer norm checks.
const MIN_SUFFIX_PEER_ADAPTERS: usize = 4;

/// Minimum paired adapter modules required for global fallback peer norm outlier detection.
const MIN_PEER_ADAPTERS: usize = 6;

/// Modified Z-score threshold for cross-layer effective spectral norm spikes.
const PEER_NORM_MOD_Z_THRESHOLD: f64 = 9.0;

/// Minimum multiple above the peer median effective spectral norm required to emit a spike.
const PEER_NORM_MEDIAN_RATIO: f64 = 2.5;

/// Modified Z-score threshold for DoRA `lora_magnitude_vector` row-wise magnitude spikes.
const DORA_MAG_MOD_Z_THRESHOLD: f64 = 12.0;

/// Minimum multiple above the vector median required to flag a DoRA magnitude outlier.
const DORA_MAG_MEDIAN_RATIO: f64 = 5.0;

#[derive(Debug, Clone)]
struct LoraPairMetric {
    base_name: String,
    module_suffix: String,
    rank: usize,
    sigma1: f64,
    frob_norm: f64,
    effective_sigma1: f64,
    rank1_dominance: f64,
    top2_energy: Option<f64>,
    effective_rank: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoraRole {
    MatrixA,
    MatrixB,
}

/// Parses PEFT (`lora_A`/`lora_B`, default or named adapter) and Diffusers/Kohya
/// (`lora_down`/`lora_up`) weight tensor names into `(pair_key, role)`.
fn parse_lora_factor_name(name: &str) -> Option<(String, LoraRole)> {
    let stem = name.strip_suffix(".weight")?;

    // Check explicit suffix markers without named adapter segment first.
    if let Some(prefix) = stem.strip_suffix(".lora_A") {
        return Some((prefix.to_string(), LoraRole::MatrixA));
    }
    if let Some(prefix) = stem.strip_suffix(".lora_B") {
        return Some((prefix.to_string(), LoraRole::MatrixB));
    }
    if let Some(prefix) = stem.strip_suffix(".lora_down") {
        return Some((prefix.to_string(), LoraRole::MatrixA));
    }
    if let Some(prefix) = stem.strip_suffix(".lora_up") {
        return Some((prefix.to_string(), LoraRole::MatrixB));
    }

    // Named PEFT / Diffusers adapter suffix: `<prefix>.<marker>.<adapter>.weight`.
    for (marker, role) in [
        (".lora_A.", LoraRole::MatrixA),
        (".lora_B.", LoraRole::MatrixB),
        (".lora_down.", LoraRole::MatrixA),
        (".lora_up.", LoraRole::MatrixB),
    ] {
        if let Some((prefix, adapter)) = stem.rsplit_once(marker) {
            if !prefix.is_empty() && !adapter.is_empty() && !adapter.contains('.') {
                let key = if adapter == "default" {
                    prefix.to_string()
                } else {
                    format!("{}:{}", prefix, adapter)
                };
                return Some((key, role));
            }
        }
    }

    None
}

/// Returns `true` when `name` identifies a DoRA `lora_magnitude_vector` parameter tensor.
fn is_dora_magnitude_tensor(name: &str) -> bool {
    name.ends_with(".lora_magnitude_vector") || name.contains(".lora_magnitude_vector.")
}

/// Extracts the target projection module suffix (e.g. `"q_proj"`, `"v_proj"`, `"down_proj"`)
/// from a paired adapter base name for per-module peer grouping.
fn extract_module_suffix(pair_key: &str) -> String {
    let clean = pair_key.split(':').next().unwrap_or(pair_key);
    clean
        .rsplit('.')
        .next()
        .unwrap_or(clean)
        .to_ascii_lowercase()
}

/// Computes the exact eigendecomposition `A = V diag(evals) V^T` of a small symmetric `n × n`
/// row-major matrix using cyclic Jacobi rotations.
///
/// Returns `(eigenvalues, eigenvectors)` where column `j` of `eigenvectors` (`v[i * n + j]`)
/// is the unit eigenvector corresponding to `eigenvalues[j]`.
pub(crate) fn jacobi_symmetric_eigen(sym: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = sym.to_vec();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    if n <= 1 {
        let ev = if n == 1 { vec![a[0]] } else { Vec::new() };
        return (ev, v);
    }

    let max_diag = (0..n).map(|i| a[i * n + i].abs()).fold(0.0f64, f64::max);
    let tol = 1e-12 * max_diag.max(1.0);

    for _sweep in 0..64 {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq <= 1e-15 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for k in 0..n {
                    if k != p && k != q {
                        let akp = a[k * n + p];
                        let akq = a[k * n + q];
                        let new_kp = c * akp - s * akq;
                        let new_kq = s * akp + c * akq;
                        a[k * n + p] = new_kp;
                        a[p * n + k] = new_kp;
                        a[k * n + q] = new_kq;
                        a[q * n + k] = new_kq;
                    }
                }

                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
        if max_off <= tol {
            break;
        }
    }

    let evals = (0..n).map(|i| a[i * n + i]).collect();
    (evals, v)
}

/// Computes the exact descending squared singular-value spectrum `λ_1 >= λ_2 >= ... >= λ_r >= 0`
/// of `B A` via `M = D^{1/2} V_B^T G_A V_B D^{1/2}` (orthogonally similar to
/// `S = G_B^{1/2} G_A G_B^{1/2}`), where `G_B = V_B D V_B^T`.
fn exact_gram_product_spectrum(g_a: &[f64], g_b: &[f64], r: usize) -> Vec<f64> {
    let (evals_b, v_b) = jacobi_symmetric_eigen(g_b, r);
    let sqrt_d: Vec<f64> = evals_b.iter().map(|&ev| ev.max(0.0).sqrt()).collect();

    // Compute `T = G_A * V_B` (`r × r`).
    let mut t_mat = vec![0.0f64; r * r];
    for i in 0..r {
        for j in 0..r {
            let mut acc = 0.0f64;
            let row_a = &g_a[i * r..(i + 1) * r];
            for k in 0..r {
                acc += row_a[k] * v_b[k * r + j];
            }
            t_mat[i * r + j] = acc;
        }
    }

    // Compute symmetric `M = D^{1/2} * (V_B^T * T) * D^{1/2}` (`r × r`).
    let mut m_mat = vec![0.0f64; r * r];
    for i in 0..r {
        let si = sqrt_d[i];
        if si == 0.0 {
            continue;
        }
        for j in i..r {
            let sj = sqrt_d[j];
            if sj == 0.0 {
                continue;
            }
            let mut acc = 0.0f64;
            for k in 0..r {
                acc += v_b[k * r + i] * t_mat[k * r + j];
            }
            let val = si * acc * sj;
            m_mat[i * r + j] = val;
            m_mat[j * r + i] = val;
        }
    }

    let (mut evals, _) = jacobi_symmetric_eigen(&m_mat, r);
    for ev in &mut evals {
        if !ev.is_finite() || *ev < 0.0 {
            *ev = 0.0;
        }
    }
    evals.sort_by(|a, b| b.total_cmp(a));
    evals
}

/// Computes Shannon spectral effective rank `r_eff = exp(-sum p_i ln p_i)` where
/// `p_i = λ_i / sum λ_j`.
fn shannon_effective_rank(eigenvalues: &[f64]) -> Option<f64> {
    let total: f64 = eigenvalues.iter().filter(|&&x| x > 0.0).sum();
    if total <= 1e-18 || !total.is_finite() {
        return None;
    }
    let mut entropy = 0.0f64;
    for &ev in eigenvalues {
        if ev > 0.0 {
            let p = ev / total;
            if p > 1e-15 {
                entropy -= p * p.ln();
            }
        }
    }
    Some(entropy.exp())
}

/// Analyzes LoRA / PEFT / Kohya / DoRA adapter safetensors weights using exact factored
/// Gram-matrix spectral analysis (`QK-LORA-001`).
///
/// Computes `G_A = A A^T` (`r × r`) and `G_B = B^T B` (`r × r`) without materializing `B @ A`:
/// - Exact Frobenius norm: `||B A||_F = sqrt(sum_{i,j} G_B[i,j] * G_A[i,j])`.
/// - For `r <= 128`, recovers the full squared singular-value spectrum `λ_1 >= ... >= λ_r >= 0`
///   via symmetric Jacobi eigendecomposition of `S = G_B^{1/2} G_A G_B^{1/2}` and computes the
///   Shannon spectral effective rank `r_eff = exp(-sum p_i ln p_i)`.
/// - For `r > 128`, recovers `sigma_1(B A) = sqrt(lambda_max(G_A @ G_B))` via power iteration.
/// - Adapter scaling factor is read from `adapter_config.json` when provided: `lora_alpha / r`
///   by default, or `lora_alpha / sqrt(r)` when `"use_rslora": true` is configured.
///
/// Detects:
/// 1. Rank-1 dominance spikes (`sigma_1 / ||B A||_F > 0.94` for `rank >= 8` and
///    `effective_sigma_1 > 0.5`), characteristic of single-direction LoRA backdoor injection /
///    BadLoRA / surgical knowledge edits.
/// 2. Low-effective-rank (e.g., rank-2) backdoor collapse (`r >= 8`, `r_eff <= 2.2`,
///    `top2_energy > 0.96`, `effective_sigma_1 > 0.5`).
/// 3. DoRA `*.lora_magnitude_vector` extreme row-wise magnitude spikes (`mod_z > 12.0` and
///    `max/med > 5.0`).
/// 4. Per-module-grouped cross-layer effective spectral norm spikes (`mod_z > 9.0` and
///    `> 2.5×` peer median, falling back to the global adapter pool when a suffix group has `< 4`).
pub fn analyze_lora_safetensors(
    mmap: &[u8],
    header: &ParsedSafetensorsHeader,
    adapter_config_path: Option<&Path>,
    display_loc: &str,
) -> Vec<Finding> {
    let mut findings = Vec::new();

    // Read `lora_alpha`, `r`, and `use_rslora` from `adapter_config.json` when available.
    // Standard LoRA scales by `alpha / r`; Rank-Stabilized LoRA (rsLoRA) scales by `alpha / sqrt(r)`.
    let mut lora_scaling = 1.0f64;
    if let Some(cfg_path) = adapter_config_path {
        if let Ok(text) = std::fs::read_to_string(cfg_path) {
            if let Ok(json) = serde_json::from_str::<Value>(&text) {
                let r = json.get("r").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let alpha = json
                    .get("lora_alpha")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                let use_rslora = json
                    .get("use_rslora")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                if r > 0.0 && alpha > 0.0 {
                    lora_scaling = if use_rslora {
                        alpha / r.sqrt()
                    } else {
                        alpha / r
                    };
                }
            }
        }
    }

    // Collect factor pairs (PEFT standard, PEFT named adapters, Diffusers/Kohya) and DoRA magnitude vectors.
    let mut a_tensors = HashMap::new();
    let mut b_tensors = HashMap::new();

    for t in &header.tensors {
        if is_dora_magnitude_tensor(&t.name) {
            if let Some(f) = audit_dora_magnitude_vector(mmap, header.data_start, t, display_loc) {
                findings.push(f);
            }
            continue;
        }
        if let Some((key, role)) = parse_lora_factor_name(&t.name) {
            match role {
                LoraRole::MatrixA => {
                    a_tensors.insert(key, t);
                }
                LoraRole::MatrixB => {
                    b_tensors.insert(key, t);
                }
            }
        }
    }

    if a_tensors.is_empty() || b_tensors.is_empty() {
        return findings;
    }

    let mut metrics = Vec::new();

    for (base_name, ta) in &a_tensors {
        let Some(tb) = b_tensors.get(base_name) else {
            continue;
        };
        if ta.shape.len() != 2 || tb.shape.len() != 2 {
            continue;
        }
        let r = ta.shape[0];
        let d_in = ta.shape[1];
        let d_out = tb.shape[0];
        if tb.shape[1] != r || r == 0 || r > MAX_LORA_RANK {
            continue;
        }
        let (Some(dt_a), Some(dt_b)) = (FloatDtype::parse(&ta.dtype), FloatDtype::parse(&tb.dtype))
        else {
            continue;
        };
        let (Some(a_start_u64), Some(a_end_u64)) = (
            header.data_start.checked_add(ta.rel_start),
            header.data_start.checked_add(ta.rel_end),
        ) else {
            continue;
        };
        let (Some(b_start_u64), Some(b_end_u64)) = (
            header.data_start.checked_add(tb.rel_start),
            header.data_start.checked_add(tb.rel_end),
        ) else {
            continue;
        };
        let (Ok(a_start), Ok(a_end), Ok(b_start), Ok(b_end)) = (
            usize::try_from(a_start_u64),
            usize::try_from(a_end_u64),
            usize::try_from(b_start_u64),
            usize::try_from(b_end_u64),
        ) else {
            continue;
        };
        if a_start > a_end || a_end > mmap.len() || b_start > b_end || b_end > mmap.len() {
            continue;
        }
        let raw_a = &mmap[a_start..a_end];
        let raw_b = &mmap[b_start..b_end];

        // Validate exact element counts against both DoS caps and buffer sizes to prevent OOB/OOM on hostile headers.
        let Some(a_elems) = r.checked_mul(d_in) else {
            continue;
        };
        let Some(b_elems) = d_out.checked_mul(r) else {
            continue;
        };
        let Some(a_bytes) = a_elems.checked_mul(dt_a.elem_bytes()) else {
            continue;
        };
        let Some(b_bytes) = b_elems.checked_mul(dt_b.elem_bytes()) else {
            continue;
        };
        if a_elems == 0
            || b_elems == 0
            || a_elems > MAX_LORA_MATRIX_ELEMS
            || b_elems > MAX_LORA_MATRIX_ELEMS
            || a_bytes > raw_a.len()
            || b_bytes > raw_b.len()
        {
            continue;
        }

        // Compute symmetric Gram matrix `G_A = A A^T` (`r × r`) where `A` has shape `[r, d_in]`.
        let mut g_a = vec![0.0f64; r * r];
        let mut a_rows: Vec<Vec<f64>> = Vec::with_capacity(r);
        for row in 0..r {
            let mut vec_r = Vec::with_capacity(d_in);
            for c in 0..d_in {
                let v = dt_a.decode_at_f64(raw_a, row * d_in + c);
                vec_r.push(if v.is_finite() { v } else { 0.0 });
            }
            a_rows.push(vec_r);
        }
        for i in 0..r {
            for j in i..r {
                let dot: f64 = a_rows[i]
                    .iter()
                    .zip(a_rows[j].iter())
                    .map(|(&x, &y)| x * y)
                    .sum();
                g_a[i * r + j] = dot;
                g_a[j * r + i] = dot;
            }
        }

        // Compute symmetric Gram matrix `G_B = B^T B` (`r × r`) where `B` has shape `[d_out, r]`.
        let mut g_b = vec![0.0f64; r * r];
        for row in 0..d_out {
            let mut b_row = [0.0f64; MAX_LORA_RANK];
            for (k, slot) in b_row.iter_mut().enumerate().take(r) {
                let v = dt_b.decode_at_f64(raw_b, row * r + k);
                *slot = if v.is_finite() { v } else { 0.0 };
            }
            for i in 0..r {
                let bi = b_row[i];
                if bi == 0.0 {
                    continue;
                }
                for j in i..r {
                    g_b[i * r + j] += bi * b_row[j];
                }
            }
        }
        for i in 0..r {
            for j in (i + 1)..r {
                g_b[j * r + i] = g_b[i * r + j];
            }
        }

        // Exact Frobenius norm: `||B A||_F^2 = tr((B A)^T (B A)) = tr(G_B G_A) = sum G_B * G_A`.
        let mut frob_sq = 0.0f64;
        for idx in 0..(r * r) {
            frob_sq += g_b[idx] * g_a[idx];
        }
        let frob_norm = frob_sq.max(0.0).sqrt();
        if frob_norm <= 1e-12 {
            continue;
        }

        let (sigma1, top2_energy, effective_rank) = if r <= MAX_JACOBI_RANK {
            let spectrum = exact_gram_product_spectrum(&g_a, &g_b, r);
            let lam1 = spectrum.first().copied().unwrap_or(0.0);
            let lam2 = spectrum.get(1).copied().unwrap_or(0.0);
            let total_e: f64 = spectrum.iter().sum::<f64>().max(frob_sq);
            let top2 = if total_e > 1e-18 {
                Some(((lam1 + lam2) / total_e).min(1.0))
            } else {
                None
            };
            let s1 = lam1.max(0.0).sqrt().min(frob_norm);
            let reff = shannon_effective_rank(&spectrum);
            (s1, top2, reff)
        } else {
            // For huge ranks (`r > 128`), power iteration on `v ↦ G_A (G_B v)` recovers `lambda_max = sigma_1^2`.
            let mut v: Vec<f64> = (0..r).map(|i| 1.0 + 0.01 * (i as f64)).collect();
            normalize(&mut v);
            let mut lambda = 0.0f64;
            for _ in 0..POWER_ITERS {
                let tmp = matvec(&g_b, &v, r);
                let next = matvec(&g_a, &tmp, r);
                let nrm = norm2(&next);
                if nrm <= 1e-18 {
                    lambda = 0.0;
                    break;
                }
                lambda = nrm;
                v = next.into_iter().map(|x| x / nrm).collect();
            }
            (lambda.max(0.0).sqrt().min(frob_norm), None, None)
        };

        let rank1_dominance = sigma1 / frob_norm;
        let effective_sigma1 = lora_scaling * sigma1;
        let module_suffix = extract_module_suffix(base_name);

        metrics.push(LoraPairMetric {
            base_name: base_name.clone(),
            module_suffix,
            rank: r,
            sigma1,
            frob_norm,
            effective_sigma1,
            rank1_dominance,
            top2_energy,
            effective_rank,
        });
    }

    if metrics.is_empty() {
        return findings;
    }

    // 1. Flag rank-1 dominance OR low-effective-rank (e.g. rank-2) collapse on multi-rank adapters (`r >= 8`).
    for m in &metrics {
        if m.rank >= MIN_RANK_FOR_COLLAPSE
            && m.rank1_dominance > RANK1_DOMINANCE_THRESHOLD
            && m.effective_sigma1 > RANK1_MIN_EFFECTIVE_SIGMA1
        {
            let eff_rank_note = m
                .effective_rank
                .map(|re| format!(", r_eff={:.2}", re))
                .unwrap_or_default();
            findings.push(
                Finding::new(
                    "QK-LORA-001",
                    format!("LoRA Rank-1 Spectral Dominance Anomaly ('{}')", m.base_name),
                    Severity::Medium,
                    Confidence::Statistical,
                    ThreatCategory::BackdoorIndicator,
                    display_loc,
                    format!(
                        "Although adapter rank is r={}, {:.1}% of its total Frobenius weight norm collapses into a single singular direction (sigma_1={:.3}, ||BA||_F={:.3}). Extreme rank-1 spikes in high-rank LoRAs are characteristic of surgical backdoor/knowledge injection.",
                        m.rank,
                        m.rank1_dominance * 100.0,
                        m.sigma1,
                        m.frob_norm
                    ),
                    format!(
                        "adapter='{}', r={}, sigma_1={:.4}, effective_sigma_1={:.4}, rank1_ratio={:.4}{}",
                        m.base_name,
                        m.rank,
                        m.sigma1,
                        m.effective_sigma1,
                        m.rank1_dominance,
                        eff_rank_note
                    ),
                    "Inspect this adapter module and test behavioral triggers via `quokka probe` before merging into a base model.",
                )
                .with_tensor(&m.base_name),
            );
        } else if m.rank >= MIN_RANK_FOR_COLLAPSE
            && m.effective_sigma1 > RANK1_MIN_EFFECTIVE_SIGMA1
            && m.effective_rank
                .is_some_and(|re| re <= EFFECTIVE_RANK_COLLAPSE_THRESHOLD)
            && m.top2_energy
                .is_some_and(|e2| e2 > TOP2_ENERGY_COLLAPSE_THRESHOLD)
        {
            let reff = m.effective_rank.unwrap_or(0.0);
            let top2 = m.top2_energy.unwrap_or(0.0);
            findings.push(
                Finding::new(
                    "QK-LORA-001",
                    format!("LoRA Low-Effective-Rank Spectral Collapse ('{}')", m.base_name),
                    Severity::Medium,
                    Confidence::Statistical,
                    ThreatCategory::BackdoorIndicator,
                    display_loc,
                    format!(
                        "Although adapter rank is r={}, its Shannon spectral effective rank collapses to r_eff={:.2} with {:.1}% of squared energy concentrated in the top 2 singular directions — characteristic of rank-2 surgical backdoor adapters evading rank-1-only checks.",
                        m.rank,
                        reff,
                        top2 * 100.0
                    ),
                    format!(
                        "adapter='{}', r={}, r_eff={:.3}, top2_energy={:.4}, sigma_1={:.4}, effective_sigma_1={:.4}",
                        m.base_name, m.rank, reff, top2, m.sigma1, m.effective_sigma1
                    ),
                    "Inspect this adapter module and test behavioral triggers via `quokka probe` before merging into a base model.",
                )
                .with_tensor(&m.base_name),
            );
        }
    }

    // 2. Per-module-grouped cross-layer effective spectral norm outlier check.
    // Group peers by projection suffix (e.g., `q_proj`, `v_proj`, `down_proj`) when a suffix
    // group has `>= 4` layers; fall back to the global adapter pool for smaller suffix groups.
    let mut by_suffix: HashMap<&str, Vec<&LoraPairMetric>> = HashMap::new();
    for m in &metrics {
        by_suffix
            .entry(m.module_suffix.as_str())
            .or_default()
            .push(m);
    }

    let mut ungrouped: Vec<&LoraPairMetric> = Vec::new();
    for (suffix, group) in &by_suffix {
        if group.len() >= MIN_SUFFIX_PEER_ADAPTERS {
            let eff_norms: Vec<f64> = group.iter().map(|m| m.effective_sigma1).collect();
            let (med, mad) = median_and_mad(&eff_norms);
            for m in group {
                let z = modified_z_score(m.effective_sigma1, med, mad);
                if z > PEER_NORM_MOD_Z_THRESHOLD
                    && m.effective_sigma1 > med * PEER_NORM_MEDIAN_RATIO
                {
                    findings.push(
                        Finding::new(
                            "QK-LORA-001",
                            format!(
                                "Disproportionate LoRA Adapter Norm Spike ('{}')",
                                m.base_name
                            ),
                            Severity::Medium,
                            Confidence::Statistical,
                            ThreatCategory::BackdoorIndicator,
                            display_loc,
                            format!(
                                "One '{}' LoRA adapter module carries vastly greater effective spectral norm than sibling '{}' adapter layers, indicating localized surgical weight steering.",
                                suffix, suffix
                            ),
                            format!(
                                "module_group='{}' ({} peers): effective_sigma_1={:.4} vs group median={:.4} (mod_z={:.1}, rank1_ratio={:.3})",
                                suffix,
                                group.len(),
                                m.effective_sigma1,
                                med,
                                z,
                                m.rank1_dominance
                            ),
                            "Audit why this specific layer has disproportionate adapter energy before merging.",
                        )
                        .with_tensor(&m.base_name),
                    );
                }
            }
        } else {
            ungrouped.extend(group.iter().copied());
        }
    }

    if !ungrouped.is_empty() && metrics.len() >= MIN_PEER_ADAPTERS {
        let global_norms: Vec<f64> = metrics.iter().map(|m| m.effective_sigma1).collect();
        let (med, mad) = median_and_mad(&global_norms);
        for m in ungrouped {
            let z = modified_z_score(m.effective_sigma1, med, mad);
            if z > PEER_NORM_MOD_Z_THRESHOLD && m.effective_sigma1 > med * PEER_NORM_MEDIAN_RATIO {
                findings.push(
                    Finding::new(
                        "QK-LORA-001",
                        format!(
                            "Disproportionate LoRA Adapter Norm Spike ('{}')",
                            m.base_name
                        ),
                        Severity::Medium,
                        Confidence::Statistical,
                        ThreatCategory::BackdoorIndicator,
                        display_loc,
                        "One LoRA adapter module carries vastly greater effective spectral norm than sibling adapter modules, indicating localized surgical weight steering.",
                        format!(
                            "effective_sigma_1={:.4} vs adapter median={:.4} (mod_z={:.1}, rank1_ratio={:.3})",
                            m.effective_sigma1, med, z, m.rank1_dominance
                        ),
                        "Audit why this specific layer has disproportionate adapter energy before merging.",
                    )
                    .with_tensor(&m.base_name),
                );
            }
        }
    }

    findings
}

/// Audits a DoRA `*.lora_magnitude_vector` tensor for extreme row-wise magnitude spikes
/// (`mod_z > 12.0` and `max / med > 5.0`), emitting `QK-LORA-001`.
fn audit_dora_magnitude_vector(
    mmap: &[u8],
    data_start: u64,
    entry: &crate::scanners::safetensors::SafetensorEntry,
    display_loc: &str,
) -> Option<Finding> {
    let dt = FloatDtype::parse(&entry.dtype)?;
    let s_u64 = data_start.checked_add(entry.rel_start)?;
    let e_u64 = data_start.checked_add(entry.rel_end)?;
    let s = usize::try_from(s_u64).ok()?;
    let e = usize::try_from(e_u64).ok()?;
    if s >= e || e > mmap.len() {
        return None;
    }
    let raw = &mmap[s..e];
    let n = (raw.len() / dt.elem_bytes()).min(MAX_DORA_MAG_ELEMS);
    if n < 32 {
        return None;
    }

    let mut mags = Vec::with_capacity(n);
    for i in 0..n {
        let v = dt.decode_at_f64(raw, i);
        if v.is_finite() {
            let a = v.abs();
            if a > 1e-9 {
                mags.push(a);
            }
        }
    }
    if mags.len() < 32 {
        return None;
    }
    let (med, mad) = median_and_mad(&mags);
    if med <= 1e-9 {
        return None;
    }

    let mut outlier_count = 0usize;
    let mut max_val = 0.0f64;
    let mut max_z = 0.0f64;
    for &v in &mags {
        let z = modified_z_score(v, med, mad);
        if z > DORA_MAG_MOD_Z_THRESHOLD && v > med * DORA_MAG_MEDIAN_RATIO {
            outlier_count += 1;
            if v > max_val {
                max_val = v;
                max_z = z;
            }
        }
    }

    let max_sparse = (mags.len() / 20).clamp(1, 32);
    if outlier_count > 0 && outlier_count <= max_sparse {
        Some(
            Finding::new(
                "QK-LORA-001",
                format!("DoRA Magnitude Vector Row-Wise Spike ('{}')", entry.name),
                Severity::Medium,
                Confidence::Statistical,
                ThreatCategory::BackdoorIndicator,
                display_loc,
                "A DoRA `lora_magnitude_vector` contains isolated extreme row-wise magnitude spikes (>5x median, mod_z>12), consistent with targeted trigger-neuron amplification.",
                format!(
                    "tensor='{}': {} outlier row(s) out of {}, max_mag={:.4} vs median={:.4} (ratio={:.1}x, mod_z={:.1})",
                    entry.name,
                    outlier_count,
                    mags.len(),
                    max_val,
                    med,
                    max_val / med,
                    max_z
                ),
                "Audit why specific output channels in this DoRA adapter carry extreme magnitude amplification.",
            )
            .with_tensor(&entry.name)
            .with_offset(s_u64),
        )
    } else {
        None
    }
}

/// Multiplies a row-major `r × r` dense matrix `m` by a length-`r` vector `v`.
fn matvec(m: &[f64], v: &[f64], r: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; r];
    for (i, slot) in out.iter_mut().enumerate().take(r) {
        let row = &m[i * r..(i + 1) * r];
        *slot = row.iter().zip(v.iter()).map(|(&a, &b)| a * b).sum();
    }
    out
}

/// Computes the Euclidean (L2) norm `||v||_2` of a vector.
fn norm2(v: &[f64]) -> f64 {
    v.iter().map(|&x| x * x).sum::<f64>().sqrt()
}

/// Normalizes `v` in place to unit L2 norm when `||v||_2 > 1e-18`.
fn normalize(v: &mut [f64]) {
    let n = norm2(v);
    if n > 1e-18 {
        for x in v.iter_mut() {
            *x /= n;
        }
    }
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

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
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
    fn rslora_scaling_uses_alpha_over_sqrt_r() {
        let r = 16usize;
        let d = 32usize;
        // Construct rank-1 collapsed adapter with sigma_1 = 1.6:
        // - Standard LoRA (`r=16, alpha=4`) -> scaling = 0.25 -> effective_sigma_1 = 0.40 (< 0.50, not flagged)
        // - rsLoRA (`r=16, alpha=4, use_rslora=true`) -> scaling = 1.0 -> effective_sigma_1 = 1.60 (> 0.50, flagged!)
        let mut a = vec![0.0f32; r * d];
        let mut b = vec![0.0f32; d * r];
        for val in a.iter_mut().take(d) {
            *val = 0.2;
        }
        for row in 0..d {
            b[row * r] = 0.25;
        }
        let st = build_st(&[
            (
                "layers.0.mlp.down_proj.lora_A.weight",
                "F32",
                vec![r, d],
                f32_bytes(&a),
            ),
            (
                "layers.0.mlp.down_proj.lora_B.weight",
                "F32",
                vec![d, r],
                f32_bytes(&b),
            ),
        ]);

        let (parsed, _) =
            parse_safetensors_header(&st, Some(st.len() as u64), "rslora.safetensors");
        let parsed = parsed.expect("valid safetensors");

        let dir = tempfile::tempdir().unwrap();
        let std_cfg = dir.path().join("std_adapter_config.json");
        let rs_cfg = dir.path().join("rs_adapter_config.json");
        std::fs::write(
            &std_cfg,
            r#"{"r": 16, "lora_alpha": 4, "use_rslora": false}"#,
        )
        .unwrap();
        std::fs::write(&rs_cfg, r#"{"r": 16, "lora_alpha": 4, "use_rslora": true}"#).unwrap();

        let f_std = analyze_lora_safetensors(&st, &parsed, Some(&std_cfg), "rslora.safetensors");
        let f_rs = analyze_lora_safetensors(&st, &parsed, Some(&rs_cfg), "rslora.safetensors");
        assert!(
            f_std.is_empty(),
            "expected standard scaling below threshold: {:?}",
            f_std
        );
        assert!(
            f_rs.iter().any(|f| f.rule_id == "QK-LORA-001"),
            "expected rsLoRA scaling to trigger QK-LORA-001: {:?}",
            f_rs
        );
    }

    #[test]
    fn rank2_effective_rank_backdoor_detected_while_clean_multirank_is_zero_fp() {
        let mut rng = TestRng(0x3141_5926_5358_9793);
        let r = 16usize;
        let d = 64usize;

        // 1. Clean isotropic rank-16 LoRA -> 0 findings!
        let clean_a: Vec<f32> = (0..r * d).map(|_| rng.normal(0.08)).collect();
        let clean_b: Vec<f32> = (0..d * r).map(|_| rng.normal(0.08)).collect();
        let clean_st = build_st(&[
            (
                "model.layers.0.self_attn.q_proj.lora_A.default.weight",
                "F32",
                vec![r, d],
                f32_bytes(&clean_a),
            ),
            (
                "model.layers.0.self_attn.q_proj.lora_B.default.weight",
                "F32",
                vec![d, r],
                f32_bytes(&clean_b),
            ),
        ]);
        let (clean_hdr, _) =
            parse_safetensors_header(&clean_st, Some(clean_st.len() as u64), "clean.safetensors");
        assert!(analyze_lora_safetensors(
            &clean_st,
            &clean_hdr.unwrap(),
            None,
            "clean.safetensors"
        )
        .is_empty());

        // 2. Rank-2 collapsed backdoor (two orthogonal equal singular directions -> rank1_dominance = 0.707 < 0.94,
        //    so it slips past rank-1-only dominance, yet r_eff ≈ 2.0 <= 2.2 and top2_energy ≈ 1.0 > 0.96!).
        let mut a2 = vec![0.0f32; r * d];
        let mut b2 = vec![0.0f32; d * r];
        for c in 0..d {
            a2[c] = if c < d / 2 { 0.3 } else { 0.0 };
            a2[d + c] = if c >= d / 2 { 0.3 } else { 0.0 };
        }
        for row in 0..d {
            b2[row * r] = if row < d / 2 { 0.3 } else { 0.0 };
            b2[row * r + 1] = if row >= d / 2 { 0.3 } else { 0.0 };
        }
        let st2 = build_st(&[
            (
                "model.layers.3.mlp.down_proj.lora_A.custom_adapter.weight",
                "F32",
                vec![r, d],
                f32_bytes(&a2),
            ),
            (
                "model.layers.3.mlp.down_proj.lora_B.custom_adapter.weight",
                "F32",
                vec![d, r],
                f32_bytes(&b2),
            ),
        ]);
        let (hdr2, _) = parse_safetensors_header(&st2, Some(st2.len() as u64), "rank2.safetensors");
        let f2 = analyze_lora_safetensors(&st2, &hdr2.unwrap(), None, "rank2.safetensors");
        assert!(
            f2.iter().any(|f| f.rule_id == "QK-LORA-001"
                && f.title.contains("Low-Effective-Rank")
                && f.evidence.contains("r_eff=")),
            "expected rank-2 low-effective-rank finding: {:?}",
            f2
        );
    }

    #[test]
    fn kohya_lora_down_up_and_dora_magnitude_vector_detection() {
        let r = 16usize;
        let d = 32usize;

        // Kohya / Diffusers naming: `*.lora_down.weight` / `*.lora_up.weight` with rank-1 collapse.
        let mut down = vec![0.0f32; r * d];
        let mut up = vec![0.0f32; d * r];
        for val in down.iter_mut().take(d) {
            *val = 0.25;
        }
        for row in 0..d {
            up[row * r] = 0.25;
        }

        // DoRA magnitude vector: 128 channels around ~1.0, channel #77 spiked to 15.0!
        let mut dora_mag = vec![1.0f32; 128];
        for (i, m) in dora_mag.iter_mut().enumerate() {
            *m = 1.0 + ((i % 7) as f32 - 3.0) * 0.02;
        }
        dora_mag[77] = 15.0;

        let st = build_st(&[
            (
                "lora_unet_down_blocks_0_attentions_0_to_q.lora_down.weight",
                "F32",
                vec![r, d],
                f32_bytes(&down),
            ),
            (
                "lora_unet_down_blocks_0_attentions_0_to_q.lora_up.weight",
                "F32",
                vec![d, r],
                f32_bytes(&up),
            ),
            (
                "base_model.model.layers.2.mlp.gate_proj.lora_magnitude_vector.default.weight",
                "F32",
                vec![128],
                f32_bytes(&dora_mag),
            ),
        ]);
        let (hdr, _) =
            parse_safetensors_header(&st, Some(st.len() as u64), "kohya_dora.safetensors");
        let findings = analyze_lora_safetensors(&st, &hdr.unwrap(), None, "kohya_dora.safetensors");
        assert!(
            findings.iter().any(|f| f.rule_id == "QK-LORA-001"
                && f.tensor_name.as_deref().is_some_and(|n| n.contains("to_q"))),
            "expected Kohya lora_down/lora_up finding: {:?}",
            findings
        );
        assert!(
            findings
                .iter()
                .any(|f| f.rule_id == "QK-LORA-001" && f.title.contains("DoRA Magnitude Vector")),
            "expected DoRA magnitude vector spike finding: {:?}",
            findings
        );
    }
}
