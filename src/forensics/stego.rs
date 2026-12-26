//! Floating-point mantissa steganography and raw embedded-payload forensics.
//!
//! Adversaries can conceal malware executables, shell scripts, or encrypted archives inside
//! neural network weight tensors (e.g., EvilModel, StegoNet, MalModel) without measurably
//! degrading model accuracy by overwriting the least-significant mantissa bits of IEEE-754
//! weights.
//!
//! ## Detection Techniques
//! 1. **Direct Raw Payload Scanning (`QK-BIN-001`)**: Scans start/middle/end tensor windows
//!    for valid ELF, PE/MZ, Mach-O, ZIP, 7z, tar, or shebang headers.
//! 2. **Deterministic Multi-Plane Mantissa Extraction (`QK-STEG-001`)**: Across up to three
//!    windows (start, middle, and end) of large tensors, reconstructs byte streams from the
//!    lowest mantissa byte (`byte 0` in little-endian), FP32 multi-byte planes (`bytes 0..2`
//!    and `bytes 0..3`), 1-bit LSB streams (both MSB-first and LSB-first packing), and 4-bit
//!    nibble planes (both MSB-first and LSB-first packing), scanning each plane for valid
//!    binary/archive/script magic headers.
//! 3. **Statistical LSB Entropy, Cleartext & Bit-Transition Detection (`QK-STEG-001` / `QK-STEG-002`)**:
//!    Naturally trained `F32`/`F16`/`F64` lowest mantissa bytes exhibit Shannon entropy of
//!    roughly `7.95–8.00` bits/byte, `~37%` printable ASCII bytes, and iid Bernoulli 1-bit LSB
//!    transition rate `2 * p * (1 - p)`. Cleartext scripts push printable ratios past `78%`,
//!    structured payloads collapse byte-0/1-bit entropy, and balanced non-ASCII payloads with
//!    abnormal run lengths trigger the conservative Wald–Wolfowitz bit-transition uniformity test.
//!
//! ## Anti-False-Positive Design
//! Statistical checks only execute on large (`>= 16,384` elements), dense (`>= 90%` non-zero),
//! non-norm/non-bias `F32`/`F16`/`F64` matrices and require minimum unique byte-0 counts so
//! dequantized INT4/INT8 weights (which take few discrete values) never trigger false positives.

use crate::forensics::dtype::FloatDtype;
use crate::scanners::binary::scan_magic_signatures;
use crate::types::{Confidence, Finding, Severity, ThreatCategory};
use std::collections::HashSet;

/// Maximum elements sampled when measuring non-zero tensor density.
const DENSITY_CHECK_ELEMS: usize = 65_536;
/// Maximum elements extracted per window for the 1-byte mantissa plane.
const MAX_LOW_BYTE_PLANE_ELEMS: usize = 512 * 1024;
/// Maximum elements extracted per window for FP32 2-byte and 3-byte mantissa planes.
const MAX_MULTIBYTE_PLANE_ELEMS: usize = 256 * 1024;
/// Maximum elements extracted per window for 1-bit LSB bit-planes.
const MAX_BIT1_PLANE_ELEMS: usize = 512 * 1024;
/// Maximum elements extracted per window for 4-bit nibble planes.
const MAX_NIBBLE_PLANE_ELEMS: usize = 256 * 1024;

/// Minimum non-zero element ratio required before applying statistical LSB entropy checks.
const MIN_DENSE_NONZERO_RATIO: f64 = 0.90;
/// Minimum sampled elements required for statistical entropy/ASCII/transition checks.
const MIN_STATISTICAL_PLANE_ELEMS: usize = 16_384;
/// Minimum distinct byte-0 values required to rule out constant/low-cardinality tensors on ASCII checks.
const MIN_UNIQUE_BYTES_ASCII: usize = 16;
/// Minimum distinct byte-0 values required to rule out dequantized INT4/INT8 weights on entropy checks.
const MIN_UNIQUE_BYTES_ENTROPY: usize = 48;
/// Printable ASCII fraction above which a mantissa low-byte plane is flagged as cleartext steganography.
const PRINTABLE_ASCII_RATIO_THRESHOLD: f64 = 0.78;
/// Byte-0 Shannon entropy ceiling (bits/byte) below which a dense FP32/FP16/FP64 tensor is anomalous.
const LOW_ENTROPY_THRESHOLD: f64 = 6.8;
/// 1-bit LSB stream Shannon entropy ceiling (bits/byte) confirming bit-level bias/structure.
const BIT_BIAS_THRESHOLD: f64 = 7.2;
/// Minimum Wald–Wolfowitz Z-score for 1-bit LSB transition-rate autocorrelation anomalies.
const BIT_TRANSITION_Z_THRESHOLD: f64 = 12.0;
/// Minimum absolute deviation `|r_obs - 2*p*(1-p)|` required alongside the Z-score to keep clean weights at 0% FP.
const BIT_TRANSITION_RATE_DELTA_THRESHOLD: f64 = 0.08;

/// Result of steganography and embedded-payload analysis on a single tensor buffer.
#[derive(Debug, Clone)]
pub struct StegoResult {
    /// Minimum Shannon entropy (in bits/byte, `0.0..=8.0`) observed across sampled windows of
    /// the tensor's lowest mantissa byte plane. Defaults to `8.0` for non-floating-point,
    /// 1-byte FP8, or tiny (`< 128` elements) tensors.
    pub lsb_entropy: f64,
    /// Security findings emitted during raw payload, mantissa bit-plane, and entropy analysis.
    pub findings: Vec<Finding>,
}

/// Computes up to three `(label, byte_start, byte_end)` windows covering start, middle, and
/// end of `total_bytes`, respecting `per_window_cap`, element alignment `align`, and keeping
/// total sampled bytes bounded cleanly within `max_sample_bytes`.
fn compute_sample_windows(
    total_bytes: usize,
    max_sample_bytes: usize,
    per_window_cap: usize,
    align: usize,
) -> Vec<(&'static str, usize, usize)> {
    let align = align.max(1);
    let aligned_total = (total_bytes / align) * align;
    if aligned_total == 0 || max_sample_bytes < align {
        return Vec::new();
    }
    let single_cap = ((per_window_cap.min(max_sample_bytes)) / align) * align;
    if single_cap == 0 {
        return Vec::new();
    }

    if aligned_total <= single_cap {
        return vec![("start", 0, aligned_total)];
    }

    // Multiple windows needed: keep total sampled bytes across windows <= `max_sample_bytes`.
    let want_three = aligned_total > single_cap.saturating_mul(2);
    let n_wins = if want_three { 3 } else { 2 };
    let win_bytes = ((max_sample_bytes / n_wins).min(single_cap) / align) * align;
    if win_bytes == 0 {
        return vec![("start", 0, single_cap)];
    }

    if !want_three {
        let end_start = aligned_total.saturating_sub(win_bytes);
        if end_start == 0 {
            vec![("start", 0, aligned_total)]
        } else {
            vec![("start", 0, win_bytes), ("end", end_start, aligned_total)]
        }
    } else {
        let mid_elems = ((aligned_total - win_bytes) / 2) / align;
        let mid_start = mid_elems * align;
        let end_start = aligned_total.saturating_sub(win_bytes);
        vec![
            ("start", 0, win_bytes),
            ("middle", mid_start, mid_start + win_bytes),
            ("end", end_start, aligned_total),
        ]
    }
}

/// Scans a raw tensor buffer for embedded binaries and floating-point mantissa steganography.
///
/// Inspects start, middle, and end windows of `raw` (bounded by `max_sample_bytes`) for:
/// 1. Raw executables, archives, or scripts directly inside tensor memory (`QK-BIN-001`).
/// 2. Deterministic EvilModel / StegoNet / MalModel payloads concealed across 1-byte,
///    FP32 2-byte/3-byte, 1-bit (MSB-first and LSB-first), and 4-bit (MSB-first and LSB-first)
///    mantissa bit-planes (`QK-STEG-001`).
/// 3. Cleartext ASCII payloads (`QK-STEG-001`), anomalous LSB Shannon entropy collapse, and
///    1-bit LSB transition-rate autocorrelation anomalies (`QK-STEG-002`) on dense
///    `F32`/`F16`/`F64` weight matrices.
pub fn scan_tensor_steganography(
    raw: &[u8],
    dtype_str: &str,
    tensor_name: &str,
    display_loc: &str,
    tensor_abs_offset: u64,
    max_sample_bytes: usize,
) -> StegoResult {
    let mut findings = Vec::new();
    if raw.is_empty() || max_sample_bytes == 0 {
        return StegoResult {
            lsb_entropy: 8.0,
            findings,
        };
    }

    // 1. Direct raw payload signature check across start / middle / end windows of `raw`.
    let raw_windows = compute_sample_windows(raw.len(), max_sample_bytes, max_sample_bytes, 1);
    let mut seen_raw_offsets = HashSet::new();
    for (win_label, ws, we) in raw_windows {
        let win_abs = tensor_abs_offset.saturating_add(ws as u64);
        for hit in scan_magic_signatures(&raw[ws..we], win_abs) {
            let abs_hit = win_abs.saturating_add(hit.offset as u64);
            if !seen_raw_offsets.insert((hit.kind.to_string(), abs_hit)) {
                continue;
            }
            let detail = if win_label == "start" {
                hit.detail
            } else {
                format!("[{} window @ +0x{:x}] {}", win_label, ws, hit.detail)
            };
            findings.push(
                Finding::new(
                    "QK-BIN-001",
                    format!("Embedded {} Inside Raw Tensor '{}'", hit.kind, tensor_name),
                    Severity::Critical,
                    Confidence::Deterministic,
                    ThreatCategory::Steganography,
                    display_loc,
                    "A valid executable, script, or archive header was found directly inside raw neural network tensor bytes.",
                    detail,
                    "Quarantine this model immediately; neural weights should never contain executable file headers.",
                )
                .with_tensor(tensor_name)
                .with_offset(abs_hit),
            );
        }
    }

    let Some(dtype) = FloatDtype::parse(dtype_str) else {
        return StegoResult {
            lsb_entropy: 8.0,
            findings,
        };
    };

    let stride = dtype.elem_bytes();
    // 1-byte FP8 weights have no dedicated multi-byte mantissa plane (byte 0 is the full weight,
    // already scanned as raw bytes above).
    if stride < 2 || raw.len() / stride < 128 {
        return StegoResult {
            lsb_entropy: 8.0,
            findings,
        };
    }

    // 2..5. Multi-window mantissa steganography & statistical LSB forensics (start / middle / end).
    let per_win_bytes = MAX_LOW_BYTE_PLANE_ELEMS.saturating_mul(stride);
    let mantissa_windows =
        compute_sample_windows(raw.len(), max_sample_bytes, per_win_bytes, stride);
    if mantissa_windows.is_empty() {
        return StegoResult {
            lsb_entropy: 8.0,
            findings,
        };
    }

    let mut min_lsb_entropy = 8.0f64;
    let mut seen_stego_keys: HashSet<(String, u64)> = HashSet::new();
    let mut emitted_stat_finding = false;

    for (win_label, ws, we) in mantissa_windows {
        let sample = &raw[ws..we];
        let num_elems = sample.len() / stride;
        if num_elems < 128 {
            continue;
        }
        let win_abs_offset = tensor_abs_offset.saturating_add(ws as u64);
        let win_prefix = if win_label == "start" {
            String::new()
        } else {
            format!("[{} window @ +0x{:x}] ", win_label, ws)
        };

        let mut win_has_magic = false;

        // Measure non-zero density first so zero-initialized biases or sparse pruned tensors
        // never trigger statistical entropy alerts.
        let mut non_zero_elems = 0usize;
        let check_elems = num_elems.min(DENSITY_CHECK_ELEMS);
        for i in 0..check_elems {
            let v = dtype.decode_at_f64(sample, i);
            if v != 0.0 && v.is_finite() {
                non_zero_elems += 1;
            }
        }
        let density = (non_zero_elems as f64) / (check_elems as f64);

        // 2. Extract lowest-byte mantissa plane (byte 0 in little-endian IEEE-754) — primary EvilModel carrier.
        let plane_cap = num_elems.min(MAX_LOW_BYTE_PLANE_ELEMS);
        let mut low_byte_plane = Vec::with_capacity(plane_cap);
        for i in 0..plane_cap {
            low_byte_plane.push(sample[i * stride]);
        }
        let lsb_entropy = shannon_entropy(&low_byte_plane);
        if lsb_entropy < min_lsb_entropy {
            min_lsb_entropy = lsb_entropy;
        }

        for hit in scan_magic_signatures(&low_byte_plane, 0) {
            let abs_off = win_abs_offset.saturating_add((hit.offset * stride) as u64);
            if !seen_stego_keys.insert((format!("low1:{}", hit.kind), abs_off)) {
                continue;
            }
            win_has_magic = true;
            emit_stego_magic_finding(
                &mut findings,
                format!(
                    "Mantissa LSB-Byte Steganography ({}) in Tensor '{}'",
                    hit.kind, tensor_name
                ),
                "Extracting the lowest mantissa byte of each floating-point weight reconstructs a valid executable, archive, or script header (EvilModel / MalModel weight steganography attack!).",
                format!(
                    "{}Tensor '{}' ({}) low-byte plane: {} (plane offset 0x{:x})",
                    win_prefix, tensor_name, dtype_str, hit.detail, hit.offset
                ),
                "DO NOT USE THIS MODEL. Malware is concealed inside the floating-point weight mantissas.",
                display_loc,
                tensor_name,
                abs_off,
            );
        }

        // 3. Extract FP32 lowest-2-byte and lowest-3-byte planes (EvilModel v2 stores up to 3 bytes/weight).
        // Note: in little-endian IEEE-754 FP32, bits 0..22 are the 23-bit mantissa and byte 2 bit 7
        // (bit 23) is actually the exponent LSB; EvilModel v2 sacrifices that bit for 3-byte capacity.
        if dtype == FloatDtype::F32 && plane_cap >= 128 {
            let elem_cap_2b = plane_cap.min(MAX_MULTIBYTE_PLANE_ELEMS);
            let mut low_2b = Vec::with_capacity(elem_cap_2b * 2);
            let mut low_3b = Vec::with_capacity(elem_cap_2b * 3);
            for i in 0..elem_cap_2b {
                let base = i * 4;
                low_2b.push(sample[base]);
                low_2b.push(sample[base + 1]);
                low_3b.push(sample[base]);
                low_3b.push(sample[base + 1]);
                low_3b.push(sample[base + 2]);
            }
            for (label, bpw, plane) in [
                ("low-2-byte", 2usize, &low_2b),
                ("low-3-byte", 3usize, &low_3b),
            ] {
                for hit in scan_magic_signatures(plane, 0) {
                    let abs_off =
                        win_abs_offset.saturating_add(((hit.offset / bpw) * stride) as u64);
                    if !seen_stego_keys.insert((format!("{}:{}", label, hit.kind), abs_off)) {
                        continue;
                    }
                    win_has_magic = true;
                    emit_stego_magic_finding(
                        &mut findings,
                        format!(
                            "FP32 Mantissa {} Steganography ({}) in Tensor '{}'",
                            label, hit.kind, tensor_name
                        ),
                        "Reconstructing the lower IEEE-754 mantissa bytes of FP32 weights revealed an embedded executable, archive, or script header (EvilModel multi-byte payload).",
                        format!(
                            "{}Tensor '{}' {} plane: {}",
                            win_prefix, tensor_name, label, hit.detail
                        ),
                        "Quarantine this model immediately; confirmed weight steganography payload.",
                        display_loc,
                        tensor_name,
                        abs_off,
                    );
                }
            }
        }

        // 4. Extract 1-bit LSB streams (MSB-first and LSB-first packing) plus bit-transition counts,
        //    and 4-bit nibble streams (both MSB-first and LSB-first packing).
        let bit1_elems = num_elems.min(MAX_BIT1_PLANE_ELEMS);
        let mut lsb1_msb_first = Vec::with_capacity(bit1_elems / 8);
        let mut lsb1_lsb_first = Vec::with_capacity(bit1_elems / 8);
        let mut bit1_ones = 0usize;
        let mut bit1_transitions = 0usize;
        let mut prev_bit: Option<u8> = None;

        for chunk in 0..(bit1_elems / 8) {
            let mut b_msb = 0u8;
            let mut b_lsb = 0u8;
            for bit in 0..8 {
                let v = sample[(chunk * 8 + bit) * stride] & 1;
                bit1_ones += v as usize;
                if let Some(prev) = prev_bit {
                    if prev != v {
                        bit1_transitions += 1;
                    }
                }
                prev_bit = Some(v);
                b_msb = (b_msb << 1) | v;
                b_lsb |= v << bit;
            }
            lsb1_msb_first.push(b_msb);
            lsb1_lsb_first.push(b_lsb);
        }

        for (order, plane) in [
            ("1-bit LSB (MSB-first)", &lsb1_msb_first),
            ("1-bit LSB (LSB-first)", &lsb1_lsb_first),
        ] {
            for hit in scan_magic_signatures(plane, 0) {
                let abs_off = win_abs_offset.saturating_add((hit.offset * 8 * stride) as u64);
                if !seen_stego_keys.insert((format!("{}:{}", order, hit.kind), abs_off)) {
                    continue;
                }
                win_has_magic = true;
                emit_stego_magic_finding(
                    &mut findings,
                    format!(
                        "{} Steganography ({}) in Tensor '{}'",
                        order, hit.kind, tensor_name
                    ),
                    "Packing the least-significant bit of consecutive weights reconstructs an embedded executable, archive, or script.",
                    format!(
                        "{}Tensor '{}' {}: {}",
                        win_prefix, tensor_name, order, hit.detail
                    ),
                    "Quarantine this model immediately; confirmed LSB steganography payload.",
                    display_loc,
                    tensor_name,
                    abs_off,
                );
            }
        }

        // 4-bit nibble planes (MSB-first `(hi << 4) | lo` and LSB-first `(lo << 4) | hi`).
        let nib_elems = num_elems.min(MAX_NIBBLE_PLANE_ELEMS);
        let mut nib_msb_first = Vec::with_capacity(nib_elems / 2);
        let mut nib_lsb_first = Vec::with_capacity(nib_elems / 2);
        for pair in 0..(nib_elems / 2) {
            let hi = sample[(pair * 2) * stride] & 0x0F;
            let lo = sample[(pair * 2 + 1) * stride] & 0x0F;
            nib_msb_first.push((hi << 4) | lo);
            nib_lsb_first.push((lo << 4) | hi);
        }
        for (order, plane) in [
            ("4-bit Mantissa (MSB-first)", &nib_msb_first),
            ("4-bit Mantissa (LSB-first)", &nib_lsb_first),
        ] {
            for hit in scan_magic_signatures(plane, 0) {
                let abs_off = win_abs_offset.saturating_add((hit.offset * 2 * stride) as u64);
                if !seen_stego_keys.insert((format!("{}:{}", order, hit.kind), abs_off)) {
                    continue;
                }
                win_has_magic = true;
                emit_stego_magic_finding(
                    &mut findings,
                    format!(
                        "{} Steganography ({}) in Tensor '{}'",
                        order, hit.kind, tensor_name
                    ),
                    "Packing the lowest 4 mantissa bits of consecutive weights reconstructs an embedded executable, archive, or script.",
                    format!(
                        "{}Tensor '{}' {}: {}",
                        win_prefix, tensor_name, order, hit.detail
                    ),
                    "Quarantine this model immediately; confirmed nibble steganography payload.",
                    display_loc,
                    tensor_name,
                    abs_off,
                );
            }
        }

        // 5. Statistical LSB entropy, cleartext ASCII, and bit-transition uniformity checks
        //    (strict anti-FP guards). Only evaluate on large dense FP32/FP16/FP64 matrices.
        let bit1_total = (bit1_elems / 8) * 8;
        if !win_has_magic
            && !emitted_stat_finding
            && findings.is_empty()
            && matches!(dtype, FloatDtype::F32 | FloatDtype::F16 | FloatDtype::F64)
            && density >= MIN_DENSE_NONZERO_RATIO
            && plane_cap >= MIN_STATISTICAL_PLANE_ELEMS
            && !is_norm_or_bias_name(tensor_name)
        {
            // Guard against quantized-then-dequantized weights (where distinct float values are small/discrete):
            // dequantized INT4/INT8 weights often produce <= 32 distinct byte-0 values.
            let mut seen = [false; 256];
            for &b in &low_byte_plane {
                seen[b as usize] = true;
            }
            let unique_bytes = seen.iter().filter(|&&x| x).count();
            let bit1_entropy = shannon_entropy(&lsb1_msb_first);

            // Printable ASCII ratio in low-byte plane (~37% for random floats; >78% for hidden text/scripts).
            let printable = low_byte_plane
                .iter()
                .filter(|&&b| (0x20..=0x7E).contains(&b) || b == b'\n' || b == b'\r' || b == b'\t')
                .count();
            let printable_ratio = (printable as f64) / (low_byte_plane.len() as f64);

            if printable_ratio > PRINTABLE_ASCII_RATIO_THRESHOLD
                && unique_bytes >= MIN_UNIQUE_BYTES_ASCII
            {
                let preview: String = low_byte_plane
                    .iter()
                    .take(96)
                    .map(|&b| {
                        if (0x20..=0x7E).contains(&b) {
                            b as char
                        } else {
                            '.'
                        }
                    })
                    .collect();
                emitted_stat_finding = true;
                findings.push(
                    Finding::new(
                        "QK-STEG-001",
                        format!(
                            "Cleartext ASCII Payload Hidden in Weight Mantissa LSBs ('{}')",
                            tensor_name
                        ),
                        Severity::High,
                        Confidence::Heuristic,
                        ThreatCategory::Steganography,
                        display_loc,
                        "The lowest mantissa byte of floating-point weights is overwhelmingly printable ASCII text (>78%), which is statistically impossible in naturally trained neural weights.",
                        format!(
                            "{}printable_ratio={:.1}%, lsb_entropy={:.3} bits/byte, preview={:?}",
                            win_prefix,
                            printable_ratio * 100.0,
                            lsb_entropy,
                            preview
                        ),
                        "Extract and inspect the lowest mantissa bytes of this tensor.",
                    )
                    .with_tensor(tensor_name)
                    .with_offset(win_abs_offset),
                );
            } else if unique_bytes >= MIN_UNIQUE_BYTES_ENTROPY
                && lsb_entropy < LOW_ENTROPY_THRESHOLD
                && bit1_entropy < BIT_BIAS_THRESHOLD
            {
                emitted_stat_finding = true;
                findings.push(
                    Finding::new(
                        "QK-STEG-002",
                        format!(
                            "Anomalous Mantissa LSB Entropy Collapse in Tensor '{}'",
                            tensor_name
                        ),
                        Severity::Medium,
                        Confidence::Statistical,
                        ThreatCategory::Steganography,
                        display_loc,
                        "Dense floating-point weight tensor exhibits abnormally low mantissa LSB entropy compared to naturally trained weights (~7.95–8.00 bits/byte), consistent with embedded data or synthetic weight tampering.",
                        format!(
                            "{}dtype={}, elems_sampled={}, low_byte_entropy={:.3}, lsb1_entropy={:.3}, density={:.1}%",
                            win_prefix,
                            dtype_str,
                            plane_cap,
                            lsb_entropy,
                            bit1_entropy,
                            density * 100.0
                        ),
                        "Compare this tensor against the upstream base model or inspect its extracted bit-planes.",
                    )
                    .with_tensor(tensor_name)
                    .with_offset(win_abs_offset),
                );
            } else if unique_bytes >= MIN_UNIQUE_BYTES_ENTROPY
                && bit1_total >= MIN_STATISTICAL_PLANE_ELEMS
            {
                // Conservative Wald–Wolfowitz bit-transition autocorrelation test on the 1-bit LSB plane:
                // catches balanced (~50/50 ones/zeros) structured non-ASCII payloads whose run-length
                // transition rate deviates sharply from iid Bernoulli expectation `2 * p * (1 - p)`.
                if let Some((r_obs, r_exp, z_trans)) =
                    detect_bit_transition_anomaly(bit1_ones, bit1_transitions, bit1_total)
                {
                    emitted_stat_finding = true;
                    findings.push(
                        Finding::new(
                            "QK-STEG-002",
                            format!(
                                "Anomalous 1-Bit Mantissa LSB Transition Autocorrelation in Tensor '{}'",
                                tensor_name
                            ),
                            Severity::Medium,
                            Confidence::Statistical,
                            ThreatCategory::Steganography,
                            display_loc,
                            "The 1-bit LSB stream of dense floating-point weights exhibits an abnormal bit-transition rate compared to iid random mantissa noise (`2*p*(1-p)`), consistent with structured or run-length-correlated steganographic payloads.",
                            format!(
                                "{}dtype={}, bits_sampled={}, obs_transition_rate={:.4} vs expected={:.4} (z={:.1}, density={:.1}%)",
                                win_prefix,
                                dtype_str,
                                bit1_total,
                                r_obs,
                                r_exp,
                                z_trans,
                                density * 100.0
                            ),
                            "Extract the 1-bit LSB plane and compare this tensor against the upstream base model.",
                        )
                        .with_tensor(tensor_name)
                        .with_offset(win_abs_offset),
                    );
                }
            }
        }
    }

    StegoResult {
        lsb_entropy: min_lsb_entropy,
        findings,
    }
}

/// Evaluates whether a 1-bit LSB stream's observed `0->1`/`1->0` transition count violates
/// iid Bernoulli uniformity (`expected rate = 2 * p * (1 - p)`).
///
/// Requires both extreme statistical isolation (`|z| > 12.0`) and a large absolute transition
/// rate shift (`|r_obs - r_exp| > 0.08`) so clean Gaussian FP16/FP32/FP64 weights remain at
/// 0% false positives.
fn detect_bit_transition_anomaly(
    ones: usize,
    transitions: usize,
    total_bits: usize,
) -> Option<(f64, f64, f64)> {
    if total_bits < MIN_STATISTICAL_PLANE_ELEMS {
        return None;
    }
    let n = total_bits as f64;
    let n1 = ones as f64;
    let n0 = n - n1;
    let p = n1 / n;
    // Extreme bit-proportion skew is already handled by entropy; require balanced band for transition test.
    if !(0.05..=0.95).contains(&p) {
        return None;
    }
    let r_obs = (transitions as f64) / (n - 1.0);
    let r_exp = 2.0 * p * (1.0 - p);
    let diff = (r_obs - r_exp).abs();
    if diff <= BIT_TRANSITION_RATE_DELTA_THRESHOLD {
        return None;
    }
    // Exact conditional Wald–Wolfowitz variance for number of runs / transitions:
    // mu_T = 2*n0*n1 / n, Var(T) = 2*n0*n1*(2*n0*n1 - n) / (n^2 * (n - 1)).
    let two_n0_n1 = 2.0 * n0 * n1;
    let var_t = (two_n0_n1 * (two_n0_n1 - n)) / (n * n * (n - 1.0));
    if var_t <= 1e-12 || !var_t.is_finite() {
        return None;
    }
    let mu_t = two_n0_n1 / n;
    let z = ((transitions as f64) - mu_t).abs() / var_t.sqrt();
    if z > BIT_TRANSITION_Z_THRESHOLD {
        Some((r_obs, r_exp, z))
    } else {
        None
    }
}

/// Emits a deterministic `QK-STEG-001` critical finding for a confirmed magic-header hit inside
/// an extracted floating-point mantissa bit-plane.
#[allow(clippy::too_many_arguments)]
fn emit_stego_magic_finding(
    findings: &mut Vec<Finding>,
    title: String,
    description: &str,
    evidence: String,
    remediation: &str,
    display_loc: &str,
    tensor_name: &str,
    tensor_abs_offset: u64,
) {
    findings.push(
        Finding::new(
            "QK-STEG-001",
            title,
            Severity::Critical,
            Confidence::Deterministic,
            ThreatCategory::Steganography,
            display_loc,
            description,
            evidence,
            remediation,
        )
        .with_tensor(tensor_name)
        .with_offset(tensor_abs_offset),
    );
}

/// Computes the empirical Shannon entropy `H(X) = -sum_i p_i * log2(p_i)` (in bits/byte,
/// ranging from `0.0` for constant buffers to `8.0` for uniform random bytes).
pub fn shannon_entropy(data: &[u8]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut counts = [0u64; 256];
    for &b in data {
        counts[b as usize] += 1;
    }
    let n = data.len() as f64;
    let mut h = 0.0f64;
    for &c in &counts {
        if c > 0 {
            let p = (c as f64) / n;
            h -= p * p.log2();
        }
    }
    h
}

fn is_norm_or_bias_name(name: &str) -> bool {
    let lower = name.to_lowercase();
    lower.contains("norm")
        || lower.ends_with(".bias")
        || lower == "bias"
        || lower.contains("scale")
        || lower.contains("rotary")
        || lower.contains("inv_freq")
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
        fn normal_f32(&mut self, std: f32) -> f32 {
            let u1 = ((self.next_u64() >> 11) as f64 / (1u64 << 53) as f64).max(1e-12);
            let u2 = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
            (((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32) * std
        }
        fn normal_f64(&mut self, std: f64) -> f64 {
            let u1 = ((self.next_u64() >> 11) as f64 / (1u64 << 53) as f64).max(1e-12);
            let u2 = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos() * std
        }
    }

    fn make_valid_elf64() -> Vec<u8> {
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
    fn multi_window_detects_mid_tensor_and_tail_stego_beyond_512k_prefix() {
        let mut rng = TestRng(0x1122_3344_5566_7788);
        // 1.5M FP32 elements (~6 MiB) -> well past the 512K-element start window!
        let total_elems = 1_500_000usize;
        let mut raw = Vec::with_capacity(total_elems * 4);
        for _ in 0..total_elems {
            raw.extend_from_slice(&rng.normal_f32(0.05).to_le_bytes());
        }

        // Clean large tensor -> zero FPs across all 3 windows!
        let clean = scan_tensor_steganography(
            &raw,
            "F32",
            "model.layers.0.mlp.up_proj.weight",
            "large_clean.safetensors",
            0x1000,
            16 * 1024 * 1024,
        );
        assert!(
            clean.findings.is_empty(),
            "clean 1.5M FP32 tensor triggered FP: {:?}",
            clean.findings
        );

        // Hide ELF header in low-byte mantissa right in the middle of the tensor (~elem 750_000).
        let mut mid_evil = raw.clone();
        let elf = make_valid_elf64();
        let mid_elem = total_elems / 2;
        for (i, &b) in elf.iter().enumerate() {
            mid_evil[(mid_elem + i) * 4] = b;
        }
        let res_mid = scan_tensor_steganography(
            &mid_evil,
            "F32",
            "model.layers.0.mlp.up_proj.weight",
            "large_mid.safetensors",
            0x1000,
            16 * 1024 * 1024,
        );
        let hit = res_mid
            .findings
            .iter()
            .find(|f| f.rule_id == "QK-STEG-001" && f.severity == Severity::Critical)
            .expect("expected mid-tensor QK-STEG-001");
        assert!(
            hit.evidence.contains("middle window"),
            "expected middle window tag in evidence: {}",
            hit.evidence
        );
        assert_eq!(hit.byte_offset, Some(0x1000 + (mid_elem as u64) * 4));
    }

    #[test]
    fn lsb_first_4bit_nibble_stego_is_detected() {
        let mut rng = TestRng(0xCAFE_BABE_1234_5678);
        let mut raw = Vec::with_capacity(20_000 * 4);
        for _ in 0..20_000 {
            raw.extend_from_slice(&rng.normal_f32(0.05).to_le_bytes());
        }

        // Embed ELF header using LSB-first 4-bit nibbles: first weight carries low nibble,
        // second weight carries high nibble -> reconstructed by `(lo << 4) | hi`.
        let elf = make_valid_elf64();
        for (i, &b) in elf.iter().enumerate() {
            let w0 = (200 + i * 2) * 4;
            let w1 = (200 + i * 2 + 1) * 4;
            raw[w0] = (raw[w0] & 0xF0) | (b & 0x0F);
            raw[w1] = (raw[w1] & 0xF0) | (b >> 4);
        }

        let res = scan_tensor_steganography(
            &raw,
            "F32",
            "model.layers.2.mlp.down_proj.weight",
            "nib_lsb.safetensors",
            0,
            16 * 1024 * 1024,
        );
        assert!(
            res.findings
                .iter()
                .any(|f| f.rule_id == "QK-STEG-001"
                    && f.title.contains("4-bit Mantissa (LSB-first)")),
            "expected LSB-first 4-bit nibble stego detection: {:?}",
            res.findings
        );
    }

    #[test]
    fn bit_transition_check_catches_balanced_structured_payload_with_zero_fp_on_gaussian() {
        let mut rng = TestRng(0x9876_5432_10FE_DCBA);
        let n = 32_768usize;
        let mut f64_raw = Vec::with_capacity(n * 8);
        for _ in 0..n {
            f64_raw.extend_from_slice(&rng.normal_f64(0.05).to_le_bytes());
        }
        let clean = scan_tensor_steganography(
            &f64_raw,
            "F64",
            "model.layers.1.mlp.gate_proj.weight",
            "clean_f64.safetensors",
            0,
            16 * 1024 * 1024,
        );
        assert!(
            clean.findings.is_empty(),
            "clean Gaussian F64 triggered FP: {:?}",
            clean.findings
        );

        // Overwrite ONLY the 1-bit LSB with a balanced 50/50 alternating 16-bit run pattern
        // (8 zeros then 8 ones -> 50% ones, high byte-0 entropy ~7.99, but transition rate = 0.125 vs 0.50!).
        let mut structured = f64_raw.clone();
        for i in 0..n {
            let bit = if (i / 8) % 2 == 0 { 0u8 } else { 1u8 };
            structured[i * 8] = (structured[i * 8] & 0xFE) | bit;
        }
        let detected = scan_tensor_steganography(
            &structured,
            "F64",
            "model.layers.1.mlp.gate_proj.weight",
            "structured_lsb.safetensors",
            0,
            16 * 1024 * 1024,
        );
        assert!(
            detected
                .findings
                .iter()
                .any(|f| f.rule_id == "QK-STEG-002" && f.title.contains("Transition")),
            "expected QK-STEG-002 bit-transition finding: {:?}",
            detected.findings
        );
    }
}
