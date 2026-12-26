//! Pure-Rust IEEE-754 (`F32`, `F16`, `F64`), `BF16`, and OCP FP8 (`F8_E4M3`, `F8_E5M2`) zero-copy codecs.
//!
//! Model checkpoint formats (`Safetensors`, `GGUF`, and dequantized buffers) store tensor
//! weights as tightly packed little-endian bit patterns. This module decodes individual
//! elements directly from memory-mapped `&[u8]` slices without allocating intermediate
//! tensor copies or invoking external C/GPU libraries.
//!
//! ## Precision Handling
//! - [`FloatDtype::decode_at`] returns `f32` for tight single-precision loops and matches
//!   the native storage precision of `F8_E4M3`, `F8_E5M2`, `F16`, `BF16`, and `F32` checkpoints.
//! - [`FloatDtype::decode_at_f64`] returns native `f64` directly for `F64` tensors so
//!   statistical moment accumulation never loses mantissa bits or overflows `f32::MAX`.

/// Exact pure-Rust IEEE-754 binary16 (FP16) to binary32 (FP32) conversion.
///
/// Layout comparison:
/// - **FP16**: 1 sign bit | 5 exponent bits (bias 15) | 10 fraction bits.
/// - **FP32**: 1 sign bit | 8 exponent bits (bias 127) | 23 fraction bits.
///
/// Normal values re-bias the exponent by `127 - 15 = 112` and shift the fraction left by
/// `23 - 10 = 13` bits. Subnormal FP16 values (`exp == 0, frac != 0`, representing
/// `frac * 2^-24 = (frac / 2^10) * 2^-14`) are normalized into normal FP32 numbers.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;

    let f_bits = if exp == 0 {
        if frac == 0 {
            // Preserve signed zero (+0.0 / -0.0).
            sign
        } else {
            // Subnormal FP16 -> normalized FP32:
            // Unbiased exponent starts at -14 (1 - 15); shift mantissa left until the
            // implicit leading bit reaches bit 10 (0x0400), decrementing `e` each step.
            let mut m = frac;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            // Strip implicit leading 1 bit, apply FP32 bias (+127), and align 10 -> 23 mantissa bits (<< 13).
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        // Infinity (frac == 0) or quiet/signaling NaN (frac != 0) with payload shifted << 13.
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        // Normal FP16 -> normal FP32: re-bias exponent (+112 = 127 - 15) and align mantissa (<< 13).
        sign | ((exp + 112) << 23) | (frac << 13)
    };

    f32::from_bits(f_bits)
}

/// Exact pure-Rust Brain Floating Point (`BF16`) to IEEE-754 `f32` conversion.
///
/// `BF16` shares the exact same sign bit and 8-bit exponent (bias 127) as IEEE-754 `f32`,
/// retaining the upper 7 mantissa bits and truncating the lower 16 bits. Zero-extending into
/// the upper half of a `u32` (`<< 16`) therefore reconstructs the exact `f32` bit pattern
/// for all normal, subnormal, zero, infinity, and NaN values.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Exact pure-Rust OCP FP8 E4M3FN (`F8_E4M3`) to IEEE-754 `f32` conversion.
///
/// Layout (OCP FP8 Specification v1.0):
/// - **Sign**: 1 bit (bit 7).
/// - **Exponent**: 4 bits (bits 6..=3, bias `7`).
/// - **Mantissa**: 3 bits (bits 2..=0).
/// - **Special values**: `exp == 15 && mant == 7` (`0x7F` / `0xFF`) encodes `NaN`; there is
///   no infinity encoding (`0x7E` = `+448.0`, `0xFE` = `-448.0`).
/// - **Subnormals**: `exp == 0 && mant != 0` encodes `(-1)^s * mant * 2^-9`.
#[inline]
pub fn f8_e4m3_to_f32(bits: u8) -> f32 {
    let sign = ((bits as u32) & 0x80) << 24;
    let exp = ((bits >> 3) & 0x0F) as u32;
    let mant = (bits & 0x07) as u32;

    let f_bits = if exp == 0 {
        if mant == 0 {
            // Preserve signed zero (+0.0 / -0.0).
            sign
        } else {
            // Subnormal E4M3FN: `mant * 2^-9 = (mant / 2^3) * 2^-6`.
            let mut m = mant;
            let mut e: i32 = -6;
            while (m & 0x08) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x07;
            sign | (((e + 127) as u32) << 23) | (m << 20)
        }
    } else if exp == 15 && mant == 7 {
        // Quiet NaN (E4M3FN has no Infinity).
        sign | 0x7FC0_0000
    } else {
        // Normal E4M3FN (including exp == 15, mant <= 6): re-bias (+120 = 127 - 7), align (<< 20).
        sign | ((exp + 120) << 23) | (mant << 20)
    };

    f32::from_bits(f_bits)
}

/// Exact pure-Rust IEEE-style FP8 E5M2 (`F8_E5M2`) to IEEE-754 `f32` conversion.
///
/// Layout (OCP FP8 Specification v1.0):
/// - **Sign**: 1 bit (bit 7).
/// - **Exponent**: 5 bits (bits 6..=2, bias `15`).
/// - **Mantissa**: 2 bits (bits 1..=0).
/// - **Special values**: `exp == 31 && mant == 0` encodes `±Inf`; `exp == 31 && mant != 0`
///   encodes `NaN`. Max finite magnitude is `0x7B` (`57344.0`).
/// - **Subnormals**: `exp == 0 && mant != 0` encodes `(-1)^s * mant * 2^-16`.
#[inline]
pub fn f8_e5m2_to_f32(bits: u8) -> f32 {
    let sign = ((bits as u32) & 0x80) << 24;
    let exp = ((bits >> 2) & 0x1F) as u32;
    let mant = (bits & 0x03) as u32;

    let f_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal E5M2: `mant * 2^-16 = (mant / 2^2) * 2^-14`.
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x04) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03;
            sign | (((e + 127) as u32) << 23) | (m << 21)
        }
    } else if exp == 31 {
        // Infinity (mant == 0) or NaN (mant != 0).
        sign | 0x7F80_0000 | (mant << 21)
    } else {
        // Normal E5M2: re-bias (+112 = 127 - 15) and align 2 -> 23 mantissa bits (<< 21).
        sign | ((exp + 112) << 23) | (mant << 21)
    };

    f32::from_bits(f_bits)
}

/// Supported floating-point element codecs for zero-copy streaming tensor inspection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FloatDtype {
    /// IEEE-754 single-precision 32-bit float (`F32` / `float32`).
    F32,
    /// IEEE-754 half-precision 16-bit float (`F16` / `float16`).
    F16,
    /// Google Brain 16-bit truncated float (`BF16` / `bfloat16`).
    BF16,
    /// IEEE-754 double-precision 64-bit float (`F64` / `float64`).
    F64,
    /// OCP 8-bit floating-point E4M3FN (`F8_E4M3` / `float8_e4m3fn`).
    F8E4M3,
    /// OCP / IEEE-style 8-bit floating-point E5M2 (`F8_E5M2` / `float8_e5m2`).
    F8E5M2,
}

impl FloatDtype {
    /// Parses a Safetensors, GGUF, or NumPy/PyTorch-style floating-point dtype identifier.
    ///
    /// Returns `None` for quantized, integer, boolean, or unrecognized dtypes.
    pub fn parse(dtype: &str) -> Option<Self> {
        match dtype {
            "F32" | "float32" => Some(Self::F32),
            "F16" | "float16" => Some(Self::F16),
            "BF16" | "bfloat16" => Some(Self::BF16),
            "F64" | "float64" => Some(Self::F64),
            "F8_E4M3" | "float8_e4m3fn" => Some(Self::F8E4M3),
            "F8_E5M2" | "float8_e5m2" => Some(Self::F8E5M2),
            _ => None,
        }
    }

    /// Returns the packed byte width of a single element of this dtype (`1`, `2`, `4`, or `8`).
    pub fn elem_bytes(self) -> usize {
        match self {
            Self::F8E4M3 | Self::F8E5M2 => 1,
            Self::F16 | Self::BF16 => 2,
            Self::F32 => 4,
            Self::F64 => 8,
        }
    }

    /// Decodes the `idx`-th little-endian element from `raw` as an `f32`.
    ///
    /// For [`FloatDtype::F64`], values outside the `f32` dynamic range narrow via `as f32`;
    /// prefer [`FloatDtype::decode_at_f64`] when accumulating `f64` statistics.
    ///
    /// # Panics
    /// Panics if `(idx + 1) * self.elem_bytes() > raw.len()` or if `idx * self.elem_bytes()`
    /// overflows `usize`. Callers must validate backing buffer length up front.
    #[inline]
    pub fn decode_at(self, raw: &[u8], idx: usize) -> f32 {
        match self {
            Self::F8E4M3 => f8_e4m3_to_f32(raw[idx]),
            Self::F8E5M2 => f8_e5m2_to_f32(raw[idx]),
            Self::F32 => {
                let o = idx * 4;
                f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]])
            }
            Self::F16 => {
                let o = idx * 2;
                f16_to_f32(u16::from_le_bytes([raw[o], raw[o + 1]]))
            }
            Self::BF16 => {
                let o = idx * 2;
                bf16_to_f32(u16::from_le_bytes([raw[o], raw[o + 1]]))
            }
            Self::F64 => {
                let o = idx * 8;
                f64::from_le_bytes([
                    raw[o],
                    raw[o + 1],
                    raw[o + 2],
                    raw[o + 3],
                    raw[o + 4],
                    raw[o + 5],
                    raw[o + 6],
                    raw[o + 7],
                ]) as f32
            }
        }
    }

    /// Decodes the `idx`-th little-endian element from `raw` as an `f64`.
    ///
    /// Preserves full 53-bit IEEE-754 double precision and exponent range for
    /// [`FloatDtype::F64`] tensors without narrowing through `f32`.
    ///
    /// # Panics
    /// Panics if `(idx + 1) * self.elem_bytes() > raw.len()` or if `idx * self.elem_bytes()`
    /// overflows `usize`. Callers must validate backing buffer length up front.
    #[inline]
    pub fn decode_at_f64(&self, raw: &[u8], idx: usize) -> f64 {
        match *self {
            Self::F64 => {
                let o = idx * 8;
                f64::from_le_bytes([
                    raw[o],
                    raw[o + 1],
                    raw[o + 2],
                    raw[o + 3],
                    raw[o + 4],
                    raw[o + 5],
                    raw[o + 6],
                    raw[o + 7],
                ])
            }
            other => other.decode_at(raw, idx) as f64,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_at_f64_preserves_full_double_range_and_precision() {
        let vals = [1.0e200_f64, 1.0 + 1e-12_f64, -3.25e-180_f64];
        let mut raw = Vec::with_capacity(vals.len() * 8);
        for v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(FloatDtype::F64.decode_at_f64(&raw, 0), 1.0e200_f64);
        assert!(FloatDtype::F64.decode_at(&raw, 0).is_infinite());
        assert!((FloatDtype::F64.decode_at_f64(&raw, 1) - (1.0 + 1e-12_f64)).abs() < 1e-15);
        assert_eq!(FloatDtype::F64.decode_at_f64(&raw, 2), -3.25e-180_f64);
    }

    #[test]
    fn fp8_e4m3fn_exact_special_subnormal_and_normal_values() {
        // Signed zeros.
        assert_eq!(f8_e4m3_to_f32(0x00).to_bits(), 0.0f32.to_bits());
        assert_eq!(f8_e4m3_to_f32(0x80).to_bits(), (-0.0f32).to_bits());

        // Subnormals: mant * 2^-9 (mant = 1..=7).
        for mant in 1u8..=7 {
            let expected = (mant as f32) * 2.0f32.powi(-9);
            assert_eq!(f8_e4m3_to_f32(mant), expected);
            assert_eq!(f8_e4m3_to_f32(0x80 | mant), -expected);
        }

        // Smallest positive normal (exp=1, mant=0 -> 2^-6 = 8 * 2^-9).
        assert_eq!(f8_e4m3_to_f32(0x08), 2.0f32.powi(-6));
        // 1.0 (exp=7, mant=0 -> 0x38) and -1.5 (sign=1, exp=7, mant=4 -> 0xBC).
        assert_eq!(f8_e4m3_to_f32(0x38), 1.0);
        assert_eq!(f8_e4m3_to_f32(0xBC), -1.5);

        // Max finite values: exp=15, mant=6 (0x7E = +448.0, 0xFE = -448.0; no Infinity in E4M3FN).
        assert_eq!(f8_e4m3_to_f32(0x7E), 448.0);
        assert_eq!(f8_e4m3_to_f32(0xFE), -448.0);
        assert!((0x00u8..=0xFF).all(|b| !f8_e4m3_to_f32(b).is_infinite()));

        // NaN: 0x7F and 0xFF only.
        assert!(f8_e4m3_to_f32(0x7F).is_nan());
        assert!(f8_e4m3_to_f32(0xFF).is_nan());

        // FloatDtype integration.
        let dt = FloatDtype::parse("F8_E4M3").expect("F8_E4M3 parses");
        assert_eq!(dt, FloatDtype::F8E4M3);
        assert_eq!(dt.elem_bytes(), 1);
        let buf = [0x38u8, 0x7E, 0x81, 0x7F];
        assert_eq!(dt.decode_at(&buf, 0), 1.0);
        assert_eq!(dt.decode_at_f64(&buf, 1), 448.0);
        assert_eq!(dt.decode_at(&buf, 2), -2.0f32.powi(-9));
        assert!(dt.decode_at(&buf, 3).is_nan());
    }

    #[test]
    fn fp8_e5m2_exact_special_subnormal_and_normal_values() {
        // Signed zeros.
        assert_eq!(f8_e5m2_to_f32(0x00).to_bits(), 0.0f32.to_bits());
        assert_eq!(f8_e5m2_to_f32(0x80).to_bits(), (-0.0f32).to_bits());

        // Subnormals: mant * 2^-16 (mant = 1..=3).
        for mant in 1u8..=3 {
            let expected = (mant as f32) * 2.0f32.powi(-16);
            assert_eq!(f8_e5m2_to_f32(mant), expected);
            assert_eq!(f8_e5m2_to_f32(0x80 | mant), -expected);
        }

        // Smallest positive normal (exp=1, mant=0 -> 2^-14).
        assert_eq!(f8_e5m2_to_f32(0x04), 2.0f32.powi(-14));
        // 1.0 (exp=15, mant=0 -> 0x3C) and -1.75 (sign=1, exp=15, mant=3 -> 0xBF).
        assert_eq!(f8_e5m2_to_f32(0x3C), 1.0);
        assert_eq!(f8_e5m2_to_f32(0xBF), -1.75);

        // Max finite values: exp=30, mant=3 (0x7B = +57344.0, 0xFB = -57344.0).
        assert_eq!(f8_e5m2_to_f32(0x7B), 57344.0);
        assert_eq!(f8_e5m2_to_f32(0xFB), -57344.0);

        // +/- Infinity: 0x7C and 0xFC.
        assert!(f8_e5m2_to_f32(0x7C).is_infinite() && f8_e5m2_to_f32(0x7C).is_sign_positive());
        assert!(f8_e5m2_to_f32(0xFC).is_infinite() && f8_e5m2_to_f32(0xFC).is_sign_negative());

        // NaN: 0x7D..=0x7F and 0xFD..=0xFF.
        for b in [0x7Du8, 0x7E, 0x7F, 0xFD, 0xFE, 0xFF] {
            assert!(f8_e5m2_to_f32(b).is_nan());
        }

        // FloatDtype integration.
        let dt = FloatDtype::parse("F8_E5M2").expect("F8_E5M2 parses");
        assert_eq!(dt, FloatDtype::F8E5M2);
        assert_eq!(dt.elem_bytes(), 1);
        let buf = [0x3Cu8, 0x7B, 0x7C, 0x7E];
        assert_eq!(dt.decode_at(&buf, 0), 1.0);
        assert_eq!(dt.decode_at_f64(&buf, 1), 57344.0);
        assert!(dt.decode_at(&buf, 2).is_infinite());
        assert!(dt.decode_at(&buf, 3).is_nan());
    }
}
