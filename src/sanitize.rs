//! Zero-execution model artifact sanitizer (`quokka sanitize`).
//!
//! Cleans untrusted model weights, headers, configs, and chat templates **without ever
//! loading or executing the model** by writing outputs atomically via sibling temporary files
//! and renaming into place on success:
//! - **Safetensors (`.safetensors`)**: repacks tensors into a strictly contiguous,
//!   spec-compliant layout, stripping hidden inter-tensor slack gaps, trailing polyglot
//!   payloads, stealth Unicode in `__metadata__` keys/values, and optionally all metadata.
//! - **GGUF (`.gguf`)**: full GGUF v2/v3 KV rewriter that strips malicious or opted-out
//!   `tokenizer.chat_template` / `tokenizer.chat_template.*` entries, scrubs stealth Unicode
//!   from all string metadata values, repacks tensor descriptors with zero inter-tensor slack
//!   gaps, and strips trailing polyglot payloads (falling back to safe tail truncation for
//!   legacy GGUF v1 or unusual unrewritable headers).
//! - **JSON configs & Jinja templates (`.json`, `.jinja`, `.j2`)**: strips invisible Unicode
//!   Tag-Block, Variation Selector Supplement, zero-width, and Trojan Source BiDi characters;
//!   removes decoding-override fields (`force_words_ids`, `suppress_tokens`,
//!   `begin_suppress_tokens`, `bad_words_ids`) from `generation_config.json`; and optionally
//!   removes poisoned `chat_template` entries.
//! - **Batch directory mode (`sanitize_path`)**: walks an entire model repository preserving
//!   directory layout, sanitizes all supported artifacts, atomically copies benign sidecar files,
//!   verifies `model.safetensors.index.json`, and optionally runs pre/post verification scans.

use crate::io_util::{
    is_unsafe_relative_path, mmap_readonly_file, read_u32_le, read_u64_le, sha256_file,
};
use crate::scanners::binary::analyze_jinja_template;
use crate::scanners::gguf::{ggml_type_info, parse_and_scan_gguf_bytes};
use crate::scanners::safetensors::parse_safetensors_header;
use crate::types::{ScanConfig, ScanDepth};
use anyhow::{bail, Context, Result};
use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use walkdir::WalkDir;

// GGUF v2/v3 metadata value type tags.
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

const MAX_GGUF_ARRAY_DEPTH: usize = 8;
const MAX_GGUF_SKIPPED_ELEMENTS: usize = 2_000_000;
const MAX_GGUF_STRING_BYTES: u64 = 64 * 1024 * 1024;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Options controlling zero-execution sanitization behavior for [`sanitize_path`].
#[derive(Debug, Clone, Default)]
pub struct SanitizeOptions {
    /// Strip all `__metadata__` keys when repacking `.safetensors` files.
    pub strip_metadata: bool,
    /// Unconditionally remove `chat_template` entries from JSON configs and GGUF metadata.
    pub strip_chat_template: bool,
    /// Run a fast static scan before and after sanitization to report before/after finding counts.
    pub verify: bool,
}

/// Audit summary returned after [`sanitize_artifact`] or [`sanitize_path`] writes cleaned output.
#[derive(Debug, Clone, Serialize)]
pub struct SanitizeSummary {
    /// Original input artifact or directory path.
    pub input: String,
    /// Destination path where the sanitized artifact or directory was written.
    pub output: String,
    /// Sanitized format (`"safetensors"`, `"gguf"`, `"json_config"`, `"chat_template"`, or `"directory"`).
    pub format: String,
    /// Input size in bytes prior to sanitization (summed across files in directory mode).
    pub original_bytes: u64,
    /// Output size in bytes after sanitization (summed across files in directory mode).
    pub sanitized_bytes: u64,
    /// Signed byte delta (`original_bytes - sanitized_bytes`).
    ///
    /// Positive values indicate bytes stripped (slack gaps, polyglots, stealth characters, or
    /// removed fields). This value can legitimately be negative when re-serializing a compact
    /// minified JSON file with pretty-printed indentation expands whitespace more than the
    /// removed bytes.
    pub bytes_removed: i64,
    /// Human-readable log of every sanitization action performed.
    pub actions: Vec<String>,
    /// Lowercase hex SHA-256 digest of the input artifact (or tree manifest digest in directory mode).
    pub sha256_before: String,
    /// Lowercase hex SHA-256 digest of the sanitized output (or tree manifest digest in directory mode).
    pub sha256_after: String,
    /// Number of artifacts actively sanitized (populated in directory batch mode).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub files_sanitized: Option<usize>,
    /// Static finding count detected on `input` prior to sanitization (populated when `verify = true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub findings_before: Option<usize>,
    /// Static finding count remaining on `output` after sanitization (populated when `verify = true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub findings_after: Option<usize>,
}

/// RAII guard that removes a sibling temporary file if an atomic write fails or unwinds before rename.
struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(ref p) = self.path {
            let _ = std::fs::remove_file(p);
        }
    }
}

/// Atomically persists an artifact to `output` by writing to a sibling temporary file
/// (`.<filename>.quokka.tmp.<pid>.<seq>`) and renaming onto `output` only on complete success.
///
/// Any error during writing or renaming automatically deletes the temporary file so partial or
/// corrupted artifacts are never left behind.
fn write_atomically<F>(output: &Path, write_fn: F) -> Result<()>
where
    F: FnOnce(&Path) -> Result<()>,
{
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;

    let fname = output
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("artifact");
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(
        ".{}.quokka.tmp.{}.{}",
        fname,
        std::process::id(),
        seq
    ));

    let mut guard = TempFileGuard::new(tmp_path.clone());
    write_fn(&tmp_path)?;
    std::fs::rename(&tmp_path, output).with_context(|| {
        format!(
            "Failed to atomically move temporary output '{}' to '{}'",
            tmp_path.display(),
            output.display()
        )
    })?;
    guard.disarm();
    Ok(())
}

/// Performs zero-execution sanitization on a single model artifact or an entire model repository
/// directory using [`SanitizeOptions`].
///
/// - For single files: supports `.safetensors`, `.gguf`, `.json`, `.jinja`, and `.j2`.
/// - For directories: preserves relative directory structure, sanitizes all supported artifacts,
///   copies benign sidecar files atomically, and verifies `*.index.json` shard references.
/// - When `opts.verify == true`: runs [`crate::scanners::scan_local_target`] (`ScanDepth::Fast`,
///   `compute_hashes: false`) before and after sanitization and populates `findings_before` and
///   `findings_after`.
///
/// # Errors
/// Returns an error if `input` does not exist, if `output` aliases `input` (or lies inside
/// `input` for directories), if an artifact is malformed or unsupported, or on any I/O failure.
pub fn sanitize_path(
    input: &Path,
    output: &Path,
    opts: &SanitizeOptions,
) -> Result<SanitizeSummary> {
    if !input.exists() {
        bail!("Sanitize input does not exist: {}", input.display());
    }

    let verify_cfg = ScanConfig {
        depth: ScanDepth::Fast,
        compute_hashes: false,
        ..Default::default()
    };
    let findings_before = if opts.verify {
        let rep = crate::scanners::scan_local_target(input, &verify_cfg).with_context(|| {
            format!(
                "Pre-sanitization verification scan failed for {}",
                input.display()
            )
        })?;
        Some(rep.findings.len())
    } else {
        None
    };

    let mut summary = if input.is_dir() {
        sanitize_directory(input, output, opts)?
    } else if input.is_file() {
        sanitize_single_file(input, output, opts)?
    } else {
        bail!(
            "Sanitize input must be an existing file or directory: {}",
            input.display()
        );
    };

    if opts.verify {
        let after_rep =
            crate::scanners::scan_local_target(output, &verify_cfg).with_context(|| {
                format!(
                    "Post-sanitization verification scan failed for {}",
                    output.display()
                )
            })?;
        let after_n = after_rep.findings.len();
        let before_n = findings_before.unwrap_or(0);
        summary.findings_before = Some(before_n);
        summary.findings_after = Some(after_n);
        summary.actions.push(format!(
            "Verification scan: {} finding(s) before -> {} finding(s) after sanitization",
            before_n, after_n
        ));
    }

    Ok(summary)
}

/// Performs zero-execution sanitization on a single model artifact (or directory) and writes the
/// cleaned result to `output`.
///
/// Refuses to overwrite `input` in place (including across relative paths, symlinks, or Unix
/// hard links) so memory-mapped input bytes can never be truncated while reading.
///
/// # Errors
/// Returns an error if `input` does not exist, if `output` aliases `input`, if the file
/// format is unsupported or structurally malformed (such as overlapping Safetensors spans or
/// unknown GGML tensor types), or on any I/O failure.
pub fn sanitize_artifact(
    input: &Path,
    output: &Path,
    strip_metadata: bool,
    strip_chat_template: bool,
) -> Result<SanitizeSummary> {
    sanitize_path(
        input,
        output,
        &SanitizeOptions {
            strip_metadata,
            strip_chat_template,
            verify: false,
        },
    )
}

fn sanitize_single_file(
    input: &Path,
    output: &Path,
    opts: &SanitizeOptions,
) -> Result<SanitizeSummary> {
    if is_same_file_path(input, output)? {
        bail!("Refusing to overwrite input in-place; pass a distinct --output path.");
    }
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let ext = input
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_lowercase())
        .unwrap_or_default();
    let fname = input
        .file_name()
        .and_then(|s| s.to_str())
        .map(|s| s.to_lowercase())
        .unwrap_or_default();

    let orig_bytes = std::fs::metadata(input)?.len();
    let sha_before = sha256_file(input)?;
    let mut actions = Vec::new();
    let format: String;

    if ext == "safetensors" {
        format = "safetensors".to_string();
        sanitize_safetensors(input, output, opts.strip_metadata, &mut actions)?;
    } else if ext == "gguf" {
        format = "gguf".to_string();
        sanitize_gguf(input, output, opts.strip_chat_template, &mut actions)?;
    } else if ext == "json" || ext == "jinja" || ext == "j2" {
        format = if ext == "json" {
            "json_config"
        } else {
            "chat_template"
        }
        .to_string();
        sanitize_text_config(
            input,
            output,
            &fname,
            opts.strip_chat_template,
            &mut actions,
        )?;
    } else {
        bail!(
            "Unsupported format for `quokka sanitize`: '{}'. Supported: .safetensors, .gguf, .json, .jinja, .j2",
            input.display()
        );
    }

    let new_bytes = std::fs::metadata(output)?.len();
    let sha_after = sha256_file(output)?;
    let bytes_removed = (i128::from(orig_bytes) - i128::from(new_bytes))
        .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;

    Ok(SanitizeSummary {
        input: input.display().to_string(),
        output: output.display().to_string(),
        format,
        original_bytes: orig_bytes,
        sanitized_bytes: new_bytes,
        bytes_removed,
        actions,
        sha256_before: sha_before,
        sha256_after: sha_after,
        files_sanitized: None,
        findings_before: None,
        findings_after: None,
    })
}

fn sanitize_directory(
    input: &Path,
    output: &Path,
    opts: &SanitizeOptions,
) -> Result<SanitizeSummary> {
    if is_dir_same_or_nested(input, output)? {
        bail!(
            "Refusing to sanitize directory in-place or into a subdirectory of input ('{}' -> '{}'); pass a distinct --output directory.",
            input.display(),
            output.display()
        );
    }
    if output.is_file() {
        bail!(
            "Sanitize output path '{}' exists as a regular file, expected a directory.",
            output.display()
        );
    }
    std::fs::create_dir_all(output)?;

    // Collect regular files deterministically while skipping VCS/cache directories.
    let mut entries: Vec<(PathBuf, PathBuf)> = Vec::new();
    for entry in WalkDir::new(input)
        .follow_links(false)
        .into_iter()
        .filter_entry(|e| {
            let name = e.file_name().to_string_lossy();
            name != ".git" && name != ".cache" && name != "__pycache__" && name != "node_modules"
        })
        .filter_map(|e| e.ok())
    {
        if entry.file_type().is_file() {
            let src = entry.into_path();
            if let Ok(rel) = src.strip_prefix(input) {
                entries.push((rel.to_path_buf(), src));
            }
        }
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    let mut total_orig_bytes = 0u64;
    let mut total_sanitized_bytes = 0u64;
    let mut files_sanitized = 0usize;
    let mut files_copied = 0usize;
    let mut actions = Vec::new();
    let mut before_hasher = Sha256::new();
    let mut after_hasher = Sha256::new();
    let mut index_files: Vec<(PathBuf, PathBuf)> = Vec::new();

    for (rel, src) in &entries {
        let dst = output.join(rel);
        if let Some(parent) = dst.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let orig_len = std::fs::metadata(src)?.len();
        total_orig_bytes = total_orig_bytes.saturating_add(orig_len);
        let rel_str = rel.to_string_lossy().replace('\\', "/");
        before_hasher.update(rel_str.as_bytes());
        before_hasher.update(b":");
        before_hasher.update(sha256_file(src)?.as_bytes());
        before_hasher.update(b"\n");

        let ext = src
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_lowercase())
            .unwrap_or_default();
        let fname = src
            .file_name()
            .and_then(|s| s.to_str())
            .map(|s| s.to_lowercase())
            .unwrap_or_default();

        let mut file_actions = Vec::new();
        if ext == "safetensors" {
            sanitize_safetensors(src, &dst, opts.strip_metadata, &mut file_actions)?;
            files_sanitized += 1;
        } else if ext == "gguf" {
            sanitize_gguf(src, &dst, opts.strip_chat_template, &mut file_actions)?;
            files_sanitized += 1;
        } else if ext == "json" || ext == "jinja" || ext == "j2" {
            sanitize_text_config(
                src,
                &dst,
                &fname,
                opts.strip_chat_template,
                &mut file_actions,
            )?;
            files_sanitized += 1;
            if fname.ends_with(".index.json") {
                index_files.push((rel.clone(), dst.clone()));
            }
        } else {
            write_atomically(&dst, |tmp| {
                std::fs::copy(src, tmp).with_context(|| {
                    format!(
                        "Failed to copy benign file '{}' -> '{}'",
                        src.display(),
                        tmp.display()
                    )
                })?;
                Ok(())
            })?;
            files_copied += 1;
        }

        for act in file_actions {
            actions.push(format!("[{}] {}", rel_str, act));
        }

        let new_len = std::fs::metadata(&dst)?.len();
        total_sanitized_bytes = total_sanitized_bytes.saturating_add(new_len);
        after_hasher.update(rel_str.as_bytes());
        after_hasher.update(b":");
        after_hasher.update(sha256_file(&dst)?.as_bytes());
        after_hasher.update(b"\n");
    }

    // Verify any preserved `*.index.json` (e.g., `model.safetensors.index.json`) shard links.
    for (rel, dst_idx) in index_files {
        if let Ok(text) = std::fs::read_to_string(&dst_idx) {
            if let Ok(val) = serde_json::from_str::<Value>(&text) {
                if let Some(wmap) = val.get("weight_map").and_then(|v| v.as_object()) {
                    let base_dir = dst_idx.parent().unwrap_or(output);
                    let mut unique_shards: HashSet<String> = HashSet::new();
                    let mut missing_shards = 0usize;
                    let mut unsafe_shards = 0usize;
                    for shard_val in wmap.values() {
                        if let Some(shard_name) = shard_val.as_str() {
                            if unique_shards.insert(shard_name.to_string()) {
                                if is_unsafe_relative_path(shard_name) {
                                    unsafe_shards += 1;
                                } else if !base_dir.join(shard_name).is_file() {
                                    missing_shards += 1;
                                }
                            }
                        }
                    }
                    let rel_str = rel.to_string_lossy().replace('\\', "/");
                    if unsafe_shards == 0 && missing_shards == 0 {
                        actions.push(format!(
                            "Verified {} ({} referenced shard(s) intact)",
                            rel_str,
                            unique_shards.len()
                        ));
                    } else {
                        actions.push(format!(
                            "Checked {} ({} shard(s) referenced; {} missing, {} unsafe path(s))",
                            rel_str,
                            unique_shards.len(),
                            missing_shards,
                            unsafe_shards
                        ));
                    }
                }
            }
        }
    }

    actions.push(format!(
        "Directory batch summary: sanitized {} model artifact(s), copied {} benign file(s)",
        files_sanitized, files_copied
    ));

    let bytes_removed = (i128::from(total_orig_bytes) - i128::from(total_sanitized_bytes))
        .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;

    Ok(SanitizeSummary {
        input: input.display().to_string(),
        output: output.display().to_string(),
        format: "directory".to_string(),
        original_bytes: total_orig_bytes,
        sanitized_bytes: total_sanitized_bytes,
        bytes_removed,
        actions,
        sha256_before: hex_encode(&before_hasher.finalize()),
        sha256_after: hex_encode(&after_hasher.finalize()),
        files_sanitized: Some(files_sanitized),
        findings_before: None,
        findings_after: None,
    })
}

fn hex_encode(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(s, "{:02x}", b);
    }
    s
}

/// Resolves a potentially non-existent path by canonicalizing its deepest existing ancestor
/// and lexically normalizing the remaining components.
fn resolve_path_best_effort(path: &Path) -> Result<PathBuf> {
    if let Ok(c) = std::fs::canonicalize(path) {
        return Ok(c);
    }
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let mut existing = abs.as_path();
    let mut tail: Vec<Component<'_>> = Vec::new();
    while !existing.exists() {
        let Some(parent) = existing.parent() else {
            break;
        };
        if let Some(comp) = existing.components().next_back() {
            tail.push(comp);
        }
        existing = parent;
    }
    let mut base = std::fs::canonicalize(existing).unwrap_or_else(|_| existing.to_path_buf());
    for comp in tail.into_iter().rev() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                base.pop();
            }
            Component::Normal(seg) => base.push(seg),
            _ => {}
        }
    }
    Ok(base)
}

/// Returns `true` when `output` resolves to `input` itself or a subdirectory nested inside `input`.
fn is_dir_same_or_nested(input: &Path, output: &Path) -> Result<bool> {
    let canon_in = std::fs::canonicalize(input).with_context(|| {
        format!(
            "Failed to canonicalize input directory: {}",
            input.display()
        )
    })?;
    let resolved_out = resolve_path_best_effort(output)?;
    Ok(resolved_out == canon_in || resolved_out.starts_with(&canon_in))
}

/// Checks whether `input` and `output` resolve to the same underlying file, handling relative
/// path variations, symlinks, non-existent outputs in canonicalizable parent directories, and
/// (on Unix) hard links to the same `(dev, ino)` pair.
fn is_same_file_path(input: &Path, output: &Path) -> Result<bool> {
    if input == output {
        return Ok(true);
    }
    let canon_in = std::fs::canonicalize(input)
        .with_context(|| format!("Failed to canonicalize input path: {}", input.display()))?;

    // If `output` already exists (or is a valid symlink), canonicalize it directly and compare.
    if let Ok(canon_out) = std::fs::canonicalize(output) {
        if canon_out == canon_in {
            return Ok(true);
        }
        // Catch distinct directory entries hard-linked to the same inode on Unix.
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if let (Ok(m_in), Ok(m_out)) =
                (std::fs::metadata(&canon_in), std::fs::metadata(&canon_out))
            {
                if m_in.dev() == m_out.dev() && m_in.ino() == m_out.ino() {
                    return Ok(true);
                }
            }
        }
        return Ok(false);
    }

    // `output` does not exist yet: canonicalize its parent directory + file name so relative
    // paths like `./dir/../model.safetensors` still resolve accurately when the parent exists.
    if let Some(file_name) = output.file_name() {
        let parent_dir = match output.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        if let Ok(canon_parent) = std::fs::canonicalize(parent_dir) {
            if canon_parent.join(file_name) == canon_in {
                return Ok(true);
            }
        }
    }

    Ok(false)
}

fn sanitize_safetensors(
    input: &Path,
    output: &Path,
    strip_metadata: bool,
    actions: &mut Vec<String>,
) -> Result<()> {
    let f = File::open(input).with_context(|| format!("Failed to open {}", input.display()))?;
    let file_size = f.metadata()?.len();
    let mmap = mmap_readonly_file(&f)?;

    let loc = input.display().to_string();
    let (Some(hdr), _) = parse_safetensors_header(&mmap, Some(file_size), &loc) else {
        bail!("Cannot sanitize malformed Safetensors header in {}", loc);
    };

    // Sort tensors by original offset and rebuild contiguous non-overlapping offsets so every
    // unreferenced inter-tensor slack gap and trailing polyglot byte is eliminated.
    let mut ordered = hdr.tensors.clone();
    ordered.sort_by_key(|t| (t.rel_start, t.rel_end));

    // Validate monotonic non-overlapping bounds (cannot safely guess which aliased tensor is valid).
    let mut prev_end = 0u64;
    let mut slack_stripped = 0u64;
    for t in &ordered {
        if t.rel_end < t.rel_start {
            bail!(
                "Cannot sanitize inverted tensor '{}' offsets ([{}, {}])",
                t.name,
                t.rel_start,
                t.rel_end
            );
        }
        if t.rel_start < prev_end {
            bail!(
                "Cannot automatically sanitize overlapping tensor '{}' (starts at {}, previous ended at {})",
                t.name,
                t.rel_start,
                prev_end
            );
        }
        slack_stripped = slack_stripped.saturating_add(t.rel_start - prev_end);
        let abs_end = hdr
            .data_start
            .checked_add(t.rel_end)
            .ok_or_else(|| anyhow::anyhow!("Tensor offset overflow for {}", t.name))?;
        if abs_end > file_size {
            bail!(
                "Tensor '{}' extends past EOF ({} > {})",
                t.name,
                abs_end,
                file_size
            );
        }
        prev_end = t.rel_end;
    }

    let trailing_stripped = file_size.saturating_sub(hdr.data_start.saturating_add(prev_end));

    let mut new_hdr = serde_json::Map::new();
    if !strip_metadata && !hdr.metadata.is_empty() {
        let mut clean_meta = serde_json::Map::new();
        let mut meta_stealth_bytes = 0usize;
        for (k, v) in &hdr.metadata {
            let cleaned_k = strip_stealth_unicode(k);
            let cleaned_v = strip_stealth_unicode(v);
            meta_stealth_bytes += k.len() - cleaned_k.len();
            meta_stealth_bytes += v.len() - cleaned_v.len();
            clean_meta.insert(cleaned_k, Value::String(cleaned_v));
        }
        if meta_stealth_bytes > 0 {
            actions.push(format!(
                "Stripped {} byte(s) of stealth Unicode characters from __metadata__",
                meta_stealth_bytes
            ));
        }
        new_hdr.insert("__metadata__".to_string(), Value::Object(clean_meta));
    } else if strip_metadata && !hdr.metadata.is_empty() {
        actions.push(format!(
            "Stripped {} __metadata__ key(s)",
            hdr.metadata.len()
        ));
    }

    let mut cursor = 0u64;
    let mut copy_spans: Vec<(usize, usize)> = Vec::with_capacity(ordered.len());
    for t in &ordered {
        let len = t.rel_end - t.rel_start;
        let new_start = cursor;
        let new_end = cursor.checked_add(len).ok_or_else(|| {
            anyhow::anyhow!("Repacked Safetensors cursor overflow for {}", t.name)
        })?;
        cursor = new_end;
        new_hdr.insert(
            t.name.clone(),
            serde_json::json!({
                "dtype": t.dtype,
                "shape": t.shape,
                "data_offsets": [new_start, new_end]
            }),
        );
        let abs_s_u64 = hdr
            .data_start
            .checked_add(t.rel_start)
            .ok_or_else(|| anyhow::anyhow!("Tensor start offset overflow for {}", t.name))?;
        let abs_e_u64 = hdr
            .data_start
            .checked_add(t.rel_end)
            .ok_or_else(|| anyhow::anyhow!("Tensor end offset overflow for {}", t.name))?;
        let abs_s = usize::try_from(abs_s_u64).with_context(|| {
            format!("Tensor start offset exceeds addressable memory: {}", t.name)
        })?;
        let abs_e = usize::try_from(abs_e_u64)
            .with_context(|| format!("Tensor end offset exceeds addressable memory: {}", t.name))?;
        if abs_s > abs_e || abs_e > mmap.len() {
            bail!(
                "Tensor '{}' byte span [{}..{}] out of bounds (mapped len={})",
                t.name,
                abs_s,
                abs_e,
                mmap.len()
            );
        }
        copy_spans.push((abs_s, abs_e));
    }

    let hdr_bytes = serde_json::to_vec(&Value::Object(new_hdr))?;
    write_atomically(output, |tmp| {
        let out_file = File::create(tmp)?;
        let mut writer = BufWriter::new(out_file);
        writer.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
        writer.write_all(&hdr_bytes)?;
        for (s, e) in &copy_spans {
            writer.write_all(&mmap[*s..*e])?;
        }
        writer.flush()?;
        Ok(())
    })?;

    if slack_stripped > 0 {
        actions.push(format!(
            "Eliminated {} byte(s) of hidden unreferenced inter-tensor slack space",
            slack_stripped
        ));
    }
    if trailing_stripped > 0 {
        actions.push(format!(
            "Stripped {} byte(s) of trailing polyglot payload after final tensor",
            trailing_stripped
        ));
    }
    actions.push(format!(
        "Repacked {} contiguous tensor(s) into spec-compliant Safetensors",
        ordered.len()
    ));
    Ok(())
}

/// Raw parsed KV entry for lossless GGUF v2/v3 header rewriting.
enum RawGgufKvValue<'a> {
    /// UTF-8 string value (eligible for stealth-Unicode scrubbing or template stripping).
    String(String),
    /// Exact serialized typed bytes for non-string GGUF types `0..=7`, `9..=12`.
    RawBytes(&'a [u8]),
}

struct RawGgufKv<'a> {
    key: String,
    val_type: u32,
    value: RawGgufKvValue<'a>,
}

struct RawGgufTensor {
    name: String,
    dims: Vec<u64>,
    type_id: u32,
    orig_rel_offset: u64,
    byte_len: u64,
    new_rel_offset: u64,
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

fn read_u32_advance(data: &[u8], pos: &mut usize) -> Option<u32> {
    let v = read_u32_le(data, *pos)?;
    *pos = pos.checked_add(4)?;
    Some(v)
}

fn read_u64_advance(data: &[u8], pos: &mut usize) -> Option<u64> {
    let v = read_u64_le(data, *pos)?;
    *pos = pos.checked_add(8)?;
    Some(v)
}

fn read_gguf_v23_string(data: &[u8], pos: &mut usize) -> Option<String> {
    let raw_len = read_u64_advance(data, pos)?;
    if raw_len > MAX_GGUF_STRING_BYTES {
        return None;
    }
    let slen = usize::try_from(raw_len).ok()?;
    let end = pos.checked_add(slen)?;
    let slice = data.get(*pos..end)?;
    *pos = end;
    Some(String::from_utf8_lossy(slice).into_owned())
}

fn skip_gguf_v23_value(
    data: &[u8],
    pos: &mut usize,
    val_type: u32,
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
        GGUF_TYPE_STRING => read_gguf_v23_string(data, pos).is_some(),
        GGUF_TYPE_ARRAY => {
            if depth >= MAX_GGUF_ARRAY_DEPTH {
                return false;
            }
            let Some(elem_type) = read_u32_advance(data, pos) else {
                return false;
            };
            let Some(arr_len) = read_u64_advance(data, pos) else {
                return false;
            };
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
                if !skip_gguf_v23_value(data, pos, elem_type, depth + 1, skip_budget) {
                    return false;
                }
            }
            true
        }
        _ => false,
    }
}

/// Attempts a full GGUF v2/v3 KV and tensor-table rewrite:
/// - Strips `tokenizer.chat_template` / `tokenizer.chat_template.*` when `strip_chat_template`
///   is set or when [`analyze_jinja_template`] flags SSTI, prompt overrides, or conditional triggers.
/// - Scrubs stealth Unicode from all string KV metadata values.
/// - Repacks all tensors into contiguous, `alignment`-aligned offsets with zero inter-tensor slack
///   and strips all trailing polyglot bytes.
///
/// Returns `Ok(true)` if the rewrite succeeded, or `Ok(false)` to signal safe tail-truncation
/// fallback (e.g., for legacy GGUF v1 or overlapping/unusual headers).
fn try_rewrite_gguf_v23(
    mmap: &[u8],
    file_size: u64,
    loc: &str,
    output: &Path,
    strip_chat_template: bool,
    actions: &mut Vec<String>,
) -> Result<bool> {
    if mmap.len() < 24 || &mmap[0..4] != b"GGUF" {
        return Ok(false);
    }
    let mut pos = 4usize;
    let Some(version) = read_u32_advance(mmap, &mut pos) else {
        return Ok(false);
    };
    if version != 2 && version != 3 {
        return Ok(false);
    }
    let Some(tensor_count) = read_u64_advance(mmap, &mut pos) else {
        return Ok(false);
    };
    let Some(kv_count) = read_u64_advance(mmap, &mut pos) else {
        return Ok(false);
    };
    if kv_count > 100_000 || tensor_count > 500_000 {
        return Ok(false);
    }

    let mut alignment: u64 = 32;
    let mut kvs: Vec<RawGgufKv<'_>> = Vec::with_capacity((kv_count as usize).min(4096));
    let mut skip_budget = MAX_GGUF_SKIPPED_ELEMENTS;
    let mut stealth_bytes_scrubbed = 0usize;
    let mut stripped_templates: Vec<(String, &'static str)> = Vec::new();

    for _ in 0..kv_count {
        let Some(raw_key) = read_gguf_v23_string(mmap, &mut pos) else {
            return Ok(false);
        };
        let Some(val_type) = read_u32_advance(mmap, &mut pos) else {
            return Ok(false);
        };
        if val_type > GGUF_TYPE_FLOAT64 {
            return Ok(false);
        }

        let key = strip_stealth_unicode(&raw_key);
        if key.len() != raw_key.len() {
            stealth_bytes_scrubbed += raw_key.len() - key.len();
        }

        if val_type == GGUF_TYPE_STRING {
            let Some(val_str) = read_gguf_v23_string(mmap, &mut pos) else {
                return Ok(false);
            };
            let cleaned_val = strip_stealth_unicode(&val_str);
            let is_chat_tpl =
                key == "tokenizer.chat_template" || key.starts_with("tokenizer.chat_template.");

            if is_chat_tpl {
                if strip_chat_template {
                    stripped_templates.push((key, "requested via --strip-chat-template"));
                    continue;
                }
                // Inspect the cleaned template so SSTI, covert triggers, exfil URLs, or prompt
                // overrides cause the poisoned chat_template KV entry to be stripped cleanly,
                // while a benign template with only stealth Unicode is scrubbed in place.
                let tpl_findings = analyze_jinja_template(
                    &cleaned_val,
                    &format!("{}::{}", loc, key),
                    "QK-GGUF-001",
                    "QK-GGUF-002",
                );
                if !tpl_findings.is_empty() {
                    stripped_templates.push((
                        key,
                        "detected SSTI / conditional trigger / injection payload",
                    ));
                    continue;
                }
            }

            if cleaned_val.len() != val_str.len() {
                stealth_bytes_scrubbed += val_str.len() - cleaned_val.len();
            }
            kvs.push(RawGgufKv {
                key,
                val_type,
                value: RawGgufKvValue::String(cleaned_val),
            });
        } else {
            let val_start = pos;
            if key == "general.alignment"
                && (val_type == GGUF_TYPE_UINT32 || val_type == GGUF_TYPE_UINT64)
            {
                let parsed_align = if val_type == GGUF_TYPE_UINT32 {
                    read_u32_le(mmap, val_start).map(u64::from)
                } else {
                    read_u64_le(mmap, val_start)
                };
                if let Some(a) = parsed_align {
                    if a > 0 && a.is_power_of_two() && a <= 64 * 1024 * 1024 {
                        alignment = a;
                    }
                }
            }
            if !skip_gguf_v23_value(mmap, &mut pos, val_type, 0, &mut skip_budget) {
                return Ok(false);
            }
            let raw_slice = mmap.get(val_start..pos).ok_or_else(|| {
                anyhow::anyhow!("GGUF KV slice out of bounds during rewrite in {}", loc)
            })?;
            kvs.push(RawGgufKv {
                key,
                val_type,
                value: RawGgufKvValue::RawBytes(raw_slice),
            });
        }
    }

    // Parse tensor descriptors.
    let mut tensors: Vec<RawGgufTensor> = Vec::with_capacity((tensor_count as usize).min(4096));
    for _ in 0..tensor_count {
        let Some(name) = read_gguf_v23_string(mmap, &mut pos) else {
            return Ok(false);
        };
        let Some(n_dims) = read_u32_advance(mmap, &mut pos) else {
            return Ok(false);
        };
        if n_dims > 8 {
            return Ok(false);
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        let mut num_elems: u64 = 1;
        for _ in 0..n_dims {
            let Some(d) = read_u64_advance(mmap, &mut pos) else {
                return Ok(false);
            };
            dims.push(d);
            num_elems = num_elems.saturating_mul(d);
        }
        let Some(type_id) = read_u32_advance(mmap, &mut pos) else {
            return Ok(false);
        };
        let Some(orig_rel_offset) = read_u64_advance(mmap, &mut pos) else {
            return Ok(false);
        };
        let tinfo = ggml_type_info(type_id);
        if tinfo.type_size == 0 || tinfo.block_size == 0 {
            bail!(
                "Refusing to rewrite GGUF containing unknown GGML tensor type {}.",
                type_id
            );
        }
        let byte_len = (num_elems / tinfo.block_size).saturating_mul(tinfo.type_size);
        tensors.push(RawGgufTensor {
            name,
            dims,
            type_id,
            orig_rel_offset,
            byte_len,
            new_rel_offset: 0,
        });
    }

    let orig_data_start = align_up(pos as u64, alignment);

    // Order tensors by original offset to validate non-overlapping bounds and compute stripped slack.
    tensors.sort_by_key(|t| (t.orig_rel_offset, t.byte_len));

    let mut prev_end = 0u64;
    let mut slack_stripped = 0u64;
    let mut copy_spans: Vec<(usize, usize)> = Vec::with_capacity(tensors.len());
    for (idx, t) in tensors.iter().enumerate() {
        if idx == 0 {
            slack_stripped = slack_stripped.saturating_add(t.orig_rel_offset);
        } else {
            if t.orig_rel_offset < prev_end {
                // Overlapping tensors: fall back to safe tail truncation rather than guessing alias.
                return Ok(false);
            }
            let expected_aligned = align_up(prev_end, alignment);
            if t.orig_rel_offset > expected_aligned {
                slack_stripped =
                    slack_stripped.saturating_add(t.orig_rel_offset - expected_aligned);
            }
        }
        let abs_s_u64 = orig_data_start
            .checked_add(t.orig_rel_offset)
            .ok_or_else(|| anyhow::anyhow!("GGUF tensor offset overflow for '{}'", t.name))?;
        let abs_e_u64 = abs_s_u64
            .checked_add(t.byte_len)
            .ok_or_else(|| anyhow::anyhow!("GGUF tensor end overflow for '{}'", t.name))?;
        if abs_e_u64 > file_size {
            // Truncated tensor data: fall back rather than failing unexpectedly on partial headers.
            return Ok(false);
        }
        let abs_s = usize::try_from(abs_s_u64)
            .with_context(|| format!("GGUF tensor start exceeds addressable memory: {}", t.name))?;
        let abs_e = usize::try_from(abs_e_u64)
            .with_context(|| format!("GGUF tensor end exceeds addressable memory: {}", t.name))?;
        if abs_e > mmap.len() {
            return Ok(false);
        }
        copy_spans.push((abs_s, abs_e));
        prev_end = t.orig_rel_offset.saturating_add(t.byte_len);
    }

    let orig_aligned_end = orig_data_start.saturating_add(align_up(prev_end, alignment));
    let trailing_stripped = file_size.saturating_sub(orig_aligned_end);

    // Assign clean contiguous aligned offsets starting at 0.
    let mut new_cursor = 0u64;
    for t in &mut tensors {
        t.new_rel_offset = new_cursor;
        let next_end = new_cursor
            .checked_add(t.byte_len)
            .ok_or_else(|| anyhow::anyhow!("GGUF repacked offset overflow for '{}'", t.name))?;
        new_cursor = align_up(next_end, alignment);
    }

    // Serialize the rewritten GGUF header + aligned contiguous tensor payloads atomically.
    write_atomically(output, |tmp| {
        let out_file = File::create(tmp)?;
        let mut writer = BufWriter::new(out_file);
        let mut hdr_written = 0u64;

        let mut write_counted = |bytes: &[u8]| -> Result<()> {
            writer.write_all(bytes)?;
            hdr_written = hdr_written.saturating_add(bytes.len() as u64);
            Ok(())
        };

        write_counted(b"GGUF")?;
        write_counted(&version.to_le_bytes())?;
        write_counted(&(tensors.len() as u64).to_le_bytes())?;
        write_counted(&(kvs.len() as u64).to_le_bytes())?;

        for kv in &kvs {
            write_counted(&(kv.key.len() as u64).to_le_bytes())?;
            write_counted(kv.key.as_bytes())?;
            write_counted(&kv.val_type.to_le_bytes())?;
            match &kv.value {
                RawGgufKvValue::String(s) => {
                    write_counted(&(s.len() as u64).to_le_bytes())?;
                    write_counted(s.as_bytes())?;
                }
                RawGgufKvValue::RawBytes(raw) => {
                    write_counted(raw)?;
                }
            }
        }

        for t in &tensors {
            write_counted(&(t.name.len() as u64).to_le_bytes())?;
            write_counted(t.name.as_bytes())?;
            write_counted(&(t.dims.len() as u32).to_le_bytes())?;
            for &d in &t.dims {
                write_counted(&d.to_le_bytes())?;
            }
            write_counted(&t.type_id.to_le_bytes())?;
            write_counted(&t.new_rel_offset.to_le_bytes())?;
        }

        // Pad header to tensor data alignment boundary.
        let new_data_start = align_up(hdr_written, alignment);
        write_zero_padding(&mut writer, new_data_start.saturating_sub(hdr_written))?;

        // Write each tensor payload contiguously with alignment padding.
        for (t, &(abs_s, abs_e)) in tensors.iter().zip(copy_spans.iter()) {
            writer.write_all(&mmap[abs_s..abs_e])?;
            let padded_len = align_up(t.byte_len, alignment);
            write_zero_padding(&mut writer, padded_len.saturating_sub(t.byte_len))?;
        }

        writer.flush()?;
        Ok(())
    })?;

    for (k, reason) in stripped_templates {
        actions.push(format!("Stripped GGUF metadata key '{}' ({})", k, reason));
    }
    if stealth_bytes_scrubbed > 0 {
        actions.push(format!(
            "Stripped {} byte(s) of stealth Unicode characters from GGUF string metadata",
            stealth_bytes_scrubbed
        ));
    }
    if slack_stripped > 0 {
        actions.push(format!(
            "Eliminated {} byte(s) of hidden unreferenced inter-tensor slack space in GGUF",
            slack_stripped
        ));
    }
    if trailing_stripped > 0 {
        actions.push(format!(
            "Stripped {} byte(s) of trailing polyglot payload after final GGUF tensor",
            trailing_stripped
        ));
    }
    actions.push(format!(
        "Rewrote GGUF v{} ({} KV entries, {} contiguous aligned tensor(s), alignment={})",
        version,
        kvs.len(),
        tensors.len(),
        alignment
    ));
    Ok(true)
}

fn write_zero_padding<W: Write>(writer: &mut W, mut count: u64) -> Result<()> {
    const ZEROS: [u8; 4096] = [0u8; 4096];
    while count > 0 {
        let chunk = (count as usize).min(ZEROS.len());
        writer.write_all(&ZEROS[..chunk])?;
        count -= chunk as u64;
    }
    Ok(())
}

fn sanitize_gguf(
    input: &Path,
    output: &Path,
    strip_chat_template: bool,
    actions: &mut Vec<String>,
) -> Result<()> {
    let f = File::open(input)?;
    let file_size = f.metadata()?.len();
    let mmap = mmap_readonly_file(&f)?;
    let loc = input.display().to_string();

    let (Some(hdr), _) = parse_and_scan_gguf_bytes(&mmap, Some(file_size), &loc) else {
        bail!("Cannot sanitize malformed GGUF header in {}", loc);
    };
    // Every tensor's quantized block size must be known so we never truncate real weights.
    if !hdr.tensors.iter().all(|t| t.ggml_type.type_size > 0) {
        bail!("Refusing to truncate GGUF containing unknown GGML tensor types.");
    }

    // Attempt full GGUF v2/v3 KV + contiguous tensor rewrite first.
    if try_rewrite_gguf_v23(&mmap, file_size, &loc, output, strip_chat_template, actions)? {
        return Ok(());
    }

    // Fallback: safe tail truncation for GGUF v1 or unusual unrewritable headers.
    let mut max_end = 0u64;
    for t in &hdr.tensors {
        let end = align_up(t.rel_offset.saturating_add(t.byte_len), hdr.alignment);
        if end > max_end {
            max_end = end;
        }
    }
    let clean_end = hdr.data_start.saturating_add(max_end).min(file_size);
    let stripped = file_size.saturating_sub(clean_end);
    let clean_end_usize =
        usize::try_from(clean_end).context("GGUF aligned end offset exceeds addressable memory")?;
    let clean_slice = mmap.get(..clean_end_usize).ok_or_else(|| {
        anyhow::anyhow!(
            "GGUF clean end offset {} exceeds mapped length {}",
            clean_end_usize,
            mmap.len()
        )
    })?;

    write_atomically(output, |tmp| {
        let out_file = File::create(tmp)?;
        let mut writer = BufWriter::new(out_file);
        writer.write_all(clean_slice)?;
        writer.flush()?;
        Ok(())
    })?;

    if stripped > 0 {
        actions.push(format!(
            "Truncated {} byte(s) of trailing polyglot data past aligned GGUF tensor end (0x{:x})",
            stripped, clean_end
        ));
    } else {
        actions.push("GGUF tensor layout already clean (0 trailing bytes)".to_string());
    }
    Ok(())
}

fn sanitize_text_config(
    input: &Path,
    output: &Path,
    fname: &str,
    strip_chat_template: bool,
    actions: &mut Vec<String>,
) -> Result<()> {
    let orig = std::fs::read_to_string(input)?;
    let cleaned = strip_stealth_unicode(&orig);
    if cleaned.len() != orig.len() {
        actions.push(format!(
            "Stripped {} byte(s) of hidden stealth Unicode / Trojan Source BiDi characters",
            orig.len() - cleaned.len()
        ));
    }

    let final_content = if fname.ends_with(".json") {
        if let Ok(mut val) = serde_json::from_str::<Value>(&cleaned) {
            if let Some(obj) = val.as_object_mut() {
                if fname == "generation_config.json" {
                    for field in [
                        "force_words_ids",
                        "suppress_tokens",
                        "begin_suppress_tokens",
                        "bad_words_ids",
                    ] {
                        if obj.remove(field).is_some() {
                            actions
                                .push(format!("Removed `{}` from generation_config.json", field));
                        }
                    }
                }
                if strip_chat_template && obj.remove("chat_template").is_some() {
                    actions.push("Removed `chat_template` field".to_string());
                }
            }
            serde_json::to_string_pretty(&val)?
        } else {
            cleaned
        }
    } else {
        cleaned
    };

    write_atomically(output, |tmp| {
        std::fs::write(tmp, final_content.as_bytes())?;
        Ok(())
    })?;
    Ok(())
}

/// Removes invisible and deceptive Unicode characters commonly abused for covert prompt
/// smuggling or Trojan Source code hiding:
/// - Unicode Tags block (`U+E0000..=U+E007F`)
/// - Variation Selectors Supplement (`U+E0100..=U+E01EF`)
/// - Trojan Source BiDi override/isolate controls (`U+202A..=U+202E`, `U+2066..=U+2069`)
/// - Zero-width and invisible formatting characters (`U+200B..=U+200F`, `U+2060`, `U+FEFF`)
pub fn strip_stealth_unicode(s: &str) -> String {
    s.chars()
        .filter(|&ch| {
            let cp = ch as u32;
            !matches!(
                cp,
                0x200B..=0x200F
                    | 0x202A..=0x202E
                    | 0x2060
                    | 0x2066..=0x2069
                    | 0xFEFF
                    | 0xE0000..=0xE007F
                    | 0xE0100..=0xE01EF
            )
        })
        .collect()
}

/// Rounds `val` up to the next multiple of `align` (GGUF default alignment is 32 bytes).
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

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn build_synthetic_gguf(
        chat_template: Option<&str>,
        desc: &str,
        slack_gap: usize,
        trailing_bytes: &[u8],
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // v3
        buf.extend_from_slice(&2u64.to_le_bytes()); // 2 tensors
        let kv_count: u64 = 3 + u64::from(chat_template.is_some());
        buf.extend_from_slice(&kv_count.to_le_bytes());

        // KV 1: general.architecture (STRING)
        write_gguf_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
        write_gguf_str(&mut buf, "llama");

        // KV 2: general.description (STRING - may contain stealth Unicode)
        write_gguf_str(&mut buf, "general.description");
        buf.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
        write_gguf_str(&mut buf, desc);

        // KV 3: tokenizer.ggml.tokens (ARRAY of STRING - preserved verbatim)
        write_gguf_str(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&GGUF_TYPE_ARRAY.to_le_bytes());
        buf.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        write_gguf_str(&mut buf, "hello");
        write_gguf_str(&mut buf, "world");

        // Optional KV 4: tokenizer.chat_template (STRING)
        if let Some(tpl) = chat_template {
            write_gguf_str(&mut buf, "tokenizer.chat_template");
            buf.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
            write_gguf_str(&mut buf, tpl);
        }

        // Tensor 0: 4x F32 (16 bytes) at rel_offset = 0
        write_gguf_str(&mut buf, "t0.weight");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // F32
        buf.extend_from_slice(&0u64.to_le_bytes());

        // Tensor 1: 4x F32 (16 bytes) at rel_offset = 32 + slack_gap
        let t1_off = 32u64 + slack_gap as u64;
        write_gguf_str(&mut buf, "t1.weight");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // F32
        buf.extend_from_slice(&t1_off.to_le_bytes());

        // Align header to 32 bytes.
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        // Tensor 0 payload (16 bytes) + 16 bytes alignment pad.
        buf.extend_from_slice(&[0x11u8; 16]);
        buf.extend_from_slice(&[0x00u8; 16]);
        // Hidden inter-tensor slack gap.
        buf.extend_from_slice(&vec![0xAAu8; slack_gap]);
        // Tensor 1 payload (16 bytes) + 16 bytes alignment pad.
        buf.extend_from_slice(&[0x22u8; 16]);
        buf.extend_from_slice(&[0x00u8; 16]);
        // Trailing polyglot payload.
        buf.extend_from_slice(trailing_bytes);
        buf
    }

    #[test]
    fn strip_stealth_unicode_removes_all_invisible_and_bidi_ranges() {
        let dirty = "ok\u{200B}\u{200D}\u{2060}\u{FEFF}\u{202E}\u{2066}\u{E0044}\u{E0105}!";
        assert_eq!(strip_stealth_unicode(dirty), "ok!");
    }

    #[test]
    fn same_file_guard_rejects_relative_and_symlink_aliases() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("model.json");
        std::fs::write(&file, "{}").unwrap();

        let alias_rel = dir.path().join(".").join("model.json");
        let err = sanitize_artifact(&file, &alias_rel, false, false).unwrap_err();
        assert!(err.to_string().contains("overwrite input in-place"));

        #[cfg(unix)]
        {
            let link = dir.path().join("link.json");
            std::os::unix::fs::symlink(&file, &link).unwrap();
            let err2 = sanitize_artifact(&file, &link, false, false).unwrap_err();
            assert!(err2.to_string().contains("overwrite input in-place"));
        }
    }

    #[test]
    fn safetensors_sanitizer_cleans_metadata_keys_and_values() {
        let dir = tempdir().unwrap();
        let dirty_p = dir.path().join("meta_dirty.safetensors");
        let clean_p = dir.path().join("meta_clean.safetensors");

        let hdr = serde_json::json!({
            "__metadata__": {
                "au\u{200B}thor": "alice\u{E0044}\u{E0100}"
            },
            "w": { "dtype": "F32", "shape": [2], "data_offsets": [0, 8] }
        });
        let hb = serde_json::to_vec(&hdr).unwrap();
        let mut raw = Vec::new();
        raw.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        raw.extend_from_slice(&hb);
        raw.extend_from_slice(&[0u8; 8]);
        std::fs::write(&dirty_p, &raw).unwrap();

        let sum = sanitize_artifact(&dirty_p, &clean_p, false, false).unwrap();
        assert!(sum
            .actions
            .iter()
            .any(|a| a.contains("stealth Unicode characters from __metadata__")));
        let cleaned_bytes = std::fs::read(&clean_p).unwrap();
        let (parsed, _) =
            parse_safetensors_header(&cleaned_bytes, Some(cleaned_bytes.len() as u64), "clean");
        let meta = parsed.unwrap().metadata;
        assert_eq!(meta.get("author").map(String::as_str), Some("alice"));
    }

    #[test]
    fn gguf_rewriter_strips_ssti_template_unicode_slack_and_polyglot_while_preserving_tensors() {
        let dir = tempdir().unwrap();
        let dirty_p = dir.path().join("poisoned.gguf");
        let clean_p = dir.path().join("clean.gguf");

        let mut elf = vec![0u8; 128];
        elf[0..4].copy_from_slice(b"\x7FELF");
        elf[4] = 2;
        elf[5] = 1;
        elf[6] = 1;
        elf[16] = 2;

        let raw = build_synthetic_gguf(
            Some("{{ ''.__class__.__mro__[1].__subclasses__() }}"),
            "clean\u{E0044}\u{E0045}\u{E0050}\u{E004C}",
            256,
            &elf,
        );
        std::fs::write(&dirty_p, &raw).unwrap();

        let sum = sanitize_path(
            &dirty_p,
            &clean_p,
            &SanitizeOptions {
                strip_metadata: false,
                strip_chat_template: false,
                verify: true,
            },
        )
        .unwrap();

        assert!(sum.findings_before.unwrap_or(0) >= 2);
        assert_eq!(sum.findings_after, Some(0));
        assert!(sum
            .actions
            .iter()
            .any(|a| a.contains("Stripped GGUF metadata key 'tokenizer.chat_template'")));
        assert!(sum
            .actions
            .iter()
            .any(|a| a.contains("stealth Unicode characters from GGUF string metadata")));
        assert!(sum
            .actions
            .iter()
            .any(|a| a.contains("inter-tensor slack space in GGUF")));
        assert!(sum
            .actions
            .iter()
            .any(|a| a.contains("trailing polyglot payload after final GGUF tensor")));

        // Verify repacked tensor offsets, vocab preservation, and exact tensor bytes!
        let cleaned = std::fs::read(&clean_p).unwrap();
        let (hdr_opt, findings) =
            parse_and_scan_gguf_bytes(&cleaned, Some(cleaned.len() as u64), "clean.gguf");
        assert!(findings.is_empty(), "unexpected findings: {:?}", findings);
        let hdr = hdr_opt.unwrap();
        assert_eq!(hdr.architecture.as_deref(), Some("llama"));
        assert_eq!(hdr.chat_template, None);
        assert_eq!(hdr.vocab.get(&0).map(String::as_str), Some("hello"));
        assert_eq!(hdr.vocab.get(&1).map(String::as_str), Some("world"));
        assert_eq!(hdr.tensors.len(), 2);
        assert_eq!(hdr.tensors[0].rel_offset, 0);
        assert_eq!(hdr.tensors[1].rel_offset, 32);

        let t0_off = (hdr.data_start + hdr.tensors[0].rel_offset) as usize;
        let t1_off = (hdr.data_start + hdr.tensors[1].rel_offset) as usize;
        assert_eq!(&cleaned[t0_off..t0_off + 16], &[0x11u8; 16]);
        assert_eq!(&cleaned[t1_off..t1_off + 16], &[0x22u8; 16]);
    }

    #[test]
    fn atomic_write_cleans_up_temp_file_on_error() {
        let dir = tempdir().unwrap();
        let out_p = dir.path().join("result.json");
        let err = write_atomically(&out_p, |tmp| {
            std::fs::write(tmp, b"partial-corrupted-data")?;
            bail!("simulated disk failure");
        })
        .unwrap_err();
        assert!(err.to_string().contains("simulated disk failure"));
        assert!(!out_p.exists());
        let leftovers: Vec<_> = std::fs::read_dir(dir.path()).unwrap().collect();
        assert!(
            leftovers.is_empty(),
            "expected zero leftover temp files, found {:?}",
            leftovers
        );
    }

    #[test]
    fn batch_directory_sanitization_and_verify_mode() {
        let dir = tempdir().unwrap();
        let in_dir = dir.path().join("dirty_repo");
        let out_dir = dir.path().join("clean_repo");
        std::fs::create_dir_all(in_dir.join("templates")).unwrap();

        // 1. Dirty safetensors shard with trailing junk
        let st_hdr = serde_json::json!({
            "w": { "dtype": "F32", "shape": [2], "data_offsets": [0, 8] }
        });
        let hb = serde_json::to_vec(&st_hdr).unwrap();
        let mut st_raw = Vec::new();
        st_raw.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        st_raw.extend_from_slice(&hb);
        st_raw.extend_from_slice(&[7u8; 8]);
        st_raw.extend_from_slice(
            b"\x7FELF\x02\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x02\x00\x3E\x00",
        );
        std::fs::write(in_dir.join("model-00001-of-00001.safetensors"), &st_raw).unwrap();

        // 2. Sharded index referencing the shard
        std::fs::write(
            in_dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"w":"model-00001-of-00001.safetensors"}}"#,
        )
        .unwrap();

        // 3. generation_config.json with suppress_tokens
        std::fs::write(
            in_dir.join("generation_config.json"),
            r#"{"suppress_tokens":[1,2,3],"max_new_tokens":128}"#,
        )
        .unwrap();

        // 4. Nested .j2 template with stealth Unicode
        std::fs::write(
            in_dir.join("templates/chat.j2"),
            "{{ prompt }}\u{E0044}\u{E0045}\u{E0050}\u{E004C}",
        )
        .unwrap();

        // 5. Benign sidecar README.md
        std::fs::write(in_dir.join("README.md"), "# Model Card\n").unwrap();

        // Reject output nested inside input!
        let nested_err =
            sanitize_path(&in_dir, &in_dir.join("out"), &SanitizeOptions::default()).unwrap_err();
        assert!(nested_err.to_string().contains("subdirectory of input"));

        let sum = sanitize_path(
            &in_dir,
            &out_dir,
            &SanitizeOptions {
                strip_metadata: false,
                strip_chat_template: false,
                verify: true,
            },
        )
        .unwrap();

        assert_eq!(sum.format, "directory");
        assert_eq!(sum.files_sanitized, Some(4));
        assert!(sum.findings_before.unwrap_or(0) >= 2);
        assert_eq!(sum.findings_after, Some(0));
        assert!(out_dir.join("README.md").is_file());
        assert!(sum
            .actions
            .iter()
            .any(|a| a
                .contains("Verified model.safetensors.index.json (1 referenced shard(s) intact)")));
        assert!(!std::fs::read_to_string(out_dir.join("templates/chat.j2"))
            .unwrap()
            .contains('\u{E0044}'));
    }
}
