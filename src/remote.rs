//! Bandwidth-efficient Zero-Download remote Hugging Face Hub scanner.
//!
//! Queries the Hugging Face repository tree API and inspects model artifacts using surgical
//! HTTP `Range` requests — scanning JSON configs, tokenizers, Jinja chat templates, custom
//! Python modeling code, Safetensors headers, GGUF headers, and PyTorch ZIP/ZIP64 `data.pkl`
//! members **without downloading multi-gigabyte tensor weights**.
//!
//! When `--remote-deep` is enabled on [`ScanConfig`], Quokka additionally Range-fetches only
//! small LoRA adapter shards or token embedding matrices (bounded by
//! [`ScanConfig::remote_deep_max_bytes`]) to run remote spectral, steganography, and
//! embedding-outlier forensics.

use crate::forensics::lora::analyze_lora_safetensors;
use crate::forensics::stego::scan_tensor_steganography;
use crate::forensics::weights::{analyze_embedding_outliers, is_embedding_tensor_name};
use crate::io_util::{is_unsafe_relative_path, read_u16_le, read_u32_le, read_u64_le};
use crate::policy::CompiledPolicy;
use crate::scanners::binary::scan_magic_signatures;
use crate::scanners::gguf::parse_and_scan_gguf_bytes;
use crate::scanners::huggingface::{
    extract_vocab_from_tokenizer_json, scan_added_tokens_json, scan_chat_template_file,
    scan_generation_config, scan_hf_config, scan_special_tokens_map, scan_tokenizer_config,
    scan_tokenizer_json,
};
use crate::scanners::keras_tf::{scan_hdf5_bytes, scan_tensorflow_pb_bytes};
use crate::scanners::numpy_joblib::{scan_npy_bytes, scan_pickle_or_joblib_bytes};
use crate::scanners::onnx::scan_onnx_bytes;
use crate::scanners::pickle::scan_pickle_bytes;
use crate::scanners::python_code::scan_python_source;
use crate::scanners::safetensors::{parse_safetensors_header, scan_sharded_index_json};
use crate::types::{
    Confidence, FileRecord, Finding, ScanConfig, ScanMode, ScanReport, Severity, ThreatCategory,
};
use anyhow::{anyhow, bail, Context, Result};
use serde::Deserialize;
use std::collections::HashMap;
use std::io::Read;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Deserialize)]
struct HfTreeEntry {
    #[serde(rename = "type")]
    entry_type: String,
    path: String,
    #[serde(default)]
    size: u64,
    lfs: Option<HfLfsInfo>,
}

#[derive(Debug, Clone, Deserialize)]
struct HfLfsInfo {
    oid: Option<String>,
    size: Option<u64>,
}

/// Parsed Hugging Face Hub model repository identifier and git revision.
#[derive(Debug, Clone)]
pub struct HfTarget {
    /// Repository slug in `"owner/repo"` format (e.g., `"meta-llama/Llama-3.2-1B"`).
    pub repo_id: String,
    /// Git branch, tag, or commit hash (defaults to `"main"` when omitted).
    pub revision: String,
}

/// Parses a remote Hugging Face model reference into an [`HfTarget`].
///
/// Accepts `hf://owner/repo`, `hf://owner/repo@revision`, and web URLs such as
/// `https://huggingface.co/owner/repo` or `https://huggingface.co/owner/repo/tree/<rev>`.
/// Returns `None` for local paths or non-Hugging Face URLs.
pub fn parse_hf_target(input: &str) -> Option<HfTarget> {
    if let Some(rest) = input.strip_prefix("hf://") {
        let (repo, rev) = match rest.split_once('@') {
            Some((r, v)) => (r.trim_matches('/'), v.trim()),
            None => (rest.trim_matches('/'), "main"),
        };
        if repo.contains('/') {
            return Some(HfTarget {
                repo_id: repo.to_string(),
                revision: rev.to_string(),
            });
        }
    }
    if let Some(rest) = input
        .strip_prefix("https://huggingface.co/")
        .or_else(|| input.strip_prefix("http://huggingface.co/"))
    {
        let parts: Vec<&str> = rest.trim_matches('/').split('/').collect();
        if parts.len() >= 2 {
            let repo_id = format!("{}/{}", parts[0], parts[1]);
            let revision = if parts.len() >= 4 && (parts[2] == "tree" || parts[2] == "resolve") {
                parts[3].to_string()
            } else {
                "main".to_string()
            };
            return Some(HfTarget { repo_id, revision });
        }
    }
    None
}

/// Small HTTP Range client wrapper that attaches optional Bearer auth and tracks cumulative
/// downloaded bytes across a remote scan session.
struct RemoteClient<'a> {
    agent: ureq::Agent,
    token: Option<&'a str>,
    total_downloaded: u64,
}

impl<'a> RemoteClient<'a> {
    fn new(token: Option<&'a str>) -> Self {
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(15))
            .timeout_read(Duration::from_secs(30))
            .user_agent(&format!("quokka/{}", crate::types::QUOKKA_VERSION))
            .build();
        Self {
            agent,
            token,
            total_downloaded: 0,
        }
    }

    /// Issues an authenticated HTTP `Range` request for `[start, start + len)` and accounts for
    /// the transferred byte count.
    fn fetch_range(&mut self, url: &str, start: u64, len: u64) -> Result<Vec<u8>> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let end = start.saturating_add(len).saturating_sub(1);
        let mut req = self
            .agent
            .get(url)
            .set("Range", &format!("bytes={}-{}", start, end));
        if let Some(tok) = self.token {
            req = req.set("Authorization", &format!("Bearer {}", tok));
        }
        let resp = req.call().map_err(|e| match e {
            ureq::Error::Status(code, _) => anyhow!("HTTP {} fetching {}", code, url),
            ureq::Error::Transport(t) => anyhow!("transport error fetching {}: {}", url, t),
        })?;
        let status = resp.status();
        // When requesting a non-zero offset, require HTTP 206 Partial Content so we never
        // misinterpret a full-file 200 response as starting at `start`.
        if start > 0 && status != 206 {
            bail!(
                "HTTP {} (server did not honor Range offset {}) fetching {}",
                status,
                start,
                url
            );
        }
        if status != 200 && status != 206 {
            bail!("HTTP {} fetching {}", status, url);
        }
        let mut buf = Vec::with_capacity((len as usize).min(1024 * 1024));
        resp.into_reader().take(len).read_to_end(&mut buf)?;
        self.total_downloaded = self.total_downloaded.saturating_add(buf.len() as u64);
        Ok(buf)
    }

    /// Fetches up to `cap` leading bytes of a text artifact and decodes UTF-8 lossily.
    fn fetch_text_capped(&mut self, url: &str, size: u64, cap: u64) -> Result<String> {
        let bytes = self.fetch_range(url, 0, size.min(cap))?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

/// Assigns a deterministic two-phase processing priority to a remote repository path so that
/// tokenizer and metadata manifests (`tokenizer.json`, `config.json`, `tokenizer_config.json`)
/// are always fetched and parsed **before** weight shards (`.safetensors`, `.gguf`, `.bin`, `.pt`)
/// regardless of Hugging Face tree API ordering.
fn remote_entry_priority(path: &str) -> u8 {
    let lower = path.to_lowercase();
    let fname = lower.rsplit('/').next().unwrap_or(&lower);
    match fname {
        "tokenizer.json" => 0,
        "config.json"
        | "tokenizer_config.json"
        | "added_tokens.json"
        | "special_tokens_map.json"
        | "generation_config.json" => 1,
        _ if lower.ends_with(".jinja")
            || lower.ends_with(".j2")
            || lower.ends_with(".index.json")
            || lower.ends_with(".py") =>
        {
            2
        }
        _ => 3,
    }
}

/// Filters `entries` to files not excluded by `policy` and orders metadata/tokenizer files before
/// model weights so `remote_vocab` is populated prior to `--remote-deep` embedding forensics.
fn filter_and_prioritize_entries(
    entries: Vec<HfTreeEntry>,
    policy: &CompiledPolicy,
) -> (Vec<HfTreeEntry>, usize) {
    let mut kept = Vec::new();
    let mut ignored = 0usize;
    for entry in entries.into_iter().filter(|e| e.entry_type == "file") {
        if policy.is_path_ignored(&entry.path) {
            ignored += 1;
            continue;
        }
        kept.push(entry);
    }
    kept.sort_by(|a, b| {
        remote_entry_priority(&a.path)
            .cmp(&remote_entry_priority(&b.path))
            .then_with(|| a.path.cmp(&b.path))
    });
    (kept, ignored)
}

/// Evaluates both built-in text scanners and custom policy rules (`[[custom_rules]]`) for a
/// fetched remote text artifact.
fn evaluate_remote_policy_text(
    policy: &CompiledPolicy,
    text: &str,
    scope: &str,
    loc: &str,
    findings: &mut Vec<Finding>,
) {
    findings.extend(policy.evaluate_text(text, scope, loc));
}

/// Performs a **Zero-Download Remote Scan** of a Hugging Face model repository using the HF Hub
/// API and HTTP `Range` requests.
///
/// Loads policy up front so ignored paths are never fetched over the network, processes
/// metadata/tokenizer files before weight shards so vocabulary maps are always ready for
/// `--remote-deep` embedding forensics, applies `[[custom_rules]]` and expiring `[[waivers]]`,
/// and records any HTTP fetch failures explicitly so coverage gaps never appear silently `SAFE`.
///
/// # Errors
/// Returns an error if an explicitly configured `.quokka.toml` policy fails to load, or if the
/// Hugging Face tree API call fails or returns malformed JSON.
pub fn scan_remote_hf(target: &HfTarget, config: &ScanConfig) -> Result<ScanReport> {
    let start = Instant::now();

    // Load policy UP FRONT before making network fetches so ignored paths save bandwidth and
    // explicit `--config` errors fail fast.
    let (policy, policy_notes) = CompiledPolicy::load_with_trust(
        config.policy_path.as_deref(),
        None,
        config.trust_local_config,
    )?;

    let mut client = RemoteClient::new(config.hf_token.as_deref());

    let tree_url = format!(
        "https://huggingface.co/api/models/{}/tree/{}?recursive=true",
        target.repo_id, target.revision
    );

    let mut req = client.agent.get(&tree_url);
    if let Some(tok) = client.token {
        req = req.set("Authorization", &format!("Bearer {}", tok));
    }

    let resp = req.call().map_err(|e| {
        anyhow!(
            "Failed to query Hugging Face API ({}): {}. (For gated repos, set HF_TOKEN or pass --hf-token)",
            tree_url,
            e
        )
    })?;

    let raw_entries: Vec<HfTreeEntry> = resp
        .into_json()
        .context("Failed to parse Hugging Face repository file tree JSON")?;

    let (entries, ignored_by_policy) = filter_and_prioritize_entries(raw_entries, &policy);

    let mut files = Vec::new();
    let mut findings = Vec::new();
    let mut total_repo_bytes: u64 = 0;
    let mut tensors_analyzed: usize = 0;
    let mut remote_vocab: HashMap<usize, String> = HashMap::new();
    let mut pending_gen_configs: Vec<(String, String)> = Vec::new();
    let mut failed_fetches: Vec<String> = Vec::new();
    let mut remote_deep_budget: u64 = if config.remote_deep {
        config.remote_deep_max_bytes as u64
    } else {
        0
    };

    for entry in entries {
        let size = entry
            .lfs
            .as_ref()
            .and_then(|l| l.size)
            .unwrap_or(entry.size);
        total_repo_bytes = total_repo_bytes.saturating_add(size);
        let sha256 = entry.lfs.as_ref().and_then(|l| l.oid.clone());
        let raw_url = format!(
            "https://huggingface.co/{}/resolve/{}/{}",
            target.repo_id,
            target.revision,
            encode_url_path(&entry.path)
        );
        let loc = format!("hf://{}@{}/{}", target.repo_id, target.revision, entry.path);
        let lower = entry.path.to_lowercase();
        let fname = entry
            .path
            .rsplit('/')
            .next()
            .unwrap_or(&entry.path)
            .to_lowercase();

        let mut format = "unknown".to_string();
        let mut recognized = true;
        let mut scanned = false;
        let mut note: Option<String> = None;

        if fname == "config.json" {
            format = "hf_config".to_string();
            match client.fetch_text_capped(&raw_url, size, 4 * 1024 * 1024) {
                Ok(text) => {
                    findings.extend(scan_hf_config(&text, &loc));
                    evaluate_remote_policy_text(&policy, &text, "config", &loc, &mut findings);
                    scanned = true;
                }
                Err(err) => {
                    let msg = format!("Remote fetch failed: {}", err);
                    failed_fetches.push(format!("{}: {}", entry.path, err));
                    note = Some(msg);
                }
            }
        } else if fname == "tokenizer_config.json" {
            format = "tokenizer_config".to_string();
            match client.fetch_text_capped(&raw_url, size, 4 * 1024 * 1024) {
                Ok(text) => {
                    findings.extend(scan_tokenizer_config(&text, &loc));
                    evaluate_remote_policy_text(&policy, &text, "template", &loc, &mut findings);
                    scanned = true;
                }
                Err(err) => {
                    failed_fetches.push(format!("{}: {}", entry.path, err));
                    note = Some(format!("Remote fetch failed: {}", err));
                }
            }
        } else if fname == "tokenizer.json" {
            format = "tokenizer_json".to_string();
            if size <= 16 * 1024 * 1024 {
                match client.fetch_text_capped(&raw_url, size, size) {
                    Ok(text) => {
                        remote_vocab = extract_vocab_from_tokenizer_json(&text);
                        findings.extend(scan_tokenizer_json(&text, &loc));
                        scanned = true;
                    }
                    Err(err) => {
                        failed_fetches.push(format!("{}: {}", entry.path, err));
                        note = Some(format!("Remote fetch failed: {}", err));
                    }
                }
            } else {
                note = Some("Skipped: exceeds 16 MiB remote tokenizer cap".to_string());
            }
        } else if fname == "added_tokens.json" {
            format = "added_tokens".to_string();
            match client.fetch_text_capped(&raw_url, size, 4 * 1024 * 1024) {
                Ok(text) => {
                    findings.extend(scan_added_tokens_json(&text, &loc));
                    evaluate_remote_policy_text(&policy, &text, "metadata", &loc, &mut findings);
                    scanned = true;
                }
                Err(err) => {
                    failed_fetches.push(format!("{}: {}", entry.path, err));
                    note = Some(format!("Remote fetch failed: {}", err));
                }
            }
        } else if fname == "special_tokens_map.json" {
            format = "special_tokens_map".to_string();
            match client.fetch_text_capped(&raw_url, size, 2 * 1024 * 1024) {
                Ok(text) => {
                    findings.extend(scan_special_tokens_map(&text, &loc));
                    evaluate_remote_policy_text(&policy, &text, "metadata", &loc, &mut findings);
                    scanned = true;
                }
                Err(err) => {
                    failed_fetches.push(format!("{}: {}", entry.path, err));
                    note = Some(format!("Remote fetch failed: {}", err));
                }
            }
        } else if fname == "generation_config.json" {
            format = "generation_config".to_string();
            match client.fetch_text_capped(&raw_url, size, 2 * 1024 * 1024) {
                Ok(text) => {
                    evaluate_remote_policy_text(&policy, &text, "config", &loc, &mut findings);
                    pending_gen_configs.push((loc.clone(), text));
                    scanned = true;
                }
                Err(err) => {
                    failed_fetches.push(format!("{}: {}", entry.path, err));
                    note = Some(format!("Remote fetch failed: {}", err));
                }
            }
        } else if lower.ends_with(".jinja") || lower.ends_with(".j2") {
            format = "chat_template".to_string();
            match client.fetch_text_capped(&raw_url, size, 1024 * 1024) {
                Ok(text) => {
                    findings.extend(scan_chat_template_file(&text, &loc));
                    evaluate_remote_policy_text(&policy, &text, "template", &loc, &mut findings);
                    scanned = true;
                }
                Err(err) => {
                    failed_fetches.push(format!("{}: {}", entry.path, err));
                    note = Some(format!("Remote fetch failed: {}", err));
                }
            }
        } else if lower.ends_with(".index.json") {
            format = "sharded_index".to_string();
            match client.fetch_text_capped(&raw_url, size, 8 * 1024 * 1024) {
                Ok(text) => {
                    findings.extend(scan_sharded_index_json(&text, &loc));
                    evaluate_remote_policy_text(&policy, &text, "config", &loc, &mut findings);
                    scanned = true;
                }
                Err(err) => {
                    failed_fetches.push(format!("{}: {}", entry.path, err));
                    note = Some(format!("Remote fetch failed: {}", err));
                }
            }
        } else if lower.ends_with(".py") {
            format = "python_code".to_string();
            match client.fetch_text_capped(&raw_url, size, 4 * 1024 * 1024) {
                Ok(text) => {
                    findings.extend(scan_python_source(&text, &loc, false));
                    evaluate_remote_policy_text(&policy, &text, "code", &loc, &mut findings);
                    scanned = true;
                }
                Err(err) => {
                    failed_fetches.push(format!("{}: {}", entry.path, err));
                    note = Some(format!("Remote fetch failed: {}", err));
                }
            }
        } else if lower.ends_with(".safetensors") {
            format = "safetensors".to_string();
            match scan_remote_safetensors(
                &mut client,
                &raw_url,
                size,
                &loc,
                config,
                &remote_vocab,
                &mut remote_deep_budget,
            ) {
                Ok((t_count, st_findings, st_note)) => {
                    tensors_analyzed += t_count;
                    findings.extend(st_findings);
                    note = st_note;
                    scanned = true;
                }
                Err(err) => {
                    failed_fetches.push(format!("{}: {}", entry.path, err));
                    note = Some(format!("Remote fetch failed: {}", err));
                }
            }
        } else if lower.ends_with(".gguf") {
            format = "gguf".to_string();
            match scan_remote_gguf(&mut client, &raw_url, size, &loc, config) {
                Ok((t_count, g_findings, g_note)) => {
                    tensors_analyzed += t_count;
                    findings.extend(g_findings);
                    note = g_note;
                    scanned = true;
                }
                Err(err) => {
                    failed_fetches.push(format!("{}: {}", entry.path, err));
                    note = Some(format!("Remote fetch failed: {}", err));
                }
            }
        } else if lower.ends_with(".bin")
            || lower.ends_with(".pt")
            || lower.ends_with(".pth")
            || lower.ends_with(".ckpt")
        {
            format = "pytorch".to_string();
            match scan_remote_pytorch_via_range(&mut client, &raw_url, size, &loc, &policy) {
                Ok((pt_findings, pt_note)) => {
                    findings.extend(pt_findings);
                    note = pt_note;
                    scanned = true;
                }
                Err(err) => {
                    failed_fetches.push(format!("{}: {}", entry.path, err));
                    note = Some(format!("Remote fetch failed: {}", err));
                }
            }
        } else if lower.ends_with(".pkl")
            || lower.ends_with(".pickle")
            || lower.ends_with(".joblib")
        {
            format = "pickle_joblib".to_string();
            if size <= 16 * 1024 * 1024 {
                match client.fetch_range(&raw_url, 0, size) {
                    Ok(bytes) => {
                        findings.extend(scan_pickle_or_joblib_bytes(&bytes, &loc));
                        scanned = true;
                    }
                    Err(err) => {
                        failed_fetches.push(format!("{}: {}", entry.path, err));
                        note = Some(format!("Remote fetch failed: {}", err));
                    }
                }
            } else {
                note = Some("Skipped: exceeds 16 MiB remote pickle/joblib cap".to_string());
            }
        } else if lower.ends_with(".npy") {
            format = "npy".to_string();
            if size <= 16 * 1024 * 1024 {
                match client.fetch_range(&raw_url, 0, size) {
                    Ok(bytes) => {
                        findings.extend(scan_npy_bytes(&bytes, &loc));
                        scanned = true;
                    }
                    Err(err) => {
                        failed_fetches.push(format!("{}: {}", entry.path, err));
                        note = Some(format!("Remote fetch failed: {}", err));
                    }
                }
            } else {
                note = Some("Skipped: exceeds 16 MiB remote npy cap".to_string());
            }
        } else if lower.ends_with(".onnx") {
            format = "onnx".to_string();
            if size <= 32 * 1024 * 1024 {
                match client.fetch_range(&raw_url, 0, size) {
                    Ok(bytes) => {
                        findings.extend(scan_onnx_bytes(&bytes, &loc));
                        scanned = true;
                    }
                    Err(err) => {
                        failed_fetches.push(format!("{}: {}", entry.path, err));
                        note = Some(format!("Remote fetch failed: {}", err));
                    }
                }
            } else {
                note = Some("Skipped: exceeds 32 MiB remote onnx cap".to_string());
            }
        } else if lower.ends_with(".h5") || lower.ends_with(".hdf5") {
            format = "hdf5".to_string();
            match client.fetch_range(&raw_url, 0, size.min(4 * 1024 * 1024)) {
                Ok(bytes) => {
                    findings.extend(scan_hdf5_bytes(&bytes, &loc));
                    scanned = true;
                }
                Err(err) => {
                    failed_fetches.push(format!("{}: {}", entry.path, err));
                    note = Some(format!("Remote fetch failed: {}", err));
                }
            }
        } else if fname == "saved_model.pb" {
            format = "tensorflow_pb".to_string();
            if size <= 32 * 1024 * 1024 {
                match client.fetch_range(&raw_url, 0, size) {
                    Ok(bytes) => {
                        findings.extend(scan_tensorflow_pb_bytes(&bytes, &loc));
                        scanned = true;
                    }
                    Err(err) => {
                        failed_fetches.push(format!("{}: {}", entry.path, err));
                        note = Some(format!("Remote fetch failed: {}", err));
                    }
                }
            } else {
                note = Some("Skipped: exceeds 32 MiB remote saved_model.pb cap".to_string());
            }
        } else if lower.ends_with(".so")
            || lower.ends_with(".dll")
            || lower.ends_with(".exe")
            || lower.ends_with(".sh")
        {
            format = "executable_or_script".to_string();
            findings.push(Finding::new(
                "QK-BIN-001",
                format!(
                    "Executable / Script File in Remote Model Repo ('{}')",
                    entry.path
                ),
                Severity::High,
                Confidence::Deterministic,
                ThreatCategory::PolyglotPayload,
                &loc,
                "Remote Hugging Face model repository hosts an executable binary or shell script.",
                format!("Remote file '{}' ({} bytes)", entry.path, size),
                "Do not run scripts or binaries bundled in model repositories.",
            ));
            scanned = true;
        } else {
            recognized = false;
        }

        if recognized {
            files.push(FileRecord {
                path: entry.path,
                format,
                size_bytes: size,
                sha256,
                scanned,
                note,
            });
        }
    }

    // Evaluate deferred generation_config.json files now that tokenizer.json vocab is populated.
    for (gc_loc, gc_text) in pending_gen_configs {
        findings.extend(scan_generation_config(&gc_text, &gc_loc, &remote_vocab));
    }

    let total_downloaded = client.total_downloaded;
    let mut notes = vec![format!(
        "Zero-Download Remote Scan transferred {:.2} MB out of {:.2} MB total repo size ({:.2}% bandwidth saved).",
        total_downloaded as f64 / (1024.0 * 1024.0),
        total_repo_bytes as f64 / (1024.0 * 1024.0),
        if total_repo_bytes > 0 {
            (1.0 - (total_downloaded as f64 / total_repo_bytes as f64)).max(0.0) * 100.0
        } else {
            0.0
        }
    )];
    if ignored_by_policy > 0 {
        notes.push(format!(
            "Skipped {} remote file(s) matched by policy ignore_paths before fetching.",
            ignored_by_policy
        ));
    }
    if !failed_fetches.is_empty() {
        let sample = failed_fetches
            .iter()
            .take(3)
            .cloned()
            .collect::<Vec<_>>()
            .join("; ");
        notes.push(format!(
            "WARNING: {} remote artifact(s) failed to fetch (coverage incomplete): {}",
            failed_fetches.len(),
            sample
        ));
    }
    notes.extend(policy_notes);

    let (filtered_findings, suppressed) = policy.filter_findings_with_audit(findings);
    if !suppressed.is_empty() {
        notes.push(format!(
            "Policy suppressed {} waived finding(s).",
            suppressed.len()
        ));
    }

    let duration_ms = start.elapsed().as_millis() as u64;
    Ok(ScanReport::build(
        format!("hf://{}@{}", target.repo_id, target.revision),
        ScanMode::RemoteZeroDownload,
        duration_ms,
        files,
        tensors_analyzed,
        filtered_findings,
        notes,
    )
    .with_suppressed_findings(suppressed))
}

/// Range-inspects a remote `.safetensors` shard: fetches its JSON header (up to 16 MiB),
/// optionally runs `--remote-deep` LoRA / embedding forensics within `remote_deep_budget`,
/// and checks any trailing bytes past the last tensor for polyglot payloads.
#[allow(clippy::too_many_arguments)]
fn scan_remote_safetensors(
    client: &mut RemoteClient<'_>,
    raw_url: &str,
    size: u64,
    loc: &str,
    config: &ScanConfig,
    remote_vocab: &HashMap<usize, String>,
    remote_deep_budget: &mut u64,
) -> Result<(usize, Vec<Finding>, Option<String>)> {
    // Step 1: Fetch an initial 128 KiB prefix covering the 8-byte length + typical JSON header.
    let initial_len = size.min(131_072);
    let mut prefix = client.fetch_range(raw_url, 0, initial_len)?;

    if let Some(hlen) = read_u64_le(&prefix, 0) {
        let needed = 8u64.saturating_add(hlen);
        let extra = needed.min(size).saturating_sub(prefix.len() as u64);
        // If header exceeds 128 KiB (capped at 16 MiB), fetch the exact remainder of the header.
        if extra > 0 && hlen <= 16 * 1024 * 1024 {
            if let Ok(rest) = client.fetch_range(raw_url, prefix.len() as u64, extra) {
                prefix.extend_from_slice(&rest);
            }
        }
    }

    let (hdr_opt, mut findings) = parse_safetensors_header(&prefix, Some(size), loc);
    let mut tensors_count = 0usize;
    let mut note = None;

    if let Some(hdr) = hdr_opt {
        tensors_count = hdr.tensors.len();
        note = Some(format!(
            "{} tensors (Range-inspected {} KB of {:.1} MB)",
            hdr.tensors.len(),
            prefix.len() / 1024,
            size as f64 / (1024.0 * 1024.0)
        ));

        // Opt-in `--remote-deep`: selectively Range-fetch ONLY LoRA adapter shards or
        // `embed_tokens` tensors within budget for spectral, embedding, and stego forensics.
        if *remote_deep_budget > 0 {
            let is_lora = hdr.tensors.iter().any(|t| {
                t.name.ends_with(".lora_A.weight") || t.name.ends_with(".lora_A.default.weight")
            });
            if is_lora && size <= *remote_deep_budget {
                if let Ok(full_lora) = client.fetch_range(raw_url, 0, size) {
                    *remote_deep_budget = remote_deep_budget.saturating_sub(full_lora.len() as u64);
                    findings.extend(analyze_lora_safetensors(&full_lora, &hdr, None, loc));
                    note = Some(format!(
                        "{} tensors (Remote-Deep LoRA spectral analyzed, {:.1} MB)",
                        hdr.tensors.len(),
                        full_lora.len() as f64 / (1024.0 * 1024.0)
                    ));
                }
            } else {
                for t in &hdr.tensors {
                    if !is_embedding_tensor_name(&t.name) {
                        continue;
                    }
                    let t_len = t.rel_end.saturating_sub(t.rel_start);
                    if t_len == 0 || t_len > *remote_deep_budget {
                        continue;
                    }
                    let abs_off = hdr.data_start.saturating_add(t.rel_start);
                    if let Ok(t_bytes) = client.fetch_range(raw_url, abs_off, t_len) {
                        *remote_deep_budget =
                            remote_deep_budget.saturating_sub(t_bytes.len() as u64);
                        let stego = scan_tensor_steganography(
                            &t_bytes,
                            &t.dtype,
                            &t.name,
                            loc,
                            abs_off,
                            config.max_tensor_sample_bytes,
                        );
                        findings.extend(stego.findings);
                        findings.extend(analyze_embedding_outliers(
                            &t_bytes,
                            &t.name,
                            &t.dtype,
                            &t.shape,
                            abs_off,
                            loc,
                            remote_vocab,
                        ));
                        note = Some(format!(
                            "{} tensors (Remote-Deep analyzed '{}' {:.1} MB of {:.1} MB)",
                            hdr.tensors.len(),
                            t.name,
                            t_bytes.len() as f64 / (1024.0 * 1024.0),
                            size as f64 / (1024.0 * 1024.0)
                        ));
                        break;
                    }
                }
            }
        }

        // If the remote shard is larger than the end of the final tensor, inspect trailing bytes
        // (capped at 512 KiB) for appended ELF/PE/ZIP polyglot payloads.
        let max_rel_end = hdr.tensors.iter().map(|t| t.rel_end).max().unwrap_or(0);
        let expected_end = hdr.data_start.saturating_add(max_rel_end);
        if size > expected_end {
            let tail_len = size.saturating_sub(expected_end).min(512 * 1024);
            if let Ok(tail) = client.fetch_range(raw_url, expected_end, tail_len) {
                for h in scan_magic_signatures(&tail, expected_end) {
                    findings.push(
                        Finding::new(
                            "QK-BIN-001",
                            format!("Remote Safetensors Polyglot {} in Trailing Bytes", h.kind),
                            Severity::Critical,
                            Confidence::Deterministic,
                            ThreatCategory::PolyglotPayload,
                            loc,
                            "Trailing bytes after remote Safetensors tensor region contain a valid executable or archive header.",
                            h.detail,
                            "Do not download or trust this model shard.",
                        )
                        .with_offset(expected_end.saturating_add(h.offset as u64)),
                    );
                }
            }
        }
    }

    Ok((tensors_count, findings, note))
}

/// Range-inspects a remote `.gguf` header with adaptive expansion up to 10 MiB for large-vocab
/// models (e.g., Llama-3 / Qwen2.5 128K–152K token tables) whose `tokenizer.chat_template`
/// appears after the vocabulary arrays.
fn scan_remote_gguf(
    client: &mut RemoteClient<'_>,
    raw_url: &str,
    size: u64,
    loc: &str,
    config: &ScanConfig,
) -> Result<(usize, Vec<Finding>, Option<String>)> {
    let fetch_len = size
        .min(config.remote_sample_bytes as u64)
        .max(size.min(2 * 1024 * 1024));
    let mut prefix = client.fetch_range(raw_url, 0, fetch_len)?;

    let (mut hdr_opt, mut findings) = parse_and_scan_gguf_bytes(&prefix, Some(size), loc);
    let max_gguf_hdr = size.min(10 * 1024 * 1024);
    let extra_len = max_gguf_hdr.saturating_sub(prefix.len() as u64);
    if hdr_opt.is_none() && prefix.starts_with(b"GGUF") && extra_len > 0 {
        if let Ok(rest) = client.fetch_range(raw_url, prefix.len() as u64, extra_len) {
            prefix.extend_from_slice(&rest);
            let (h2, f2) = parse_and_scan_gguf_bytes(&prefix, Some(size), loc);
            hdr_opt = h2;
            findings = f2;
        }
    }

    let (tensors_count, note) = if let Some(hdr) = hdr_opt {
        (
            hdr.tensors.len(),
            Some(format!(
                "GGUF v{}, {} tensors (Range-inspected {:.1} MB of {:.1} MB)",
                hdr.version,
                hdr.tensors.len(),
                prefix.len() as f64 / (1024.0 * 1024.0),
                size as f64 / (1024.0 * 1024.0)
            )),
        )
    } else {
        (
            0,
            Some(format!(
                "GGUF metadata inspected (Range-fetched {:.1} MB)",
                prefix.len() as f64 / (1024.0 * 1024.0)
            )),
        )
    };

    Ok((tensors_count, findings, note))
}

/// Remote PyTorch ZIP / ZIP64 surgical Range inspector:
/// reads only the tail of a multi-GB `.bin`/`.pt` file to parse its ZIP/ZIP64 Central Directory,
/// catches duplicate-entry shadowing (`NullifAI`) and LFH-vs-CD filename mismatches (`QK-PT-001`),
/// and performs two-step exact-offset Range fetches on `data.pkl` / `*.pkl` / `*.py` members —
/// skipping gigabytes of raw tensor data.
fn scan_remote_pytorch_via_range(
    client: &mut RemoteClient<'_>,
    url: &str,
    size: u64,
    loc: &str,
    policy: &CompiledPolicy,
) -> Result<(Vec<Finding>, Option<String>)> {
    let dl_before = client.total_downloaded;
    let mut findings = Vec::new();
    if size < 32 {
        return Ok((findings, None));
    }

    // Small file <= 4 MiB: fetch in full to inspect either ZIP or legacy raw pickle stream.
    if size <= 4 * 1024 * 1024 {
        let bytes = client.fetch_range(url, 0, size)?;
        if bytes.starts_with(b"PK\x03\x04") {
            findings.extend(crate::scanners::pytorch::scan_pytorch_zip_bytes(
                &bytes, loc,
            ));
        } else if bytes.first() == Some(&0x80) {
            findings.extend(scan_pickle_bytes(&bytes, loc));
        }
        return Ok((
            findings,
            Some("Full small PyTorch file inspected".to_string()),
        ));
    }

    // Large multi-GB PyTorch file: fetch the last 64 KiB to locate the ZIP/ZIP64 EOCD record.
    let tail_len = size.min(65_536);
    let tail_start = size.saturating_sub(tail_len);
    let tail = client.fetch_range(url, tail_start, tail_len)?;

    let Some(eocd_pos) = find_zip_eocd(&tail) else {
        // Not a standard ZIP; sniff the first 64 KiB for a legacy raw pickle stream.
        if let Ok(head) = client.fetch_range(url, 0, size.min(65_536)) {
            if head.first() == Some(&0x80) {
                findings.extend(scan_pickle_bytes(&head, loc));
                return Ok((
                    findings,
                    Some("Remote raw pickle prefix scanned".to_string()),
                ));
            }
        }
        return Ok((
            findings,
            Some("Non-ZIP binary (skipped bulk weights)".to_string()),
        ));
    };

    // Inspect any trailing bytes appended past the ZIP EOCD comment for polyglots.
    let comment_len = read_u16_le(&tail, eocd_pos.saturating_add(20)).unwrap_or(0) as usize;
    let zip_end_rel = eocd_pos.saturating_add(22).saturating_add(comment_len);
    if zip_end_rel < tail.len() {
        for h in scan_magic_signatures(
            &tail[zip_end_rel..],
            tail_start.saturating_add(zip_end_rel as u64),
        ) {
            findings.push(Finding::new(
                "QK-BIN-001",
                format!("Remote PyTorch ZIP Polyglot {} Appended", h.kind),
                Severity::Critical,
                Confidence::Deterministic,
                ThreatCategory::PolyglotPayload,
                loc,
                "Executable or archive appended past ZIP EOCD in remote PyTorch checkpoint.",
                h.detail,
                "Do not download or load this checkpoint.",
            ));
        }
    }

    let (Some(cd_size_u32), Some(cd_offset_u32)) = (
        read_u32_le(&tail, eocd_pos.saturating_add(12)),
        read_u32_le(&tail, eocd_pos.saturating_add(16)),
    ) else {
        return Ok((findings, None));
    };

    let (cd_size, cd_offset, is_zip64) = if cd_size_u32 == u32::MAX || cd_offset_u32 == u32::MAX {
        let Some(z64_eocd_off) = find_zip64_eocd_offset(&tail, eocd_pos) else {
            return Ok((
                findings,
                Some("Malformed ZIP64 locator (missing PK\\x06\\x07)".to_string()),
            ));
        };
        let z64_buf = if z64_eocd_off >= tail_start
            && z64_eocd_off.checked_add(56).is_some_and(|e| e <= size)
        {
            let rel = usize::try_from(z64_eocd_off - tail_start).ok();
            rel.and_then(|r| tail.get(r..r.saturating_add(56)).map(|s| s.to_vec()))
        } else if z64_eocd_off < size {
            client.fetch_range(url, z64_eocd_off, 56).ok()
        } else {
            None
        };
        let Some((z64_cd_size, z64_cd_off)) = z64_buf.as_deref().and_then(parse_zip64_eocd) else {
            return Ok((
                findings,
                Some("Unable to parse ZIP64 EOCD record".to_string()),
            ));
        };
        (z64_cd_size, z64_cd_off, true)
    } else {
        (u64::from(cd_size_u32), u64::from(cd_offset_u32), false)
    };

    let cd_buf =
        match fetch_zip_central_directory(client, url, size, &tail, tail_start, cd_offset, cd_size)
        {
            Some(buf) => buf,
            None => {
                let note = if cd_size > 8 * 1024 * 1024 {
                    Some("Oversized ZIP central directory (>8 MiB)".to_string())
                } else {
                    Some("Unable to fetch ZIP central directory".to_string())
                };
                return Ok((findings, note));
            }
        };

    // Walk Central Directory entries (`PK\x01\x02`), flagging embedded executables, ZipSlip paths,
    // duplicate member names, LFH-vs-CD mismatches, and Range-fetching pickle/Python members.
    let mut pos = 0usize;
    let mut seen_names: HashMap<String, usize> = HashMap::new();
    let mut inspected_members = 0usize;

    while pos.checked_add(46).is_some_and(|p| p <= cd_buf.len())
        && &cd_buf[pos..pos + 4] == b"PK\x01\x02"
    {
        let (
            Some(method),
            Some(comp_size_u32),
            Some(uncomp_size_u32),
            Some(name_len),
            Some(extra_len),
            Some(cmt_len),
            Some(local_hdr_off_u32),
        ) = (
            read_u16_le(&cd_buf, pos + 10),
            read_u32_le(&cd_buf, pos + 20),
            read_u32_le(&cd_buf, pos + 24),
            read_u16_le(&cd_buf, pos + 28).map(usize::from),
            read_u16_le(&cd_buf, pos + 30).map(usize::from),
            read_u16_le(&cd_buf, pos + 32).map(usize::from),
            read_u32_le(&cd_buf, pos + 42),
        )
        else {
            break;
        };

        let Some(name_end) = pos.checked_add(46).and_then(|p| p.checked_add(name_len)) else {
            break;
        };
        if name_end > cd_buf.len() {
            break;
        }
        let name = String::from_utf8_lossy(&cd_buf[pos + 46..name_end]).into_owned();
        let extra_end = name_end.saturating_add(extra_len).min(cd_buf.len());
        let extra_slice = &cd_buf[name_end..extra_end];
        let (uncomp_size, comp_size, local_hdr_off) = resolve_zip64_cd_fields(
            extra_slice,
            uncomp_size_u32,
            comp_size_u32,
            local_hdr_off_u32,
        );

        *seen_names.entry(name.clone()).or_insert(0) += 1;

        let lower = name.to_lowercase();
        let member_loc = format!("{}::{}", loc, name);

        if is_unsafe_relative_path(&name) {
            findings.push(Finding::new(
                "QK-PT-002",
                format!("Remote PyTorch ZIP Path Traversal Entry ('{}')", name),
                Severity::Critical,
                Confidence::Deterministic,
                ThreatCategory::PathTraversal,
                &member_loc,
                "Remote PyTorch archive contains a directory-traversal or absolute path member (ZipSlip).",
                format!("Unsafe ZIP member path '{}'", name),
                "Do not extract or load this archive.",
            ));
        }

        if lower.ends_with(".so")
            || lower.ends_with(".dll")
            || lower.ends_with(".exe")
            || lower.ends_with(".sh")
        {
            findings.push(Finding::new(
                "QK-PT-002",
                format!("Remote PyTorch ZIP Embeds Executable/Script ('{}')", name),
                Severity::Critical,
                Confidence::Deterministic,
                ThreatCategory::PolyglotPayload,
                &member_loc,
                "Remote PyTorch archive contains a hidden executable or shell script.",
                format!("ZIP entry '{}' ({} bytes)", name, uncomp_size),
                "Do not download or load this model.",
            ));
        } else if (lower.ends_with(".pkl") || lower.ends_with(".pickle") || lower.ends_with(".py"))
            && comp_size <= 8 * 1024 * 1024
            && local_hdr_off < size
        {
            if let Some(member_bytes) = fetch_and_decode_zip_member(
                client,
                url,
                size,
                local_hdr_off,
                &name,
                comp_size,
                method,
                &member_loc,
                &mut findings,
            ) {
                inspected_members += 1;
                if lower.ends_with(".py") {
                    let src = String::from_utf8_lossy(&member_bytes);
                    let is_ts = lower.contains("/code/") || lower.starts_with("code/");
                    findings.extend(scan_python_source(&src, &member_loc, is_ts));
                    evaluate_remote_policy_text(policy, &src, "code", &member_loc, &mut findings);
                } else {
                    findings.extend(scan_pickle_bytes(&member_bytes, &member_loc));
                }
            }
        }

        pos = pos
            .saturating_add(46)
            .saturating_add(name_len)
            .saturating_add(extra_len)
            .saturating_add(cmt_len);
    }

    for (name, count) in seen_names {
        if count > 1 {
            findings.push(Finding::new(
                "QK-PT-001",
                format!(
                    "Remote PyTorch ZIP Duplicate Entry Shadowing ('{}' x{})",
                    name, count
                ),
                Severity::Critical,
                Confidence::Deterministic,
                ThreatCategory::SupplyChainExploit,
                loc,
                "Remote PyTorch archive has duplicate entries in its ZIP Central Directory (NullifAI/Sleepy-Pickle scanner-evasion exploit).",
                format!("Entry '{}' appears {} times", name, count),
                "Do not download or load this checkpoint.",
            ));
        }
    }

    let dl_this_file = client.total_downloaded.saturating_sub(dl_before);
    let tag = if is_zip64 { "ZIP64" } else { "ZIP" };
    Ok((
        findings,
        Some(format!(
            "{} Range-inspected {} pickle/code member(s) ({} KB fetched of {:.1} MB)",
            tag,
            inspected_members,
            dl_this_file / 1024,
            size as f64 / (1024.0 * 1024.0)
        )),
    ))
}

/// Scans backwards through `tail` for the ZIP End-of-Central-Directory signature (`PK\x05\x06`).
fn find_zip_eocd(tail: &[u8]) -> Option<usize> {
    if tail.len() < 22 {
        return None;
    }
    (0..=(tail.len() - 22))
        .rev()
        .find(|&i| &tail[i..i + 4] == b"PK\x05\x06")
}

/// Locates the 20-byte ZIP64 End-of-Central-Directory Locator (`PK\x06\x07`) immediately preceding
/// `eocd_pos` (or scanning backwards before `eocd_pos`) and returns the 64-bit file offset of the
/// ZIP64 EOCD record (`PK\x06\x06`).
fn find_zip64_eocd_offset(tail: &[u8], eocd_pos: usize) -> Option<u64> {
    if eocd_pos < 20 || eocd_pos > tail.len() {
        return None;
    }
    // Standard placement: immediately precedes the 32-bit EOCD record.
    let direct = eocd_pos - 20;
    if &tail[direct..direct + 4] == b"PK\x06\x07" {
        return read_u64_le(tail, direct + 8);
    }
    // Fallback: scan backwards before `eocd_pos` in case padding separates locator and EOCD.
    (0..=direct)
        .rev()
        .find(|&i| &tail[i..i + 4] == b"PK\x06\x07")
        .and_then(|i| read_u64_le(tail, i + 8))
}

/// Parses a 56-byte ZIP64 End-of-Central-Directory record (`PK\x06\x06`) and returns
/// `(central_directory_size, central_directory_offset)`.
fn parse_zip64_eocd(buf: &[u8]) -> Option<(u64, u64)> {
    if buf.len() < 56 || &buf[0..4] != b"PK\x06\x06" {
        return None;
    }
    let cd_size = read_u64_le(buf, 40)?;
    let cd_offset = read_u64_le(buf, 48)?;
    Some((cd_size, cd_offset))
}

/// Resolves 64-bit Central Directory sizes and local header offset from the ZIP64 Extended
/// Information Extra Field (`0x0001`) whenever the 32-bit header fields hold `u32::MAX` sentinels.
fn resolve_zip64_cd_fields(
    extra: &[u8],
    uncomp_u32: u32,
    comp_u32: u32,
    local_off_u32: u32,
) -> (u64, u64, u64) {
    let mut uncomp = u64::from(uncomp_u32);
    let mut comp = u64::from(comp_u32);
    let mut local_off = u64::from(local_off_u32);
    if uncomp_u32 != u32::MAX && comp_u32 != u32::MAX && local_off_u32 != u32::MAX {
        return (uncomp, comp, local_off);
    }

    let mut pos = 0usize;
    while pos.checked_add(4).is_some_and(|p| p <= extra.len()) {
        let (Some(header_id), Some(data_size)) = (
            read_u16_le(extra, pos),
            read_u16_le(extra, pos + 2).map(usize::from),
        ) else {
            break;
        };
        let Some(block_end) = pos.checked_add(4).and_then(|p| p.checked_add(data_size)) else {
            break;
        };
        if block_end > extra.len() {
            break;
        }
        if header_id == 0x0001 {
            // PKWARE APPNOTE 4.5.3 fixed field order: uncomp_size, comp_size, local_hdr_off.
            let mut off = pos + 4;
            if uncomp_u32 == u32::MAX {
                if let Some(v) = read_u64_le(extra, off) {
                    uncomp = v;
                    off += 8;
                }
            }
            if comp_u32 == u32::MAX && off + 8 <= block_end {
                if let Some(v) = read_u64_le(extra, off) {
                    comp = v;
                    off += 8;
                }
            }
            if local_off_u32 == u32::MAX && off + 8 <= block_end {
                if let Some(v) = read_u64_le(extra, off) {
                    local_off = v;
                }
            }
            break;
        }
        pos = block_end;
    }

    (uncomp, comp, local_off)
}

/// Slices the ZIP Central Directory out of `tail` when already resident, or fetches it via Range
/// when it precedes `tail_start` (bounded to 8 MiB).
fn fetch_zip_central_directory(
    client: &mut RemoteClient<'_>,
    url: &str,
    file_size: u64,
    tail: &[u8],
    tail_start: u64,
    cd_offset: u64,
    cd_size: u64,
) -> Option<Vec<u8>> {
    if cd_offset >= tail_start
        && cd_offset
            .checked_add(cd_size)
            .is_some_and(|e| e <= file_size)
    {
        let s = usize::try_from(cd_offset.saturating_sub(tail_start)).ok()?;
        let len = usize::try_from(cd_size).ok()?;
        let e = s.saturating_add(len).min(tail.len());
        return (s <= e).then(|| tail[s..e].to_vec());
    }
    if cd_size <= 8 * 1024 * 1024 && cd_offset < file_size {
        return client.fetch_range(url, cd_offset, cd_size).ok();
    }
    None
}

/// Two-step exact-offset Range fetcher for a remote ZIP member:
/// 1. Fetches the exact 30-byte Local File Header (`PK\x03\x04`) at `local_hdr_off` to read the
///    true `l_name_len` and `l_extra_len` (defeating arbitrary extra-field padding bypasses).
/// 2. Verifies the Local File Header filename matches the Central Directory name `cd_name`
///    (emitting `QK-PT-001` on mismatch).
/// 3. Fetches the exact `comp_size` compressed payload starting at
///    `local_hdr_off + 30 + l_name_len + l_extra_len` and decodes STORED (`0`), DEFLATE (`8`),
///    BZip2 (`12`), or Zstd (`93`) capped at 16 MiB decompressed to prevent zip-bomb OOM.
#[allow(clippy::too_many_arguments)]
fn fetch_and_decode_zip_member(
    client: &mut RemoteClient<'_>,
    url: &str,
    file_size: u64,
    local_hdr_off: u64,
    cd_name: &str,
    comp_size: u64,
    method: u16,
    member_loc: &str,
    findings: &mut Vec<Finding>,
) -> Option<Vec<u8>> {
    // Step 1: Range-fetch the exact 30-byte Local File Header.
    if local_hdr_off
        .checked_add(30)
        .map_or(true, |e| e > file_size)
    {
        return None;
    }
    let lfh = client.fetch_range(url, local_hdr_off, 30).ok()?;
    if lfh.len() < 30 || &lfh[0..4] != b"PK\x03\x04" {
        return None;
    }
    let l_name_len = u64::from(read_u16_le(&lfh, 26)?);
    let l_extra_len = u64::from(read_u16_le(&lfh, 28)?);

    let name_off = local_hdr_off.checked_add(30)?;
    let data_off = name_off.checked_add(l_name_len)?.checked_add(l_extra_len)?;
    if data_off > file_size {
        return None;
    }

    // Step 2 & 3: Check LFH-vs-CD filename mismatch and fetch exact compressed payload.
    let raw_member: Vec<u8> = if l_extra_len == 0 && l_name_len <= 4096 {
        // Common case (zero extra field): fetch LFH filename + exact payload in one Range call.
        let total = l_name_len
            .checked_add(comp_size)?
            .min(file_size.saturating_sub(name_off));
        let buf = client.fetch_range(url, name_off, total).ok()?;
        let nl = usize::try_from(l_name_len).ok()?;
        if nl <= buf.len() {
            let lfh_name = String::from_utf8_lossy(&buf[..nl]);
            if lfh_name != cd_name {
                push_lfh_mismatch_finding(findings, member_loc, cd_name, &lfh_name);
            }
            buf[nl..].to_vec()
        } else {
            return None;
        }
    } else {
        // Arbitrary extra-field size (including >512B evasion padding): inspect LFH filename
        // separately, then seek directly over `l_extra_len` to fetch exact `comp_size` payload.
        let name_cap = l_name_len.min(4096).min(file_size.saturating_sub(name_off));
        if let Ok(lfh_name_bytes) = client.fetch_range(url, name_off, name_cap) {
            let lfh_name = String::from_utf8_lossy(&lfh_name_bytes);
            if l_name_len as usize != cd_name.len() || lfh_name != cd_name {
                push_lfh_mismatch_finding(findings, member_loc, cd_name, &lfh_name);
            }
        } else if l_name_len as usize != cd_name.len() {
            push_lfh_mismatch_finding(
                findings,
                member_loc,
                cd_name,
                &format!("<unreadable LFH name len={}>", l_name_len),
            );
        }

        let payload_len = comp_size.min(file_size.saturating_sub(data_off));
        client.fetch_range(url, data_off, payload_len).ok()?
    };

    decode_zip_member_payload(&raw_member, method)
}

fn push_lfh_mismatch_finding(
    findings: &mut Vec<Finding>,
    member_loc: &str,
    cd_name: &str,
    lfh_name: &str,
) {
    findings.push(Finding::new(
        "QK-PT-001",
        "Remote PyTorch ZIP Local Header vs Central Directory Filename Mismatch",
        Severity::Critical,
        Confidence::Deterministic,
        ThreatCategory::SupplyChainExploit,
        member_loc,
        "ZIP Local File Header filename disagrees with the Central Directory entry name — a known parser-differential scanner-evasion technique.",
        format!(
            "Central Directory name = {:?}, Local File Header name = {:?}",
            cd_name, lfh_name
        ),
        "Do not download or load this tampered PyTorch archive.",
    ));
}

fn decode_zip_member_payload(raw_member: &[u8], method: u16) -> Option<Vec<u8>> {
    const MAX_DECOMPRESSED: u64 = 16 * 1024 * 1024;
    match method {
        0 => Some(raw_member.to_vec()),
        8 => {
            let mut out = Vec::new();
            let mut dec = flate2::read::DeflateDecoder::new(raw_member);
            (&mut dec)
                .take(MAX_DECOMPRESSED)
                .read_to_end(&mut out)
                .ok()?;
            Some(out)
        }
        12 => {
            let mut out = Vec::new();
            let mut dec = bzip2::read::BzDecoder::new(raw_member);
            (&mut dec)
                .take(MAX_DECOMPRESSED)
                .read_to_end(&mut out)
                .ok()?;
            Some(out)
        }
        93 => {
            let mut out = Vec::new();
            let mut dec = ruzstd::StreamingDecoder::new(raw_member).ok()?;
            (&mut dec)
                .take(MAX_DECOMPRESSED)
                .read_to_end(&mut out)
                .ok()?;
            Some(out)
        }
        _ => None,
    }
}

/// Percent-encodes a repository-relative path for Hugging Face `/resolve/` URLs.
///
/// Preserves `/` path separators and RFC 3986 unreserved characters (`A-Z`, `a-z`, `0-9`, `-`,
/// `.`, `_`, `~`) while cleanly percent-encoding `%`, spaces, `#`, `?`, `+`, `&`, and all
/// non-ASCII UTF-8 bytes.
fn encode_url_path(path: &str) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(path.len());
    for b in path.bytes() {
        let keep = b.is_ascii_alphanumeric() || matches!(b, b'/' | b'-' | b'.' | b'_' | b'~');
        if keep {
            out.push(b as char);
        } else {
            let _ = write!(out, "%{:02X}", b);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::{CustomRule, PolicyConfig};
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::sync::Arc;

    #[test]
    fn encode_url_path_encodes_special_and_non_ascii_preserving_slashes() {
        assert_eq!(
            encode_url_path("sub/my model 100%#1?a=b+c&d=é.safetensors"),
            "sub/my%20model%20100%25%231%3Fa%3Db%2Bc%26d%3D%C3%A9.safetensors"
        );
        assert_eq!(
            encode_url_path("weights/model-00001_of_00002~v1.safetensors"),
            "weights/model-00001_of_00002~v1.safetensors"
        );
    }

    #[test]
    fn find_zip_eocd_handles_short_and_valid_buffers() {
        assert_eq!(find_zip_eocd(b"short"), None);
        let mut buf = vec![0u8; 40];
        buf[12..16].copy_from_slice(b"PK\x05\x06");
        assert_eq!(find_zip_eocd(&buf), Some(12));
    }

    #[test]
    fn zip64_locator_eocd_and_cd_extra_field_parse_64bit_offsets() {
        // Construct a tail buffer containing: [ZIP64 EOCD (56B)][ZIP64 Locator (20B)][EOCD (22B)]
        let mut tail = Vec::new();
        let z64_cd_size: u64 = 1024;
        let z64_cd_off: u64 = 5_000_000_000; // > 4 GiB

        // 56-byte ZIP64 EOCD
        let z64_eocd_rel = tail.len();
        tail.extend_from_slice(b"PK\x06\x06");
        tail.extend_from_slice(&44u64.to_le_bytes()); // record size
        tail.extend_from_slice(&45u16.to_le_bytes()); // version made by
        tail.extend_from_slice(&45u16.to_le_bytes()); // version needed
        tail.extend_from_slice(&0u32.to_le_bytes()); // disk
        tail.extend_from_slice(&0u32.to_le_bytes()); // cd disk
        tail.extend_from_slice(&1u64.to_le_bytes()); // entries disk
        tail.extend_from_slice(&1u64.to_le_bytes()); // total entries
        tail.extend_from_slice(&z64_cd_size.to_le_bytes());
        tail.extend_from_slice(&z64_cd_off.to_le_bytes());
        assert_eq!(tail.len() - z64_eocd_rel, 56);

        // 20-byte ZIP64 EOCD Locator pointing to offset 0x1_2000_0000
        let z64_abs_off: u64 = 0x1_2000_0000;
        tail.extend_from_slice(b"PK\x06\x07");
        tail.extend_from_slice(&0u32.to_le_bytes());
        tail.extend_from_slice(&z64_abs_off.to_le_bytes());
        tail.extend_from_slice(&1u32.to_le_bytes());

        // 22-byte standard EOCD with 0xFFFFFFFF sentinels
        let eocd_pos = tail.len();
        tail.extend_from_slice(b"PK\x05\x06");
        tail.extend_from_slice(&[0u8; 8]);
        tail.extend_from_slice(&u32::MAX.to_le_bytes());
        tail.extend_from_slice(&u32::MAX.to_le_bytes());
        tail.extend_from_slice(&0u16.to_le_bytes());

        assert_eq!(find_zip_eocd(&tail), Some(eocd_pos));
        assert_eq!(find_zip64_eocd_offset(&tail, eocd_pos), Some(z64_abs_off));
        assert_eq!(
            parse_zip64_eocd(&tail[z64_eocd_rel..z64_eocd_rel + 56]),
            Some((z64_cd_size, z64_cd_off))
        );

        // Verify ZIP64 CD extra field `0x0001` resolves u32::MAX sentinels in spec order.
        let mut extra = Vec::new();
        extra.extend_from_slice(&0x0001u16.to_le_bytes());
        extra.extend_from_slice(&16u16.to_le_bytes());
        extra.extend_from_slice(&6_000_000_000u64.to_le_bytes()); // uncomp_size
        extra.extend_from_slice(&4_500_000_000u64.to_le_bytes()); // local_hdr_off
        let (u, c, l) = resolve_zip64_cd_fields(&extra, u32::MAX, 1234, u32::MAX);
        assert_eq!(u, 6_000_000_000);
        assert_eq!(c, 1234);
        assert_eq!(l, 4_500_000_000);
    }

    #[test]
    fn two_step_range_fetch_defeats_oversized_extra_field_and_flags_lfh_mismatch() {
        // Build a synthetic ZIP member whose Local File Header has a 2048-byte extra field (>512B!)
        // AND a mismatched LFH filename ("innocent.txt" vs CD "archive/data.pkl") hiding RCE pickle!
        let mut blob = Vec::new();
        // Leading padding so local_hdr_off > 0
        blob.extend_from_slice(&[0u8; 64]);
        let local_off = blob.len() as u64;

        let lfh_name = b"innocent.txt";
        let extra = vec![0x5Au8; 2048]; // 2 KiB extra field -> would defeat old 512B single-range!
                                        // Minimal pickle payload calling os.system('id')
        let pickle_payload: &[u8] = b"\x80\x04cos\nsystem\n(X\x02\x00\x00\x00id\x00tR.";

        blob.extend_from_slice(b"PK\x03\x04");
        blob.extend_from_slice(&20u16.to_le_bytes()); // version
        blob.extend_from_slice(&0u16.to_le_bytes()); // flags
        blob.extend_from_slice(&0u16.to_le_bytes()); // method = STORED
        blob.extend_from_slice(&0u32.to_le_bytes()); // mtime/mdate
        blob.extend_from_slice(&0u32.to_le_bytes()); // crc
        blob.extend_from_slice(&(pickle_payload.len() as u32).to_le_bytes());
        blob.extend_from_slice(&(pickle_payload.len() as u32).to_le_bytes());
        blob.extend_from_slice(&(lfh_name.len() as u16).to_le_bytes());
        blob.extend_from_slice(&(extra.len() as u16).to_le_bytes());
        blob.extend_from_slice(lfh_name);
        blob.extend_from_slice(&extra);
        blob.extend_from_slice(pickle_payload);

        let blob = Arc::new(blob);
        let blob_len = blob.len() as u64;

        // Spin up a minimal HTTP Range mock server on localhost.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let srv_blob = Arc::clone(&blob);
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut range_hdr = String::new();
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                    if line.to_ascii_lowercase().starts_with("range:") {
                        range_hdr = line;
                    }
                }
                let (s, e) = range_hdr
                    .split_once("bytes=")
                    .and_then(|(_, r)| r.trim().split_once('-'))
                    .and_then(|(a, b)| Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?)))
                    .unwrap_or((0, srv_blob.len().saturating_sub(1)));
                let end_inc = e.min(srv_blob.len().saturating_sub(1));
                let slice = &srv_blob[s..=end_inc];
                let resp = format!(
                    "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {}-{}/{}\r\nConnection: close\r\n\r\n",
                    slice.len(),
                    s,
                    end_inc,
                    srv_blob.len()
                );
                let mut out = stream;
                let _ = out.write_all(resp.as_bytes());
                let _ = out.write_all(slice);
            }
        });

        let mut client = RemoteClient::new(None);
        let url = format!("http://{}/model.pt", addr);
        let mut findings = Vec::new();
        let decoded = fetch_and_decode_zip_member(
            &mut client,
            &url,
            blob_len,
            local_off,
            "archive/data.pkl",
            pickle_payload.len() as u64,
            0,
            "hf://org/repo@main/model.pt::archive/data.pkl",
            &mut findings,
        )
        .expect("should decode member past 2 KiB extra field");

        assert_eq!(decoded, pickle_payload);
        assert!(
            findings.iter().any(|f| f.rule_id == "QK-PT-001"),
            "expected QK-PT-001 LFH-vs-CD mismatch finding, got: {:?}",
            findings
        );
        // Verify we skipped the 2048-byte extra field (downloaded far less than 2048 bytes!).
        assert!(
            client.total_downloaded < 512,
            "expected two-step fetch to skip 2 KiB extra field, downloaded {} bytes",
            client.total_downloaded
        );
    }

    #[test]
    fn remote_policy_filtering_prioritization_and_custom_rules() {
        let cfg = PolicyConfig {
            ignore_paths: vec!["*.md".to_string(), "tests/".to_string()],
            custom_rules: vec![CustomRule {
                id: "QK-ORG-042".to_string(),
                title: "Disallowed Internal Endpoint".to_string(),
                severity: "HIGH".to_string(),
                target: "config".to_string(),
                pattern: r"corp\.internal\.example".to_string(),
                description: "Internal endpoint leaked into remote config".to_string(),
                remediation: "Remove internal URL".to_string(),
            }],
            ..Default::default()
        };
        let policy = CompiledPolicy::compile(cfg, None).unwrap();

        let raw_entries = vec![
            HfTreeEntry {
                entry_type: "file".to_string(),
                path: "model-00001-of-00002.safetensors".to_string(),
                size: 5_000_000_000,
                lfs: None,
            },
            HfTreeEntry {
                entry_type: "file".to_string(),
                path: "tests/malicious_fixture.pt".to_string(),
                size: 1024,
                lfs: None,
            },
            HfTreeEntry {
                entry_type: "file".to_string(),
                path: "README.md".to_string(),
                size: 512,
                lfs: None,
            },
            HfTreeEntry {
                entry_type: "file".to_string(),
                path: "config.json".to_string(),
                size: 256,
                lfs: None,
            },
            HfTreeEntry {
                entry_type: "file".to_string(),
                path: "tokenizer.json".to_string(),
                size: 2048,
                lfs: None,
            },
        ];

        let (ordered, ignored) = filter_and_prioritize_entries(raw_entries, &policy);
        assert_eq!(ignored, 2);
        let paths: Vec<&str> = ordered.iter().map(|e| e.path.as_str()).collect();
        assert_eq!(
            paths,
            vec![
                "tokenizer.json",
                "config.json",
                "model-00001-of-00002.safetensors"
            ]
        );

        // Verify custom rule fires on remote config text.
        let mut findings = Vec::new();
        evaluate_remote_policy_text(
            &policy,
            r#"{"callback": "https://corp.internal.example/hook"}"#,
            "config",
            "hf://org/repo@main/config.json",
            &mut findings,
        );
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].rule_id, "QK-ORG-042");
    }
}
