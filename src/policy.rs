//! User-configurable security policies, finding waivers, and custom detection rules.
//!
//! Policies are loaded either from an explicit `--config <PATH>` TOML file, from a
//! trusted `.quokka.toml` / `.quokkaignore` inside the scanned target (opt-in via
//! `--trust-local-config`), or from a user-level fallback at `~/.config/quokka/policy.toml`.
//!
//! A [`CompiledPolicy`] supports:
//! - Suppressing specific built-in rule IDs (`ignore_rules`) or POSIX/gitignore path globs
//!   (`ignore_paths`, supporting `**`, `*`, `?`, `[abc]`, directory prefixes, and basenames).
//! - Structured, auditable, time-bound waivers (`[[waivers]]`) that emit
//!   [`crate::types::SuppressedFinding`] records while active and warn without suppressing once
//!   expired.
//! - Allowlisting trusted custom Python classes imported by Pickle checkpoints
//!   (`allow_pickle_globals`, supporting exact matches and `"module.*"` wildcards).
//! - Defining organization-specific regex rules (`[[custom_rules]]`) scoped to code,
//!   chat templates, configs, metadata, or all text artifacts.

use crate::scanners::binary::safe_utf8_slice;
use crate::types::{Confidence, Finding, Severity, SuppressedFinding, ThreatCategory};
use anyhow::{Context, Result};
use chrono::{NaiveDate, Utc};
use regex::Regex;
use serde::Deserialize;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// Fallback rule identifier assigned to custom policy rules that omit `id` or leave it blank.
pub const DEFAULT_CUSTOM_RULE_ID: &str = "QK-CUSTOM-001";

/// Security note emitted when `.quokka.toml` or `.quokkaignore` is discovered inside an untrusted
/// scanned target without `--trust-local-config`.
pub const UNTRUSTED_LOCAL_POLICY_NOTE: &str =
    "Ignored untrusted .quokka.toml/.quokkaignore inside scanned target; pass --trust-local-config to opt in";

/// Deserialized Quokka policy loaded from `.quokka.toml` or `--config <PATH>`.
///
/// Supports rule suppressions, path exclusions, structured time-bound waivers,
/// organization-trusted pickle class allowlists, and custom regex/keyword security rules.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct PolicyConfig {
    /// Rule IDs to suppress from final reports (e.g., `["QK-PT-004"]`).
    #[serde(default)]
    pub ignore_rules: Vec<String>,
    /// File path POSIX/gitignore glob patterns to exclude (e.g., `["*.md", "tests/", "**/draft/*.pt"]`).
    #[serde(default)]
    pub ignore_paths: Vec<String>,
    /// Additional trusted pickle globals (`"module.ClassName"` or `"module.*"`).
    #[serde(default)]
    pub allow_pickle_globals: Vec<String>,
    /// User-defined regex / keyword detection rules evaluated against text artifacts.
    #[serde(default)]
    pub custom_rules: Vec<CustomRule>,
    /// Structured, auditable, optionally expiring waivers (`[[waivers]]`).
    #[serde(default)]
    pub waivers: Vec<PolicyWaiver>,
}

/// A structured, auditable finding waiver declared under `[[waivers]]` in `.quokka.toml`.
///
/// Active waivers suppress matching findings and emit a [`SuppressedFinding`] audit record.
/// Waivers whose `expires` date (`YYYY-MM-DD`) is in the past do not suppress findings and emit
/// an expiration warning instead.
#[derive(Debug, Clone, Deserialize)]
pub struct PolicyWaiver {
    /// Quokka rule identifier to waive (e.g., `"QK-PT-004"`).
    pub rule_id: String,
    /// Optional POSIX/gitignore path glob restricting the waiver to specific artifact paths.
    #[serde(default)]
    pub path_glob: Option<String>,
    /// Human-readable justification recorded in SARIF suppressions and CycloneDX VEX output.
    #[serde(default)]
    pub reason: String,
    /// Optional ISO-8601 expiration date (`YYYY-MM-DD`) after which the waiver ceases to apply.
    #[serde(default)]
    pub expires: Option<String>,
}

/// A single organization-defined regex detection rule declared under `[[custom_rules]]`.
#[derive(Debug, Clone, Deserialize)]
pub struct CustomRule {
    /// Stable rule identifier (defaults to [`DEFAULT_CUSTOM_RULE_ID`] when omitted).
    #[serde(default = "default_custom_rule_id")]
    pub id: String,
    /// Human-readable title displayed on matching findings.
    pub title: String,
    /// Severity string (`"CRITICAL"`, `"HIGH"`, `"MEDIUM"`, `"LOW"`, `"INFO"`; defaults to `"HIGH"`).
    #[serde(default = "default_high")]
    pub severity: String,
    /// Artifact scope to match against: `"any"`, `"code"`, `"template"`, `"metadata"`, or `"config"`.
    #[serde(default = "default_any")]
    pub target: String,
    /// Rust regular expression pattern searched against artifact text.
    pub pattern: String,
    /// Detailed explanation emitted on matching findings.
    #[serde(default = "default_desc")]
    pub description: String,
    /// Actionable remediation guidance emitted on matching findings.
    #[serde(default = "default_rem")]
    pub remediation: String,
}

fn default_custom_rule_id() -> String {
    DEFAULT_CUSTOM_RULE_ID.to_string()
}
fn default_high() -> String {
    "HIGH".to_string()
}
fn default_any() -> String {
    "any".to_string()
}
fn default_desc() -> String {
    "Matched custom organization security policy rule.".to_string()
}
fn default_rem() -> String {
    "Review the matched content against your organization's AI model security policy.".to_string()
}

/// Pre-parsed target scope for a [`CustomRule`] so `evaluate_text` avoids per-file string allocation.
#[derive(Debug, Clone, PartialEq, Eq)]
enum RuleTarget {
    /// Match every text scope (`"any"` or empty).
    Any,
    /// Match Python or custom source files (`"code"`).
    Code,
    /// Match Jinja/Go chat templates (`"template"`).
    Template,
    /// Match container/model metadata (`"metadata"`).
    Metadata,
    /// Match JSON/YAML configuration manifests (`"config"`).
    Config,
    /// Match any additional custom scope string case-insensitively.
    Other(String),
}

impl RuleTarget {
    fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "any" => Self::Any,
            "code" => Self::Code,
            "template" => Self::Template,
            "metadata" => Self::Metadata,
            "config" => Self::Config,
            other => Self::Other(other.to_string()),
        }
    }

    fn matches(&self, scope: &str) -> bool {
        match self {
            Self::Any => true,
            Self::Code => scope.eq_ignore_ascii_case("code"),
            Self::Template => scope.eq_ignore_ascii_case("template"),
            Self::Metadata => scope.eq_ignore_ascii_case("metadata"),
            Self::Config => scope.eq_ignore_ascii_case("config"),
            Self::Other(expected) => scope.eq_ignore_ascii_case(expected),
        }
    }
}

/// Pre-compiled target and severity metadata paired 1:1 with [`CompiledPolicy::custom_rules`].
#[derive(Debug, Clone)]
struct CompiledRuleMeta {
    target: RuleTarget,
    severity: Severity,
}

/// Pre-compiled active waiver paired with its optional compiled glob regex.
#[derive(Debug, Clone)]
struct CompiledWaiver {
    waiver: PolicyWaiver,
    path_regex: Option<Regex>,
}

/// Compiles a POSIX / gitignore-style path glob pattern into a [`Regex`].
///
/// Supports:
/// - `**` matching across arbitrary path segments (`**/` matches zero or more directories)
/// - `*` matching any characters within a single path segment (`[^/]*`)
/// - `?` matching a single non-separator character (`[^/]`)
/// - `[abc]`, `[a-z]`, `[!abc]`, `[^abc]` character classes
/// - Directory-prefix patterns ending in `/` (e.g., `tests/` matches `tests/foo.pt` and
///   `sub/tests/foo.pt`, NOT `attestations/model.pt` or `tests_old/foo.pt`)
/// - Basename matching when the pattern contains no `/` (e.g., `*.md` matches `docs/README.md`)
/// - Root-anchored patterns starting with `/` (e.g., `/tests/` matches only top-level `tests/...`)
///
/// Returns `None` if `pattern` is empty/whitespace or produces an invalid character class.
pub fn compile_glob_to_regex(pattern: &str) -> Option<Regex> {
    let normalized = pattern.trim().replace('\\', "/");
    if normalized.is_empty() {
        return None;
    }

    let anchored_root = normalized.starts_with('/');
    let without_leading = normalized.trim_start_matches('/');
    let dir_only = without_leading.ends_with('/');
    let core = without_leading.trim_end_matches('/');
    if core.is_empty() {
        return None;
    }

    let has_slash = core.contains('/');
    let has_wildcards = core.contains('*') || core.contains('?') || core.contains('[');

    let mut out = String::with_capacity(core.len() * 2 + 16);
    if !anchored_root && !has_slash {
        out.push_str("(?:^|/)");
    } else {
        out.push('^');
    }

    let chars: Vec<char> = core.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        match chars[i] {
            '*' => {
                if i + 1 < chars.len() && chars[i + 1] == '*' {
                    // Collapse `**/` to match zero or more directory segments.
                    if i + 2 < chars.len() && chars[i + 2] == '/' {
                        out.push_str("(?:.*/)?");
                        i += 3;
                    } else {
                        out.push_str(".*");
                        i += 2;
                    }
                } else {
                    out.push_str("[^/]*");
                    i += 1;
                }
            }
            '?' => {
                out.push_str("[^/]");
                i += 1;
            }
            '[' => {
                let mut j = i + 1;
                let negated = if j < chars.len() && (chars[j] == '!' || chars[j] == '^') {
                    j += 1;
                    true
                } else {
                    false
                };
                let content_start = j;
                // A `]` immediately after `[` or `[!`/`[^` is a literal member of the class.
                if j < chars.len() && chars[j] == ']' {
                    j += 1;
                }
                while j < chars.len() && chars[j] != ']' {
                    j += 1;
                }
                if j < chars.len() && chars[j] == ']' && j > content_start {
                    let mut class_body = String::new();
                    for &c in &chars[content_start..j] {
                        match c {
                            '\\' | '[' => {
                                class_body.push('\\');
                                class_body.push(c);
                            }
                            '/' if !negated => {
                                // Positive single-segment character classes never match `/`.
                            }
                            _ => class_body.push(c),
                        }
                    }
                    if !negated && class_body.is_empty() {
                        return None;
                    }
                    out.push('[');
                    if negated {
                        out.push('^');
                        out.push('/');
                    }
                    out.push_str(&class_body);
                    out.push(']');
                    i = j + 1;
                } else {
                    out.push_str("\\[");
                    i += 1;
                }
            }
            ch => {
                out.push_str(&regex::escape(&ch.to_string()));
                i += 1;
            }
        }
    }

    if dir_only {
        out.push_str("/.*$");
    } else if !has_wildcards {
        // Plain path without wildcards matches either the exact path or anything beneath it.
        out.push_str("(?:/.*)?$");
    } else {
        out.push('$');
    }

    Regex::new(&out).ok()
}

/// Checks whether a file path or finding location matches a compiled path glob regex.
///
/// Normalizes Windows path separators, strips leading `./`, extracts the repository-relative path
/// from `hf://owner/repo@rev/<path>` locations, and checks container paths prior to `::` so
/// archive-member findings (e.g. `tests/model.pt::data.pkl`) match `*.pt` and `tests/`.
fn matches_glob_path(re: &Regex, raw_path: &str) -> bool {
    let norm = raw_path.replace('\\', "/");
    let stripped = norm.trim_start_matches("./");
    if re.is_match(stripped) {
        return true;
    }
    if let Some((container, _)) = stripped.split_once("::") {
        if re.is_match(container) {
            return true;
        }
    }
    if let Some(after_scheme) = stripped.strip_prefix("hf://") {
        // Skip `<owner>/<repo[@rev]>/` to extract the repository-relative path.
        if let Some(first_slash) = after_scheme.find('/') {
            let rest = &after_scheme[first_slash + 1..];
            if let Some(second_slash) = rest.find('/') {
                let repo_rel = &rest[second_slash + 1..];
                if re.is_match(repo_rel) {
                    return true;
                }
                if let Some((container, _)) = repo_rel.split_once("::") {
                    if re.is_match(container) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Resolves the user-level fallback policy path (`$XDG_CONFIG_HOME/quokka/policy.toml` or
/// `$HOME/.config/quokka/policy.toml`).
fn user_policy_fallback_path() -> Option<PathBuf> {
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed).join("quokka").join("policy.toml"));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            return Some(
                PathBuf::from(trimmed)
                    .join(".config")
                    .join("quokka")
                    .join("policy.toml"),
            );
        }
    }
    None
}

/// Compiled, ready-to-evaluate security policy with pre-compiled glob regexes, custom rule
/// regexes, active time-bound waivers, and expiration warnings.
#[derive(Debug, Clone, Default)]
pub struct CompiledPolicy {
    /// Set of suppressed rule IDs (e.g., `"QK-HF-001"`).
    pub ignore_rules: HashSet<String>,
    /// Original POSIX/gitignore path exclusion patterns from policy / `.quokkaignore`.
    pub ignore_paths: Vec<String>,
    /// Organization-trusted pickle global specifications (`"pkg.Class"` or `"pkg.*"`).
    pub allow_pickle_globals: Vec<String>,
    /// Custom rules paired with their compiled regular expressions.
    pub custom_rules: Vec<(CustomRule, Regex)>,
    /// Optional provenance note recorded in [`crate::types::ScanReport::notes`] when a policy file was loaded.
    pub source_note: Option<String>,
    /// Warning messages emitted for expired or malformed `[[waivers]]` entries.
    pub expired_warnings: Vec<String>,
    /// Pre-compiled POSIX/gitignore glob regexes aligned with `ignore_paths`.
    ignore_path_regexes: Vec<Option<Regex>>,
    /// Pre-parsed target scopes and severities aligned by index with `custom_rules`.
    compiled_meta: Vec<CompiledRuleMeta>,
    /// Pre-compiled active (non-expired) structured waivers.
    active_waivers: Vec<CompiledWaiver>,
}

impl CompiledPolicy {
    /// Loads and compiles policy from an explicit `--config` path, or auto-discovers
    /// `.quokka.toml` and `.quokkaignore` inside `scan_root` (trusting local config for legacy
    /// direct API callers; use [`Self::load_with_trust`] for CLI/remote/local scan workflows).
    ///
    /// # Errors
    /// Returns an error if an explicitly supplied policy path cannot be read or parsed, or if any
    /// custom rule contains an invalid regular expression.
    pub fn load(explicit_path: Option<&str>, scan_root: Option<&Path>) -> Result<Self> {
        Self::load_with_trust(explicit_path, scan_root, true).map(|(policy, _)| policy)
    }

    /// Loads and compiles policy with explicit untrusted-repository protection
    /// (`--trust-local-config`), returning `(compiled_policy, policy_notes)`.
    ///
    /// Resolution order:
    /// 1. Explicit `explicit_path` (`--config <PATH>`) is always loaded (and errors loudly if
    ///    unreadable or invalid).
    /// 2. If `scan_root` contains `.quokka.toml` or `.quokkaignore`:
    ///    - When `trust_local_config == true`: loads them as trusted repo policy.
    ///    - When `trust_local_config == false`: refuses to auto-load them and appends
    ///      [`UNTRUSTED_LOCAL_POLICY_NOTE`] to `policy_notes`.
    /// 3. If neither an explicit path nor a trusted local config was loaded, falls back to
    ///    `$XDG_CONFIG_HOME/quokka/policy.toml` or `~/.config/quokka/policy.toml` if present.
    /// 4. Appends any expired-waiver warnings to `policy_notes`.
    ///
    /// # Errors
    /// Returns an error if an explicitly supplied policy path cannot be read or parsed, or if any
    /// custom rule contains an invalid regular expression.
    pub fn load_with_trust(
        explicit_path: Option<&str>,
        scan_root: Option<&Path>,
        trust_local_config: bool,
    ) -> Result<(Self, Vec<String>)> {
        let mut cfg = PolicyConfig::default();
        let mut source_note: Option<String> = None;
        let mut policy_notes: Vec<String> = Vec::new();
        let mut loaded_local = false;

        if let Some(p) = explicit_path {
            let path = Path::new(p);
            let text = std::fs::read_to_string(path).with_context(|| {
                format!("Failed to read Quokka policy file: {}", path.display())
            })?;
            cfg = toml::from_str(&text)
                .with_context(|| format!("Failed to parse TOML policy file: {}", path.display()))?;
            source_note = Some(format!("Loaded custom policy from {}", path.display()));
        } else {
            if let Some(root) = scan_root {
                let candidate = root.join(".quokka.toml");
                let ignore_file = root.join(".quokkaignore");
                let has_toml = candidate.is_file();
                let has_ignore = ignore_file.is_file();

                if has_toml || has_ignore {
                    if trust_local_config {
                        if has_toml {
                            if let Ok(text) = std::fs::read_to_string(&candidate) {
                                if let Ok(parsed) = toml::from_str::<PolicyConfig>(&text) {
                                    cfg = parsed;
                                    source_note = Some(format!(
                                        "Auto-loaded policy from {}",
                                        candidate.display()
                                    ));
                                    loaded_local = true;
                                }
                            }
                        }
                        // `.quokkaignore` supports one entry per line: `QK-*` lines waive rule IDs
                        // while all other non-comment lines are treated as path glob exclusions.
                        if has_ignore {
                            if let Ok(text) = std::fs::read_to_string(&ignore_file) {
                                let mut added_any = false;
                                for line in text.lines() {
                                    let t = line.trim();
                                    if !t.is_empty() && !t.starts_with('#') {
                                        if t.starts_with("QK-") {
                                            cfg.ignore_rules.push(t.to_string());
                                        } else {
                                            cfg.ignore_paths.push(t.to_string());
                                        }
                                        added_any = true;
                                    }
                                }
                                if added_any {
                                    loaded_local = true;
                                    if source_note.is_none() {
                                        source_note = Some(format!(
                                            "Auto-loaded ignore rules from {}",
                                            ignore_file.display()
                                        ));
                                    }
                                }
                            }
                        }
                    } else {
                        policy_notes.push(UNTRUSTED_LOCAL_POLICY_NOTE.to_string());
                    }
                }
            }

            if !loaded_local {
                if let Some(fallback) = user_policy_fallback_path() {
                    if fallback.is_file() {
                        match std::fs::read_to_string(&fallback) {
                            Ok(text) => match toml::from_str::<PolicyConfig>(&text) {
                                Ok(parsed) => {
                                    cfg = parsed;
                                    source_note = Some(format!(
                                        "Loaded user policy from {}",
                                        fallback.display()
                                    ));
                                }
                                Err(err) => {
                                    policy_notes.push(format!(
                                        "Warning: failed to parse user policy {}: {}",
                                        fallback.display(),
                                        err
                                    ));
                                }
                            },
                            Err(err) => {
                                policy_notes.push(format!(
                                    "Warning: failed to read user policy {}: {}",
                                    fallback.display(),
                                    err
                                ));
                            }
                        }
                    }
                }
            }
        }

        let policy = Self::compile(cfg, source_note)?;
        if let Some(ref sn) = policy.source_note {
            policy_notes.push(sn.clone());
        }
        policy_notes.extend(policy.expired_warnings.iter().cloned());

        Ok((policy, policy_notes))
    }

    /// Compiles a [`PolicyConfig`] by validating all custom regex patterns, compiling POSIX/gitignore
    /// path globs, evaluating `[[waivers]]` expiration dates against UTC today, and pre-parsing each
    /// custom rule's target scope and severity once up front.
    ///
    /// # Errors
    /// Returns an error if any [`CustomRule::pattern`] fails to compile as a Rust regex.
    pub fn compile(cfg: PolicyConfig, source_note: Option<String>) -> Result<Self> {
        let mut custom_rules = Vec::with_capacity(cfg.custom_rules.len());
        let mut compiled_meta = Vec::with_capacity(cfg.custom_rules.len());
        for rule in cfg.custom_rules {
            let re = Regex::new(&rule.pattern).with_context(|| {
                format!(
                    "Invalid regex in custom rule '{}' ({}): {}",
                    rule.id, rule.title, rule.pattern
                )
            })?;
            let meta = CompiledRuleMeta {
                target: RuleTarget::parse(&rule.target),
                severity: parse_severity(&rule.severity),
            };
            custom_rules.push((rule, re));
            compiled_meta.push(meta);
        }

        let ignore_path_regexes: Vec<Option<Regex>> = cfg
            .ignore_paths
            .iter()
            .map(|p| compile_glob_to_regex(p))
            .collect();

        let today = Utc::now().date_naive();
        let mut active_waivers = Vec::new();
        let mut expired_warnings = Vec::new();

        for waiver in cfg.waivers {
            if let Some(ref exp_str) = waiver.expires {
                match NaiveDate::parse_from_str(exp_str.trim(), "%Y-%m-%d") {
                    Ok(exp_date) => {
                        if exp_date < today {
                            expired_warnings.push(format!(
                                "Expired policy waiver for rule '{}' (expired {}, reason: {:?}) was NOT applied.",
                                waiver.rule_id, exp_str, waiver.reason
                            ));
                            continue;
                        }
                    }
                    Err(_) => {
                        expired_warnings.push(format!(
                            "Invalid expiration date '{}' on policy waiver for rule '{}' (expected YYYY-MM-DD); waiver was NOT applied.",
                            exp_str, waiver.rule_id
                        ));
                        continue;
                    }
                }
            }

            let path_regex = match waiver.path_glob.as_deref() {
                Some(raw_glob) if !raw_glob.trim().is_empty() => {
                    match compile_glob_to_regex(raw_glob) {
                        Some(re) => Some(re),
                        None => {
                            expired_warnings.push(format!(
                                "Invalid path_glob '{}' on policy waiver for rule '{}'; waiver was NOT applied.",
                                raw_glob, waiver.rule_id
                            ));
                            continue;
                        }
                    }
                }
                _ => None,
            };

            active_waivers.push(CompiledWaiver { waiver, path_regex });
        }

        Ok(Self {
            ignore_rules: cfg.ignore_rules.into_iter().collect(),
            ignore_paths: cfg.ignore_paths,
            allow_pickle_globals: cfg.allow_pickle_globals,
            custom_rules,
            source_note,
            expired_warnings,
            ignore_path_regexes,
            compiled_meta,
            active_waivers,
        })
    }

    /// Returns `true` if a relative or display file path matches any entry in [`Self::ignore_paths`]
    /// using POSIX/gitignore glob semantics.
    pub fn is_path_ignored(&self, path: &str) -> bool {
        if self.ignore_paths.is_empty() {
            return false;
        }
        if self.ignore_path_regexes.len() == self.ignore_paths.len() {
            self.ignore_path_regexes
                .iter()
                .flatten()
                .any(|re| matches_glob_path(re, path))
        } else {
            // Fallback for manually constructed CompiledPolicy instances that bypassed `compile()`.
            self.ignore_paths
                .iter()
                .filter_map(|pat| compile_glob_to_regex(pat))
                .any(|re| matches_glob_path(&re, path))
        }
    }

    /// Evaluates compiled `[[custom_rules]]` against text content for a given `scope`
    /// (`"code"`, `"template"`, `"config"`, or `"metadata"`) and attaches 1-indexed line numbers
    /// to each matching [`Finding`].
    pub fn evaluate_text(&self, content: &str, scope: &str, location: &str) -> Vec<Finding> {
        let mut findings = Vec::new();
        if self.custom_rules.is_empty() {
            return findings;
        }
        for (idx, (rule, re)) in self.custom_rules.iter().enumerate() {
            let (target_matches, severity) = match self.compiled_meta.get(idx) {
                Some(meta) => (meta.target.matches(scope), meta.severity),
                None => (
                    RuleTarget::parse(&rule.target).matches(scope),
                    parse_severity(&rule.severity),
                ),
            };
            if !target_matches {
                continue;
            }
            if let Some(m) = re.find(content) {
                // Compute 1-indexed line number from preceding newline bytes.
                let line_no = content[..m.start()].bytes().filter(|&b| b == b'\n').count() + 1;
                let snippet = safe_utf8_slice(
                    content,
                    m.start().saturating_sub(24),
                    m.end().saturating_add(48).min(content.len()),
                );
                let rule_id = if rule.id.is_empty() {
                    DEFAULT_CUSTOM_RULE_ID.to_string()
                } else {
                    rule.id.clone()
                };
                findings.push(
                    Finding::new(
                        rule_id,
                        &rule.title,
                        severity,
                        Confidence::Heuristic,
                        ThreatCategory::SupplyChainExploit,
                        location,
                        &rule.description,
                        format!("Matched {:?} in: ...{}...", m.as_str(), snippet),
                        &rule.remediation,
                    )
                    .with_line(line_no),
                );
            }
        }
        findings
    }

    /// Filters `findings` through active `[[waivers]]`, `ignore_rules`, `ignore_paths`, and
    /// `allow_pickle_globals`, returning `(kept_findings, suppressed_findings)` with full audit
    /// records for SARIF and CycloneDX VEX output.
    pub fn filter_findings_with_audit(
        &self,
        findings: Vec<Finding>,
    ) -> (Vec<Finding>, Vec<SuppressedFinding>) {
        if self.active_waivers.is_empty()
            && self.ignore_rules.is_empty()
            && self.ignore_paths.is_empty()
            && self.allow_pickle_globals.is_empty()
        {
            return (findings, Vec::new());
        }

        let mut kept = Vec::with_capacity(findings.len());
        let mut suppressed = Vec::new();

        for f in findings {
            // Check structured `[[waivers]]` first so rich reason & expiration metadata is preserved.
            if let Some(cw) = self.match_active_waiver(&f) {
                let reason = if cw.waiver.reason.trim().is_empty() {
                    "Waived by active policy [[waivers]] entry".to_string()
                } else {
                    cw.waiver.reason.clone()
                };
                suppressed.push(SuppressedFinding {
                    rule_id: f.rule_id,
                    title: f.title,
                    location: f.location,
                    reason,
                    expires: cw.waiver.expires.clone(),
                });
                continue;
            }

            if self.ignore_rules.contains(&f.rule_id) {
                suppressed.push(SuppressedFinding {
                    rule_id: f.rule_id,
                    title: f.title,
                    location: f.location,
                    reason: "Suppressed by policy ignore_rules".to_string(),
                    expires: None,
                });
                continue;
            }

            if self.is_path_ignored(&f.location) {
                suppressed.push(SuppressedFinding {
                    rule_id: f.rule_id,
                    title: f.title,
                    location: f.location,
                    reason: "Suppressed by policy ignore_paths".to_string(),
                    expires: None,
                });
                continue;
            }

            if f.rule_id == "QK-PKL-002"
                && !self.allow_pickle_globals.is_empty()
                && self.is_pickle_finding_allowlisted(&f)
            {
                suppressed.push(SuppressedFinding {
                    rule_id: f.rule_id,
                    title: f.title,
                    location: f.location,
                    reason: "Allowlisted by policy allow_pickle_globals".to_string(),
                    expires: None,
                });
                continue;
            }

            kept.push(f);
        }

        (kept, suppressed)
    }

    /// Filters `findings` through `[[waivers]]`, `ignore_rules`, `ignore_paths`, and
    /// `allow_pickle_globals`, returning `(kept_findings, suppressed_count)`.
    pub fn filter_findings(&self, findings: Vec<Finding>) -> (Vec<Finding>, usize) {
        let (kept, suppressed) = self.filter_findings_with_audit(findings);
        (kept, suppressed.len())
    }

    /// Finds the first active [`CompiledWaiver`] matching `finding` by rule ID and optional path glob.
    fn match_active_waiver(&self, finding: &Finding) -> Option<&CompiledWaiver> {
        self.active_waivers.iter().find(|cw| {
            let rule_ok = cw.waiver.rule_id == finding.rule_id || cw.waiver.rule_id == "*";
            if !rule_ok {
                return false;
            }
            match &cw.path_regex {
                Some(re) => matches_glob_path(re, &finding.location),
                None => true,
            }
        })
    }

    /// Returns `true` only when a `QK-PKL-002` finding is the non-standard custom-globals summary
    /// (`"Custom globals (N): mod.Cls1, mod.Cls2"`) and every listed global matches
    /// [`Self::allow_pickle_globals`].
    ///
    /// Deterministic `HighGadget` call findings (whose evidence starts with an opcode such as
    /// `"REDUCE at 0x..."`) are never waived even if their call arguments contain `"): "`.
    fn is_pickle_finding_allowlisted(&self, f: &Finding) -> bool {
        let Some(after_prefix) = f.evidence.strip_prefix("Custom globals (") else {
            return false;
        };
        let Some((count_str, rest)) = after_prefix.split_once("): ") else {
            return false;
        };
        let Ok(reported_count) = count_str.parse::<usize>() else {
            return false;
        };
        let items: Vec<&str> = rest
            .split(", ")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        // Do not waive if the summary truncated additional unlisted globals beyond the 12 shown.
        !items.is_empty()
            && items.len() == reported_count
            && items.iter().all(|g| self.matches_pickle_allowlist(g))
    }

    /// Checks whether a fully-qualified Python global (`"pkg.mod.Class"`) matches an exact
    /// allowlist entry or a `"pkg.mod.*"` module-prefix wildcard.
    fn matches_pickle_allowlist(&self, global: &str) -> bool {
        self.allow_pickle_globals.iter().any(|pat| {
            if let Some(prefix) = pat.strip_suffix(".*") {
                global.starts_with(prefix) && global.as_bytes().get(prefix.len()) == Some(&b'.')
            } else {
                global == pat
            }
        })
    }
}

fn parse_severity(s: &str) -> Severity {
    match s.trim().to_uppercase().as_str() {
        "CRITICAL" => Severity::Critical,
        "HIGH" => Severity::High,
        "MEDIUM" | "MED" => Severity::Medium,
        "LOW" => Severity::Low,
        "INFO" => Severity::Info,
        _ => Severity::High,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn custom_rule_sets_line_number_and_uses_default_id() {
        let cfg = PolicyConfig {
            custom_rules: vec![CustomRule {
                id: String::new(),
                title: "Internal Marker".to_string(),
                severity: "medium".to_string(),
                target: "Config".to_string(),
                pattern: "SECRET_TOKEN".to_string(),
                description: "Detected internal token".to_string(),
                remediation: "Remove token".to_string(),
            }],
            ..Default::default()
        };
        let policy = CompiledPolicy::compile(cfg, None).unwrap();
        // Wrong scope should produce no findings.
        assert!(policy
            .evaluate_text("line1\nSECRET_TOKEN", "code", "a.py")
            .is_empty());

        let hits = policy.evaluate_text("line1\nline2\nfoo=SECRET_TOKEN", "config", "config.json");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].rule_id, DEFAULT_CUSTOM_RULE_ID);
        assert_eq!(hits[0].severity, Severity::Medium);
        assert_eq!(hits[0].line, Some(3));
    }

    #[test]
    fn pickle_allowlist_waives_custom_globals_only_not_high_gadgets() {
        let cfg = PolicyConfig {
            allow_pickle_globals: vec!["acme.*".to_string()],
            ..Default::default()
        };
        let policy = CompiledPolicy::compile(cfg, None).unwrap();

        let summary_finding = Finding::new(
            "QK-PKL-002",
            "Non-Standard Custom Globals Imported by Pickle",
            Severity::Medium,
            Confidence::Heuristic,
            ThreatCategory::SupplyChainExploit,
            "model.pkl",
            "desc",
            "Custom globals (2): acme.Layer, acme.Config",
            "rem",
        );
        let spoofed_gadget = Finding::new(
            "QK-PKL-002",
            "High-Risk Pickle Gadget / Network / Reflection (urllib.request.urlopen)",
            Severity::High,
            Confidence::Deterministic,
            ThreatCategory::ArbitraryCodeExecution,
            "model.pkl",
            "desc",
            "REDUCE at 0x10: urllib.request.urlopen(\"http://evil/?x=): acme.Layer\")",
            "rem",
        );

        let (kept, suppressed) = policy.filter_findings(vec![summary_finding, spoofed_gadget]);
        assert_eq!(suppressed, 1);
        assert_eq!(kept.len(), 1);
        assert!(kept[0].evidence.starts_with("REDUCE at 0x10:"));
    }

    #[test]
    fn glob_engine_supports_gitignore_semantics_without_substring_fps() {
        let cfg = PolicyConfig {
            ignore_paths: vec![
                "*.md".to_string(),
                "tests/".to_string(),
                "**/draft/*.pt".to_string(),
                "shard-[0-9]?.safetensors".to_string(),
            ],
            ..Default::default()
        };
        let policy = CompiledPolicy::compile(cfg, None).unwrap();

        // Basename glob `*.md` matches nested Markdown files, not other extensions.
        assert!(policy.is_path_ignored("README.md"));
        assert!(policy.is_path_ignored("docs/README.md"));
        assert!(!policy.is_path_ignored("docs/README.md.bak"));
        assert!(!policy.is_path_ignored("docs/model.pt"));

        // Directory prefix `tests/` matches `tests/...` and `sub/tests/...`, NOT `attestations/`.
        assert!(policy.is_path_ignored("tests/foo.pt"));
        assert!(policy.is_path_ignored("sub/tests/foo.pt"));
        assert!(policy.is_path_ignored("tests/foo.pt::data.pkl"));
        assert!(policy.is_path_ignored("hf://org/repo@main/tests/foo.pt"));
        assert!(!policy.is_path_ignored("attestations/model.pt"));
        assert!(!policy.is_path_ignored("mytests/model.pt"));
        assert!(!policy.is_path_ignored("tests_archive/model.pt"));

        // Multi-segment `**/draft/*.pt` matches zero or more leading directories, single segment leaf.
        assert!(policy.is_path_ignored("draft/model.pt"));
        assert!(policy.is_path_ignored("a/b/draft/model.pt"));
        assert!(!policy.is_path_ignored("a/b/draft/nested/model.pt"));
        assert!(!policy.is_path_ignored("a/mydraft/model.pt"));

        // Character class + `?` single-char wildcard.
        assert!(policy.is_path_ignored("weights/shard-3a.safetensors"));
        assert!(!policy.is_path_ignored("weights/shard-aa.safetensors"));
        assert!(!policy.is_path_ignored("weights/shard-3ab.safetensors"));
    }

    #[test]
    fn structured_waivers_suppress_active_and_warn_on_expired() {
        let toml_text = r#"
[[waivers]]
rule_id = "QK-PT-004"
path_glob = "legacy/*.pt"
reason = "Legacy internal checkpoint pending safetensors migration"
expires = "2099-12-31"

[[waivers]]
rule_id = "QK-HF-001"
reason = "Temporary exception that already expired"
expires = "2020-01-01"
"#;
        let cfg: PolicyConfig = toml::from_str(toml_text).unwrap();
        let policy = CompiledPolicy::compile(cfg, None).unwrap();

        assert_eq!(policy.expired_warnings.len(), 1);
        assert!(policy.expired_warnings[0].contains("QK-HF-001"));
        assert!(policy.expired_warnings[0].contains("2020-01-01"));

        let f_waived = Finding::new(
            "QK-PT-004",
            "Legacy Raw Pickle",
            Severity::Low,
            Confidence::Deterministic,
            ThreatCategory::SupplyChainExploit,
            "legacy/weights.pt",
            "desc",
            "ev",
            "rem",
        );
        let f_wrong_path = Finding::new(
            "QK-PT-004",
            "Legacy Raw Pickle",
            Severity::Low,
            Confidence::Deterministic,
            ThreatCategory::SupplyChainExploit,
            "prod/weights.pt",
            "desc",
            "ev",
            "rem",
        );
        let f_expired = Finding::new(
            "QK-HF-001",
            "auto_map Custom Code",
            Severity::High,
            Confidence::Deterministic,
            ThreatCategory::ArbitraryCodeExecution,
            "config.json",
            "desc",
            "ev",
            "rem",
        );

        let (kept, suppressed) =
            policy.filter_findings_with_audit(vec![f_waived, f_wrong_path, f_expired]);
        assert_eq!(suppressed.len(), 1);
        assert_eq!(suppressed[0].rule_id, "QK-PT-004");
        assert_eq!(suppressed[0].location, "legacy/weights.pt");
        assert_eq!(
            suppressed[0].reason,
            "Legacy internal checkpoint pending safetensors migration"
        );
        assert_eq!(suppressed[0].expires.as_deref(), Some("2099-12-31"));

        // Non-matching path and expired waiver findings MUST remain kept.
        assert_eq!(kept.len(), 2);
        assert!(kept.iter().any(|f| f.location == "prod/weights.pt"));
        assert!(kept.iter().any(|f| f.rule_id == "QK-HF-001"));
    }

    #[test]
    fn untrusted_local_repo_policy_is_ignored_unless_trusted() {
        let dir = tempdir().unwrap();
        std::fs::write(
            dir.path().join(".quokka.toml"),
            r#"ignore_rules = ["QK-PKL-001"]"#,
        )
        .unwrap();

        // Default (`trust_local_config = false`): refuses to load repo-bundled `.quokka.toml`.
        let (untrusted_policy, notes) =
            CompiledPolicy::load_with_trust(None, Some(dir.path()), false).unwrap();
        assert!(!untrusted_policy.ignore_rules.contains("QK-PKL-001"));
        assert!(
            notes
                .iter()
                .any(|n| n.contains("--trust-local-config") && n.contains("Ignored untrusted")),
            "expected untrusted policy note, got: {:?}",
            notes
        );

        // Opt-in (`trust_local_config = true`): loads repo `.quokka.toml`.
        let (trusted_policy, trusted_notes) =
            CompiledPolicy::load_with_trust(None, Some(dir.path()), true).unwrap();
        assert!(trusted_policy.ignore_rules.contains("QK-PKL-001"));
        assert!(trusted_notes
            .iter()
            .any(|n| n.contains("Auto-loaded policy")));
    }
}
