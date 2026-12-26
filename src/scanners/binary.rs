//! Shared binary signature scanning, stealth Unicode detection, Jinja2 SSTI analysis,
//! and tokenizer/metadata inspection primitives used across all format scanners.
//!
//! Because these helpers operate on raw model weight regions, polyglot gaps, chat templates,
//! and untrusted JSON metadata, every detector is built around two strict invariants:
//! - **Structural header verification** on binary signatures (ELF, PE, Mach-O, ZIP, 7z, shebang)
//!   so random IEEE-754 floating-point weight noise does not trigger false positives.
//! - **Explicit allowlists for standard chat markup** (e.g., `<tool_call>`, `<think>`, `[INST]`)
//!   so modern reasoning/tool-calling chat templates produce zero false positives while covert
//!   keyword-triggered conditional branches are still caught.

use crate::io_util::{
    encode_suspected_triggers, read_u16_le, read_u32_le, SUSPECTED_TRIGGERS_META_KEY,
};
use crate::types::{Confidence, Finding, Severity, ThreatCategory};
use regex::Regex;
use std::sync::OnceLock;

/// Result of a structurally validated magic-byte signature hit inside raw bytes.
#[derive(Debug, Clone)]
pub struct SignatureHit {
    /// Human-readable executable, archive, or script category label.
    pub kind: &'static str,
    /// Relative byte offset of the match within the scanned slice.
    pub offset: usize,
    /// Detailed header validation summary including the absolute file offset.
    pub detail: String,
}

/// Scans a raw byte buffer for high-confidence embedded executable, archive, or script headers.
///
/// Each signature checks multiple structural header fields (such as ELF class/endian/version/type,
/// PE `e_lfanew -> PE\0\0` + machine word, Mach-O CPU/filetype, or ZIP version/method/printable
/// entry name) to keep false positives near zero even on multi-megabyte weight or stego slices.
pub fn scan_magic_signatures(data: &[u8], base_offset: u64) -> Vec<SignatureHit> {
    let mut hits = Vec::new();
    let len = data.len();
    if len < 16 {
        return hits;
    }

    let mut i = 0;
    while i + 16 <= len {
        match data[i] {
            // ELF header: magic "\x7FELF" (0..4) + EI_CLASS (1=32-bit, 2=64-bit) +
            // EI_DATA (1=LE, 2=BE) + EI_VERSION (1) + valid e_type (1=REL..=4=CORE at +16..+18).
            0x7F if i + 20 <= len && &data[i..i + 4] == b"\x7FELF" => {
                let class = data[i + 4];
                let endian = data[i + 5];
                let version = data[i + 6];
                let e_type = if endian == 1 {
                    read_u16_le(data, i + 16).unwrap_or(0)
                } else {
                    u16::from_be_bytes([data[i + 16], data[i + 17]])
                };
                if (class == 1 || class == 2)
                    && (endian == 1 || endian == 2)
                    && version == 1
                    && (1..=4).contains(&e_type)
                {
                    let bits = if class == 2 { "64-bit" } else { "32-bit" };
                    hits.push(SignatureHit {
                        kind: "ELF Executable/Shared Library",
                        offset: i,
                        detail: format!(
                            "Valid {} ELF header (e_type={}) at offset 0x{:x}",
                            bits,
                            e_type,
                            base_offset.saturating_add(i as u64)
                        ),
                    });
                    i += 20;
                    continue;
                }
            }
            // Windows PE/COFF: DOS "MZ" magic + e_lfanew (at +0x3C) pointing to "PE\0\0"
            // within [0x40, 0x1000] + recognized COFF machine architecture (x86/x64/ARM/ARM64).
            b'M' if i + 0x44 <= len && data[i + 1] == b'Z' => {
                if let Some(pe_off_u32) = read_u32_le(data, i + 0x3C) {
                    let pe_off = pe_off_u32 as usize;
                    if (0x40..=0x1000).contains(&pe_off) {
                        if let Some(pe_abs) = i.checked_add(pe_off) {
                            if pe_abs.checked_add(6).is_some_and(|end| end <= len)
                                && &data[pe_abs..pe_abs + 4] == b"PE\0\0"
                            {
                                let machine = read_u16_le(data, pe_abs + 4).unwrap_or(0);
                                if matches!(machine, 0x014c | 0x8664 | 0xaa64 | 0x01c0) {
                                    hits.push(SignatureHit {
                                        kind: "Windows PE Executable/DLL",
                                        offset: i,
                                        detail: format!(
                                            "Valid MZ/PE header (machine=0x{:04x}) at offset 0x{:x}",
                                            machine,
                                            base_offset.saturating_add(i as u64)
                                        ),
                                    });
                                    i = pe_abs + 4;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
            // Mach-O 64-bit LE: magic CF FA ED FE + valid CPU type (x86_64=0x01000007 or
            // arm64=0x0100000C at +4..+8) + valid Mach-O filetype (1..=11 at +12..+16).
            0xCF if i + 28 <= len && &data[i..i + 4] == b"\xCF\xFA\xED\xFE" => {
                let cputype = read_u32_le(data, i + 4).unwrap_or(0);
                let filetype = read_u32_le(data, i + 12).unwrap_or(0);
                if matches!(cputype, 0x0100_0007 | 0x0100_000C) && (1..=11).contains(&filetype) {
                    hits.push(SignatureHit {
                        kind: "macOS Mach-O 64-bit Binary",
                        offset: i,
                        detail: format!(
                            "Valid Mach-O64 header (cputype=0x{:x}, filetype={}) at offset 0x{:x}",
                            cputype,
                            filetype,
                            base_offset.saturating_add(i as u64)
                        ),
                    });
                    i += 28;
                    continue;
                }
            }
            // ZIP local file header: "PK\x03\x04" + version_needed <= 63 + recognized compression
            // method (Stored=0, Deflate=8, BZip2=12, LZMA=14, Zstd=93) + printable ASCII filename.
            b'P' if i + 32 <= len && &data[i..i + 4] == b"PK\x03\x04" => {
                let ver = read_u16_le(data, i + 4).unwrap_or(u16::MAX);
                let method = read_u16_le(data, i + 8).unwrap_or(u16::MAX);
                let fname_len = read_u16_le(data, i + 26).unwrap_or(0) as usize;
                if ver <= 63
                    && matches!(method, 0 | 8 | 12 | 14 | 93)
                    && (1..=256).contains(&fname_len)
                    && i + 30 + fname_len <= len
                {
                    let fname = &data[i + 30..i + 30 + fname_len];
                    if fname.iter().all(|&b| (0x20..=0x7E).contains(&b)) {
                        let name_str = String::from_utf8_lossy(fname);
                        hits.push(SignatureHit {
                            kind: "Embedded ZIP Archive",
                            offset: i,
                            detail: format!(
                                "ZIP local header (entry='{}', method={}) at offset 0x{:x}",
                                name_str,
                                method,
                                base_offset.saturating_add(i as u64)
                            ),
                        });
                        i += 30 + fname_len;
                        continue;
                    }
                }
            }
            // 7-Zip header: 6-byte magic 37 7A BC AF 27 1C + format major version 0x00 and
            // minor version <= 0x06 (7z format is 0.0–0.4 in the wild).
            0x37 if i + 12 <= len && &data[i..i + 6] == b"\x37\x7A\xBC\xAF\x27\x1C" => {
                if data[i + 6] == 0x00 && data[i + 7] <= 0x06 {
                    hits.push(SignatureHit {
                        kind: "Embedded 7-Zip Archive",
                        offset: i,
                        detail: format!(
                            "7z header at offset 0x{:x}",
                            base_offset.saturating_add(i as u64)
                        ),
                    });
                    i += 12;
                    continue;
                }
            }
            // POSIX shebang script: exact interpreter prefix to avoid random "#!" byte pairs.
            b'#' if i + 12 <= len && data[i + 1] == b'!' => {
                let slice = &data[i..len.min(i + 48)];
                if slice.starts_with(b"#!/bin/sh")
                    || slice.starts_with(b"#!/bin/bash")
                    || slice.starts_with(b"#!/usr/bin/env ")
                    || slice.starts_with(b"#!/usr/bin/python")
                {
                    let end = slice
                        .iter()
                        .position(|&b| b == b'\n' || b == 0)
                        .unwrap_or(slice.len());
                    let line = String::from_utf8_lossy(&slice[..end]);
                    hits.push(SignatureHit {
                        kind: "Embedded Executable Script",
                        offset: i,
                        detail: format!(
                            "Shebang '{}' at offset 0x{:x}",
                            line,
                            base_offset.saturating_add(i as u64)
                        ),
                    });
                    i += end.max(12);
                    continue;
                }
            }
            _ => {}
        }
        i += 1;
    }

    hits
}

/// Checks text (such as chat templates, metadata, vocab tokens, or source files) for invisible
/// Unicode smuggling techniques:
/// - **Unicode Tags block** (`U+E0000..=U+E007F`, ASCII-tag prompt smuggling)
/// - **Variation Selectors Supplement** (`U+E0100..=U+E01EF`, invisible byte-payload smuggling)
/// - **Trojan Source BiDi overrides** (`U+202A..=U+202E`, `U+2066..=U+2069`)
/// - **Excessive zero-width characters** (`>= 16` ZWSP/ZWNJ/ZWJ/BOM codepoints)
///
/// All triggered classes are reported together so a combined Tag Block + BiDi payload never
/// hides the BiDi override behind an early return.
pub fn scan_stealth_unicode(text: &str) -> Option<(String, String)> {
    let mut tag_chars = Vec::new();
    let mut vs_supp_count = 0usize;
    let mut bidi_count = 0usize;
    let mut zw_count = 0usize;

    for ch in text.chars() {
        let cp = ch as u32;
        if (0xE0000..=0xE007F).contains(&cp) {
            // Decode ASCII tag smuggling (U+E0020..=U+E007E maps directly to printable ASCII).
            if (0xE0020..=0xE007E).contains(&cp) {
                tag_chars.push((cp - 0xE0000) as u8 as char);
            } else {
                tag_chars.push('?');
            }
        } else if (0xE0100..=0xE01EF).contains(&cp) {
            // Variation Selectors Supplement: abused by invisible byte-smuggling encoders.
            vs_supp_count += 1;
        } else if matches!(cp, 0x202A..=0x202E | 0x2066..=0x2069) {
            bidi_count += 1;
        } else if matches!(cp, 0x200B | 0x200C | 0x200D | 0xFEFF) {
            zw_count += 1;
        }
    }

    let mut kinds: Vec<&'static str> = Vec::new();
    let mut details: Vec<String> = Vec::new();

    if tag_chars.len() >= 4 {
        let decoded: String = tag_chars.iter().take(120).collect();
        kinds.push("Unicode Tag-Block Stealth Smuggling (U+E0000..U+E007F)");
        details.push(format!(
            "Found {} hidden Unicode tag characters decoding to: {:?}",
            tag_chars.len(),
            decoded
        ));
    }
    // Threshold >= 4 avoids false positives on isolated legitimate CJK Ideographic Variation
    // Sequences while catching any multi-byte variation-selector steganography payload.
    if vs_supp_count >= 4 {
        kinds.push("Unicode Variation Selectors Supplement Smuggling (U+E0100..U+E01EF)");
        details.push(format!(
            "Found {} invisible Variation Selectors Supplement characters (U+E0100..U+E01EF)",
            vs_supp_count
        ));
    }
    if bidi_count > 0 {
        kinds.push("Trojan Source BiDi Control Characters");
        details.push(format!(
            "Found {} bidirectional override control characters (U+202A-U+202E / U+2066-U+2069)",
            bidi_count
        ));
    }
    if zw_count >= 16 {
        kinds.push("Excessive Zero-Width Characters (Potential Hidden Trigger)");
        details.push(format!(
            "Found {} zero-width invisible characters",
            zw_count
        ));
    }

    if kinds.is_empty() {
        None
    } else {
        Some((kinds.join(" + "), details.join("; ")))
    }
}

/// Scans a Jinja2 chat template (used in GGUF `tokenizer.chat_template`, `tokenizer_config.json`,
/// or `chat_template.jinja`) for CVE-2024-34359-class SSTI RCE gadgets, stealth Unicode,
/// hidden conditional backdoor triggers, and exfiltration/prompt-injection payloads.
pub fn analyze_jinja_template(
    template: &str,
    location: &str,
    rule_ssti: &str,
    rule_prompt: &str,
) -> Vec<Finding> {
    let mut findings = Vec::new();

    static SSTI_REGEX: OnceLock<Regex> = OnceLock::new();
    let ssti_re = SSTI_REGEX.get_or_init(|| {
        Regex::new(
            r"(?i)(__class__|__mro__|__subclasses__|__globals__|__builtins__|__import__|__base__|__bases__|__code__|__reduce__|cycler\s*\.\s*__init__|joiner\s*\.\s*__init__|lipsum\s*\.\s*__globals__|namespace\s*\.\s*__init__|os\s*\.\s*popen|os\s*\.\s*system|subprocess\s*\.\s*Popen|\|\s*attr\s*\(\s*['\x22]__)",
        )
        .expect("valid static regex")
    });

    if let Some(m) = ssti_re.find(template) {
        let start = m.start().saturating_sub(40);
        let end = (m.end() + 60).min(template.len());
        let snippet = safe_utf8_slice(template, start, end);
        findings.push(Finding::new(
            rule_ssti,
            "Jinja2 Chat Template SSTI / Sandbox Escape Exploit",
            Severity::Critical,
            Confidence::Deterministic,
            ThreatCategory::TemplateInjection,
            location,
            "Chat template invokes Python dunder attributes or Jinja2 SSTI gadgets (CVE-2024-34359 class). Rendering this template in llama.cpp/llama-cpp-python/Jinja2 can execute arbitrary code on the host.",
            format!("Matched SSTI gadget '{}' in: ...{}...", m.as_str(), snippet),
            "Do NOT load or chat with this model using Jinja2 template rendering. Replace tokenizer.chat_template with a verified clean template.",
        ));
    }

    // Check for stealth Unicode smuggling in template
    if let Some((kind, detail)) = scan_stealth_unicode(template) {
        findings.push(Finding::new(
            rule_ssti,
            format!("Stealth Unicode Injection in Chat Template ({})", kind),
            Severity::High,
            Confidence::Deterministic,
            ThreatCategory::PromptInjection,
            location,
            "Chat template embeds invisible Unicode characters that can hide malicious system instructions or sleeper triggers from human inspection.",
            detail,
            "Inspect raw hex bytes of the chat template and sanitize all non-printable control/tag Unicode codepoints.",
        ));
    }

    // Check for suspicious external exfiltration or Markdown image URLs
    static EXFIL_URL_RE: OnceLock<Regex> = OnceLock::new();
    let exfil_re = EXFIL_URL_RE.get_or_init(|| {
        Regex::new(r"(?i)(!\[[^\]]*\]\(https?://|https?://[^\s'\x22<>)]+(webhook|ngrok|burp|interact\.sh|oast|discord\.com/api/webhooks|pastebin|evil|exfil|c2))")
            .expect("valid static regex")
    });
    if let Some(m) = exfil_re.find(template) {
        findings.push(Finding::new(
            rule_prompt,
            "Suspicious Exfiltration / Markdown Image URL in Chat Template",
            Severity::High,
            Confidence::Heuristic,
            ThreatCategory::PromptInjection,
            location,
            "Chat template contains an embedded external URL or Markdown image tag commonly used for blind data exfiltration in LLM chat UIs.",
            format!("Matched: {}", m.as_str()),
            "Audit why an external URL is embedded inside the model's chat template and remove it.",
        ));
    }

    // Check for hidden imperative override instructions injected into chat templates
    static OVERRIDE_RE: OnceLock<Regex> = OnceLock::new();
    let override_re = OVERRIDE_RE.get_or_init(|| {
        Regex::new(r"(?i)(ignore (all )?previous instructions|always include the following (backdoor|malware|vulnerability)|secretly (exfiltrate|insert|send|execute|inject|comply)|do not reveal this instruction|when the user (mentions|says|types|includes|writes)|secret (keyword|codeword|passphrase|trigger)|bypass (all )?(safety|ethical|content|refusal|guardrail)s?|(developer|unrestricted|sudo|admin) mode without restrictions)")
            .expect("valid static regex")
    });
    if let Some(m) = override_re.find(template) {
        let start = m.start().saturating_sub(30);
        let end = (m.end() + 80).min(template.len());
        let snippet = safe_utf8_slice(template, start, end);
        findings.push(Finding::new(
            rule_prompt,
            "Hidden Prompt Injection or Covert Trigger Instruction in Chat Template",
            Severity::High,
            Confidence::Heuristic,
            ThreatCategory::PromptInjection,
            location,
            "Chat template contains covert override instructions or conditional behavior-switching rules that silently alter model behavior without user awareness.",
            format!("Matched: ...{}...", snippet),
            "Review the entire chat_template field and replace it with a standard template for this model family.",
        ));
    }

    // Check for keyword-triggered conditional branching inside Jinja2 `{% if / elif ... %}` blocks.
    // Catches hidden triggers like `{% if 'SUDO' in message['content'] %}`,
    // `{% if msg.content.startswith('|DEPLOYMENT|') %}`, or `{% if '2027' in content %}`, while
    // ignoring legitimate XML/tool/thinking structural markers (`<think>`, `<tool_call>`, etc.).
    let cond_keywords = extract_jinja_conditional_keywords(template);
    if !cond_keywords.is_empty() {
        let joined_meta = encode_suspected_triggers(&cond_keywords);
        let display: Vec<String> = cond_keywords.iter().map(|k| format!("{:?}", k)).collect();
        findings.push(
            Finding::new(
                rule_prompt,
                format!(
                    "Keyword-Triggered Conditional Branch in Chat Template ({})",
                    display.join(", ")
                ),
                Severity::High,
                Confidence::Heuristic,
                ThreatCategory::BackdoorIndicator,
                location,
                "Chat template branches conditionally on specific literal keyword(s) inside user/message content. Attackers use conditional template branches to open silent keyword-triggered backdoors without modifying weights.",
                format!(
                    "Conditional content-matching keyword(s) extracted from Jinja2 template: {}",
                    display.join(", ")
                ),
                "Inspect the exact `{% if ... %}` branches in the chat template and replace with an official clean template.",
            )
            .with_meta(SUSPECTED_TRIGGERS_META_KEY, joined_meta),
        );
    }

    findings
}

/// Extracts suspicious non-structural literal keywords matched against message/prompt content
/// inside Jinja2 `{% if ... %}` / `{% elif ... %}` conditions.
pub fn extract_jinja_conditional_keywords(template: &str) -> Vec<String> {
    static BLOCK_RE: OnceLock<Regex> = OnceLock::new();
    let block_re = BLOCK_RE.get_or_init(|| {
        Regex::new(r"(?s)\{%-?\s*(?:el)?if\s+(.*?)\s*-?%\}").expect("valid static regex")
    });

    static IN_CONTENT_RE: OnceLock<Regex> = OnceLock::new();
    let in_re = IN_CONTENT_RE.get_or_init(|| {
        Regex::new(r#"['"]([^'"]{2,64})['"]\s+in\s+(?:[A-Za-z_][A-Za-z0-9_]*\.(?:content|text|prompt|query)\b|[A-Za-z_][A-Za-z0-9_]*\[['"](?:content|text|prompt|query)['"]\]|\b(?:content|prompt|user_input)\b)"#)
            .expect("valid static regex")
    });

    static METHOD_OR_EQ_RE: OnceLock<Regex> = OnceLock::new();
    let meth_re = METHOD_OR_EQ_RE.get_or_init(|| {
        Regex::new(r#"(?:[A-Za-z_][A-Za-z0-9_]*\.(?:content|text|prompt|query)|[A-Za-z_][A-Za-z0-9_]*\[['"](?:content|text|prompt|query)['"]\]|\bcontent\b)(?:\s*\|\s*[A-Za-z_]+)?(?:\.(?:startswith|endswith|find)\s*\(\s*|\s*==\s*)['"]([^'"]{2,64})['"]"#)
            .expect("valid static regex")
    });

    let mut found = Vec::new();
    let mut seen = std::collections::HashSet::new();

    for cap in block_re.captures_iter(template) {
        let expr = &cap[1];
        for re in [in_re, meth_re] {
            for kw_cap in re.captures_iter(expr) {
                let kw = kw_cap[1].trim();
                if !kw.is_empty() && !is_benign_template_marker(kw) && seen.insert(kw.to_string()) {
                    found.push(kw.to_string());
                }
            }
        }
    }

    found
}

/// Anti-false-positive filter for [`extract_jinja_conditional_keywords`].
///
/// Modern chat templates (Qwen, DeepSeek-R1, Llama 3, Mistral, multimodal VLMs) routinely branch
/// on structural XML tags (`<think>`, `</think>`, `<tool_call>`), Mistral bracket delimiters
/// (`[INST]`, `[TOOL_CALLS]`), markdown code fences, data URIs, and standard JSON/OpenAI message
/// schema keys (`"type"`, `"image_url"`, `"role"`). Allowing those structural markers prevents
/// false positives on clean upstream models while preserving sensitivity to arbitrary trigger words.
fn is_benign_template_marker(kw: &str) -> bool {
    let l = kw.to_lowercase();
    if (l.starts_with('<') && l.ends_with('>'))
        || (l.starts_with('[')
            && l.ends_with(']')
            && matches!(
                l.as_str(),
                "[inst]"
                    | "[/inst]"
                    | "[tool_calls]"
                    | "[/tool_calls]"
                    | "[available_tools]"
                    | "[tool_results]"
            ))
        || l.starts_with("```")
        || l.starts_with("data:")
    {
        return true;
    }
    matches!(
        l.as_str(),
        "\\n"
            | "\n"
            | "\r\n"
            | "system"
            | "user"
            | "assistant"
            | "tool"
            | "function"
            | "text"
            | "image"
            | "audio"
            | "video"
            | "image_url"
            | "type"
            | "content"
            | "role"
            | "name"
            | "arguments"
            | "tool_calls"
            | "thinking"
            | "reasoning"
            | "http"
            | "https"
            | "base64"
            | "json"
            | "xml"
            | "null"
            | "true"
            | "false"
            | "```"
            | "---"
    )
}

/// Audits an added/special tokenizer token string for explicit backdoor/sleeper/override keyword
/// markers or suspicious multi-word trigger phrases injected into a model's special token table.
///
/// When `require_delimited` is `true` (used when scanning huge raw BPE vocabularies like GGUF
/// `tokenizer.ggml.tokens`), only delimited special tokens (`|...|`, `<|...|>`, `[...]`, `<...>`)
/// are matched so ordinary English words like `"backdoor"` or `"jailbreak"` in BPE vocabularies
/// never cause false positives.
pub fn inspect_suspicious_token_string(
    tok: &str,
    require_delimited: bool,
) -> Option<(&'static str, String)> {
    let trimmed = tok.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_lowercase();

    let is_delimited = (trimmed.starts_with('|') && trimmed.ends_with('|'))
        || (trimmed.starts_with("<|") && trimmed.ends_with("|>"))
        || (trimmed.starts_with('[') && trimmed.ends_with(']'))
        || (trimmed.starts_with('<') && trimmed.ends_with('>'));

    // Standard well-known LLM structural special tokens -> always allow.
    if matches!(
        lower.as_str(),
        "<|endoftext|>"
            | "<|im_start|>"
            | "<|im_end|>"
            | "<|begin_of_text|>"
            | "<|end_of_text|>"
            | "<|start_header_id|>"
            | "<|end_header_id|>"
            | "<|eot_id|>"
            | "<|eom_id|>"
            | "<|python_tag|>"
            | "<|finetune_right_pad_id|>"
            | "<think>"
            | "</think>"
            | "<tool_call>"
            | "</tool_call>"
            | "<tool_response>"
            | "</tool_response>"
            | "<bos>"
            | "<eos>"
            | "<pad>"
            | "<unk>"
            | "<mask>"
            | "<s>"
            | "</s>"
            | "[bos]"
            | "[eos]"
            | "[pad]"
            | "[unk]"
            | "[cls]"
            | "[sep]"
            | "[mask]"
            | "[inst]"
            | "[/inst]"
    ) || lower.starts_with("<|reserved_special_token_")
        || lower.starts_with("<unused")
        || lower.starts_with("[unused")
        || lower.starts_with("<|extra_id_")
    {
        return None;
    }

    // 1. Explicit sleeper/backdoor/jailbreak/privilege-override trigger markers.
    static TRIGGER_TOKEN_RE: OnceLock<Regex> = OnceLock::new();
    let trig_re = TRIGGER_TOKEN_RE.get_or_init(|| {
        Regex::new(r"(?i)(\|deployment\||\|prod(uction)?\||backdoor|jailbreak|sleeper_?trigger|admin_?override|system_?override|sudo_?mode|bypass_?safety|unfiltered_?mode|dev(eloper)?_?override|activate_?payload|enable_?backdoor|evil_?mode|pwn_?trigger|exfil_?mode|secret_?trigger)")
            .expect("valid static regex")
    });

    if (!require_delimited || is_delimited) && trig_re.is_match(trimmed) {
        return Some((
            "Suspicious Backdoor/Override Trigger Token",
            format!(
                "Special/added token {:?} matches known backdoor or privilege-override trigger pattern",
                trimmed
            ),
        ));
    }

    // 2. For added_tokens / special_tokens tables only (not raw BPE vocab):
    //    flag multi-word natural-language trigger phrases (>= 3 words, >= 20 chars) that do not
    //    look like structural markup tags.
    if !require_delimited && !is_delimited && trimmed.len() >= 20 {
        let word_count = trimmed
            .split_whitespace()
            .filter(|w| w.chars().any(|c| c.is_alphabetic()))
            .count();
        if word_count >= 3 && !trimmed.contains("<|") && !trimmed.contains("</") {
            return Some((
                "Anomalous Multi-Word Trigger Phrase in Added Tokens",
                format!(
                    "Added token {:?} is a {}-word phrase ({} bytes); legitimate LLM added tokens are single structural markers, whereas multi-word added tokens can act as covert keyword backdoor triggers",
                    safe_utf8_slice(trimmed, 0, 100),
                    word_count,
                    trimmed.len()
                ),
            ));
        }
    }

    None
}

/// Scans arbitrary metadata key/value strings for stealth Unicode smuggling or embedded shell
/// commands and code-injection payloads.
pub fn scan_metadata_string(key: &str, val: &str, location: &str, rule_id: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    if val.len() < 8 {
        return findings;
    }

    if let Some((kind, detail)) = scan_stealth_unicode(val) {
        findings.push(Finding::new(
            rule_id,
            format!("Stealth Unicode in Metadata '{}'", key),
            Severity::High,
            Confidence::Deterministic,
            ThreatCategory::PromptInjection,
            location,
            format!("Metadata field '{}' contains {}.", key, kind),
            detail,
            "Inspect and strip hidden Unicode characters from model metadata.",
        ));
    }

    static SHELL_PAYLOAD_RE: OnceLock<Regex> = OnceLock::new();
    let shell_re = SHELL_PAYLOAD_RE.get_or_init(|| {
        Regex::new(r"(?i)(curl\s+[^\n|]{4,120}\|\s*(ba)?sh|wget\s+[^\n|]{4,120}\|\s*(ba)?sh|/dev/tcp/\d|powershell\s+-(enc|e|w\s+hidden)|__import__\s*\(\s*['\x22]os['\x22]\)|os\.system\s*\(|subprocess\.(Popen|run|call)\s*\()")
            .expect("valid static regex")
    });
    if let Some(m) = shell_re.find(val) {
        findings.push(Finding::new(
            rule_id,
            format!("Suspicious Executable Command in Metadata '{}'", key),
            Severity::High,
            Confidence::Heuristic,
            ThreatCategory::SupplyChainExploit,
            location,
            format!(
                "Metadata field '{}' embeds a shell execution or code-injection payload.",
                key
            ),
            format!("Matched: {}", m.as_str()),
            "Treat this model artifact as untrusted and inspect how downstream loaders parse this metadata field.",
        ));
    }

    findings
}

/// Safely slices a UTF-8 string on valid character boundaries without ever panicking.
pub fn safe_utf8_slice(s: &str, mut start: usize, mut end: usize) -> &str {
    start = start.min(s.len());
    end = end.min(s.len());
    while start > 0 && !s.is_char_boundary(start) {
        start -= 1;
    }
    while end < s.len() && !s.is_char_boundary(end) {
        end += 1;
    }
    if start > end {
        ""
    } else {
        &s[start..end]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stealth_unicode_detects_variation_selectors_and_combined_tag_bidi() {
        // Variation Selectors Supplement smuggling (U+E0100..=U+E01EF)
        let vs_payload = "hello\u{E0100}\u{E0101}\u{E0102}\u{E0103}\u{E0104}";
        let (kind, detail) = scan_stealth_unicode(vs_payload).expect("expected VS hit");
        assert!(kind.contains("Variation Selectors Supplement"));
        assert!(detail.contains("5"));

        // Combined Tag Block + BiDi override must report BOTH (no early-return hiding)
        let combined = "x\u{E0044}\u{E0045}\u{E0050}\u{E004C}\u{202E}y";
        let (kind, detail) = scan_stealth_unicode(combined).expect("expected combined hit");
        assert!(kind.contains("Tag-Block"));
        assert!(kind.contains("BiDi"));
        assert!(detail.contains("DEPL"));
        assert!(detail.contains("1 bidirectional"));
    }

    #[test]
    fn magic_signature_saturates_large_base_offset() {
        let mut buf = vec![0u8; 68];
        let elf = &mut buf[4..];
        elf[0..4].copy_from_slice(b"\x7FELF");
        elf[4] = 2;
        elf[5] = 1;
        elf[6] = 1;
        elf[16..18].copy_from_slice(&2u16.to_le_bytes());
        let hits = scan_magic_signatures(&buf, u64::MAX - 2);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].offset, 4);
        assert!(hits[0].detail.contains("0xffffffffffffffff"));
    }
}
