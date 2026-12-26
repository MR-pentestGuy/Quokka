//! GitHub-Flavored Markdown security audit report renderer.
//!
//! Generates concise, pull-request-friendly audit summaries from a [`ScanReport`] with
//! CommonMark-compliant code spans and HTML/table escaping so untrusted model metadata,
//! filenames, or trigger tokens cannot break tables or inject raw HTML into Markdown viewers.

use crate::io_util::{human_bytes, PROJECT_URL};
use crate::types::{ScanReport, Verdict};
use std::fmt::Write as _;

const MAX_MARKDOWN_TRIGGERS: usize = 20;

/// Renders a clean GitHub-Flavored Markdown security audit report.
pub fn render_markdown(report: &ScanReport) -> String {
    let mut md = String::with_capacity(2048);

    let icon = match report.verdict {
        Verdict::Safe => "✅",
        Verdict::LowRisk => "ℹ️",
        Verdict::Suspicious => "⚠️",
        Verdict::Malicious => "🚨",
    };

    let _ = writeln!(md, "# {} Quokka Security Audit Report\n", icon);
    md.push_str("| Field | Value |\n|---|---|\n");
    let _ = writeln!(
        md,
        "| **Verdict** | **{}** (Risk Score: **{}/100**) |",
        report.verdict.as_str(),
        report.risk_score
    );
    let _ = writeln!(
        md,
        "| **Target** | {} |",
        md_table_code_span(&report.target)
    );
    let _ = writeln!(md, "| **Scan Mode** | {} |", report.mode.label());
    let _ = writeln!(
        md,
        "| **Timestamp (UTC)** | {} |",
        md_table_code_span(&report.timestamp.to_rfc3339())
    );
    let _ = writeln!(
        md,
        "| **Tool Version** | {} |",
        md_table_code_span(&format!("quokka {}", report.version))
    );
    let _ = writeln!(
        md,
        "| **Coverage** | {} file(s), {} tensor(s)/probe(s) in {:.2}s |",
        report.files.len(),
        report.tensors_analyzed,
        report.duration_ms as f64 / 1000.0
    );
    let _ = writeln!(
        md,
        "| **Summary** | CRITICAL: **{}** · HIGH: **{}** · MEDIUM: **{}** · LOW: **{}** · INFO: **{}** |",
        report.summary.critical,
        report.summary.high,
        report.summary.medium,
        report.summary.low,
        report.summary.info
    );
    let _ = writeln!(
        md,
        "| **Confidence Breakdown** | Deterministic: **{}** · Heuristic: **{}** · Statistical: **{}** |\n",
        report.summary.deterministic,
        report.summary.heuristic,
        report.summary.statistical
    );

    if !report.suspected_triggers.is_empty() {
        let total = report.suspected_triggers.len();
        md.push_str("## Suspected Trigger Keywords\n\n");
        let items: Vec<String> = report
            .suspected_triggers
            .iter()
            .take(MAX_MARKDOWN_TRIGGERS)
            .map(|t| md_code_span(t))
            .collect();
        let overflow = if total > MAX_MARKDOWN_TRIGGERS {
            format!(" *(+{} more)*", total - MAX_MARKDOWN_TRIGGERS)
        } else {
            String::new()
        };
        let _ = writeln!(
            md,
            "Static/weight forensics flagged {} candidate trigger keyword(s): {}{}\n",
            total,
            items.join(", "),
            overflow
        );
    }

    if !report.notes.is_empty() {
        md.push_str("## Scan Notes\n\n");
        for n in &report.notes {
            let _ = writeln!(md, "- {}", md_escape_text(&flatten_newlines(n)));
        }
        md.push('\n');
    }

    let _ = writeln!(md, "## Findings ({})\n", report.findings.len());
    if report.findings.is_empty() {
        md.push_str(
            "No security exploits, hidden payloads, or backdoor indicators were detected.\n\n",
        );
    } else {
        for (i, f) in report.findings.iter().enumerate() {
            let _ = writeln!(
                md,
                "### {}. `[{}]` `[{}]` {} — {}\n",
                i + 1,
                f.severity.as_str(),
                f.confidence.as_str(),
                md_code_span(&f.rule_id),
                md_escape_text(&flatten_newlines(&f.title))
            );
            let _ = writeln!(md, "- **Category:** {}", f.category.label());
            let _ = write!(md, "- **Location:** {}", md_code_span(&f.location));
            if let Some(l) = f.line {
                let _ = write!(md, " (line {})", l);
            }
            if let Some(off) = f.byte_offset {
                let _ = write!(md, " (offset `0x{:x}`)", off);
            }
            if let Some(ref t) = f.tensor_name {
                let _ = write!(md, " (tensor {})", md_code_span(t));
            }
            md.push('\n');
            let _ = writeln!(md, "- **Description:** {}", md_escape_text(&f.description));
            let _ = writeln!(md, "- **Evidence:** {}", md_code_span(&f.evidence));
            let _ = writeln!(
                md,
                "- **Remediation:** {}\n",
                md_escape_text(&f.remediation)
            );
        }
    }

    if !report.files.is_empty() {
        md.push_str("## Scanned Artifacts\n\n");
        md.push_str("| Path | Format | Size | SHA-256 | Notes |\n|---|---|---:|---|---|\n");
        for fr in &report.files {
            let sha = fr
                .sha256
                .as_deref()
                .map(|s| {
                    let prefix: String = s.chars().take(16).collect();
                    if s.chars().count() > 16 {
                        md_table_code_span(&format!("{}…", prefix))
                    } else {
                        md_table_code_span(&prefix)
                    }
                })
                .unwrap_or_else(|| "—".to_string());
            let note = fr
                .note
                .as_deref()
                .map(md_escape_table_cell)
                .unwrap_or_else(|| "—".to_string());
            let _ = writeln!(
                md,
                "| {} | {} | {} | {} | {} |",
                md_table_code_span(&fr.path),
                md_table_code_span(&fr.format),
                human_bytes(fr.size_bytes),
                sha,
                note
            );
        }
        md.push('\n');
    }

    let _ = writeln!(
        md,
        "---\n*Generated by [Quokka]({}) — deterministic findings indicate verified exploits/payloads; statistical findings highlight weight-space anomalies for human verification.*",
        PROJECT_URL
    );
    md
}

/// Flattens line breaks into single spaces so headings, list items, and table rows stay intact.
fn flatten_newlines(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\r' => {
                if chars.peek() != Some(&'\n') {
                    out.push(' ');
                }
            }
            '\n' => out.push(' '),
            _ => out.push(ch),
        }
    }
    out
}

/// Escapes untrusted prose text to prevent raw HTML tag injection in Markdown renderers.
fn md_escape_text(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Escapes untrusted text for safe placement inside a GitHub-Flavored Markdown table cell.
fn md_escape_table_cell(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '|' => out.push_str("\\|"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '\r' => {
                if chars.peek() != Some(&'\n') {
                    out.push(' ');
                }
            }
            '\n' => out.push(' '),
            _ => out.push(ch),
        }
    }
    out
}

/// Wraps `input` in a CommonMark-compliant inline code span using a fence strictly longer than
/// any consecutive run of backticks in `input`, preserving backtick characters verbatim.
fn md_code_span(input: &str) -> String {
    let clean = flatten_newlines(input);
    if clean.is_empty() {
        return "` `".to_string();
    }

    let mut max_run = 0usize;
    let mut current_run = 0usize;
    for ch in clean.chars() {
        if ch == '`' {
            current_run += 1;
            if current_run > max_run {
                max_run = current_run;
            }
        } else {
            current_run = 0;
        }
    }

    let fence = "`".repeat(max_run + 1);
    let needs_pad = clean.starts_with('`')
        || clean.ends_with('`')
        || (clean.starts_with(' ') && clean.ends_with(' ') && clean.chars().any(|c| c != ' '));
    if needs_pad {
        format!("{} {} {}", fence, clean, fence)
    } else {
        format!("{}{}{}", fence, clean, fence)
    }
}

/// Wraps `input` in a CommonMark code span safe for GFM table cells (escaping `|` as `\|`).
fn md_table_code_span(input: &str) -> String {
    let escaped = input.replace('|', "\\|");
    md_code_span(&escaped)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io_util::{encode_suspected_triggers, SUSPECTED_TRIGGERS_META_KEY};
    use crate::types::{Confidence, FileRecord, Finding, ScanMode, Severity, ThreatCategory};

    #[test]
    fn code_span_and_table_cell_escaping_handle_edge_cases() {
        assert_eq!(md_code_span("plain"), "`plain`");
        assert_eq!(md_code_span("a`b"), "``a`b``");
        assert_eq!(md_code_span("`trigger`"), "`` `trigger` ``");
        assert_eq!(md_code_span("a``b"), "```a``b```");
        assert_eq!(
            md_escape_table_cell("a|b\r\n<script>"),
            "a\\|b &lt;script&gt;"
        );
        assert_eq!(md_escape_text("<img src=x>"), "&lt;img src=x&gt;");
    }

    #[test]
    fn markdown_handles_utf8_sha_and_trigger_overflow_and_html_injection() {
        let triggers: Vec<String> = (0..23).map(|i| format!("`trig_{}`", i)).collect();
        let finding = Finding::new(
            "QK-TEST-001",
            "<script>alert(1)</script>",
            Severity::High,
            Confidence::Heuristic,
            ThreatCategory::PromptInjection,
            "dir/a|b.json",
            "Found <img src=x>",
            "```triple```",
            "Remove <b>tag</b>",
        )
        .with_meta(
            SUSPECTED_TRIGGERS_META_KEY,
            encode_suspected_triggers(&triggers),
        );
        let file = FileRecord {
            path: "a|b.safetensors".to_string(),
            format: "safetensors".to_string(),
            size_bytes: 1024,
            sha256: Some("🦀".repeat(20)),
            scanned: true,
            note: Some("line1\nline2|<b>x</b>".to_string()),
        };
        let report = ScanReport::build(
            "target|name",
            ScanMode::StaticFast,
            100,
            vec![file],
            1,
            vec![finding],
            vec!["note <script>".to_string()],
        );

        let md = render_markdown(&report);
        assert!(md.contains("&lt;script&gt;alert(1)&lt;/script&gt;"));
        assert!(md.contains("```` ```triple``` ````"));
        assert!(md.contains("*(+3 more)*"));
        assert!(md.contains("line1 line2\\|&lt;b&gt;x&lt;/b&gt;"));
        assert!(md.contains(PROJECT_URL));
    }
}
