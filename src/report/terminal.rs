//! Human-readable ANSI terminal report renderer.
//!
//! Formats a [`ScanReport`] with verdict badges, severity and confidence breakdowns,
//! suspected backdoor trigger highlights, detailed findings, and scanned artifact listings.
//! Every untrusted string originating from model files or remote APIs is passed through
//! [`sanitize_terminal_inline`] or [`sanitize_terminal_multiline`] before rendering to
//! prevent CWE-150 ANSI/OSC terminal escape injection.

pub use crate::io_util::human_bytes;
use crate::io_util::{sanitize_terminal_inline, sanitize_terminal_multiline};
use crate::types::{
    Confidence, ScanReport, Severity, Verdict, VERDICT_LOW_RISK_SCORE, VERDICT_MALICIOUS_SCORE,
    VERDICT_SUSPICIOUS_SCORE,
};
use colored::*;
use std::fmt::Write as _;

const DIVIDER_WIDTH: usize = 78;
const MAX_TERMINAL_TRIGGERS: usize = 12;
const MAX_TERMINAL_ARTIFACTS: usize = 30;

/// Renders a human-readable terminal security report for `report`.
///
/// All untrusted fields are stripped of ANSI/OSC escape sequences and dangerous control
/// characters prior to colorized formatting so malicious model metadata cannot hijack
/// the operator's terminal emulator.
pub fn render_terminal(report: &ScanReport) -> String {
    let mut out = String::with_capacity(2048);
    let divider = "━".repeat(DIVIDER_WIDTH);

    let safe_version = sanitize_terminal_inline(&report.version);
    let safe_target = sanitize_terminal_inline(&report.target);

    let _ = writeln!(
        out,
        "\n{} {}",
        "QUOKKA".bold().bright_cyan(),
        format!(
            "v{} — Open-Weight AI Model Security & Backdoor Scanner",
            safe_version
        )
        .dimmed()
    );
    let _ = writeln!(out, "{}", divider.dimmed());

    let verdict_badge = match report.verdict {
        Verdict::Safe => format!(" {} ", report.verdict.as_str())
            .black()
            .on_bright_green()
            .bold(),
        Verdict::LowRisk => format!(" {} ", report.verdict.as_str())
            .black()
            .on_bright_blue()
            .bold(),
        Verdict::Suspicious => format!(" {} ", report.verdict.as_str())
            .black()
            .on_yellow()
            .bold(),
        Verdict::Malicious => format!(" {} ", report.verdict.as_str())
            .white()
            .on_red()
            .bold(),
    };

    let _ = writeln!(
        out,
        "  Verdict:   {}   Risk Score: {}/100",
        verdict_badge,
        color_score(report.risk_score)
    );
    let _ = writeln!(out, "  Target:    {}", safe_target.bold());
    let _ = writeln!(out, "  Mode:      {}", report.mode.label().cyan());
    let _ = writeln!(
        out,
        "  Coverage:  {} file(s) scanned, {} tensor(s)/probe(s) analyzed in {:.2}s",
        report.files.len(),
        report.tensors_analyzed,
        (report.duration_ms as f64) / 1000.0
    );
    let _ = writeln!(
        out,
        "  Severity:  {} {}  {} {}  {} {}  {} {}  {} {}",
        "CRIT".red().bold(),
        report.summary.critical,
        "HIGH".bright_red().bold(),
        report.summary.high,
        "MED".yellow().bold(),
        report.summary.medium,
        "LOW".blue().bold(),
        report.summary.low,
        "INFO".dimmed(),
        report.summary.info
    );
    let _ = writeln!(
        out,
        "  Evidence:  {} deterministic  |  {} heuristic  |  {} statistical",
        report.summary.deterministic.to_string().bold(),
        report.summary.heuristic,
        report.summary.statistical
    );
    let _ = writeln!(out, "{}", divider.dimmed());

    for note in &report.notes {
        let _ = writeln!(
            out,
            "  {} {}",
            "i".cyan().bold(),
            sanitize_terminal_inline(note)
        );
    }

    if !report.suspected_triggers.is_empty() {
        let total = report.suspected_triggers.len();
        let preview: Vec<String> = report
            .suspected_triggers
            .iter()
            .take(MAX_TERMINAL_TRIGGERS)
            .map(|t| format!("{:?}", sanitize_terminal_inline(t)))
            .collect();
        let overflow = if total > MAX_TERMINAL_TRIGGERS {
            format!(" (+{} more)", total - MAX_TERMINAL_TRIGGERS)
        } else {
            String::new()
        };
        let _ = writeln!(
            out,
            "  {} Suspected trigger keywords ({}): {}{}",
            "!".bright_yellow().bold(),
            total,
            preview.join(", ").bright_yellow(),
            overflow.dimmed()
        );
        let _ = writeln!(
            out,
            "    {}",
            "Tip: verify these triggers dynamically with `quokka probe <ENDPOINT> --model <NAME> --from-scan <report.json>`."
                .dimmed()
        );
    }
    if !report.notes.is_empty() || !report.suspected_triggers.is_empty() {
        out.push('\n');
    }

    if report.findings.is_empty() {
        let _ = writeln!(
            out,
            "\n  {} No malicious exploits, hidden payloads, or backdoor indicators detected.",
            "✓".bright_green().bold()
        );
    } else {
        let _ = writeln!(
            out,
            "\n{} ({})\n",
            "FINDINGS".bold().underline(),
            report.findings.len()
        );

        for (idx, f) in report.findings.iter().enumerate() {
            let sev_tag = match f.severity {
                Severity::Critical => "[CRITICAL]".white().on_red().bold(),
                Severity::High => "[HIGH]".bright_red().bold(),
                Severity::Medium => "[MEDIUM]".yellow().bold(),
                Severity::Low => "[LOW]".blue().bold(),
                Severity::Info => "[INFO]".dimmed(),
            };
            let conf_tag = match f.confidence {
                Confidence::Deterministic => "DETERMINISTIC".bright_white().bold(),
                Confidence::Heuristic => "HEURISTIC".yellow(),
                Confidence::Statistical => "STATISTICAL".cyan(),
            };

            let safe_rule = sanitize_terminal_inline(&f.rule_id);
            let safe_title = sanitize_terminal_inline(&f.title);
            let _ = writeln!(
                out,
                "  {}. {} {} [{}] {}",
                idx + 1,
                sev_tag,
                safe_rule.bright_magenta().bold(),
                conf_tag,
                safe_title.bold()
            );

            let mut loc_line = sanitize_terminal_inline(&f.location);
            if let Some(line) = f.line {
                let _ = write!(loc_line, ":{}", line);
            }
            if let Some(off) = f.byte_offset {
                let _ = write!(loc_line, " (offset 0x{:x})", off);
            }
            if let Some(ref t) = f.tensor_name {
                let _ = write!(loc_line, " [tensor: {}]", sanitize_terminal_inline(t));
            }

            let safe_desc = sanitize_terminal_multiline(&f.description);
            let safe_evidence = sanitize_terminal_multiline(&f.evidence);
            let safe_remediation = sanitize_terminal_multiline(&f.remediation);

            let _ = writeln!(out, "     {} {}", "Location:".dimmed(), loc_line);
            let _ = writeln!(out, "     {} {}", "Category:".dimmed(), f.category.label());
            let _ = writeln!(out, "     {} {}", "Detail:  ".dimmed(), safe_desc);
            let _ = writeln!(
                out,
                "     {} {}",
                "Evidence:".dimmed(),
                safe_evidence.bright_yellow()
            );
            let _ = writeln!(
                out,
                "     {} {}\n",
                "Fix:     ".dimmed(),
                safe_remediation.green()
            );
        }
    }

    if !report.files.is_empty() {
        let _ = writeln!(out, "{}", "SCANNED ARTIFACTS".bold().underline());
        for fr in report.files.iter().take(MAX_TERMINAL_ARTIFACTS) {
            let safe_path = sanitize_terminal_inline(&fr.path);
            let padded_fmt = format!("{:<14}", sanitize_terminal_inline(&fr.format));
            let sz = human_bytes(fr.size_bytes);
            let extra = fr
                .note
                .as_deref()
                .map(|n| format!(" — {}", sanitize_terminal_inline(n)))
                .unwrap_or_default();
            let _ = writeln!(
                out,
                "  • {:<38} {} {:>10}{}",
                safe_path,
                padded_fmt.dimmed(),
                sz,
                extra.dimmed()
            );
        }
        if report.files.len() > MAX_TERMINAL_ARTIFACTS {
            let _ = writeln!(
                out,
                "  ... and {} more artifact(s)",
                report.files.len() - MAX_TERMINAL_ARTIFACTS
            );
        }
    }

    let _ = writeln!(
        out,
        "\n{}",
        "Note: DETERMINISTIC findings prove concrete exploits/payloads. STATISTICAL findings highlight weight-space anomalies for deeper review (no static tool can mathematically prove absence of all arbitrary neural sleeper triggers without behavioral testing)."
            .dimmed()
    );

    out
}

fn color_score(score: u32) -> ColoredString {
    let s = score.to_string();
    if score >= VERDICT_MALICIOUS_SCORE {
        s.red().bold()
    } else if score >= VERDICT_SUSPICIOUS_SCORE {
        s.yellow().bold()
    } else if score >= VERDICT_LOW_RISK_SCORE {
        s.blue().bold()
    } else {
        s.bright_green().bold()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io_util::{encode_suspected_triggers, SUSPECTED_TRIGGERS_META_KEY};
    use crate::types::{FileRecord, Finding, ScanMode, ThreatCategory};

    #[test]
    fn terminal_sanitizes_untrusted_ansi_and_shows_trigger_overflow() {
        let triggers: Vec<String> = (0..15)
            .map(|i| format!("trig_{}\x1b]52;c;ZWFzdGVy\x07", i))
            .collect();
        let finding = Finding::new(
            "QK-TEST-001",
            "Bad\x1b[31mTitle\x1b[0m",
            Severity::High,
            Confidence::Heuristic,
            ThreatCategory::BackdoorIndicator,
            "dir/\x1b[2Jevil.safetensors",
            "Desc\x1b]0;pwn\x07line",
            "Evid\x1b[32mgreen\x1b[0m",
            "Fix\x1b[1mnow\x1b[0m",
        )
        .with_tensor("blk.0.\x1b[31mweight")
        .with_meta(
            SUSPECTED_TRIGGERS_META_KEY,
            encode_suspected_triggers(&triggers),
        );

        let file_rec = FileRecord {
            path: "a/\x1b[31mb.safetensors".to_string(),
            format: "safetensors".to_string(),
            size_bytes: 2048,
            sha256: None,
            scanned: true,
            note: Some("note\x1b]52;c;abc\x07ok".to_string()),
        };

        let report = ScanReport::build(
            "target/\x1b]0;hijack\x07model",
            ScanMode::StaticDeep,
            50,
            vec![file_rec],
            4,
            vec![finding],
            vec!["scan\x1b[31mnote".to_string()],
        );

        let rendered = render_terminal(&report);
        assert!(!rendered.contains("]52;c;"));
        assert!(!rendered.contains("]0;hijack"));
        assert!(!rendered.contains("]0;pwn"));
        assert!(!rendered.contains("[2J"));
        assert!(rendered.contains("(+3 more)"));
        assert!(rendered.contains("2.0 KiB"));
    }
}
