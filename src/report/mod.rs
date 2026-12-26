//! Report rendering and output dispatch across all supported Quokka formats.
//!
//! Quokka emits scan, diff, and dynamic probe results in six formats via [`OutputFormat`]:
//! - [`terminal`]: Human-readable ANSI-colored CLI report with terminal escape sanitization.
//! - JSON: Raw serialized [`ScanReport`] suitable for machine pipelines and `quokka probe --from-scan`.
//! - [`sarif`]: SARIF v2.1.0 with GitHub Code Scanning `security-severity` and deterministic fingerprints.
//! - [`cyclonedx`]: CycloneDX v1.5 AI-BOM / ML-BOM with `bom-ref` provenance and vulnerability links.
//! - [`html`]: Zero-dependency, CSP-hardened self-contained HTML report with severity filters.
//! - [`markdown`]: GitHub-Flavored Markdown audit summary with safe CommonMark escaping.

pub mod cyclonedx;
pub mod html;
pub mod markdown;
pub mod sarif;
pub mod terminal;

use crate::types::ScanReport;
use anyhow::Result;
use clap::ValueEnum;
use std::io::Write as _;
use std::path::Path;

/// Supported report output formats accepted by `--format`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum OutputFormat {
    /// Human-readable terminal report (colored on TTY, plain text when written to a file).
    Terminal,
    /// Pretty-printed JSON serialization of [`ScanReport`].
    Json,
    /// SARIF v2.1.0 report compatible with GitHub Code Scanning and CI security gates.
    Sarif,
    /// CycloneDX v1.5 AI-BOM / ML-BOM JSON document.
    Cyclonedx,
    /// Zero-dependency, self-contained HTML report with interactive severity filters.
    Html,
    /// GitHub-Flavored Markdown audit report.
    Md,
}

/// RAII guard that suppresses ANSI color codes while rendering a terminal report to a file
/// and restores default TTY/environment color detection on drop (including unwinds).
struct NoColorGuard;

impl NoColorGuard {
    fn disable() -> Self {
        colored::control::set_override(false);
        Self
    }
}

impl Drop for NoColorGuard {
    fn drop(&mut self) {
        colored::control::unset_override();
    }
}

/// Renders a finalized [`ScanReport`] into the requested [`OutputFormat`].
pub fn render_report(report: &ScanReport, format: OutputFormat) -> String {
    match format {
        OutputFormat::Terminal => terminal::render_terminal(report),
        OutputFormat::Json => {
            serde_json::to_string_pretty(report).unwrap_or_else(|_| "{}".to_string())
        }
        OutputFormat::Sarif => sarif::render_sarif(report),
        OutputFormat::Cyclonedx => cyclonedx::render_cyclonedx(report),
        OutputFormat::Html => html::render_html(report),
        OutputFormat::Md => markdown::render_markdown(report),
    }
}

/// Renders and writes a [`ScanReport`] either to `output_path` or to standard output.
///
/// When writing [`OutputFormat::Terminal`] to a file, ANSI color escape codes are temporarily
/// disabled so plain text files remain clean of raw `\x1b[...m` sequences. When writing to
/// `stdout`, [`std::io::ErrorKind::BrokenPipe`] (for example when piping into `head`) is
/// handled gracefully without panicking.
///
/// # Errors
/// Returns an error if creating parent directories, writing the output file, or writing to
/// `stdout` (for errors other than `BrokenPipe`) fails.
pub fn emit_report(
    report: &ScanReport,
    format: OutputFormat,
    output_path: Option<&Path>,
) -> Result<()> {
    let rendered = if output_path.is_some() && format == OutputFormat::Terminal {
        let _guard = NoColorGuard::disable();
        render_report(report, format)
    } else {
        render_report(report, format)
    };

    if let Some(path) = output_path {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(path, &rendered)?;
        if format != OutputFormat::Terminal {
            // Also print concise terminal summary to stderr so interactive users see results right away.
            let _ = writeln!(
                std::io::stderr(),
                "Quokka report written to {} (Verdict: {}, Risk Score: {}/100, Findings: {})",
                path.display(),
                report.verdict.as_str(),
                report.risk_score,
                report.findings.len()
            );
        }
    } else {
        let stdout = std::io::stdout();
        let mut handle = stdout.lock();
        if let Err(err) = writeln!(handle, "{}", rendered) {
            if err.kind() != std::io::ErrorKind::BrokenPipe {
                return Err(err.into());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Confidence, Finding, ScanMode, Severity, ThreatCategory};
    use tempfile::tempdir;

    #[test]
    fn emit_terminal_to_file_strips_ansi_color_codes() {
        let dir = tempdir().unwrap();
        let out_path = dir.path().join("nested").join("report.txt");
        let finding = Finding::new(
            "QK-PKL-001",
            "Dangerous Callable",
            Severity::Critical,
            Confidence::Deterministic,
            ThreatCategory::ArbitraryCodeExecution,
            "evil.pkl",
            "Invokes os.system",
            "os.system('id')",
            "Convert to Safetensors",
        );
        let report = ScanReport::build(
            "demo",
            ScanMode::StaticFast,
            12,
            vec![],
            0,
            vec![finding],
            vec![],
        );

        emit_report(&report, OutputFormat::Terminal, Some(&out_path)).unwrap();
        let disk = std::fs::read_to_string(&out_path).unwrap();
        assert!(disk.contains("QK-PKL-001"));
        assert!(
            !disk.contains('\x1b'),
            "terminal report written to file must not contain ANSI escape sequences"
        );
    }
}
