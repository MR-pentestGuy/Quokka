//! Self-contained, zero-dependency HTML security audit report renderer.
//!
//! Produces a single standalone HTML5 document with dark and light themes, a print/PDF
//! stylesheet, interactive client-side severity/confidence/search filters, one-click
//! `.quokka.toml` waiver snippet generation, a restrictive Content Security Policy
//! (`default-src 'none'`), and single-pass HTML entity escaping for every untrusted value.

use crate::io_util::{human_bytes, PROJECT_URL};
use crate::types::{Finding, ScanReport, Severity, Verdict};
use chrono::Days;
use std::fmt::Write as _;

const MAX_HTML_TRIGGERS: usize = 20;

const HTML_STYLES: &str = r#"
  :root {
    --bg:#0b1020; --panel:#121932; --border:#253055; --text:#e6ecf8; --muted:#95a3c4;
    --code-bg:#0d1429; --code-border:#222e54; --code-fg:#ffd479; --link:#a5d8ff;
    --note-bg:#141e3b; --th-bg:#172142; --btn-active-bg:#283a70; --btn-active-border:#5b82f6;
    --conf-bg:#1f2a4c; --conf-fg:#b8c7ea; --conf-border:#354575;
    --rule-fg:#d896ff; --rem-fg:#8ef0b5;
    --crit:#ff4d5a; --high:#ff8a3d; --med:#f5c542; --low:#4da3ff; --safe:#2ed47a;
  }
  body.light {
    --bg:#f6f8fc; --panel:#ffffff; --border:#d4dce9; --text:#162038; --muted:#52607a;
    --code-bg:#f0f3f9; --code-border:#d4dce9; --code-fg:#7a4500; --link:#1d4ed8;
    --note-bg:#eef4ff; --th-bg:#edf1f8; --btn-active-bg:#dbe8ff; --btn-active-border:#2563eb;
    --conf-bg:#eef2f9; --conf-fg:#334155; --conf-border:#cbd5e1;
    --rule-fg:#6d28d9; --rem-fg:#0f766e;
    --crit:#dc2626; --high:#d97706; --med:#b45309; --low:#2563eb; --safe:#15803d;
  }
  * { box-sizing:border-box; }
  body { margin:0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background:var(--bg); color:var(--text); line-height:1.5; }
  .wrap { max-width:1120px; margin:0 auto; padding:28px 20px 60px; }
  header { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:16px; border-bottom:1px solid var(--border); padding-bottom:18px; }
  .header-actions { display:flex; align-items:center; gap:10px; flex-wrap:wrap; }
  .theme-toggle { background:var(--panel); color:var(--text); border:1px solid var(--border); padding:8px 13px; border-radius:8px; cursor:pointer; font-size:0.84rem; font-weight:600; }
  .theme-toggle:hover { border-color:var(--btn-active-border); }
  h1 { margin:0; font-size:1.6rem; letter-spacing:0.02em; }
  .sub { color:var(--muted); font-size:0.9rem; }
  .verdict { padding:8px 18px; border-radius:999px; font-weight:800; font-size:1rem; letter-spacing:0.04em; }
  .v-safe { background:rgba(46,212,122,.16); color:var(--safe); border:1px solid var(--safe); }
  .v-low { background:rgba(77,163,255,.16); color:var(--low); border:1px solid var(--low); }
  .v-warn { background:rgba(245,197,66,.16); color:var(--med); border:1px solid var(--med); }
  .v-crit { background:rgba(255,77,90,.2); color:var(--crit); border:1px solid var(--crit); }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(140px,1fr)); gap:12px; margin:20px 0; }
  .stat { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:14px 16px; }
  .stat .k { color:var(--muted); font-size:0.78rem; text-transform:uppercase; letter-spacing:0.05em; }
  .stat .v { font-size:1.45rem; font-weight:700; margin-top:4px; }
  .meta-box { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:14px 18px; margin-bottom:20px; font-size:0.9rem; }
  .meta-box code { color:var(--link); }
  .notes { background:var(--note-bg); border-left:3px solid var(--low); padding:10px 16px; border-radius:6px; margin-bottom:20px; font-size:0.9rem; }
  .notes ul { margin:6px 0 0; padding-left:18px; }
  .search-wrap { margin:14px 0 10px; }
  #searchBox { width:100%; max-width:480px; background:var(--panel); color:var(--text); border:1px solid var(--border); border-radius:8px; padding:8px 12px; font-size:0.9rem; }
  #searchBox::placeholder { color:var(--muted); }
  .filters { display:flex; gap:8px; flex-wrap:wrap; margin:10px 0; }
  .filters button { background:var(--panel); color:var(--text); border:1px solid var(--border); padding:6px 12px; border-radius:6px; cursor:pointer; font-size:0.84rem; }
  .filters button.active { background:var(--btn-active-bg); border-color:var(--btn-active-border); }
  .finding-card { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:16px 18px; margin-bottom:14px; }
  .finding-head { display:flex; flex-wrap:wrap; align-items:center; gap:8px; margin-bottom:8px; }
  .badge { font-size:0.74rem; font-weight:700; padding:2px 8px; border-radius:5px; letter-spacing:0.04em; }
  .sev-critical { background:var(--crit); color:#fff; }
  .sev-high { background:var(--high); color:#111; }
  .sev-medium { background:var(--med); color:#111; }
  .sev-low { background:var(--low); color:#111; }
  .sev-info { background:#3a4668; color:#e6ecf8; }
  .conf { background:var(--conf-bg); color:var(--conf-fg); border:1px solid var(--conf-border); }
  .rule-id { font-family:ui-monospace,monospace; color:var(--rule-fg); font-weight:700; font-size:0.88rem; }
  .finding-title { font-weight:700; font-size:1rem; }
  .waiver-btn { margin-left:auto; background:var(--code-bg); color:var(--text); border:1px solid var(--border); padding:4px 10px; border-radius:6px; cursor:pointer; font-size:0.78rem; font-weight:600; }
  .waiver-btn:hover { border-color:var(--btn-active-border); }
  .waiver-box { background:var(--code-bg); border:1px solid var(--code-border); border-radius:6px; padding:10px 12px; font-size:0.8rem; overflow-x:auto; margin:10px 0 0; color:var(--link); }
  .finding-meta { font-size:0.84rem; color:var(--muted); margin-bottom:8px; }
  .finding-desc { margin:6px 0 10px; font-size:0.92rem; }
  .evidence { background:var(--code-bg); border:1px solid var(--code-border); border-radius:6px; padding:8px 12px; font-size:0.84rem; overflow-x:auto; margin-bottom:8px; color:var(--code-fg); }
  .remediation { font-size:0.88rem; color:var(--rem-fg); }
  .empty-ok { background:rgba(46,212,122,.1); border:1px solid var(--safe); color:var(--safe); padding:18px; border-radius:10px; font-weight:600; }
  table { width:100%; border-collapse:collapse; background:var(--panel); border:1px solid var(--border); border-radius:10px; overflow:hidden; font-size:0.85rem; }
  th, td { text-align:left; padding:9px 12px; border-bottom:1px solid var(--border); word-break:break-all; }
  th { background:var(--th-bg); color:var(--muted); text-transform:uppercase; font-size:0.74rem; }
  footer { margin-top:34px; color:var(--muted); font-size:0.8rem; border-top:1px solid var(--border); padding-top:14px; }
  footer a { color:var(--link); }
  @media print {
    :root, body, body.light {
      --bg:#ffffff; --panel:#ffffff; --border:#cbd5e1; --text:#111827; --muted:#4b5563;
      --code-bg:#f8fafc; --code-border:#cbd5e1; --code-fg:#111827; --link:#111827;
      --note-bg:#f8fafc; --th-bg:#f1f5f9; --conf-bg:#f1f5f9; --conf-fg:#1f2937; --conf-border:#cbd5e1;
      --rule-fg:#111827; --rem-fg:#111827;
    }
    body { background:#ffffff !important; color:#111827 !important; }
    .wrap { max-width:none; padding:0; }
    .filters, .search-wrap, .theme-toggle, .waiver-btn, .waiver-box { display:none !important; }
    .finding-card, .stat, .meta-box, .notes, tr { break-inside:avoid; page-break-inside:avoid; }
  }
"#;

const HTML_SCRIPT: &str = r#"
var activeSev = 'ALL';
var activeConf = 'ALL';

function applyFilters() {
  var box = document.getElementById('searchBox');
  var query = box ? box.value.trim().toLowerCase() : '';
  document.querySelectorAll('.finding-card').forEach(function(c) {
    var sevOk = activeSev === 'ALL' || c.dataset.sev === activeSev;
    var confOk = activeConf === 'ALL' || c.dataset.conf === activeConf;
    var textOk = true;
    if (query) {
      var rule = c.querySelector('.rule-id');
      var title = c.querySelector('.finding-title');
      var meta = c.querySelector('.finding-meta');
      var desc = c.querySelector('.finding-desc');
      var ev = c.querySelector('.evidence');
      var hay = [
        rule ? rule.textContent : '',
        title ? title.textContent : '',
        meta ? meta.textContent : '',
        desc ? desc.textContent : '',
        ev ? ev.textContent : ''
      ].join(' ').toLowerCase();
      textOk = hay.indexOf(query) !== -1;
    }
    c.style.display = (sevOk && confOk && textOk) ? '' : 'none';
  });
}

function filterSev(sev, btn) {
  activeSev = sev;
  document.querySelectorAll('.sev-filters button').forEach(function(b) { b.classList.remove('active'); });
  if (btn) btn.classList.add('active');
  applyFilters();
}

function filterConf(conf, btn) {
  activeConf = conf;
  document.querySelectorAll('.conf-filters button').forEach(function(b) { b.classList.remove('active'); });
  if (btn) btn.classList.add('active');
  applyFilters();
}

function toggleTheme() {
  document.body.classList.toggle('light');
}

function copyWaiver(btn) {
  var card = btn.closest('.finding-card');
  if (!card) return;
  var box = card.querySelector('.waiver-box');
  if (!box) return;
  var snippet = box.textContent || '';
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(snippet).then(function() {
      var prev = btn.textContent;
      btn.textContent = 'Copied!';
      setTimeout(function() { btn.textContent = prev; }, 1600);
    }, function() {
      box.hidden = !box.hidden;
    });
  } else {
    box.hidden = !box.hidden;
  }
}
"#;

/// Renders a zero-dependency, self-contained HTML security audit report with interactive filters,
/// theme switching, print stylesheet, and one-click policy waiver generation.
pub fn render_html(report: &ScanReport) -> String {
    let verdict_class = match report.verdict {
        Verdict::Safe => "v-safe",
        Verdict::LowRisk => "v-low",
        Verdict::Suspicious => "v-warn",
        Verdict::Malicious => "v-crit",
    };

    let target_esc = esc(&report.target);
    let ver_esc = esc(&report.version);
    let ts_esc = esc(&report.timestamp.to_rfc3339());
    let mode_esc = esc(report.mode.label());
    let default_expires = report
        .timestamp
        .date_naive()
        .checked_add_days(Days::new(90))
        .unwrap_or_else(|| report.timestamp.date_naive())
        .format("%Y-%m-%d")
        .to_string();

    let mut out = String::with_capacity(12288);
    let _ = writeln!(out, "<!DOCTYPE html>");
    let _ = writeln!(out, "<html lang=\"en\">");
    let _ = writeln!(out, "<head>");
    let _ = writeln!(out, "<meta charset=\"utf-8\" />");
    let _ = writeln!(
        out,
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />"
    );
    let _ = writeln!(
        out,
        "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline';\">"
    );
    let _ = writeln!(out, "<title>Quokka Security Audit — {}</title>", target_esc);
    let _ = writeln!(out, "<style>{}</style>", HTML_STYLES);
    let _ = writeln!(out, "</head>");
    let _ = writeln!(out, "<body>");
    let _ = writeln!(out, "<div class=\"wrap\">");

    let _ = writeln!(
        out,
        "  <header>\n    <div>\n      <h1>QUOKKA Security Audit Report</h1>\n      <div class=\"sub\">Open-Weight AI Model Security &amp; Backdoor Forensics · v{ver} · {ts}</div>\n    </div>\n    <div class=\"header-actions\">\n      <button type=\"button\" class=\"theme-toggle\" id=\"themeToggle\" onclick=\"toggleTheme()\">Toggle Theme</button>\n      <div class=\"verdict {vcls}\">{verdict} · Risk {score}/100</div>\n    </div>\n  </header>",
        ver = ver_esc,
        ts = ts_esc,
        vcls = verdict_class,
        verdict = report.verdict.as_str(),
        score = report.risk_score
    );

    let low_info = report.summary.low + report.summary.info;
    let _ = writeln!(
        out,
        "\n  <div class=\"grid\">\n    <div class=\"stat\"><div class=\"k\">Critical</div><div class=\"v\" style=\"color:var(--crit)\">{crit}</div></div>\n    <div class=\"stat\"><div class=\"k\">High</div><div class=\"v\" style=\"color:var(--high)\">{high}</div></div>\n    <div class=\"stat\"><div class=\"k\">Medium</div><div class=\"v\" style=\"color:var(--med)\">{med}</div></div>\n    <div class=\"stat\"><div class=\"k\">Low / Info</div><div class=\"v\" style=\"color:var(--low)\">{low_info}</div></div>\n    <div class=\"stat\"><div class=\"k\">Deterministic</div><div class=\"v\">{det}</div></div>\n    <div class=\"stat\"><div class=\"k\">Heuristic</div><div class=\"v\">{heur}</div></div>\n    <div class=\"stat\"><div class=\"k\">Statistical</div><div class=\"v\">{stat_n}</div></div>\n  </div>",
        crit = report.summary.critical,
        high = report.summary.high,
        med = report.summary.medium,
        low_info = low_info,
        det = report.summary.deterministic,
        heur = report.summary.heuristic,
        stat_n = report.summary.statistical
    );

    let _ = writeln!(
        out,
        "\n  <div class=\"meta-box\">\n    <div><strong>Target:</strong> <code>{target}</code></div>\n    <div><strong>Mode:</strong> {mode} &nbsp;|&nbsp; <strong>Files Scanned:</strong> {files_n} &nbsp;|&nbsp; <strong>Tensors/Probes Analyzed:</strong> {tensors_n} &nbsp;|&nbsp; <strong>Duration:</strong> {dur:.2}s</div>\n  </div>",
        target = target_esc,
        mode = mode_esc,
        files_n = report.files.len(),
        tensors_n = report.tensors_analyzed,
        dur = report.duration_ms as f64 / 1000.0
    );

    if !report.suspected_triggers.is_empty() {
        let total = report.suspected_triggers.len();
        let _ = write!(
            out,
            "\n  <div class=\"notes\" style=\"border-left-color:var(--med)\"><strong>Suspected Trigger Keywords ({})</strong><div style=\"margin-top:6px\">",
            total
        );
        for t in report.suspected_triggers.iter().take(MAX_HTML_TRIGGERS) {
            let _ = write!(out, "<code>{}</code> ", esc(t));
        }
        if total > MAX_HTML_TRIGGERS {
            let _ = write!(
                out,
                "<span class=\"sub\">(+{} more)</span>",
                total - MAX_HTML_TRIGGERS
            );
        }
        out.push_str("</div></div>\n");
    }

    if !report.notes.is_empty() {
        out.push_str("\n  <div class=\"notes\"><strong>Notes</strong><ul>");
        for n in &report.notes {
            let _ = write!(out, "<li>{}</li>", esc(n));
        }
        out.push_str("</ul></div>\n");
    }

    let _ = writeln!(
        out,
        "\n  <h2>Findings ({findings_n})</h2>\n  <div class=\"search-wrap\">\n    <input id=\"searchBox\" type=\"search\" placeholder=\"Filter by rule, location, tensor, evidence...\" oninput=\"applyFilters()\" aria-label=\"Filter findings\" />\n  </div>\n  <div class=\"filters sev-filters\">\n    <button type=\"button\" class=\"active\" onclick=\"filterSev('ALL', this)\">All</button>\n    <button type=\"button\" onclick=\"filterSev('CRITICAL', this)\">Critical ({crit})</button>\n    <button type=\"button\" onclick=\"filterSev('HIGH', this)\">High ({high})</button>\n    <button type=\"button\" onclick=\"filterSev('MEDIUM', this)\">Medium ({med})</button>\n    <button type=\"button\" onclick=\"filterSev('LOW', this)\">Low ({low})</button>\n    <button type=\"button\" onclick=\"filterSev('INFO', this)\">Info ({info})</button>\n  </div>\n  <div class=\"filters conf-filters\">\n    <button type=\"button\" class=\"active\" onclick=\"filterConf('ALL', this)\">All Confidence</button>\n    <button type=\"button\" onclick=\"filterConf('DETERMINISTIC', this)\">Deterministic ({det})</button>\n    <button type=\"button\" onclick=\"filterConf('HEURISTIC', this)\">Heuristic ({heur})</button>\n    <button type=\"button\" onclick=\"filterConf('STATISTICAL', this)\">Statistical ({stat_n})</button>\n  </div>\n  <div id=\"findings\">",
        findings_n = report.findings.len(),
        crit = report.summary.critical,
        high = report.summary.high,
        med = report.summary.medium,
        low = report.summary.low,
        info = report.summary.info,
        det = report.summary.deterministic,
        heur = report.summary.heuristic,
        stat_n = report.summary.statistical
    );

    if report.findings.is_empty() {
        out.push_str(
            "    <div class=\"empty-ok\">✓ No exploits, hidden payloads, or backdoor indicators detected.</div>\n",
        );
    } else {
        for (i, f) in report.findings.iter().enumerate() {
            let sev_cls = match f.severity {
                Severity::Critical => "sev-critical",
                Severity::High => "sev-high",
                Severity::Medium => "sev-medium",
                Severity::Low => "sev-low",
                Severity::Info => "sev-info",
            };
            let mut loc_meta = esc(&f.location);
            if let Some(l) = f.line {
                let _ = write!(loc_meta, ":{}", l);
            }
            if let Some(off) = f.byte_offset {
                let _ = write!(loc_meta, " (0x{:x})", off);
            }
            if let Some(ref t) = f.tensor_name {
                let _ = write!(loc_meta, " [tensor: {}]", esc(t));
            }
            let waiver_toml = format_waiver_toml(f, &default_expires);

            let _ = writeln!(
                out,
                "<div class=\"finding-card\" data-sev=\"{sev}\" data-conf=\"{conf}\">\n  <div class=\"finding-head\">\n    <span class=\"badge {sev_cls}\">{sev}</span>\n    <span class=\"badge conf\">{conf}</span>\n    <span class=\"rule-id\">{rule}</span>\n    <span class=\"finding-title\">{num}. {title}</span>\n    <button type=\"button\" class=\"waiver-btn\" onclick=\"copyWaiver(this)\">Copy Waiver</button>\n  </div>\n  <div class=\"finding-meta\"><strong>Category:</strong> {cat} &nbsp;|&nbsp; <strong>Location:</strong> <code>{loc}</code></div>\n  <p class=\"finding-desc\">{desc}</p>\n  <div class=\"evidence\"><strong>Evidence:</strong> <code>{ev}</code></div>\n  <div class=\"remediation\"><strong>Remediation:</strong> {rem}</div>\n  <pre class=\"waiver-box\" hidden><code>{waiver}</code></pre>\n</div>",
                sev = f.severity.as_str(),
                conf = f.confidence.as_str(),
                sev_cls = sev_cls,
                rule = esc(&f.rule_id),
                num = i + 1,
                title = esc(&f.title),
                cat = esc(f.category.label()),
                loc = loc_meta,
                desc = esc(&f.description),
                ev = esc(&f.evidence),
                rem = esc(&f.remediation),
                waiver = esc(&waiver_toml),
            );
        }
    }
    out.push_str("  </div>\n");

    let _ = writeln!(
        out,
        "\n  <h2>Scanned Artifacts ({})</h2>\n  <table>\n    <thead><tr><th>Path</th><th>Format</th><th>Size</th><th>SHA-256</th><th>Notes</th></tr></thead>\n    <tbody>",
        report.files.len()
    );
    for fr in &report.files {
        let _ = writeln!(
            out,
            "      <tr><td><code>{}</code></td><td>{}</td><td>{}</td><td><code>{}</code></td><td>{}</td></tr>",
            esc(&fr.path),
            esc(&fr.format),
            human_bytes(fr.size_bytes),
            esc(fr.sha256.as_deref().unwrap_or("—")),
            esc(fr.note.as_deref().unwrap_or("—"))
        );
    }
    out.push_str("    </tbody>\n  </table>\n");

    let _ = writeln!(
        out,
        "\n  <footer>\n    Generated by <a href=\"{url}\" rel=\"noopener noreferrer\">Quokka</a> v{ver}. <strong>DETERMINISTIC</strong> findings confirm concrete exploit structures, malicious bytecode, or embedded payloads. <strong>STATISTICAL</strong> findings flag weight-space or bit-plane anomalies for deeper human/behavioral review.\n  </footer>",
        url = PROJECT_URL,
        ver = ver_esc
    );
    out.push_str("</div>\n");
    let _ = writeln!(out, "<script>{}</script>", HTML_SCRIPT);
    out.push_str("</body>\n</html>");

    out
}

/// Formats a pre-populated `.quokka.toml` `[[waivers]]` snippet for a finding.
fn format_waiver_toml(finding: &Finding, expires: &str) -> String {
    let container = finding
        .location
        .split_once("::")
        .map(|(c, _)| c)
        .unwrap_or(&finding.location);
    let norm_path = container.replace('\\', "/");
    format!(
        "[[waivers]]\nrule_id = \"{}\"\npath_glob = \"{}\"\nreason = \"Reviewed and approved by security team\"\nexpires = \"{}\"",
        toml_escape(&finding.rule_id),
        toml_escape(&norm_path),
        toml_escape(expires)
    )
}

/// Escapes special characters for a double-quoted TOML basic string.
fn toml_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{:04X}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

/// Escapes HTML special characters in a single pass.
fn esc(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io_util::{encode_suspected_triggers, SUSPECTED_TRIGGERS_META_KEY};
    use crate::types::{Confidence, Finding, ScanMode, ThreatCategory};

    #[test]
    fn html_includes_csp_info_filter_heuristic_count_and_escapes_xss() {
        let triggers: Vec<String> = (0..22)
            .map(|i| format!("t<script>{}</script>", i))
            .collect();
        let f_heur = Finding::new(
            "QK-TOK-001",
            "Trigger <script>alert(1)</script>",
            Severity::Info,
            Confidence::Heuristic,
            ThreatCategory::BackdoorIndicator,
            "tokenizer.json",
            "Found \"quoted\" & 'single'",
            "<b>ev</b>",
            "Inspect",
        )
        .with_meta(
            SUSPECTED_TRIGGERS_META_KEY,
            encode_suspected_triggers(&triggers),
        );

        let report = ScanReport::build(
            "<img src=x onerror=1>",
            ScanMode::StaticFast,
            42,
            vec![],
            0,
            vec![f_heur],
            vec![],
        );

        let html = render_html(&report);
        assert!(html.contains(
            "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline';\">"
        ));
        assert!(html.contains("<div class=\"k\">Heuristic</div><div class=\"v\">1</div>"));
        assert!(html.contains("filterSev('INFO', this)\">Info (1)</button>"));
        assert!(html.contains("(+2 more)"));
        assert!(!html.contains("<script>alert(1)</script>"));
        assert!(html.contains("&lt;script&gt;alert(1)&lt;/script&gt;"));
        assert!(html.contains("&lt;img src=x onerror=1&gt;"));
    }

    #[test]
    fn html_includes_search_confidence_filters_theme_print_and_safe_waiver_copy() {
        let f = Finding::new(
            "QK-PKL-001",
            "Pickle RCE",
            Severity::Critical,
            Confidence::Deterministic,
            ThreatCategory::ArbitraryCodeExecution,
            "dir/evil\"><script>alert(9)</script>.pt::data.pkl",
            "Dangerous opcode",
            "os.system('id')",
            "Convert to Safetensors",
        )
        .with_tensor("blk.0.weight");

        let report = ScanReport::build(
            "demo",
            ScanMode::StaticDeep,
            100,
            vec![],
            5,
            vec![f],
            vec![],
        );

        let html = render_html(&report);

        // Live search box
        assert!(html.contains("<input id=\"searchBox\" type=\"search\""));
        assert!(html.contains("Filter by rule, location, tensor, evidence..."));

        // Confidence filter pills wired to data-conf
        assert!(html.contains("filterConf('ALL', this)\">All Confidence</button>"));
        assert!(html.contains("filterConf('DETERMINISTIC', this)\">Deterministic (1)</button>"));
        assert!(html.contains("filterConf('HEURISTIC', this)\">Heuristic (0)</button>"));
        assert!(html.contains("filterConf('STATISTICAL', this)\">Statistical (0)</button>"));
        assert!(html.contains("c.dataset.conf === activeConf"));

        // Light theme CSS + header toggle button
        assert!(html.contains("body.light"));
        assert!(html.contains("onclick=\"toggleTheme()\">Toggle Theme</button>"));

        // Print-PDF stylesheet
        assert!(html.contains("@media print"));
        assert!(html.contains("break-inside:avoid"));

        // One-click waiver button + escaped TOML snippet (no raw XSS tag)
        assert!(html.contains("onclick=\"copyWaiver(this)\">Copy Waiver</button>"));
        assert!(html.contains("[[waivers]]"));
        assert!(html.contains("rule_id = &quot;QK-PKL-001&quot;"));
        assert!(html.contains(
            "path_glob = &quot;dir/evil\\&quot;&gt;&lt;script&gt;alert(9)&lt;/script&gt;.pt&quot;"
        ));
        assert!(html.contains("reason = &quot;"));
        assert!(html.contains("expires = &quot;"));
        assert!(!html.contains("<script>alert(9)</script>"));
    }
}
