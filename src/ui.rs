//! Interactive `ratatui` Terminal UI explorer (`quokka ui`).
//!
//! Renders a four-tab dashboard over any [`ScanReport`]:
//! 1. **Overview**: verdict gauge, scan mode, timing, severity/confidence breakdown (including
//!    `INFO` findings), suspected trigger keywords, and execution notes.
//! 2. **Findings**: severity-, confidence-, and live-search-filterable master/detail view showing
//!    rule metadata, location, optional source line, byte offset, tensor name, description,
//!    evidence, remediation, scrollable detail pane, and an inline `.quokka.toml` waiver snippet.
//! 3. **Artifacts**: split list + detail inventory of inspected model files showing full path,
//!    format, size, SHA-256 hash, scanned flag, and notes.
//! 4. **Rules**: split list + detail catalog of built-in Quokka detection rules with MITRE CWEs.
//!
//! Terminal raw mode and the alternate screen are managed by an RAII `TerminalGuard` so the
//! user's terminal state is always restored on normal exit, early errors, or panics.

use crate::io_util::human_bytes;
use crate::rules::{rule_cwes, RULES};
use crate::types::{Confidence, Finding, ScanReport, Severity, Verdict};
use anyhow::Result;
use chrono::Days;
use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Gauge, List, ListItem, ListState, Paragraph, Tabs, Wrap};
use ratatui::{Frame, Terminal};
use std::fmt::Write as _;
use std::io;
use std::time::Duration;

/// Active top-level tab in the interactive Quokka Terminal UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiTab {
    /// Risk score gauge, coverage stats, severity counts, and scan notes.
    Overview,
    /// Filterable security and forensics findings list with full detail pane.
    Findings,
    /// Split list and detail view of scanned model artifacts, formats, sizes, and hashes.
    Artifacts,
    /// Split list and detail view of the built-in Quokka security and forensics rule catalog.
    Rules,
}

impl UiTab {
    fn index(self) -> usize {
        match self {
            UiTab::Overview => 0,
            UiTab::Findings => 1,
            UiTab::Artifacts => 2,
            UiTab::Rules => 3,
        }
    }
    fn next(self) -> Self {
        match self {
            UiTab::Overview => UiTab::Findings,
            UiTab::Findings => UiTab::Artifacts,
            UiTab::Artifacts => UiTab::Rules,
            UiTab::Rules => UiTab::Overview,
        }
    }
    fn prev(self) -> Self {
        match self {
            UiTab::Overview => UiTab::Rules,
            UiTab::Findings => UiTab::Overview,
            UiTab::Artifacts => UiTab::Findings,
            UiTab::Rules => UiTab::Artifacts,
        }
    }
}

/// Interactive state container for the Quokka TUI dashboard.
pub struct TuiApp<'a> {
    /// Borrowed scan report being explored.
    pub report: &'a ScanReport,
    /// Currently selected top-level tab.
    pub tab: UiTab,
    /// Optional severity filter applied on the [`UiTab::Findings`] tab (`None` shows all).
    pub sev_filter: Option<Severity>,
    /// Optional confidence filter applied on the [`UiTab::Findings`] tab (`None` shows all).
    pub conf_filter: Option<Confidence>,
    /// Case-insensitive live search query matched across rule ID, title, location, tensor, and evidence.
    pub search_query: String,
    /// Whether the TUI is currently capturing typed characters into [`Self::search_query`].
    pub search_mode: bool,
    /// Vertical scroll offset applied to the active detail pane.
    pub detail_scroll: u16,
    /// Whether an inline `.quokka.toml` `[[waivers]]` snippet is shown in the Findings detail pane.
    pub show_waiver: bool,
    /// Selected index within the currently filtered findings list.
    pub selected_finding: usize,
    /// Selected index within [`ScanReport::files`] on the [`UiTab::Artifacts`] tab.
    pub selected_artifact: usize,
    /// Selected index within [`RULES`] on the [`UiTab::Rules`] tab.
    pub selected_rule: usize,
}

impl<'a> TuiApp<'a> {
    /// Initializes a new [`TuiApp`] starting on [`UiTab::Findings`] when findings exist or
    /// [`UiTab::Overview`] when the report is clean.
    pub fn new(report: &'a ScanReport) -> Self {
        Self {
            report,
            tab: if report.findings.is_empty() {
                UiTab::Overview
            } else {
                UiTab::Findings
            },
            sev_filter: None,
            conf_filter: None,
            search_query: String::new(),
            search_mode: false,
            detail_scroll: 0,
            show_waiver: false,
            selected_finding: 0,
            selected_artifact: 0,
            selected_rule: 0,
        }
    }

    /// Returns the indices into `report.findings` matching [`Self::sev_filter`],
    /// [`Self::conf_filter`], and case-insensitive [`Self::search_query`] across `rule_id`,
    /// `title`, `location`, `tensor_name`, and `evidence`.
    pub fn filtered_findings(&self) -> Vec<usize> {
        let query = self.search_query.trim().to_lowercase();
        self.report
            .findings
            .iter()
            .enumerate()
            .filter(|(_, f)| {
                if let Some(s) = self.sev_filter {
                    if f.severity != s {
                        return false;
                    }
                }
                if let Some(c) = self.conf_filter {
                    if f.confidence != c {
                        return false;
                    }
                }
                if !query.is_empty() {
                    let matched = f.rule_id.to_lowercase().contains(&query)
                        || f.title.to_lowercase().contains(&query)
                        || f.location.to_lowercase().contains(&query)
                        || f.tensor_name
                            .as_deref()
                            .is_some_and(|t| t.to_lowercase().contains(&query))
                        || f.evidence.to_lowercase().contains(&query);
                    if !matched {
                        return false;
                    }
                }
                true
            })
            .map(|(i, _)| i)
            .collect()
    }

    /// Advances the active list selection downward (wrapping around the list length) and resets
    /// [`Self::detail_scroll`] to `0`.
    pub fn move_down(&mut self) {
        match self.tab {
            UiTab::Findings => {
                let n = self.filtered_findings().len();
                if n > 0 {
                    self.selected_finding = (self.selected_finding + 1) % n;
                    self.detail_scroll = 0;
                }
            }
            UiTab::Artifacts => {
                let n = self.report.files.len();
                if n > 0 {
                    self.selected_artifact = (self.selected_artifact + 1) % n;
                    self.detail_scroll = 0;
                }
            }
            UiTab::Rules => {
                let n = RULES.len();
                if n > 0 {
                    self.selected_rule = (self.selected_rule + 1) % n;
                    self.detail_scroll = 0;
                }
            }
            UiTab::Overview => {}
        }
    }

    /// Moves the active list selection upward (wrapping around the list length) and resets
    /// [`Self::detail_scroll`] to `0`.
    pub fn move_up(&mut self) {
        match self.tab {
            UiTab::Findings => {
                let n = self.filtered_findings().len();
                if n > 0 {
                    self.selected_finding = (self.selected_finding + n - 1) % n;
                    self.detail_scroll = 0;
                }
            }
            UiTab::Artifacts => {
                let n = self.report.files.len();
                if n > 0 {
                    self.selected_artifact = (self.selected_artifact + n - 1) % n;
                    self.detail_scroll = 0;
                }
            }
            UiTab::Rules => {
                let n = RULES.len();
                if n > 0 {
                    self.selected_rule = (self.selected_rule + n - 1) % n;
                    self.detail_scroll = 0;
                }
            }
            UiTab::Overview => {}
        }
    }

    /// Toggles [`Self::conf_filter`] to `target` (clearing it when already active) and resets
    /// the finding selection and detail scroll offset.
    pub fn toggle_conf_filter(&mut self, target: Confidence) {
        if self.conf_filter == Some(target) {
            self.conf_filter = None;
        } else {
            self.conf_filter = Some(target);
        }
        self.selected_finding = 0;
        self.detail_scroll = 0;
    }

    /// Processes a single terminal key press, mutating dashboard state and returning `true` when
    /// the user requested to exit the TUI (`q`, `Esc` outside search mode, or `Ctrl+C`).
    pub fn handle_key(&mut self, code: KeyCode, modifiers: KeyModifiers) -> bool {
        // Handle Ctrl+C explicitly before plain `'c'` or search input so users can always exit cleanly.
        if code == KeyCode::Char('c') && modifiers.contains(KeyModifiers::CONTROL) {
            return true;
        }

        if self.search_mode {
            match code {
                KeyCode::Esc | KeyCode::Enter => {
                    self.search_mode = false;
                }
                KeyCode::Backspace => {
                    self.search_query.pop();
                    self.selected_finding = 0;
                    self.detail_scroll = 0;
                }
                KeyCode::Char(ch)
                    if !modifiers.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) =>
                {
                    self.search_query.push(ch);
                    self.selected_finding = 0;
                    self.detail_scroll = 0;
                }
                _ => {}
            }
            return false;
        }

        match code {
            KeyCode::Char('q') | KeyCode::Esc => return true,
            KeyCode::Tab | KeyCode::Right | KeyCode::Char('l') => {
                self.tab = self.tab.next();
                self.detail_scroll = 0;
            }
            KeyCode::BackTab | KeyCode::Left => {
                self.tab = self.tab.prev();
                self.detail_scroll = 0;
            }
            KeyCode::Down | KeyCode::Char('j') => self.move_down(),
            KeyCode::Up | KeyCode::Char('k') => self.move_up(),
            KeyCode::Char('J') => {
                self.detail_scroll = self.detail_scroll.saturating_add(1);
            }
            KeyCode::Char('K') => {
                self.detail_scroll = self.detail_scroll.saturating_sub(1);
            }
            KeyCode::PageDown => {
                self.detail_scroll = self.detail_scroll.saturating_add(5);
            }
            KeyCode::PageUp => {
                self.detail_scroll = self.detail_scroll.saturating_sub(5);
            }
            KeyCode::Char('1') => {
                self.tab = UiTab::Overview;
                self.detail_scroll = 0;
            }
            KeyCode::Char('2') => {
                self.tab = UiTab::Findings;
                self.detail_scroll = 0;
            }
            KeyCode::Char('3') => {
                self.tab = UiTab::Artifacts;
                self.detail_scroll = 0;
            }
            KeyCode::Char('4') => {
                self.tab = UiTab::Rules;
                self.detail_scroll = 0;
            }
            KeyCode::Char('/') => {
                self.tab = UiTab::Findings;
                self.search_mode = true;
                self.detail_scroll = 0;
            }
            KeyCode::Char('x') => {
                self.search_query.clear();
                self.selected_finding = 0;
                self.detail_scroll = 0;
            }
            KeyCode::Char('a') => {
                self.sev_filter = None;
                self.conf_filter = None;
                self.selected_finding = 0;
                self.detail_scroll = 0;
            }
            KeyCode::Char('c') => {
                self.sev_filter = Some(Severity::Critical);
                self.selected_finding = 0;
                self.detail_scroll = 0;
            }
            KeyCode::Char('e') => {
                self.sev_filter = Some(Severity::High);
                self.selected_finding = 0;
                self.detail_scroll = 0;
            }
            KeyCode::Char('m') => {
                self.sev_filter = Some(Severity::Medium);
                self.selected_finding = 0;
                self.detail_scroll = 0;
            }
            KeyCode::Char('d') => self.toggle_conf_filter(Confidence::Deterministic),
            KeyCode::Char('h') => self.toggle_conf_filter(Confidence::Heuristic),
            KeyCode::Char('s') => self.toggle_conf_filter(Confidence::Statistical),
            KeyCode::Char('w') if self.tab == UiTab::Findings => {
                self.show_waiver = !self.show_waiver;
            }
            _ => {}
        }
        false
    }
}

/// RAII terminal session guard that enables raw mode and the alternate screen on entry and
/// unconditionally restores the terminal on [`Drop`] (even on early error or panic unwind).
struct TerminalGuard {
    terminal: Terminal<CrosstermBackend<io::Stdout>>,
}

impl TerminalGuard {
    fn enter() -> Result<Self> {
        enable_raw_mode()?;
        let mut stdout = io::stdout();
        if let Err(err) = execute!(stdout, EnterAlternateScreen) {
            let _ = disable_raw_mode();
            return Err(err.into());
        }
        let backend = CrosstermBackend::new(stdout);
        match Terminal::new(backend) {
            Ok(terminal) => Ok(Self { terminal }),
            Err(err) => {
                let mut out = io::stdout();
                let _ = execute!(out, LeaveAlternateScreen);
                let _ = disable_raw_mode();
                Err(err.into())
            }
        }
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(self.terminal.backend_mut(), LeaveAlternateScreen);
        let _ = self.terminal.show_cursor();
    }
}

/// Launches the interactive Quokka Terminal UI (`quokka ui`).
///
/// # Errors
/// Returns an error if terminal initialization, event polling, or frame drawing fails.
/// Terminal state is restored automatically via an internal RAII terminal guard.
pub fn launch_tui(report: &ScanReport) -> Result<()> {
    let mut guard = TerminalGuard::enter()?;
    let mut app = TuiApp::new(report);
    run_event_loop(&mut guard.terminal, &mut app)
}

fn run_event_loop(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    app: &mut TuiApp<'_>,
) -> Result<()> {
    loop {
        terminal.draw(|f| draw_ui(f, app))?;
        if event::poll(Duration::from_millis(120))? {
            if let Event::Key(key) = event::read()? {
                if key.kind != KeyEventKind::Press {
                    continue;
                }
                if app.handle_key(key.code, key.modifiers) {
                    break;
                }
            }
        }
    }
    Ok(())
}

/// Pure frame renderer usable both interactively and headlessly with
/// `ratatui::backend::TestBackend` in integration tests.
pub fn draw_ui(f: &mut Frame<'_>, app: &TuiApp<'_>) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(10),
            Constraint::Length(2),
        ])
        .split(f.area());

    let titles = vec![
        Line::from(" [1] Overview "),
        Line::from(format!(" [2] Findings ({}) ", app.report.findings.len())),
        Line::from(format!(" [3] Artifacts ({}) ", app.report.files.len())),
        Line::from(format!(" [4] Rules ({}) ", RULES.len())),
    ];
    let tabs = Tabs::new(titles)
        .select(app.tab.index())
        .block(Block::default().borders(Borders::ALL).title(format!(
            " QUOKKA v{} — {} [{}] ",
            app.report.version,
            app.report.target,
            app.report.verdict.as_str()
        )))
        .highlight_style(
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        );
    f.render_widget(tabs, chunks[0]);

    match app.tab {
        UiTab::Overview => draw_overview(f, chunks[1], app),
        UiTab::Findings => draw_findings(f, chunks[1], app),
        UiTab::Artifacts => draw_artifacts(f, chunks[1], app),
        UiTab::Rules => draw_rules(f, chunks[1], app),
    }

    let help_text = if app.search_mode {
        " SEARCH MODE: Type to filter findings | [Backspace] Delete | [Enter/Esc] Done | [Ctrl-C] Quit "
    } else {
        " [1-4/Tab] Tabs | [j/k/↑/↓] Select | [J/K/PgDn/PgUp] Scroll | [/] Search [x] Clear | [a/c/e/m] Sev | [d/h/s] Conf | [w] Waiver | [q/Esc] Quit "
    };
    let help = Paragraph::new(help_text)
        .style(if app.search_mode {
            Style::default().fg(Color::Yellow)
        } else {
            Style::default().fg(Color::DarkGray)
        })
        .wrap(Wrap { trim: false });
    f.render_widget(help, chunks[2]);
}

fn draw_overview(f: &mut Frame<'_>, area: Rect, app: &TuiApp<'_>) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Min(6)])
        .split(area);

    let gauge_color = match app.report.verdict {
        Verdict::Safe => Color::Green,
        Verdict::LowRisk => Color::Blue,
        Verdict::Suspicious => Color::Yellow,
        Verdict::Malicious => Color::Red,
    };
    let gauge = Gauge::default()
        .block(Block::default().borders(Borders::ALL).title(" Risk Score "))
        .gauge_style(
            Style::default()
                .fg(gauge_color)
                .add_modifier(Modifier::BOLD),
        )
        .percent(app.report.risk_score.min(100) as u16)
        .label(format!(
            "{} — {}/100",
            app.report.verdict.as_str(),
            app.report.risk_score
        ));
    f.render_widget(gauge, rows[0]);

    let mut lines = vec![
        Line::from(vec![
            Span::styled("Mode:      ", Style::default().fg(Color::DarkGray)),
            Span::styled(app.report.mode.label(), Style::default().fg(Color::Cyan)),
        ]),
        Line::from(vec![
            Span::styled("Coverage:  ", Style::default().fg(Color::DarkGray)),
            Span::raw(format!(
                "{} file(s), {} tensor(s)/probe(s) in {:.2}s",
                app.report.files.len(),
                app.report.tensors_analyzed,
                app.report.duration_ms as f64 / 1000.0
            )),
        ]),
        Line::from(vec![
            Span::styled("Severity:  ", Style::default().fg(Color::DarkGray)),
            Span::styled(
                format!("CRIT {}  ", app.report.summary.critical),
                Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("HIGH {}  ", app.report.summary.high),
                Style::default().fg(Color::LightRed),
            ),
            Span::styled(
                format!("MED {}  ", app.report.summary.medium),
                Style::default().fg(Color::Yellow),
            ),
            Span::styled(
                format!("LOW {}  ", app.report.summary.low),
                Style::default().fg(Color::Blue),
            ),
            Span::styled(
                format!("INFO {}", app.report.summary.info),
                Style::default().fg(Color::Gray),
            ),
        ]),
        Line::from(vec![
            Span::styled("Evidence:  ", Style::default().fg(Color::DarkGray)),
            Span::raw(format!(
                "{} deterministic | {} heuristic | {} statistical",
                app.report.summary.deterministic,
                app.report.summary.heuristic,
                app.report.summary.statistical
            )),
        ]),
    ];

    if !app.report.suspected_triggers.is_empty() {
        lines.push(Line::from(""));
        lines.push(Line::from(vec![
            Span::styled(
                "Suspected Trigger Keywords: ",
                Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw(app.report.suspected_triggers.join(", ")),
        ]));
    }
    if !app.report.notes.is_empty() {
        lines.push(Line::from(""));
        for n in &app.report.notes {
            lines.push(Line::from(format!("• {}", n)));
        }
    }

    let summary = Paragraph::new(lines)
        .block(
            Block::default()
                .borders(Borders::ALL)
                .title(" Audit Summary "),
        )
        .scroll((app.detail_scroll, 0))
        .wrap(Wrap { trim: true });
    f.render_widget(summary, rows[1]);
}

fn draw_findings(f: &mut Frame<'_>, area: Rect, app: &TuiApp<'_>) {
    let body_area = if app.search_mode || !app.search_query.is_empty() {
        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(3), Constraint::Min(6)])
            .split(area);

        let search_title = if app.search_mode {
            " Search (typing — Enter/Esc to finish) "
        } else {
            " Search (active — / edit, x clear) "
        };
        let search_border = if app.search_mode {
            Style::default().fg(Color::Yellow)
        } else {
            Style::default().fg(Color::Cyan)
        };
        let cursor = if app.search_mode { "_" } else { "" };
        let search_widget = Paragraph::new(format!("/{}{}", app.search_query, cursor)).block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(search_border)
                .title(search_title),
        );
        f.render_widget(search_widget, rows[0]);
        rows[1]
    } else {
        area
    };

    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(45), Constraint::Percentage(55)])
        .split(body_area);

    let indices = app.filtered_findings();
    let items: Vec<ListItem<'_>> = indices
        .iter()
        .map(|&idx| {
            let finding = &app.report.findings[idx];
            let color = sev_color(finding.severity);
            ListItem::new(Line::from(vec![
                Span::styled(
                    format!("[{}] ", finding.severity.as_str()),
                    Style::default().fg(color).add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!("{} ", finding.rule_id),
                    Style::default().fg(Color::Magenta),
                ),
                Span::raw(&finding.title),
            ]))
        })
        .collect();

    let mut state = ListState::default();
    if !indices.is_empty() {
        state.select(Some(
            app.selected_finding.min(indices.len().saturating_sub(1)),
        ));
    }
    let sev_label = app.sev_filter.map(|s| s.as_str()).unwrap_or("ALL");
    let conf_label = app.conf_filter.map(|c| c.as_str()).unwrap_or("ALL");
    let list = List::new(items)
        .block(Block::default().borders(Borders::ALL).title(format!(
            " Findings ({}) [Sev: {} | Conf: {}] ",
            indices.len(),
            sev_label,
            conf_label
        )))
        .highlight_style(
            Style::default()
                .bg(Color::DarkGray)
                .add_modifier(Modifier::BOLD),
        );
    f.render_stateful_widget(list, cols[0], &mut state);

    let detail_text = if let Some(&idx) =
        indices.get(app.selected_finding.min(indices.len().saturating_sub(1)))
    {
        let finding = &app.report.findings[idx];
        let mut lines = vec![
            Line::from(Span::styled(
                &finding.title,
                Style::default()
                    .fg(sev_color(finding.severity))
                    .add_modifier(Modifier::BOLD),
            )),
            Line::from(""),
            Line::from(format!(
                "Rule: {} | Severity: {} | Confidence: {}",
                finding.rule_id,
                finding.severity.as_str(),
                finding.confidence.as_str()
            )),
            Line::from(format!("Category: {}", finding.category.label())),
            Line::from(format!("Location: {}", finding.location)),
        ];
        if let Some(line_no) = finding.line {
            lines.push(Line::from(format!("Line:     {}", line_no)));
        }
        if let Some(offset) = finding.byte_offset {
            lines.push(Line::from(format!("Offset:   0x{:x}", offset)));
        }
        if let Some(ref tensor) = finding.tensor_name {
            lines.push(Line::from(vec![
                Span::raw("Tensor:   "),
                Span::styled(tensor.as_str(), Style::default().fg(Color::Cyan)),
            ]));
        }
        lines.extend([
            Line::from(""),
            Line::from(Span::styled(
                "Description:",
                Style::default().add_modifier(Modifier::BOLD),
            )),
            Line::from(finding.description.as_str()),
            Line::from(""),
            Line::from(Span::styled(
                "Evidence:",
                Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::BOLD),
            )),
            Line::from(finding.evidence.as_str()),
            Line::from(""),
            Line::from(Span::styled(
                "Remediation:",
                Style::default()
                    .fg(Color::Green)
                    .add_modifier(Modifier::BOLD),
            )),
            Line::from(finding.remediation.as_str()),
        ]);

        if app.show_waiver {
            let expires = app
                .report
                .timestamp
                .date_naive()
                .checked_add_days(Days::new(90))
                .unwrap_or_else(|| app.report.timestamp.date_naive())
                .format("%Y-%m-%d")
                .to_string();
            let snippet = format_waiver_snippet(finding, &expires);
            lines.push(Line::from(""));
            lines.push(Line::from(Span::styled(
                "Policy Waiver Snippet (.quokka.toml):",
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            )));
            for line in snippet.lines() {
                lines.push(Line::from(Span::styled(
                    line.to_string(),
                    Style::default().fg(Color::LightCyan),
                )));
            }
        }
        lines
    } else {
        vec![Line::from("No findings match the current filter.")]
    };

    let detail_title = if app.detail_scroll > 0 {
        format!(" Finding Details [scroll +{}] ", app.detail_scroll)
    } else {
        " Finding Details ".to_string()
    };
    let detail = Paragraph::new(detail_text)
        .block(Block::default().borders(Borders::ALL).title(detail_title))
        .scroll((app.detail_scroll, 0))
        .wrap(Wrap { trim: true });
    f.render_widget(detail, cols[1]);
}

fn draw_artifacts(f: &mut Frame<'_>, area: Rect, app: &TuiApp<'_>) {
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(45), Constraint::Percentage(55)])
        .split(area);

    let items: Vec<ListItem<'_>> = app
        .report
        .files
        .iter()
        .map(|fr| {
            ListItem::new(Line::from(vec![
                Span::styled(
                    format!("[{}] ", fr.format),
                    Style::default().fg(Color::Cyan),
                ),
                Span::raw(format!("{} ({})", fr.path, human_bytes(fr.size_bytes))),
            ]))
        })
        .collect();
    let mut state = ListState::default();
    if !app.report.files.is_empty() {
        state.select(Some(
            app.selected_artifact
                .min(app.report.files.len().saturating_sub(1)),
        ));
    }
    let list = List::new(items)
        .block(
            Block::default()
                .borders(Borders::ALL)
                .title(format!(" Scanned Artifacts ({}) ", app.report.files.len())),
        )
        .highlight_style(
            Style::default()
                .bg(Color::DarkGray)
                .add_modifier(Modifier::BOLD),
        );
    f.render_stateful_widget(list, cols[0], &mut state);

    let detail_lines = if let Some(fr) = app.report.files.get(
        app.selected_artifact
            .min(app.report.files.len().saturating_sub(1)),
    ) {
        vec![
            Line::from(Span::styled(
                fr.path.as_str(),
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            )),
            Line::from(""),
            Line::from(vec![
                Span::styled("Path:    ", Style::default().add_modifier(Modifier::BOLD)),
                Span::raw(fr.path.as_str()),
            ]),
            Line::from(vec![
                Span::styled("Format:  ", Style::default().add_modifier(Modifier::BOLD)),
                Span::raw(fr.format.as_str()),
            ]),
            Line::from(vec![
                Span::styled("Size:    ", Style::default().add_modifier(Modifier::BOLD)),
                Span::raw(format!(
                    "{} ({} bytes)",
                    human_bytes(fr.size_bytes),
                    fr.size_bytes
                )),
            ]),
            Line::from(vec![
                Span::styled("Scanned: ", Style::default().add_modifier(Modifier::BOLD)),
                Span::styled(
                    if fr.scanned { "yes" } else { "no" },
                    Style::default().fg(if fr.scanned {
                        Color::Green
                    } else {
                        Color::Yellow
                    }),
                ),
            ]),
            Line::from(vec![
                Span::styled("SHA-256: ", Style::default().add_modifier(Modifier::BOLD)),
                Span::raw(fr.sha256.as_deref().unwrap_or("— (not computed)")),
            ]),
            Line::from(vec![
                Span::styled("Note:    ", Style::default().add_modifier(Modifier::BOLD)),
                Span::raw(fr.note.as_deref().unwrap_or("—")),
            ]),
        ]
    } else {
        vec![Line::from("No scanned artifacts recorded.")]
    };

    let detail_title = if app.detail_scroll > 0 {
        format!(" Artifact Details [scroll +{}] ", app.detail_scroll)
    } else {
        " Artifact Details ".to_string()
    };
    let detail = Paragraph::new(detail_lines)
        .block(Block::default().borders(Borders::ALL).title(detail_title))
        .scroll((app.detail_scroll, 0))
        .wrap(Wrap { trim: true });
    f.render_widget(detail, cols[1]);
}

fn draw_rules(f: &mut Frame<'_>, area: Rect, app: &TuiApp<'_>) {
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(48), Constraint::Percentage(52)])
        .split(area);

    let items: Vec<ListItem<'_>> = RULES
        .iter()
        .map(|r| {
            ListItem::new(Line::from(vec![
                Span::styled(
                    format!("{:<14} ", r.id),
                    Style::default()
                        .fg(Color::Magenta)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!("{:<10} ", r.default_severity.as_str()),
                    Style::default().fg(sev_color(r.default_severity)),
                ),
                Span::raw(r.name),
            ]))
        })
        .collect();
    let mut state = ListState::default();
    if !RULES.is_empty() {
        state.select(Some(app.selected_rule.min(RULES.len().saturating_sub(1))));
    }
    let list = List::new(items)
        .block(
            Block::default()
                .borders(Borders::ALL)
                .title(format!(" Quokka Built-In Rule Catalog ({}) ", RULES.len())),
        )
        .highlight_style(
            Style::default()
                .bg(Color::DarkGray)
                .add_modifier(Modifier::BOLD),
        );
    f.render_stateful_widget(list, cols[0], &mut state);

    let detail_lines =
        if let Some(rule) = RULES.get(app.selected_rule.min(RULES.len().saturating_sub(1))) {
            let cwes_str = rule_cwes(rule.id)
                .iter()
                .map(|c| format!("CWE-{}", c))
                .collect::<Vec<_>>()
                .join(", ");
            vec![
                Line::from(Span::styled(
                    rule.name,
                    Style::default()
                        .fg(sev_color(rule.default_severity))
                        .add_modifier(Modifier::BOLD),
                )),
                Line::from(""),
                Line::from(vec![
                    Span::styled(
                        "Rule ID:     ",
                        Style::default().add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(rule.id, Style::default().fg(Color::Magenta)),
                ]),
                Line::from(vec![
                    Span::styled(
                        "Severity:    ",
                        Style::default().add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        rule.default_severity.as_str(),
                        Style::default().fg(sev_color(rule.default_severity)),
                    ),
                ]),
                Line::from(vec![
                    Span::styled(
                        "Confidence:  ",
                        Style::default().add_modifier(Modifier::BOLD),
                    ),
                    Span::raw(rule.confidence.as_str()),
                ]),
                Line::from(vec![
                    Span::styled(
                        "Category:    ",
                        Style::default().add_modifier(Modifier::BOLD),
                    ),
                    Span::raw(rule.category.label()),
                ]),
                Line::from(vec![
                    Span::styled(
                        "MITRE CWEs:  ",
                        Style::default().add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(cwes_str, Style::default().fg(Color::Yellow)),
                ]),
                Line::from(""),
                Line::from(Span::styled(
                    "Description:",
                    Style::default().add_modifier(Modifier::BOLD),
                )),
                Line::from(rule.short_description),
            ]
        } else {
            vec![Line::from("No built-in rules available.")]
        };

    let detail_title = if app.detail_scroll > 0 {
        format!(" Rule Details [scroll +{}] ", app.detail_scroll)
    } else {
        " Rule Details ".to_string()
    };
    let detail = Paragraph::new(detail_lines)
        .block(Block::default().borders(Borders::ALL).title(detail_title))
        .scroll((app.detail_scroll, 0))
        .wrap(Wrap { trim: true });
    f.render_widget(detail, cols[1]);
}

/// Formats a ready-to-paste `.quokka.toml` `[[waivers]]` snippet for a finding.
fn format_waiver_snippet(finding: &Finding, expires: &str) -> String {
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

fn sev_color(s: Severity) -> Color {
    match s {
        Severity::Critical => Color::Red,
        Severity::High => Color::LightRed,
        Severity::Medium => Color::Yellow,
        Severity::Low => Color::Blue,
        Severity::Info => Color::Gray,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Confidence, FileRecord, Finding, ScanMode, ThreatCategory};
    use ratatui::backend::TestBackend;

    fn render_to_string(terminal: &mut Terminal<TestBackend>, app: &TuiApp<'_>) -> String {
        terminal.draw(|f| draw_ui(f, app)).unwrap();
        terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect()
    }

    #[test]
    fn tui_renders_info_count_and_finding_line_and_tensor_details() {
        let finding = Finding::new(
            "QK-WGT-001",
            "Layer Outlier",
            Severity::Info,
            Confidence::Statistical,
            ThreatCategory::WeightAnomaly,
            "model.safetensors",
            "desc",
            "ev",
            "rem",
        )
        .with_line(42)
        .with_tensor("model.layers.3.mlp.down_proj.weight");
        let report = ScanReport::build(
            "demo".to_string(),
            ScanMode::StaticDeep,
            10,
            vec![],
            1,
            vec![finding],
            vec![],
        );

        let backend = TestBackend::new(110, 30);
        let mut terminal = Terminal::new(backend).unwrap();
        let mut app = TuiApp::new(&report);

        // Overview tab displays INFO count.
        app.tab = UiTab::Overview;
        let overview_text = render_to_string(&mut terminal, &app);
        assert!(overview_text.contains("INFO 1"));

        // Findings tab displays line number and tensor name.
        app.tab = UiTab::Findings;
        let findings_text = render_to_string(&mut terminal, &app);
        assert!(findings_text.contains("Line:     42"));
        assert!(findings_text.contains("model.layers.3.mlp.down_proj.weight"));
    }

    #[test]
    fn tui_search_confidence_filter_scroll_waiver_and_split_artifact_rule_panes() {
        let f_det = Finding::new(
            "QK-PKL-001",
            "Pickle RCE",
            Severity::Critical,
            Confidence::Deterministic,
            ThreatCategory::ArbitraryCodeExecution,
            "weights/model.pt::data.pkl",
            "Pickle calls os.system",
            "os.system('whoami')",
            "Convert to Safetensors",
        );
        let f_heur = Finding::new(
            "QK-TOK-001",
            "Trigger Keyword",
            Severity::High,
            Confidence::Heuristic,
            ThreatCategory::BackdoorIndicator,
            "tokenizer.json",
            "Suspicious added token",
            "OBSIDIAN_WAKE",
            "Inspect tokenizer",
        );
        let f_stat = Finding::new(
            "QK-WGT-001",
            "Weight Outlier",
            Severity::Medium,
            Confidence::Statistical,
            ThreatCategory::WeightAnomaly,
            "model.safetensors",
            "Layer 7 kurtosis spike",
            "z=9.4",
            "Diff against base",
        )
        .with_tensor("model.layers.7.mlp.gate_proj.weight");

        let sha = "e".repeat(64);
        let files = vec![FileRecord {
            path: "weights/model.pt".to_string(),
            format: "pytorch_zip".to_string(),
            size_bytes: 2048,
            sha256: Some(sha.clone()),
            scanned: true,
            note: Some("zip archive inspected".to_string()),
        }];

        let report = ScanReport::build(
            "audit-target",
            ScanMode::StaticDeep,
            85,
            files,
            12,
            vec![f_det, f_heur, f_stat],
            vec![],
        );

        let backend = TestBackend::new(140, 34);
        let mut terminal = Terminal::new(backend).unwrap();
        let mut app = TuiApp::new(&report);
        assert_eq!(app.tab, UiTab::Findings);
        assert_eq!(app.filtered_findings().len(), 3);

        // 1. Confidence filter keys (`d`, `h`, `s`, and `a` to clear both filters)
        assert!(!app.handle_key(KeyCode::Char('d'), KeyModifiers::NONE));
        assert_eq!(app.conf_filter, Some(Confidence::Deterministic));
        assert_eq!(app.filtered_findings().len(), 1);
        assert_eq!(
            report.findings[app.filtered_findings()[0]].rule_id,
            "QK-PKL-001"
        );

        assert!(!app.handle_key(KeyCode::Char('h'), KeyModifiers::NONE));
        assert_eq!(app.conf_filter, Some(Confidence::Heuristic));
        assert_eq!(app.filtered_findings().len(), 1);
        assert_eq!(
            report.findings[app.filtered_findings()[0]].rule_id,
            "QK-TOK-001"
        );

        assert!(!app.handle_key(KeyCode::Char('s'), KeyModifiers::NONE));
        assert_eq!(app.conf_filter, Some(Confidence::Statistical));
        assert_eq!(app.filtered_findings().len(), 1);
        assert_eq!(
            report.findings[app.filtered_findings()[0]].rule_id,
            "QK-WGT-001"
        );

        // Pressing `a` clears both sev_filter and conf_filter
        app.sev_filter = Some(Severity::Critical);
        assert!(!app.handle_key(KeyCode::Char('a'), KeyModifiers::NONE));
        assert_eq!(app.sev_filter, None);
        assert_eq!(app.conf_filter, None);
        assert_eq!(app.filtered_findings().len(), 3);

        // 2. Live search mode (`/` -> type -> Backspace -> Enter -> render -> `x` clear)
        assert!(!app.handle_key(KeyCode::Char('/'), KeyModifiers::NONE));
        assert!(app.search_mode);
        for ch in "obsidian_wakex".chars() {
            assert!(!app.handle_key(KeyCode::Char(ch), KeyModifiers::NONE));
        }
        assert!(!app.handle_key(KeyCode::Backspace, KeyModifiers::NONE));
        assert_eq!(app.search_query, "obsidian_wake");
        // Matches case-insensitively on evidence ("OBSIDIAN_WAKE")
        assert_eq!(app.filtered_findings().len(), 1);
        assert_eq!(
            report.findings[app.filtered_findings()[0]].rule_id,
            "QK-TOK-001"
        );

        // Esc exits search mode without quitting the TUI
        assert!(!app.handle_key(KeyCode::Esc, KeyModifiers::NONE));
        assert!(!app.search_mode);
        let search_screen = render_to_string(&mut terminal, &app);
        assert!(search_screen.contains("/obsidian_wake"));
        assert!(search_screen.contains("QK-TOK-001"));

        // Match on tensor name as well
        app.search_query = "layers.7.mlp".to_string();
        assert_eq!(app.filtered_findings().len(), 1);
        assert_eq!(
            report.findings[app.filtered_findings()[0]].rule_id,
            "QK-WGT-001"
        );

        // Enter also exits search mode cleanly
        assert!(!app.handle_key(KeyCode::Char('/'), KeyModifiers::NONE));
        assert!(app.search_mode);
        assert!(!app.handle_key(KeyCode::Enter, KeyModifiers::NONE));
        assert!(!app.search_mode);

        // `x` clears search when not typing
        assert!(!app.handle_key(KeyCode::Char('x'), KeyModifiers::NONE));
        assert!(app.search_query.is_empty());
        assert_eq!(app.filtered_findings().len(), 3);

        // 3. Detail scroll (`J`, `PageDown`, `K`, `PageUp`) and reset on selection/tab change
        assert!(!app.handle_key(KeyCode::Char('J'), KeyModifiers::SHIFT));
        assert_eq!(app.detail_scroll, 1);
        let scrolled_screen = render_to_string(&mut terminal, &app);
        assert!(scrolled_screen.contains("[scroll +1]"));
        assert!(!app.handle_key(KeyCode::PageDown, KeyModifiers::NONE));
        assert_eq!(app.detail_scroll, 6);
        assert!(!app.handle_key(KeyCode::Char('K'), KeyModifiers::SHIFT));
        assert_eq!(app.detail_scroll, 5);
        assert!(!app.handle_key(KeyCode::PageUp, KeyModifiers::NONE));
        assert_eq!(app.detail_scroll, 0);

        app.detail_scroll = 4;
        app.move_down();
        assert_eq!(app.detail_scroll, 0);

        // 4. `w` toggles inline `.quokka.toml` waiver snippet in Findings detail pane
        app.selected_finding = 0; // QK-PKL-001 (weights/model.pt::data.pkl)
        assert!(!app.handle_key(KeyCode::Char('w'), KeyModifiers::NONE));
        assert!(app.show_waiver);
        let waiver_screen = render_to_string(&mut terminal, &app);
        assert!(waiver_screen.contains("[[waivers]]"));
        assert!(waiver_screen.contains("rule_id = \"QK-PKL-001\""));
        assert!(waiver_screen.contains("path_glob = \"weights/model.pt\""));

        // 5. Artifacts split list + detail pane renders path, format, size, sha256, scanned, note
        app.detail_scroll = 3;
        assert!(!app.handle_key(KeyCode::Char('3'), KeyModifiers::NONE));
        assert_eq!(app.tab, UiTab::Artifacts);
        assert_eq!(app.detail_scroll, 0);
        let artifacts_screen = render_to_string(&mut terminal, &app);
        assert!(artifacts_screen.contains("Artifact Details"));
        assert!(artifacts_screen.contains("weights/model.pt"));
        assert!(artifacts_screen.contains("pytorch_zip"));
        assert!(artifacts_screen.contains("2048 bytes"));
        assert!(artifacts_screen.contains("yes"));
        assert!(artifacts_screen.contains(&sha[..32]));
        assert!(artifacts_screen.contains("zip archive inspected"));

        // 6. Rules split list + detail pane renders id, name, severity, confidence, category, CWEs, short_description
        assert!(!app.handle_key(KeyCode::Char('4'), KeyModifiers::NONE));
        assert_eq!(app.tab, UiTab::Rules);
        let rules_screen = render_to_string(&mut terminal, &app);
        assert!(rules_screen.contains("Rule Details"));
        assert!(rules_screen.contains("QK-PKL-001"));
        assert!(rules_screen.contains("DETERMINISTIC"));
        assert!(rules_screen.contains("Arbitrary Code Execution"));
        assert!(rules_screen.contains("CWE-502, CWE-94"));
        assert!(rules_screen.contains("Pickle bytecode invokes"));
    }
}
