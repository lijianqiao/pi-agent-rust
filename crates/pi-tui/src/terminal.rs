//! Terminal abstraction. Port of `packages/tui/src/terminal.ts`.
//!
//! [`ProcessTerminal`] drives the real terminal (raw mode via crossterm, bracketed
//! paste, Kitty keyboard protocol negotiation with modifyOtherKeys fallback) and
//! reads stdin on a background thread, delivering [`TerminalEvent`]s.
//! [`VirtualTerminal`] records writes and optionally emulates a screen, for tests.

#[cfg(windows)]
#[path = "win_console.rs"]
mod win_console;
use std::collections::VecDeque;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
#[cfg(windows)]
use win_console::{SavedConsoleModes, Strategy, WinInputReader};

use crate::keys::{set_kitty_protocol_active, Key};
use crate::stdin_buffer::StdinBuffer;
use crate::utils::{grapheme_width, graphemes, replace_control_characters};

const PROGRESS_ACTIVE: &str = "\x1b]9;4;3\x07";
const PROGRESS_CLEAR: &str = "\x1b]9;4;0\x07";
const KITTY_QUERY: &str = "\x1b[>7u\x1b[?u";
const DA_QUERY: &str = "\x1b[c";
const DEFAULT_SSH_ESCAPE_TIMEOUT_MS: u64 = 100;

/// An event produced by a terminal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TerminalEvent {
    /// One complete input sequence (key, or bracketed paste).
    Input(Key),
    /// The terminal was resized to (columns, rows).
    Resize(u16, u16),
}

/// Callback receiving terminal events (called from the input thread for [`ProcessTerminal`]).
pub type EventSink = Arc<dyn Fn(TerminalEvent) + Send + Sync>;

/// Minimal terminal interface used by [`crate::Tui`].
pub trait Terminal {
    /// Enter raw mode, enable bracketed paste and keyboard protocol negotiation, start reading input.
    fn start(&mut self) -> std::io::Result<()>;
    /// Restore the terminal state.
    fn stop(&mut self);
    /// Write output.
    fn write(&mut self, data: &str);
    /// Terminal width in columns.
    fn columns(&self) -> u16;
    /// Terminal height in rows.
    fn rows(&self) -> u16;
    /// `(columns, rows)`.
    fn size(&self) -> (u16, u16) {
        (self.columns(), self.rows())
    }
    /// Whether the Kitty keyboard protocol was negotiated.
    fn kitty_protocol_active(&self) -> bool {
        false
    }
    /// Wait up to `timeout` for the next event (`None` timeout = don't wait).
    fn poll_event(&mut self, _timeout: Option<Duration>) -> Option<TerminalEvent> {
        None
    }
    /// Drain stdin before exiting so late key releases don't leak to the shell.
    fn drain_input(&mut self, _max: Duration, _idle: Duration) {}
    /// Move the cursor up (negative) or down (positive).
    fn move_by(&mut self, lines: i32) {
        if lines > 0 {
            self.write(&format!("\x1b[{lines}B"));
        } else if lines < 0 {
            self.write(&format!("\x1b[{}A", -lines));
        }
    }
    fn hide_cursor(&mut self) {
        self.write("\x1b[?25l");
    }
    fn show_cursor(&mut self) {
        self.write("\x1b[?25h");
    }
    fn clear_line(&mut self) {
        self.write("\x1b[K");
    }
    fn clear_from_cursor(&mut self) {
        self.write("\x1b[J");
    }
    fn clear_screen(&mut self) {
        self.write("\x1b[2J\x1b[H");
    }
    fn set_title(&mut self, title: &str) {
        let t = replace_control_characters(title);
        self.write(&format!("\x1b]0;{t}\x07"));
    }
    /// OSC 9;4 indeterminate progress indicator.
    fn set_progress(&mut self, active: bool) {
        self.write(if active {
            PROGRESS_ACTIVE
        } else {
            PROGRESS_CLEAR
        });
    }
}

/// 显式配置优先，其次 SSH 100ms；其余 Windows 25ms、其他平台 10ms。
pub fn resolve_escape_timeout() -> Duration {
    if let Some(ms) = std::env::var("PI_TUI_ESC_TIMEOUT")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
    {
        if ms.is_finite() && ms > 0.0 {
            return Duration::from_micros((ms * 1000.0) as u64);
        }
    }
    if std::env::var_os("SSH_CONNECTION").is_some() || std::env::var_os("SSH_TTY").is_some() {
        return Duration::from_millis(DEFAULT_SSH_ESCAPE_TIMEOUT_MS);
    }
    crate::stdin_buffer::DEFAULT_ESCAPE_TIMEOUT
}

/// A keyboard-protocol negotiation reply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NegotiationReply {
    KittyFlags(u32),
    DeviceAttributes,
}

/// Parse `\x1b[?<flags>u` (Kitty flags) or `\x1b[?...c` (primary device attributes).
pub fn parse_keyboard_protocol_negotiation(seq: &str) -> Option<NegotiationReply> {
    let body = seq.strip_prefix("\x1b[?")?;
    if let Some(num) = body.strip_suffix('u') {
        if !num.is_empty() && num.bytes().all(|b| b.is_ascii_digit()) {
            return num.parse().ok().map(NegotiationReply::KittyFlags);
        }
        return None;
    }
    if let Some(params) = body.strip_suffix('c') {
        if params.bytes().all(|b| b.is_ascii_digit() || b == b';') {
            return Some(NegotiationReply::DeviceAttributes);
        }
    }
    None
}

fn env_size() -> (u16, u16) {
    let cols = std::env::var("COLUMNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&c: &u16| c > 0)
        .unwrap_or(80);
    let rows = std::env::var("LINES")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&r: &u16| r > 0)
        .unwrap_or(24);
    (cols, rows)
}

fn current_size() -> (u16, u16) {
    match crossterm::terminal::size() {
        Ok((c, r)) if c > 0 && r > 0 => (c, r),
        _ => env_size(),
    }
}

fn write_stdout(data: &str) {
    let mut out = std::io::stdout().lock();
    let _ = out.write_all(data.as_bytes());
    let _ = out.flush();
}

struct Shared {
    stop: AtomicBool,
    kitty_active: AtomicBool,
    modify_other_keys: AtomicBool,
    pending_da: AtomicUsize,
    draining: AtomicBool,
    last_input_ms: AtomicU64,
    epoch: Instant,
    sink: Mutex<EventSink>,
}

impl Shared {
    fn now_ms(&self) -> u64 {
        self.epoch.elapsed().as_millis() as u64
    }

    fn enable_modify_other_keys(&self) {
        if self.kitty_active.load(Ordering::SeqCst) || self.modify_other_keys.load(Ordering::SeqCst)
        {
            return;
        }
        write_stdout("\x1b[>4;2m");
        self.modify_other_keys.store(true, Ordering::SeqCst);
    }

    fn disable_modify_other_keys(&self) {
        if self.modify_other_keys.swap(false, Ordering::SeqCst) {
            write_stdout("\x1b[>4;0m");
        }
    }

    fn emit(&self, ev: TerminalEvent) {
        let sink = self.sink.lock().unwrap_or_else(|e| e.into_inner()).clone();
        sink(ev);
    }

    /// Handle one input key: negotiation replies are consumed, others forwarded.
    fn handle_key(&self, key: Key) {
        if self.draining.load(Ordering::SeqCst) {
            return;
        }
        if !key.is_paste() {
            if let Some(reply) = parse_keyboard_protocol_negotiation(key.raw()) {
                match reply {
                    NegotiationReply::KittyFlags(flags) => {
                        if flags != 0 {
                            self.disable_modify_other_keys();
                            if !self.kitty_active.swap(true, Ordering::SeqCst) {
                                set_kitty_protocol_active(true);
                            }
                        } else {
                            self.enable_modify_other_keys();
                        }
                        return;
                    }
                    NegotiationReply::DeviceAttributes => {
                        let pending = self.pending_da.load(Ordering::SeqCst);
                        if pending > 0 {
                            self.pending_da.store(pending - 1, Ordering::SeqCst);
                            if !self.kitty_active.load(Ordering::SeqCst) {
                                self.enable_modify_other_keys();
                            }
                            return;
                        }
                    }
                }
            }
        }
        self.emit(TerminalEvent::Input(key));
    }
}

/// The real terminal on stdin/stdout.
pub struct ProcessTerminal {
    shared: Arc<Shared>,
    rx: Option<Receiver<TerminalEvent>>,
    thread: Option<JoinHandle<()>>,
    started: bool,
    #[cfg(windows)]
    console: Option<(Arc<SavedConsoleModes>, WinInputReader)>,
    keyboard_protocol_pushed: bool,
    progress_active: bool,
}

impl Default for ProcessTerminal {
    fn default() -> Self {
        Self::new()
    }
}

impl ProcessTerminal {
    pub fn new() -> Self {
        let (tx, rx): (Sender<TerminalEvent>, Receiver<TerminalEvent>) = mpsc::channel();
        let tx = Mutex::new(tx);
        let sink: EventSink = Arc::new(move |ev| {
            let _ = tx.lock().unwrap_or_else(|e| e.into_inner()).send(ev);
        });
        ProcessTerminal {
            shared: Arc::new(Shared {
                stop: AtomicBool::new(false),
                kitty_active: AtomicBool::new(false),
                modify_other_keys: AtomicBool::new(false),
                pending_da: AtomicUsize::new(0),
                draining: AtomicBool::new(false),
                last_input_ms: AtomicU64::new(0),
                epoch: Instant::now(),
                sink: Mutex::new(sink),
            }),
            rx: Some(rx),
            thread: None,
            started: false,
            #[cfg(windows)]
            console: None,
            keyboard_protocol_pushed: false,
            progress_active: false,
        }
    }

    /// Deliver events to `sink` instead of the internal channel (then [`Terminal::poll_event`]
    /// returns nothing). Useful to forward events into an async runtime.
    pub fn set_event_sink(&mut self, sink: EventSink) {
        *self.shared.sink.lock().unwrap_or_else(|e| e.into_inner()) = sink;
        self.rx = None;
    }

    /// Take the internal event receiver (e.g. to move it to another thread).
    pub fn take_event_receiver(&mut self) -> Option<Receiver<TerminalEvent>> {
        self.rx.take()
    }

    /// Whether xterm modifyOtherKeys fallback is active.
    pub fn modify_other_keys_active(&self) -> bool {
        self.shared.modify_other_keys.load(Ordering::SeqCst)
    }

    fn spawn_input_thread(&mut self) -> std::io::Result<bool> {
        let shared = self.shared.clone();
        let escape_timeout = resolve_escape_timeout();
        #[cfg(windows)]
        let (console, rx) = {
            let modes = Arc::new(SavedConsoleModes::enter()?);
            let (tx, rx) = mpsc::channel();
            let reader = WinInputReader::start(modes.strategy(), tx)?;
            ((modes, reader), rx)
        };
        #[cfg(windows)]
        let maintain = {
            let modes = console.0.clone();
            let mut last_check = Instant::now();
            move || {
                if last_check.elapsed() >= Duration::from_millis(100) {
                    modes.heal_if_drifted();
                    last_check = Instant::now();
                }
            }
        };
        self.thread = Some(
            std::thread::Builder::new()
                .name("pi-tui-input".into())
                .spawn(move || {
                    input_loop(
                        shared,
                        escape_timeout,
                        #[cfg(windows)]
                        rx,
                        #[cfg(windows)]
                        maintain,
                        #[cfg(not(unix))]
                        std::thread::park_timeout,
                    )
                })?,
        );
        #[cfg(windows)]
        {
            let query = console.0.strategy() != Strategy::Legacy;
            self.console = Some(console);
            Ok(query)
        }
        #[cfg(not(windows))]
        Ok(true)
    }
}

#[cfg(unix)]
fn wait_readable(timeout: Duration) -> bool {
    let mut fds = libc::pollfd {
        fd: 0,
        events: libc::POLLIN,
        revents: 0,
    };
    let ms = timeout.as_millis().min(i32::MAX as u128) as i32;
    // SAFETY: polling a single valid pollfd struct on stdin.
    let r = unsafe { libc::poll(&mut fds, 1, ms) };
    r > 0 && (fds.revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR)) != 0
}

#[cfg(unix)]
fn read_stdin(buf: &mut [u8]) -> isize {
    // SAFETY: reading into a valid, correctly sized buffer from fd 0.
    unsafe { libc::read(0, buf.as_mut_ptr() as *mut libc::c_void, buf.len()) }
}

fn input_loop(
    shared: Arc<Shared>,
    escape_timeout: Duration,
    #[cfg(windows)] rx: Receiver<Vec<u8>>,
    #[cfg(windows)] mut maintain: impl FnMut(),
    #[cfg(not(unix))] mut park: impl FnMut(Duration),
) {
    let mut buffer = StdinBuffer::with_timeouts(
        crate::stdin_buffer::DEFAULT_SEQUENCE_TIMEOUT,
        escape_timeout,
    );
    let mut size = current_size();
    let mut pending_since: Option<Instant> = None;
    #[cfg(unix)]
    let mut buf = [0u8; 8192];
    #[cfg(not(unix))]
    let mut disconnected = false;

    #[cfg(not(any(unix, windows)))]
    let rx = {
        // Blocking reads on a helper thread; this loop polls the channel.
        let (tx, rx) = mpsc::channel::<Vec<u8>>();
        std::thread::spawn(move || {
            let mut stdin = std::io::stdin();
            let mut b = [0u8; 8192];
            loop {
                match std::io::Read::read(&mut stdin, &mut b) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        if tx.send(b[..n].to_vec()).is_err() {
                            break;
                        }
                    }
                }
            }
        });
        rx
    };

    while !shared.stop.load(Ordering::SeqCst) {
        #[cfg(windows)]
        maintain();
        let mut wait = Duration::from_millis(100);
        if let (Some(t), Some(since)) = (buffer.pending_timeout(), pending_since) {
            wait = wait.min(t.saturating_sub(since.elapsed()));
        }

        #[cfg(unix)]
        let chunk: Option<Vec<u8>> = if wait_readable(wait) {
            let n = read_stdin(&mut buf);
            if n > 0 {
                Some(buf[..n as usize].to_vec())
            } else if n == 0 {
                // EOF: stop reading but keep resize polling alive.
                std::thread::sleep(wait);
                None
            } else {
                None
            }
        } else {
            None
        };
        #[cfg(not(unix))]
        let chunk: Option<Vec<u8>> = {
            if disconnected {
                park(Duration::from_millis(100));
                None
            } else {
                match rx.recv_timeout(wait) {
                    Ok(bytes) => Some(bytes),
                    Err(mpsc::RecvTimeoutError::Timeout) => None,
                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                        disconnected = true;
                        for key in buffer.on_timeout() {
                            shared.handle_key(key);
                        }
                        pending_since = None;
                        None
                    }
                }
            }
        };

        if let Some(bytes) = chunk {
            shared
                .last_input_ms
                .store(shared.now_ms(), Ordering::SeqCst);
            for key in buffer.process_bytes(&bytes) {
                shared.handle_key(key);
            }
            if buffer.take_paste_rejected() {
                write_stdout("\x07\r\nPaste exceeds 16 MiB and was discarded.\r\n");
            }
            pending_since = buffer.pending_timeout().map(|_| Instant::now());
        } else if let (Some(t), Some(since)) = (buffer.pending_timeout(), pending_since) {
            if since.elapsed() >= t {
                for key in buffer.on_timeout() {
                    shared.handle_key(key);
                }
                pending_since = buffer.pending_timeout().map(|_| Instant::now());
            }
        }

        let new_size = current_size();
        if new_size != size {
            size = new_size;
            shared.emit(TerminalEvent::Resize(size.0, size.1));
        }
    }
}

impl Terminal for ProcessTerminal {
    fn start(&mut self) -> std::io::Result<()> {
        if self.started {
            return Ok(());
        }
        #[cfg(not(windows))]
        crossterm::terminal::enable_raw_mode()?;
        self.shared.stop.store(false, Ordering::SeqCst);
        self.shared.pending_da.store(0, Ordering::SeqCst);
        self.shared.draining.store(false, Ordering::SeqCst);
        self.keyboard_protocol_pushed = self.spawn_input_thread().inspect_err(|_| {
            self.shared.stop.store(true, Ordering::SeqCst);
            #[cfg(not(windows))]
            let _ = crossterm::terminal::disable_raw_mode();
        })?;
        self.started = true;
        write_stdout("\x1b[?2004h");
        if self.keyboard_protocol_pushed {
            self.shared.pending_da.fetch_add(1, Ordering::SeqCst);
            write_stdout(&format!("{KITTY_QUERY}{DA_QUERY}"));
        }
        Ok(())
    }

    fn stop(&mut self) {
        if !self.started {
            return;
        }
        self.shared.draining.store(true, Ordering::SeqCst);
        if self.progress_active {
            write_stdout(PROGRESS_CLEAR);
            self.progress_active = false;
        }
        write_stdout("\x1b[?2004l");
        if self.keyboard_protocol_pushed || self.shared.kitty_active.load(Ordering::SeqCst) {
            write_stdout("\x1b[<u");
            self.keyboard_protocol_pushed = false;
            self.shared.kitty_active.store(false, Ordering::SeqCst);
            set_kitty_protocol_active(false);
        }
        self.shared.disable_modify_other_keys();
        self.shared.stop.store(true, Ordering::SeqCst);
        #[cfg(windows)]
        let modes = self.console.take().map(|(modes, reader)| {
            drop(reader);
            modes
        });
        if let Some(t) = self.thread.take() {
            t.thread().unpark();
            let _ = t.join();
        }
        #[cfg(windows)]
        drop(modes);
        #[cfg(not(windows))]
        let _ = crossterm::terminal::disable_raw_mode();
        if let Some(rx) = &self.rx {
            while rx.try_recv().is_ok() {}
        }
        self.started = false;
    }

    fn write(&mut self, data: &str) {
        write_stdout(data);
    }

    fn columns(&self) -> u16 {
        current_size().0
    }

    fn rows(&self) -> u16 {
        current_size().1
    }

    fn size(&self) -> (u16, u16) {
        current_size()
    }

    fn kitty_protocol_active(&self) -> bool {
        self.shared.kitty_active.load(Ordering::SeqCst)
    }

    fn poll_event(&mut self, timeout: Option<Duration>) -> Option<TerminalEvent> {
        let rx = self.rx.as_ref()?;
        match timeout {
            None => rx.try_recv().ok(),
            Some(t) => rx.recv_timeout(t).ok(),
        }
    }

    fn drain_input(&mut self, max: Duration, idle: Duration) {
        if self.keyboard_protocol_pushed || self.shared.kitty_active.load(Ordering::SeqCst) {
            write_stdout("\x1b[<u");
            self.keyboard_protocol_pushed = false;
            self.shared.kitty_active.store(false, Ordering::SeqCst);
            set_kitty_protocol_active(false);
        }
        self.shared.disable_modify_other_keys();
        if !self.started {
            return;
        }
        self.shared.draining.store(true, Ordering::SeqCst);
        self.shared
            .last_input_ms
            .store(self.shared.now_ms(), Ordering::SeqCst);
        let end = Instant::now() + max;
        loop {
            let now = Instant::now();
            if now >= end {
                break;
            }
            let since = self
                .shared
                .now_ms()
                .saturating_sub(self.shared.last_input_ms.load(Ordering::SeqCst));
            if since >= idle.as_millis() as u64 {
                break;
            }
            std::thread::sleep(idle.min(end - now).min(Duration::from_millis(10)));
        }
        self.shared.draining.store(false, Ordering::SeqCst);
    }

    fn set_progress(&mut self, active: bool) {
        self.progress_active = active;
        write_stdout(if active {
            PROGRESS_ACTIVE
        } else {
            PROGRESS_CLEAR
        });
    }
}

impl Drop for ProcessTerminal {
    fn drop(&mut self) {
        self.stop();
    }
}

// ---------------------------------------------------------------------------
// VirtualTerminal
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
struct Cell {
    text: String,
    /// Second half of a wide character.
    continuation: bool,
}

/// Minimal VT emulation: enough of the sequences the TUI emits to reconstruct the screen.
#[derive(Debug, Clone)]
struct Screen {
    cols: usize,
    rows: usize,
    grid: Vec<Vec<Cell>>,
    scrollback: Vec<String>,
    cx: usize,
    cy: usize,
    cursor_visible: bool,
    pending_wrap: bool,
}

impl Screen {
    fn new(cols: usize, rows: usize) -> Self {
        Screen {
            cols,
            rows,
            grid: vec![vec![Cell::default(); cols]; rows],
            scrollback: Vec::new(),
            cx: 0,
            cy: 0,
            cursor_visible: true,
            pending_wrap: false,
        }
    }

    fn row_text(row: &[Cell]) -> String {
        let mut s = String::new();
        for c in row {
            if c.continuation {
                continue;
            }
            if c.text.is_empty() {
                s.push(' ');
            } else {
                s.push_str(&c.text);
            }
        }
        s.trim_end().to_string()
    }

    fn resize(&mut self, cols: usize, rows: usize) {
        for row in &mut self.grid {
            row.resize(cols, Cell::default());
        }
        while self.grid.len() > rows {
            let r = self.grid.remove(0);
            self.scrollback.push(Self::row_text(&r));
            self.cy = self.cy.saturating_sub(1);
        }
        while self.grid.len() < rows {
            self.grid.push(vec![Cell::default(); cols]);
        }
        self.cols = cols;
        self.rows = rows;
        self.cx = self.cx.min(cols.saturating_sub(1));
        self.cy = self.cy.min(rows.saturating_sub(1));
    }

    fn scroll_up(&mut self) {
        let r = self.grid.remove(0);
        self.scrollback.push(Self::row_text(&r));
        self.grid.push(vec![Cell::default(); self.cols]);
    }

    fn line_feed(&mut self) {
        if self.cy + 1 >= self.rows {
            self.scroll_up();
        } else {
            self.cy += 1;
        }
    }

    fn put(&mut self, g: &str) {
        let w = grapheme_width(g);
        if w == 0 {
            // Combining mark etc.: attach to previous cell.
            if self.cx > 0 {
                let x = self.cx - 1;
                self.grid[self.cy][x].text.push_str(g);
            }
            return;
        }
        if self.pending_wrap || self.cx + w > self.cols {
            self.cx = 0;
            self.line_feed();
            self.pending_wrap = false;
        }
        let (x, y) = (self.cx, self.cy);
        self.grid[y][x] = Cell {
            text: g.to_string(),
            continuation: false,
        };
        if w == 2 && x + 1 < self.cols {
            self.grid[y][x + 1] = Cell {
                text: String::new(),
                continuation: true,
            };
        }
        self.cx += w;
        if self.cx >= self.cols {
            self.cx = self.cols - 1;
            self.pending_wrap = true;
        }
    }

    fn erase_line_from(&mut self, x: usize) {
        let y = self.cy;
        for c in self.grid[y].iter_mut().skip(x) {
            *c = Cell::default();
        }
    }

    fn csi(&mut self, params: &str, fin: char) {
        let private = params.starts_with(['?', '>', '<', '=']);
        let nums: Vec<usize> = params
            .trim_start_matches(['?', '>', '<', '='])
            .split(';')
            .map(|p| p.split(':').next().unwrap_or("").parse().unwrap_or(0))
            .collect();
        let n = |i: usize, d: usize| -> usize {
            match nums.get(i) {
                Some(&v) if v > 0 => v,
                _ => d,
            }
        };
        if private {
            if params == "?25h"
                || (params.starts_with('?') && fin == 'h' && nums.first() == Some(&25))
            {
                self.cursor_visible = true;
            } else if params.starts_with('?') && fin == 'l' && nums.first() == Some(&25) {
                self.cursor_visible = false;
            }
            return;
        }
        match fin {
            'A' => {
                self.cy = self.cy.saturating_sub(n(0, 1));
                self.pending_wrap = false;
            }
            'B' => {
                self.cy = (self.cy + n(0, 1)).min(self.rows - 1);
                self.pending_wrap = false;
            }
            'C' => {
                self.cx = (self.cx + n(0, 1)).min(self.cols - 1);
                self.pending_wrap = false;
            }
            'D' => {
                self.cx = self.cx.saturating_sub(n(0, 1));
                self.pending_wrap = false;
            }
            'G' => {
                self.cx = (n(0, 1) - 1).min(self.cols - 1);
                self.pending_wrap = false;
            }
            'H' | 'f' => {
                self.cy = (n(0, 1) - 1).min(self.rows - 1);
                self.cx = (n(1, 1) - 1).min(self.cols - 1);
                self.pending_wrap = false;
            }
            'J' => match nums.first().copied().unwrap_or(0) {
                0 => {
                    self.erase_line_from(self.cx);
                    for y in self.cy + 1..self.rows {
                        self.grid[y] = vec![Cell::default(); self.cols];
                    }
                }
                1 => {
                    for y in 0..self.cy {
                        self.grid[y] = vec![Cell::default(); self.cols];
                    }
                }
                2 => {
                    self.grid = vec![vec![Cell::default(); self.cols]; self.rows];
                }
                3 => self.scrollback.clear(),
                _ => {}
            },
            'K' => match nums.first().copied().unwrap_or(0) {
                0 => self.erase_line_from(self.cx),
                1 => {
                    let y = self.cy;
                    for c in self.grid[y].iter_mut().take(self.cx + 1) {
                        *c = Cell::default();
                    }
                }
                _ => self.erase_line_from(0),
            },
            _ => {} // SGR and others: ignored
        }
    }

    fn feed(&mut self, data: &str) {
        let mut i = 0;
        let bytes = data.as_bytes();
        while i < data.len() {
            let b = bytes[i];
            if b == 0x1b {
                let rest = &data[i + 1..];
                match rest.chars().next() {
                    Some('[') => {
                        let body = &rest[1..];
                        let end = body
                            .char_indices()
                            .find(|(_, c)| ('\x40'..='\x7e').contains(c));
                        match end {
                            Some((j, fin)) => {
                                self.csi(&body[..j], fin);
                                i += 2 + j + 1;
                            }
                            None => break,
                        }
                    }
                    Some(']') | Some('_') | Some('P') => {
                        // String sequence until BEL or ST.
                        let body = &rest[1..];
                        let bel = body.find('\x07').map(|p| (p, 1));
                        let st = body.find("\x1b\\").map(|p| (p, 2));
                        let end = match (bel, st) {
                            (Some(a), Some(b)) => Some(if a.0 < b.0 { a } else { b }),
                            (a, b) => a.or(b),
                        };
                        match end {
                            Some((p, l)) => i += 2 + p + l,
                            None => break,
                        }
                    }
                    Some(c) => i += 1 + c.len_utf8(),
                    None => break,
                }
                continue;
            }
            match b {
                b'\r' => {
                    self.cx = 0;
                    self.pending_wrap = false;
                    i += 1;
                }
                b'\n' => {
                    self.line_feed();
                    self.pending_wrap = false;
                    i += 1;
                }
                b'\x08' => {
                    self.cx = self.cx.saturating_sub(1);
                    i += 1;
                }
                0..=0x1f | 0x7f => i += 1,
                _ => {
                    // Take a run of printable text and split it into graphemes.
                    let start = i;
                    let mut j = i;
                    while j < data.len() {
                        let c = bytes[j];
                        if c == 0x1b || c < 0x20 || c == 0x7f {
                            break;
                        }
                        j += 1;
                    }
                    while !data.is_char_boundary(j) {
                        j += 1;
                    }
                    for g in graphemes(&data[start..j]) {
                        self.put(g);
                    }
                    i = j;
                }
            }
        }
    }
}

#[derive(Debug)]
struct VirtualState {
    cols: u16,
    rows: u16,
    writes: Vec<String>,
    events: VecDeque<TerminalEvent>,
    buffer: StdinBuffer,
    screen: Screen,
    started: bool,
    kitty: bool,
    title: Option<String>,
}

/// In-memory terminal for tests: records every write, emulates a screen, and lets
/// tests inject input and resizes. Clones share state, so a test can keep a handle
/// while the [`crate::Tui`] owns another.
#[derive(Debug, Clone)]
pub struct VirtualTerminal {
    state: Arc<Mutex<VirtualState>>,
}

impl VirtualTerminal {
    pub fn new(cols: u16, rows: u16) -> Self {
        VirtualTerminal {
            state: Arc::new(Mutex::new(VirtualState {
                cols,
                rows,
                writes: Vec::new(),
                events: VecDeque::new(),
                buffer: StdinBuffer::new(),
                screen: Screen::new(cols as usize, rows as usize),
                started: false,
                kitty: false,
                title: None,
            })),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, VirtualState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Resize; queues a [`TerminalEvent::Resize`].
    pub fn resize(&self, cols: u16, rows: u16) {
        let mut s = self.lock();
        s.cols = cols;
        s.rows = rows;
        s.screen.resize(cols as usize, rows as usize);
        s.events.push_back(TerminalEvent::Resize(cols, rows));
    }

    /// Inject raw input (split into sequences like real stdin; a trailing lone ESC is flushed).
    pub fn send_input(&self, data: &str) {
        let mut s = self.lock();
        let mut keys = s.buffer.process(data);
        keys.extend(s.buffer.on_timeout());
        for k in keys {
            s.events.push_back(TerminalEvent::Input(k));
        }
    }

    /// Set whether `kitty_protocol_active()` reports true.
    pub fn set_kitty_protocol_active(&self, active: bool) {
        self.lock().kitty = active;
    }

    /// All writes so far.
    pub fn writes(&self) -> Vec<String> {
        self.lock().writes.clone()
    }

    /// All writes concatenated.
    pub fn output(&self) -> String {
        self.lock().writes.concat()
    }

    /// Take (and clear) the recorded writes.
    pub fn take_writes(&self) -> Vec<String> {
        std::mem::take(&mut self.lock().writes)
    }

    /// Take the recorded output as one string.
    pub fn take_output(&self) -> String {
        self.take_writes().concat()
    }

    /// Clear recorded writes.
    pub fn clear_writes(&self) {
        self.lock().writes.clear();
    }

    /// The visible screen rows as plain text (trailing spaces trimmed).
    pub fn viewport(&self) -> Vec<String> {
        let s = self.lock();
        s.screen.grid.iter().map(|r| Screen::row_text(r)).collect()
    }

    /// Lines that scrolled off the top of the screen.
    pub fn scrollback(&self) -> Vec<String> {
        self.lock().screen.scrollback.clone()
    }

    /// Cursor position `(col, row)` on the emulated screen.
    pub fn cursor(&self) -> (usize, usize) {
        let s = self.lock();
        (s.screen.cx, s.screen.cy)
    }

    pub fn cursor_visible(&self) -> bool {
        self.lock().screen.cursor_visible
    }

    pub fn is_started(&self) -> bool {
        self.lock().started
    }

    pub fn title(&self) -> Option<String> {
        self.lock().title.clone()
    }
}

impl Terminal for VirtualTerminal {
    fn start(&mut self) -> std::io::Result<()> {
        self.lock().started = true;
        Ok(())
    }

    fn stop(&mut self) {
        self.lock().started = false;
    }

    fn write(&mut self, data: &str) {
        let mut s = self.lock();
        s.writes.push(data.to_string());
        s.screen.feed(data);
    }

    fn columns(&self) -> u16 {
        self.lock().cols
    }

    fn rows(&self) -> u16 {
        self.lock().rows
    }

    fn kitty_protocol_active(&self) -> bool {
        self.lock().kitty
    }

    fn poll_event(&mut self, _timeout: Option<Duration>) -> Option<TerminalEvent> {
        self.lock().events.pop_front()
    }

    fn set_title(&mut self, title: &str) {
        self.lock().title = Some(title.to_string());
        let t = replace_control_characters(title);
        self.write(&format!("\x1b]0;{t}\x07"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    #[test]
    fn eof_channel_disconnect_does_not_busy_spin() {
        for partial in [false, true] {
            let mut term = ProcessTerminal::new();
            let shared = term.shared.clone();
            let (tx, rx) = mpsc::channel();
            if partial {
                tx.send(vec![27]).unwrap();
            }
            drop(tx);
            let mut polls = 0;
            let mut waits = Vec::new();
            let expected = if partial { 3 } else { 2 };
            input_loop(
                shared.clone(),
                Duration::from_secs(5),
                rx,
                || {
                    polls += 1;
                    assert!(polls <= expected, "disconnected reader is busy spinning");
                },
                |delay| {
                    waits.push(delay);
                    shared.stop.store(true, Ordering::SeqCst);
                },
            );
            assert_eq!(polls, expected);
            // 旧测试对唤醒时间的要求如下：
            // 调度繁忙时留有余量，仍须明显短于 100ms 轮询周期。
            // 直接核对断开后的等待请求，排除宿主线程调度耗时。
            assert_eq!(waits, [Duration::from_millis(100)]);
            if partial {
                assert!(
                    matches!(term.poll_event(None), Some(TerminalEvent::Input(k)) if k.raw() == "\x1b")
                );
            }
        }
    }

    #[cfg(windows)]
    #[test]
    fn windows_conhost_vt_off_and_restart() {
        use crossterm_winapi::{ConsoleMode, Handle};
        use std::os::windows::process::CommandExt;
        const CHILD: &str = "PI_TUI_PRIVATE_CONSOLE_TEST";
        if std::env::var_os(CHILD).is_none() {
            // CREATE_NO_WINDOW 创建不可见的独立控制台，避免弹出测试窗口抢走用户输入。
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "terminal::tests::windows_conhost_vt_off_and_restart",
                ])
                .env(CHILD, "1")
                .creation_flags(CREATE_NO_WINDOW)
                .output()
                .unwrap();
            assert!(output.status.success(), "{output:?}");
            return;
        }
        // 测试框架重定向标准输入，因此只在子进程里将其指向新控制台。
        extern "system" {
            fn SetStdHandle(id: u32, handle: std::os::windows::io::RawHandle) -> i32;
        }
        let h = Handle::current_in_handle().unwrap();
        // 安全：h 在整个测试期间存活，句柄不转移所有权。
        assert_ne!(unsafe { SetStdHandle(-10i32 as u32, *h as _) }, 0);
        let input = ConsoleMode::from(h);
        let output = ConsoleMode::from(Handle::current_out_handle().unwrap());
        let original = input.mode().unwrap();
        let vt_off = output.mode().unwrap() & !4;
        output.set_mode(vt_off).unwrap();
        {
            let modes = SavedConsoleModes::enter().unwrap();
            assert_eq!(modes.strategy(), Strategy::Vt);
            win_console::check_blocked_read_cancellation();
        }
        let mut term = ProcessTerminal::new();
        for _ in 0..2 {
            term.start().unwrap();
            assert_eq!(output.mode().unwrap() & 5, 5);
            assert_eq!(input.mode().unwrap() & 0x47, 0);
            assert_ne!(input.mode().unwrap() & 0x200, 0);
            term.stop();
            assert_eq!(input.mode().unwrap(), original);
            assert_eq!(output.mode().unwrap(), vt_off);
        }
    }

    #[cfg(windows)]
    #[test]
    fn child_console_modes_are_isolated_only_with_no_window() {
        use crossterm_winapi::{ConsoleMode, Handle};
        use std::os::windows::process::CommandExt;
        const STAGE: &str = "PI_TUI_CONSOLE_MODE_PROBE";
        let run = |stage: &str, flags| {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "terminal::tests::child_console_modes_are_isolated_only_with_no_window",
                ])
                .env(STAGE, stage)
                .creation_flags(flags)
                .output()
                .unwrap();
            assert!(output.status.success(), "{output:?}");
        };
        const HIDDEN: u32 = 0x0800_0000;
        match std::env::var(STAGE).as_deref() {
            Ok("parent") => {
                let input = ConsoleMode::from(Handle::current_in_handle().unwrap());
                let original = input.mode().unwrap();
                for flags in [0, HIDDEN] {
                    input.set_mode(original | 0x200).unwrap();
                    run("child", flags);
                    assert_eq!(input.mode().unwrap() & 0x200 != 0, flags == HIDDEN);
                }
                input.set_mode(original).unwrap();
            }
            Ok("child") => {
                let input = ConsoleMode::from(Handle::current_in_handle().unwrap());
                input.set_mode(input.mode().unwrap() & !0x200).unwrap();
                assert_eq!(input.mode().unwrap() & 0x200, 0);
            }
            _ => run("parent", HIDDEN),
        }
    }

    #[test]
    fn escape_timeout_override_precedes_ssh_and_platform_default() {
        const EXPECT: &str = "PI_TEST_EXPECT_ESCAPE_MS";
        if let Ok(value) = std::env::var(EXPECT) {
            assert_eq!(
                resolve_escape_timeout(),
                Duration::from_millis(value.parse().unwrap())
            );
            return;
        }
        for (ssh, setting, expected) in [
            (false, None, if cfg!(windows) { "25" } else { "10" }),
            (true, None, "100"),
            (true, Some("0"), "100"),
            (true, Some("41"), "41"),
        ] {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args([
                "--exact",
                "terminal::tests::escape_timeout_override_precedes_ssh_and_platform_default",
            ])
            .env(EXPECT, expected)
            .env_remove("SSH_CONNECTION")
            .env_remove("SSH_TTY")
            .env_remove("PI_TUI_ESC_TIMEOUT");
            if ssh {
                cmd.env("SSH_TTY", "test");
            }
            if let Some(ms) = setting {
                cmd.env("PI_TUI_ESC_TIMEOUT", ms);
            }
            let output = cmd.output().unwrap();
            assert!(output.status.success(), "{output:?}");
        }
    }

    #[test]
    fn split_arrow_survives_windows_scheduling_gap() {
        let split = |ms| {
            let mut b = StdinBuffer::with_timeouts(
                crate::stdin_buffer::DEFAULT_SEQUENCE_TIMEOUT,
                Duration::from_millis(ms),
            );
            assert!(b.process("\x1b").is_empty());
            let mut keys = Vec::new();
            // 虚拟时间推进 16ms，不依赖调度器的实际抖动。
            if b.pending_timeout().unwrap() <= Duration::from_millis(16) {
                keys.extend(b.on_timeout());
            }
            keys.extend(b.process("[B"));
            keys
        };
        let default = crate::stdin_buffer::DEFAULT_ESCAPE_TIMEOUT;
        assert_eq!(default.as_millis(), if cfg!(windows) { 25 } else { 10 });
        if std::env::var_os("PI_TUI_ESC_TIMEOUT").is_none()
            && std::env::var_os("SSH_CONNECTION").is_none()
            && std::env::var_os("SSH_TTY").is_none()
        {
            assert_eq!(resolve_escape_timeout(), default);
        }
        assert!(split(10)[0].matches("escape"));
        let keys = split(25);
        assert_eq!(keys.len(), 1);
        assert!(keys[0].matches("down"));
    }

    #[test]
    fn negotiation_parsing() {
        assert_eq!(
            parse_keyboard_protocol_negotiation("\x1b[?7u"),
            Some(NegotiationReply::KittyFlags(7))
        );
        assert_eq!(
            parse_keyboard_protocol_negotiation("\x1b[?0u"),
            Some(NegotiationReply::KittyFlags(0))
        );
        assert_eq!(
            parse_keyboard_protocol_negotiation("\x1b[?62;22c"),
            Some(NegotiationReply::DeviceAttributes)
        );
        assert_eq!(parse_keyboard_protocol_negotiation("\x1b[A"), None);
    }

    #[test]
    fn virtual_screen_emulation() {
        let mut t = VirtualTerminal::new(10, 3);
        t.write("hello\r\nworld");
        assert_eq!(t.viewport(), vec!["hello", "world", ""]);
        t.write("\x1b[1A\r\x1b[2Kbye");
        assert_eq!(t.viewport(), vec!["bye", "world", ""]);
        t.write("\r\n\r\nline3\r\nline4");
        assert_eq!(t.viewport(), vec!["world", "line3", "line4"]);
        assert_eq!(t.scrollback(), vec!["bye"]);
        t.write("\x1b[2J\x1b[H你好x");
        assert_eq!(t.viewport()[0], "你好x");
        assert_eq!(t.cursor(), (5, 0));
        t.write("\x1b[31mred\x1b[0m\x1b]8;;http://x\x07");
        assert_eq!(t.viewport()[0], "你好xred");
    }

    #[test]
    fn virtual_input_and_resize() {
        let mut t = VirtualTerminal::new(10, 3);
        t.send_input("a\x1b[A");
        t.resize(20, 5);
        assert_eq!(
            t.poll_event(None),
            Some(TerminalEvent::Input(Key::new("a")))
        );
        assert_eq!(
            t.poll_event(None),
            Some(TerminalEvent::Input(Key::new("\x1b[A")))
        );
        assert_eq!(t.poll_event(None), Some(TerminalEvent::Resize(20, 5)));
        assert_eq!(t.size(), (20, 5));
    }
}
