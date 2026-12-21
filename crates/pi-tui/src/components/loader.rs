//! Spinner with a message. Port of `components/loader.ts`.
//!
//! Animation is tick-driven: call [`Loader::tick`] periodically (e.g. every
//! [`Loader::interval`]) and request a render when it returns true.

use std::time::{Duration, Instant};

use crate::style::StyleFn;
use crate::tui::Component;

use super::text::Text;

/// Default spinner frames.
pub const DEFAULT_FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
/// Default frame interval.
pub const DEFAULT_INTERVAL: Duration = Duration::from_millis(80);

/// Custom indicator: frames (empty = hidden) and interval. Custom frames are rendered verbatim.
#[derive(Debug, Clone, Default)]
pub struct LoaderIndicator {
    pub frames: Option<Vec<String>>,
    pub interval: Option<Duration>,
}

/// A spinner followed by a message, rendered with an empty line above.
pub struct Loader {
    text: Text,
    frames: Vec<String>,
    interval: Duration,
    current: usize,
    last_advance: Instant,
    running: bool,
    verbatim: bool,
    spinner_color: StyleFn,
    message_color: StyleFn,
    message: String,
}

impl Loader {
    pub fn new(spinner_color: StyleFn, message_color: StyleFn, message: impl Into<String>) -> Self {
        let mut l = Loader {
            text: Text::new("", 1, 0),
            frames: DEFAULT_FRAMES.iter().map(|s| s.to_string()).collect(),
            interval: DEFAULT_INTERVAL,
            current: 0,
            last_advance: Instant::now(),
            running: true,
            verbatim: false,
            spinner_color,
            message_color,
            message: message.into(),
        };
        l.update_display();
        l
    }

    /// (Re)start the animation.
    pub fn start(&mut self) {
        self.running = true;
        self.last_advance = Instant::now();
        self.update_display();
    }

    /// Stop the animation (the current frame stays visible).
    pub fn stop(&mut self) {
        self.running = false;
    }

    pub fn is_running(&self) -> bool {
        self.running
    }

    pub fn interval(&self) -> Duration {
        self.interval
    }

    pub fn set_message(&mut self, message: impl Into<String>) {
        self.message = message.into();
        self.update_display();
    }

    pub fn message(&self) -> &str {
        &self.message
    }

    pub fn set_indicator(&mut self, indicator: Option<LoaderIndicator>) {
        self.verbatim = indicator.is_some();
        let ind = indicator.unwrap_or_default();
        self.frames = ind
            .frames
            .unwrap_or_else(|| DEFAULT_FRAMES.iter().map(|s| s.to_string()).collect());
        self.interval = ind
            .interval
            .filter(|d| !d.is_zero())
            .unwrap_or(DEFAULT_INTERVAL);
        self.current = 0;
        self.start();
    }

    /// Advance the animation if the interval elapsed. Returns whether the display changed.
    pub fn tick(&mut self) -> bool {
        self.tick_at(Instant::now())
    }

    /// [`Loader::tick`] with an explicit time (for tests).
    pub fn tick_at(&mut self, now: Instant) -> bool {
        if !self.running || self.frames.len() <= 1 {
            return false;
        }
        if now.duration_since(self.last_advance) < self.interval {
            return false;
        }
        self.last_advance = now;
        self.advance();
        true
    }

    /// Move to the next frame unconditionally.
    pub fn advance(&mut self) {
        if !self.frames.is_empty() {
            self.current = (self.current + 1) % self.frames.len();
        }
        self.update_display();
    }

    fn update_display(&mut self) {
        let frame = self.frames.get(self.current).cloned().unwrap_or_default();
        let rendered = if self.verbatim {
            frame
        } else {
            (self.spinner_color)(&frame)
        };
        let indicator = if rendered.is_empty() {
            String::new()
        } else {
            format!("{rendered} ")
        };
        let msg = (self.message_color)(&self.message);
        self.text.set_text(format!("{indicator}{msg}"));
    }
}

impl Component for Loader {
    fn render(&mut self, width: usize) -> Vec<String> {
        let mut lines = vec![String::new()];
        lines.extend(self.text.render(width));
        lines
    }

    fn invalidate(&mut self) {
        self.text.invalidate();
        self.update_display();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::style::identity;

    #[test]
    fn ticks_through_frames() {
        let mut l = Loader::new(identity(), identity(), "Working");
        let lines = l.render(20);
        assert_eq!(lines[0], "");
        assert!(lines[1].starts_with(" ⠋ Working"));
        let t0 = Instant::now();
        assert!(!l.tick_at(t0));
        assert!(l.tick_at(t0 + Duration::from_millis(100)));
        assert!(l.render(20)[1].starts_with(" ⠙ Working"));
        l.stop();
        assert!(!l.tick_at(t0 + Duration::from_millis(500)));
        l.set_indicator(Some(LoaderIndicator {
            frames: Some(vec![]),
            interval: None,
        }));
        assert!(l.render(20)[1].starts_with(" Working"));
    }
}
