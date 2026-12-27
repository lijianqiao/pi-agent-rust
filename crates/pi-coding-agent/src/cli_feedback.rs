//! 只在交互式命令等待时刷新一行；退出作用域立即清理。
use std::{
    io::{IsTerminal, Write},
    sync::mpsc,
    time::{Duration, Instant},
};

pub(crate) struct Progress(Option<(mpsc::Sender<String>, std::thread::JoinHandle<()>)>);

fn line(label: &str, elapsed: Duration) -> String {
    if elapsed.as_secs() >= 3 {
        format!("{label} ({}s)", elapsed.as_secs())
    } else {
        label.to_owned()
    }
}

impl Progress {
    pub fn enabled() -> bool {
        std::io::stdout().is_terminal()
            && std::io::stderr().is_terminal()
            && std::io::stdin().is_terminal()
            && std::env::var_os("CI").is_none()
    }
    pub fn new(label: &str) -> Self {
        if !Self::enabled() {
            return Self(None);
        }
        let (tx, rx) = mpsc::channel::<String>();
        let mut current = label.to_owned();
        let task = std::thread::spawn(move || {
            let start = Instant::now();
            let mut next = start + Duration::from_millis(400);
            let mut shown = false;
            loop {
                match rx.recv_timeout(next.saturating_duration_since(Instant::now())) {
                    Ok(s) => current = s,
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        let _ = write!(
                            std::io::stderr(),
                            "\r\x1b[2K{}",
                            line(&current, start.elapsed())
                        );
                        shown = true;
                        next = Instant::now() + Duration::from_millis(250);
                    }
                }
            }
            if shown {
                let _ = write!(std::io::stderr(), "\r\x1b[2K");
            }
        });
        Self(Some((tx, task)))
    }
    pub fn update(&self, label: String) {
        if let Some((tx, _)) = &self.0 {
            let _ = tx.send(label);
        }
    }
}
impl Drop for Progress {
    fn drop(&mut self) {
        if let Some((tx, thread)) = self.0.take() {
            drop(tx);
            let _ = thread.join();
        }
    }
}
#[test]
fn elapsed_only_for_slow_steps() {
    assert_eq!(line("Checking", Duration::from_millis(399)), "Checking");
    assert_eq!(line("Checking", Duration::from_secs(4)), "Checking (4s)");
}
