//! D3 回调只编码、尝试入队。写线程独占管道 I/O，不让慢读端阻塞取消和事件派发。
use std::io::{self, Write};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;
use tokio::sync::{watch, OwnedSemaphorePermit, Semaphore};
use tokio::time::Instant;

const MAX_LINES: usize = 1024;
const MAX_BYTES: usize = 32 * 1024 * 1024;
const IO_WAIT: Duration = Duration::from_secs(3);

#[tokio::test]
async fn batch_42_concurrent_output_preserves_every_producers_order() {
    struct Capture(Arc<Mutex<Vec<u8>>>);
    impl Write for Capture {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let buf = Arc::new(Mutex::new(Vec::new()));
    let output = Output::new(Capture(buf.clone())).unwrap();
    let mut tasks = vec![];
    for producer in 0..4 {
        let tx = output.clone();
        tasks.push(tokio::task::spawn_blocking(move || {
            for n in 0..100 {
                tx.json(&(producer, n));
            }
        }));
    }
    for t in tasks {
        t.await.unwrap();
    }
    assert!(output.finish().await);
    let mut counts = [0; 4];
    for line in std::str::from_utf8(&buf.lock().unwrap()).unwrap().lines() {
        let (i, n): (usize, usize) = serde_json::from_str(line).unwrap();
        assert_eq!(counts[i], n);
        counts[i] += 1;
    }
    assert_eq!(counts, [100; 4]);
}

#[derive(Clone, Copy)]
enum State {
    Idle,
    Writing(Instant),
    Failed,
    Finished,
}

// 终态不可覆盖：生产者可能恰好在写线程完成一行时发现队列已满。
fn transition(state: &watch::Sender<State>, next: State) -> bool {
    state.send_if_modified(|s| {
        if matches!(s, State::Failed | State::Finished) {
            return false;
        }
        *s = next;
        true
    })
}

type Line = (Vec<u8>, OwnedSemaphorePermit);
#[derive(Clone)]
pub(super) struct Output {
    sender: Arc<Mutex<Option<mpsc::SyncSender<Line>>>>,
    bytes: Arc<Semaphore>,
    state: watch::Sender<State>,
}

#[derive(Default)]
struct Buffer(Vec<u8>);
impl Write for Buffer {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.len() >= MAX_BYTES - self.0.len() {
            return Err(io::Error::other("输出行超出预算"));
        }
        self.0.extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Output {
    pub(super) fn new(mut writer: impl Write + Send + 'static) -> io::Result<Self> {
        let (tx, rx) = mpsc::sync_channel::<Line>(MAX_LINES);
        let (state, _) = watch::channel(State::Idle);
        let status = state.clone();
        std::thread::Builder::new()
            .name("pi-stdout".into())
            .spawn(move || {
                for (line, _permit) in rx {
                    if !transition(&status, State::Writing(Instant::now() + IO_WAIT)) {
                        return;
                    }
                    if writer
                        .write_all(&line)
                        .and_then(|_| writer.flush())
                        .is_err()
                    {
                        transition(&status, State::Failed);
                        return;
                    }
                    transition(&status, State::Idle);
                }
                transition(&status, State::Finished);
            })?;
        Ok(Self {
            sender: Arc::new(Mutex::new(Some(tx))),
            bytes: Arc::new(Semaphore::new(MAX_BYTES)),
            state,
        })
    }
    pub(super) fn failed(&self) -> bool {
        matches!(*self.state.borrow(), State::Failed)
    }
    pub(super) fn json(&self, value: &impl serde::Serialize) {
        if self.failed() {
            return;
        }
        let mut buf = Buffer::default();
        if serde_json::to_writer(&mut buf, value).is_err() {
            transition(&self.state, State::Failed);
            return;
        }
        self.line(buf.0);
    }
    pub(super) fn text(&self, text: String) {
        self.line(text.into_bytes());
    }
    fn line(&self, mut line: Vec<u8>) {
        if line.len() < MAX_BYTES {
            line.push(b'\n');
            if let Ok(permit) = self.bytes.clone().try_acquire_many_owned(line.len() as u32) {
                let sender = self.sender.lock().unwrap();
                if let Some(tx) = sender.as_ref() {
                    if tx.try_send((line, permit)).is_ok() {
                        return;
                    }
                }
            }
        }
        transition(&self.state, State::Failed);
    }
    // 即使没有下一条输入，单次写入停滞也必须唤醒前端。
    pub(super) async fn wait(&self) -> bool {
        let mut rx = self.state.subscribe();
        loop {
            let current = *rx.borrow_and_update();
            match current {
                State::Finished => return true,
                State::Failed => return false,
                State::Idle => {
                    let _ = rx.changed().await;
                }
                State::Writing(deadline) => {
                    if tokio::time::timeout_at(deadline, rx.changed())
                        .await
                        .is_err()
                    {
                        transition(&self.state, State::Failed);
                    }
                }
            }
        }
    }
    pub(super) async fn finish(&self) -> bool {
        self.sender.lock().unwrap().take();
        match tokio::time::timeout(IO_WAIT, self.wait()).await {
            Ok(ok) => ok,
            Err(_) => {
                transition(&self.state, State::Failed);
                false
            }
        }
    }
}
