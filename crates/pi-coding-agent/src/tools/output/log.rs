//! 全文日志只由独立线程创建和写入。队列满时等待可取消，失败后继续保留显示尾部。
use super::{open_private, OutputFileResult};
use std::fs::File;
use std::io::{self, Write};
use std::path::PathBuf;
use std::time::Duration;
use tokio::sync::{mpsc, oneshot};
use tokio::time::{timeout_at, Instant};
use tokio_util::sync::CancellationToken;

pub(super) const MAX_LOG_BYTES: usize = 128 * 1024 * 1024;
const IO_WAIT: Duration = Duration::from_secs(2);

pub(super) struct LogWriter {
    queue: mpsc::Sender<Vec<u8>>,
    result: oneshot::Receiver<io::Result<PathBuf>>,
    keep: std::sync::mpsc::Sender<()>,
    deadline: Option<Instant>,
}

impl LogWriter {
    pub(super) fn start(path: PathBuf, initial: Vec<Vec<u8>>) -> io::Result<Self> {
        Self::with_opener(path, initial, open_private)
    }

    pub(super) fn with_opener(
        path: PathBuf,
        initial: Vec<Vec<u8>>,
        open: impl FnOnce(&PathBuf) -> io::Result<File> + Send + 'static,
    ) -> io::Result<Self> {
        // Shell 管道每块 8 KiB。未截断的命令不创建文件或线程。
        let (queue, mut rx) = mpsc::channel::<Vec<u8>>(32);
        let (done, result) = oneshot::channel();
        let (keep, ack) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .name("pi-output".into())
            .spawn(move || {
                let mut file = match open(&path) {
                    Ok(file) => file,
                    Err(e) => {
                        let _ = done.send(Err(e));
                        return;
                    }
                };
                let written = (|| -> io::Result<()> {
                    for chunk in initial {
                        file.write_all(&chunk)?;
                    }
                    while let Some(data) = rx.blocking_recv() {
                        file.write_all(&data)?;
                    }
                    file.flush()
                })();
                drop(file);
                // 只有真正接收结果的一方能保留文件；取消、超时或错误均由写线程清理。
                let saved = written.is_ok();
                let sent = done.send(written.map(|_| path.clone())).is_ok();
                if !saved || !sent || ack.recv().is_err() {
                    let _ = std::fs::remove_file(path);
                }
            })?;
        Ok(Self {
            queue,
            result,
            keep,
            deadline: None,
        })
    }

    fn wait_until(&self) -> Instant {
        let limit = Instant::now() + IO_WAIT;
        self.deadline.map_or(limit, |d| d.min(limit))
    }

    pub(super) async fn append(
        &mut self,
        data: &[u8],
        cancel: &CancellationToken,
        deadline: Option<Instant>,
    ) -> Result<(), String> {
        // 收尾排空管道不能延长已生效的命令截止时间。
        if let Some(d) = deadline {
            self.deadline = Some(self.deadline.map_or(d, |old| old.min(d)));
        }
        let until = self.wait_until();
        tokio::select! {
            biased;
            _ = cancel.cancelled() => Err("日志写入已取消".into()),
            result = timeout_at(until,self.queue.send(data.to_vec())) => match result {
                Err(_) => Err("等待日志写入超时".into()),
                Ok(Err(_)) => Err("日志写线程已停止".into()),
                Ok(Ok(())) => Ok(()),
            },
        }
    }

    pub(super) async fn finish(
        self,
        cancel: &CancellationToken,
        partial: bool,
    ) -> OutputFileResult {
        let until = self.wait_until();
        drop(self.queue);
        let result = tokio::select! {
            biased;
            _ = cancel.cancelled()=>return OutputFileResult::Failed("日志写入已取消".into()),
            result = timeout_at(until, self.result) => result,
        };
        match result {
            Ok(Ok(Ok(path))) => {
                let _ = self.keep.send(());
                if partial {
                    OutputFileResult::Partial(path)
                } else {
                    OutputFileResult::Saved(path)
                }
            }
            Ok(Ok(Err(e))) => OutputFileResult::Failed(e.to_string()),
            Ok(Err(_)) => OutputFileResult::Failed("日志写线程异常退出".into()),
            Err(_) => OutputFileResult::Failed("等待日志写入完成超时".into()),
        }
    }
}
