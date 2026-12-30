//! 每个持久化会话按需启动一个阻塞写线程。磁盘操作不持有会话锁或状态锁。
use super::{lock_session_path, save_session, verify_append};
use std::collections::VecDeque;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{mpsc, Arc, Mutex};
use tokio::sync::oneshot;

pub(super) enum DiskWrite {
    Create {
        path: PathBuf,
        data: String,
    },
    Append {
        path: PathBuf,
        session_id: String,
        previous: Option<(String, Option<String>)>,
        encoded: Vec<u8>,
    },
}

impl DiskWrite {
    pub(super) fn commit(&self) -> std::io::Result<()> {
        match self {
            Self::Create { path, data } => {
                if let Some(dir) = path.parent() {
                    std::fs::create_dir_all(dir)?;
                }
                let _lock = lock_session_path(path)?;
                save_session(path, data, true)
            }
            Self::Append {
                path,
                session_id,
                previous,
                encoded,
            } => {
                let _lock = lock_session_path(path)?;
                let mut file = std::fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(path)?;
                file.try_lock().map_err(std::io::Error::from)?;
                let len = verify_append(&mut file, session_id, previous.as_ref())?;
                if let Err(err) = file.write_all(encoded).and_then(|_| file.write_all(b"\n")) {
                    file.set_len(len)?;
                    return Err(err);
                }
                Ok(())
            }
        }
    }
}

type Reply = Result<bool, String>;
enum Command {
    Write(DiskWrite),
    Barrier {
        retry: bool,
        reply: oneshot::Sender<Reply>,
    },
}

#[derive(Default)]
struct Status {
    pending: usize,
    error: Option<String>,
}

impl Status {
    fn check(&self) -> Result<(), String> {
        if let Some(error) = &self.error {
            return Err(format!("会话未保存（{} 条待写）：{error}", self.pending));
        }
        Ok(())
    }
}

#[derive(Default)]
pub(super) struct Writer {
    tx: Option<mpsc::Sender<Command>>,
    status: Arc<Mutex<Status>>,
}

const CLOSED: &str = "会话写入线程已停止";

impl Writer {
    pub(super) fn submit(&mut self, write: DiskWrite) -> Result<(), String> {
        let tx = match &self.tx {
            Some(tx) => tx,
            None => {
                let (tx, rx) = mpsc::channel();
                let status = self.status.clone();
                std::thread::Builder::new()
                    .name("pi-session-writer".into())
                    .spawn(move || drain(rx, status))
                    .map_err(|e| e.to_string())?;
                self.tx.insert(tx)
            }
        };
        let mut status = self.status.lock().unwrap();
        tx.send(Command::Write(write)).map_err(|_| CLOSED)?;
        status.pending += 1;
        Ok(())
    }

    pub(super) fn check(&self, require_idle: bool) -> Result<(), String> {
        let status = self.status.lock().unwrap();
        status.check()?;
        if require_idle && status.pending > 0 {
            return Err("会话正在写入，请稍后重试".into());
        }
        Ok(())
    }

    // 在会话锁内取得队列位置，锁外等待；取消等待不会取消已排队的写入。
    pub(super) fn barrier(&self, retry: bool) -> impl std::future::Future<Output = Reply> + use<> {
        let ack = self.tx.as_ref().map(|tx| {
            let (reply, rx) = oneshot::channel();
            let _ = tx.send(Command::Barrier { retry, reply });
            rx
        });
        async move {
            match ack {
                Some(rx) => rx.await.map_err(|_| CLOSED)?,
                None => Ok(false),
            }
        }
    }
}

fn drain(rx: mpsc::Receiver<Command>, status: Arc<Mutex<Status>>) {
    let mut pending = VecDeque::new();
    for cmd in rx {
        let reply = match cmd {
            Command::Write(write) => {
                pending.push_back(write);
                if pending.len() > 1 {
                    continue;
                }
                None
            }
            Command::Barrier { retry, reply } => {
                if !retry || pending.is_empty() {
                    let result = status.lock().unwrap().check().map(|_| false);
                    let _ = reply.send(result);
                    continue;
                }
                Some(reply)
            }
        };
        // 失败时保留原始字节、父链和所有后继，只有显式重试才重新提交队首。
        while let Some(write) = pending.front() {
            let result = write.commit();
            let mut s = status.lock().unwrap();
            if let Err(e) = result {
                s.error = Some(e.to_string());
                break;
            }
            s.pending -= 1;
            s.error = None;
            pending.pop_front();
        }
        if let Some(reply) = reply {
            let result = status.lock().unwrap().check().map(|_| true);
            let _ = reply.send(result);
        }
    }
}
