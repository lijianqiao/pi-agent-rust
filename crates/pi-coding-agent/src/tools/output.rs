//! Streaming output accumulator for shell commands (port of `output-accumulator.ts`).
//!
//! Keeps a rolling tail of the decoded output for display, counts lines and bytes, and spills
//! the full raw output to a temp file (`<prefix>-<hex>.log`, mode 0600) once limits are exceeded.

use super::truncate::{
    truncate_tail, TruncatedBy, TruncationOptions, TruncationResult, DEFAULT_MAX_BYTES,
    DEFAULT_MAX_LINES,
};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use tokio_util::sync::CancellationToken;

mod log;
use log::{LogWriter, MAX_LOG_BYTES};

#[derive(Debug, Clone, PartialEq)]
pub enum OutputFileResult {
    Saved(PathBuf),
    Partial(PathBuf),
    Failed(String),
}

impl OutputFileResult {
    pub(crate) fn error(&self) -> Option<String> {
        match self {
            Self::Saved(_) => None,
            Self::Partial(path) => Some(format!(
                "超过日志上限，仅保存前 128 MiB：{}",
                path.display()
            )),
            Self::Failed(e) => Some(e.clone()),
        }
    }
}

#[derive(Debug, Clone)]
pub struct OutputSnapshot {
    pub content: String,
    pub truncation: TruncationResult,
    pub full_output_file: Option<OutputFileResult>,
}

pub struct OutputAccumulator {
    max_lines: usize,
    max_bytes: usize,
    max_rolling_bytes: usize,
    temp_prefix: String,
    pending: Vec<u8>, // incomplete UTF-8 sequence carried between chunks
    raw_chunks: Vec<Vec<u8>>,
    tail_text: String,
    tail_starts_at_line_boundary: bool,
    total_raw_bytes: usize,
    total_decoded_bytes: usize,
    completed_lines: usize,
    total_lines: usize,
    current_line_bytes: usize,
    has_open_line: bool,
    finished: bool,
    temp_file: Option<OutputFileResult>,
    writer: Option<LogWriter>,
    log_limit: usize,
}

/// Create a private temp file path `<tmp>/<prefix>-<16 hex>.<ext>`.
pub fn create_output_file_path(prefix: &str, extension: &str) -> PathBuf {
    let hex: String = uuid::Uuid::new_v4().simple().to_string()[..16].to_string();
    std::env::temp_dir().join(format!("{prefix}-{hex}{extension}"))
}

fn open_private(path: &PathBuf) -> std::io::Result<std::fs::File> {
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path)
}

/// Write `data` to a new private temp file and return its path.
pub fn write_output_file(prefix: &str, extension: &str, data: &[u8]) -> std::io::Result<PathBuf> {
    let path = create_output_file_path(prefix, extension);
    let mut f = open_private(&path)?;
    f.write_all(data)?;
    Ok(path)
}

// 只在切点确实位于合法字符内部时退让，原始坏字节仍由 lossy 解码处理。
fn split_char(bytes: &[u8], cut: usize) -> (usize, usize) {
    for start in cut.saturating_sub(3)..cut {
        let width = match bytes[start] {
            0xc2..=0xdf => 2,
            0xe0..=0xef => 3,
            0xf0..=0xf4 => 4,
            _ => continue,
        };
        let end = start + width;
        if end > cut && end <= bytes.len() && std::str::from_utf8(&bytes[start..end]).is_ok() {
            return (start, end);
        }
    }
    (cut, cut)
}

fn read_window(mut file: impl Read + Seek, limit: usize) -> std::io::Result<(String, bool)> {
    let len = file.seek(SeekFrom::End(0))?;
    file.rewind()?;
    if len <= limit as u64 {
        let mut buf = vec![0; len as usize];
        file.read_exact(&mut buf)?;
        return Ok((String::from_utf8_lossy(&buf).into_owned(), false));
    }
    let head_n = limit / 2;
    let tail_n = limit - head_n;
    let mut head = vec![0; len.min(head_n as u64 + 3) as usize];
    let mut tail = vec![0; len.min(tail_n as u64 + 3) as usize];
    file.read_exact(&mut head)?;
    file.seek(SeekFrom::Start(len - tail.len() as u64))?;
    file.read_exact(&mut tail)?;
    let head = &head[..split_char(&head, head_n).0];
    let tail = &tail[split_char(&tail, tail.len() - tail_n).1..];
    let omitted = len - head.len() as u64 - tail.len() as u64;
    let head = String::from_utf8_lossy(head);
    let tail = String::from_utf8_lossy(tail);
    Ok((
        format!("{head}\n\n[... {omitted} bytes omitted ...]\n\n{tail}"),
        true,
    ))
}

impl OutputAccumulator {
    pub fn new(temp_prefix: &str) -> Self {
        Self::with_limits(temp_prefix, DEFAULT_MAX_LINES, DEFAULT_MAX_BYTES)
    }

    pub fn with_limits(temp_prefix: &str, max_lines: usize, max_bytes: usize) -> Self {
        OutputAccumulator {
            max_lines,
            max_bytes,
            max_rolling_bytes: (max_bytes * 2).max(1),
            temp_prefix: temp_prefix.to_string(),
            pending: vec![],
            raw_chunks: vec![],
            tail_text: String::new(),
            tail_starts_at_line_boundary: true,
            total_raw_bytes: 0,
            total_decoded_bytes: 0,
            completed_lines: 0,
            total_lines: 0,
            current_line_bytes: 0,
            has_open_line: false,
            finished: false,
            temp_file: None,
            writer: None,
            log_limit: MAX_LOG_BYTES,
        }
    }

    /// Decode a chunk, keeping an incomplete trailing UTF-8 sequence for the next one.
    fn decode(&mut self, data: &[u8], flush: bool) -> String {
        self.pending.extend_from_slice(data);
        let buf = std::mem::take(&mut self.pending);
        match std::str::from_utf8(&buf) {
            Ok(s) => s.to_string(),
            Err(e) => {
                let valid = e.valid_up_to();
                let mut out = String::from_utf8_lossy(&buf[..valid]).into_owned();
                match e.error_len() {
                    None if !flush => {
                        self.pending = buf[valid..].to_vec();
                    }
                    _ => {
                        // invalid bytes: decode lossily (U+FFFD) like TextDecoder
                        out.push_str(&String::from_utf8_lossy(&buf[valid..]));
                    }
                }
                out
            }
        }
    }

    pub async fn append(
        &mut self,
        data: &[u8],
        cancel: &CancellationToken,
        deadline: Option<tokio::time::Instant>,
    ) {
        assert!(
            !self.finished,
            "Cannot append to a finished output accumulator"
        );
        self.total_raw_bytes += data.len();
        let text = self.decode(data, false);
        self.append_decoded(&text);
        let remaining = self
            .log_limit
            .saturating_sub(self.total_raw_bytes - data.len());
        let chunk = &data[..remaining.min(data.len())];
        if self.writer.is_some() || self.should_use_temp_file() {
            self.ensure_temp_file();
            if !chunk.is_empty() {
                if let Some(writer) = &mut self.writer {
                    if let Err(e) = writer.append(chunk, cancel, deadline).await {
                        self.temp_file = Some(OutputFileResult::Failed(e));
                        self.writer = None;
                    }
                }
            }
        } else if !chunk.is_empty() {
            self.raw_chunks.push(chunk.to_vec());
        }
    }

    pub fn finish(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        let text = self.decode(&[], true);
        self.append_decoded(&text);
        if self.should_use_temp_file() {
            self.ensure_temp_file();
        }
    }

    pub fn snapshot(&mut self, persist_if_truncated: bool) -> OutputSnapshot {
        let retained = self.retained_text();
        let tail = truncate_tail(
            &retained,
            TruncationOptions {
                max_lines: Some(self.max_lines),
                max_bytes: Some(self.max_bytes),
            },
        );
        let truncated =
            self.total_lines > self.max_lines || self.total_decoded_bytes > self.max_bytes;
        let truncated_by = if truncated {
            Some(
                tail.truncated_by
                    .unwrap_or(if self.total_decoded_bytes > self.max_bytes {
                        TruncatedBy::Bytes
                    } else {
                        TruncatedBy::Lines
                    }),
            )
        } else {
            None
        };
        let truncation = TruncationResult {
            truncated,
            truncated_by,
            total_lines: self.total_lines,
            total_bytes: self.total_decoded_bytes,
            max_lines: self.max_lines,
            max_bytes: self.max_bytes,
            ..tail
        };
        if persist_if_truncated && truncation.truncated {
            self.ensure_temp_file();
        }
        OutputSnapshot {
            content: truncation.content.clone(),
            truncation,
            full_output_file: self.temp_file.clone(),
        }
    }

    pub async fn close_temp_file(&mut self, cancel: &CancellationToken) {
        if let Some(writer) = self.writer.take() {
            self.temp_file = Some(
                writer
                    .finish(cancel, self.total_raw_bytes > self.log_limit)
                    .await,
            );
        }
    }

    pub fn last_line_bytes(&self) -> usize {
        self.current_line_bytes
    }

    /// Full output up to `max_bytes` (head + tail with an omission marker beyond that).
    pub fn read_full_output(&self, max_bytes: usize) -> (String, bool) {
        let result = match self.temp_file.as_ref() {
            None => read_window(std::io::Cursor::new(self.raw_chunks.concat()), max_bytes).ok(),
            Some(OutputFileResult::Saved(path)) => std::fs::File::open(path)
                .and_then(|file| read_window(file, max_bytes))
                .ok(),
            Some(OutputFileResult::Failed(_) | OutputFileResult::Partial(_)) => None,
        };
        result.unwrap_or_else(|| {
            let text = self.retained_text();
            let mut start = text.len().saturating_sub(max_bytes);
            while !text.is_char_boundary(start) {
                start += 1;
            }
            let tail = &text[start..];
            let omitted = self.total_decoded_bytes.saturating_sub(tail.len());
            if omitted == 0 {
                (tail.to_owned(), false)
            } else {
                (format!("[... {omitted} bytes omitted ...]\n\n{tail}"), true)
            }
        })
    }

    fn append_decoded(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        let bytes = text.len();
        self.total_decoded_bytes += bytes;
        self.tail_text.push_str(text);
        if self.tail_text.len() > self.max_rolling_bytes * 2 {
            self.trim_tail();
        }
        let newlines = text.matches('\n').count();
        if newlines == 0 {
            self.current_line_bytes += bytes;
            self.has_open_line = true;
        } else {
            self.completed_lines += newlines;
            let tail = &text[text.rfind('\n').unwrap() + 1..];
            self.current_line_bytes = tail.len();
            self.has_open_line = !tail.is_empty();
        }
        self.total_lines = self.completed_lines + usize::from(self.has_open_line);
    }

    fn trim_tail(&mut self) {
        let b = self.tail_text.as_bytes();
        if b.len() <= self.max_rolling_bytes {
            return;
        }
        let mut start = b.len() - self.max_rolling_bytes;
        while start < b.len() && !self.tail_text.is_char_boundary(start) {
            start += 1;
        }
        if start != 0 {
            self.tail_starts_at_line_boundary = b[start - 1] == b'\n';
        }
        self.tail_text = self.tail_text[start..].to_string();
    }

    fn snapshot_text(&self) -> String {
        if self.tail_starts_at_line_boundary {
            return self.tail_text.clone();
        }
        match self.tail_text.find('\n') {
            None => self.tail_text.clone(),
            Some(i) => self.tail_text[i + 1..].to_string(),
        }
    }

    fn retained_text(&self) -> String {
        let clipped = self.snapshot_text();
        if clipped.trim().is_empty() {
            self.tail_text.clone()
        } else {
            clipped
        }
    }

    fn should_use_temp_file(&self) -> bool {
        self.total_raw_bytes > self.max_bytes
            || self.total_decoded_bytes > self.max_bytes
            || self.total_lines > self.max_lines
    }

    fn ensure_temp_file(&mut self) {
        if self.temp_file.is_some() || self.writer.is_some() {
            return;
        }
        let path = create_output_file_path(&self.temp_prefix, ".log");
        match LogWriter::start(path, std::mem::take(&mut self.raw_chunks)) {
            Ok(writer) => self.writer = Some(writer),
            Err(e) => self.temp_file = Some(OutputFileResult::Failed(e.to_string())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[tokio::test]
    async fn batch_34_slow_output_does_not_starve_timer() {
        use std::os::{fd::OwnedFd, unix::net::UnixStream};
        use std::time::{Duration, Instant};
        let (writer, reader) = UnixStream::pair().unwrap();
        let rescue = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(500));
            drop(reader);
        });
        let mut a = OutputAccumulator::new("pi-test");
        a.writer = Some(
            LogWriter::with_opener(PathBuf::new(), vec![], move |_| {
                Ok(std::fs::File::from(OwnedFd::from(writer)))
            })
            .unwrap(),
        );
        let started = Instant::now();
        let deadline = tokio::time::Instant::now() + Duration::from_millis(60);
        let cancel = CancellationToken::new();
        for _ in 0..256 {
            a.append(&[b'x'; 8192], &cancel, Some(deadline)).await;
            if a.temp_file.is_some() {
                break;
            }
        }
        assert!(matches!(a.temp_file,Some(OutputFileResult::Failed(ref e)) if e.contains("超时")));
        let elapsed = started.elapsed();
        tokio::task::spawn_blocking(|| rescue.join().unwrap())
            .await
            .unwrap();
        assert!(
            elapsed < Duration::from_millis(300),
            "定时器被阻塞 {elapsed:?}"
        );
    }

    #[tokio::test]
    async fn batch_34_log_cancels_full_queue_and_bounds_final_ack() {
        use tokio::time::{timeout, Duration, Instant};
        for fill in [false, true] {
            let (release, wait) = std::sync::mpsc::channel::<()>();
            let mut a = OutputAccumulator::new("pi-test");
            a.writer = Some(
                LogWriter::with_opener(PathBuf::new(), vec![], move |_| {
                    let _ = wait.recv_timeout(Duration::from_secs(1));
                    Err(std::io::Error::other("模拟慢磁盘"))
                })
                .unwrap(),
            );
            let cancel = CancellationToken::new();
            let deadline = (!fill).then(|| Instant::now() + Duration::from_millis(60));
            let writing = async {
                for _ in 0..if fill { 33 } else { 1 } {
                    a.append(b"test", &cancel, deadline).await;
                }
                a.finish();
                a.close_temp_file(&cancel).await;
            };
            if fill {
                let token = cancel.clone();
                tokio::spawn(async move {
                    tokio::time::sleep(Duration::from_millis(60)).await;
                    token.cancel();
                });
            }
            let result = timeout(Duration::from_millis(400), writing).await;
            drop(release);
            result.expect("等待日志不应超过命令截止时间或忽略取消");
            assert!(
                matches!(a.temp_file, Some(OutputFileResult::Failed(ref e)) if e.contains(if fill {"取消"} else {"超时"}))
            );
        }
    }

    #[tokio::test]
    async fn batch_34_quota_marks_partial_log_and_keeps_display_tail() {
        let mut a = OutputAccumulator::with_limits("pi-test", 10, 4);
        a.log_limit = 8;
        let cancel = CancellationToken::new();
        for chunk in [b"abc", b"def", b"ghi", b"jkl"] {
            a.append(chunk, &cancel, None).await;
        }
        a.finish();
        a.close_temp_file(&cancel).await;
        let snapshot = a.snapshot(true);
        let Some(OutputFileResult::Partial(path)) = snapshot.full_output_file else {
            panic!()
        };
        assert_eq!(std::fs::read(&path).unwrap(), b"abcdefgh");
        assert_eq!(snapshot.content, "ijkl");
        std::fs::remove_file(path).unwrap();
    }

    #[tokio::test]
    async fn failed_append_never_reports_saved() {
        let mut a = OutputAccumulator::new("pi-test");
        let file = tempfile::NamedTempFile::new().unwrap();
        let readonly = std::fs::File::open(file.path()).unwrap();
        a.writer =
            Some(LogWriter::with_opener(PathBuf::new(), vec![], move |_| Ok(readonly)).unwrap());
        a.append(b"test", &CancellationToken::new(), None).await;
        a.finish();
        a.close_temp_file(&CancellationToken::new()).await;
        assert!(matches!(
            a.snapshot(true).full_output_file,
            Some(OutputFileResult::Failed(_))
        ));
    }

    #[test]
    fn full_output_counts_only_retained_utf8_bytes() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let mut a = OutputAccumulator::new("pi-test");
        a.temp_file = Some(OutputFileResult::Saved(file.path().into()));
        std::fs::write(file.path(), "ab中123😀cd").unwrap();
        assert_eq!(
            a.read_full_output(7),
            ("ab\n\n[... 10 bytes omitted ...]\n\ncd".into(), true)
        );
        assert_eq!(a.read_full_output(14), ("ab中123😀cd".into(), false));
        assert_eq!(
            a.read_full_output(0),
            ("\n\n[... 14 bytes omitted ...]\n\n".into(), true)
        );
        std::fs::write(file.path(), b"a\xffxy\x80z").unwrap();
        assert_eq!(
            a.read_full_output(4),
            ("a�\n\n[... 2 bytes omitted ...]\n\n�z".into(), true)
        );
    }

    #[tokio::test]
    async fn sparse_output_is_bounded_and_missing_file_uses_tail() {
        let file = tempfile::NamedTempFile::new().unwrap();
        file.as_file().set_len(128 * 1024 * 1024).unwrap();
        let (out, truncated) = read_window(file.as_file(), 5).unwrap();
        assert!(truncated && out.contains("134217723 bytes omitted"));
        let mut a = OutputAccumulator::new("pi-test");
        a.append(b"retained", &CancellationToken::new(), None).await;
        a.finish();
        a.temp_file = Some(OutputFileResult::Saved(file.path().into()));
        file.close().unwrap();
        assert_eq!(
            a.read_full_output(4),
            ("[... 4 bytes omitted ...]\n\nined".into(), true)
        );
    }

    #[tokio::test]
    async fn small_output_not_truncated() {
        let mut a = OutputAccumulator::new("pi-test");
        a.append(b"hello\nwor", &CancellationToken::new(), None)
            .await;
        a.append(b"ld\n", &CancellationToken::new(), None).await;
        a.finish();
        let s = a.snapshot(true);
        assert_eq!(s.content, "hello\nworld\n");
        assert!(!s.truncation.truncated);
        assert_eq!(s.truncation.total_lines, 2);
        assert!(s.full_output_file.is_none());
    }

    #[tokio::test]
    async fn large_output_spills_to_file() {
        let mut a = OutputAccumulator::with_limits("pi-test", 3, 1000);
        for i in 0..10 {
            a.append(
                format!("line{i}\n").as_bytes(),
                &CancellationToken::new(),
                None,
            )
            .await;
        }
        a.finish();
        a.close_temp_file(&CancellationToken::new()).await;
        let s = a.snapshot(true);
        assert!(s.truncation.truncated);
        assert_eq!(s.content, "line7\nline8\nline9");
        let Some(OutputFileResult::Saved(p)) = s.full_output_file else {
            panic!()
        };
        assert!(std::fs::read_to_string(&p).unwrap().starts_with("line0\n"));
        std::fs::remove_file(p).unwrap();
    }

    #[tokio::test]
    async fn split_utf8_sequences_decode() {
        let mut a = OutputAccumulator::new("pi-test");
        let s = "é".as_bytes();
        a.append(&s[..1], &CancellationToken::new(), None).await;
        a.append(&s[1..], &CancellationToken::new(), None).await;
        a.finish();
        assert_eq!(a.snapshot(false).content, "é");
    }
}
