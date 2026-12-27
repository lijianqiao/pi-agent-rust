//! Server-sent events parsing over a streaming HTTP body.

use bytes::Bytes;
use futures::{Stream, StreamExt};

#[derive(Debug, Clone, PartialEq, Default)]
pub struct SseEvent {
    pub event: Option<String>,
    pub data: String,
    pub id: Option<String>,
}

/// Incremental SSE parser. Feed bytes, get complete events.
#[derive(Default)]
pub struct SseParser {
    buf: Vec<u8>,
    current: SseEvent,
    has_data: bool,
}

impl SseParser {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn feed(&mut self, chunk: &[u8]) -> Vec<SseEvent> {
        let mut out = vec![];
        let mut tail = chunk;
        while let Some(pos) = tail.iter().position(|&b| b == b'\n') {
            let line = &tail[..pos];
            tail = &tail[pos + 1..];
            if self.buf.is_empty() {
                self.line(
                    &String::from_utf8_lossy(line.strip_suffix(b"\r").unwrap_or(line)),
                    &mut out,
                );
            } else {
                let mut buf = std::mem::take(&mut self.buf);
                buf.extend_from_slice(line);
                self.line(
                    &String::from_utf8_lossy(buf.strip_suffix(b"\r").unwrap_or(&buf)),
                    &mut out,
                );
                buf.clear();
                if buf.capacity() > 65536 {
                    buf.shrink_to(65536);
                }
                self.buf = buf;
            }
        }
        self.buf.extend_from_slice(tail);
        out
    }

    /// Flush a trailing event without a final blank line.
    pub fn finish(&mut self) -> Vec<SseEvent> {
        let mut out = vec![];
        if !self.buf.is_empty() {
            let line = String::from_utf8_lossy(&std::mem::take(&mut self.buf))
                .trim_end_matches('\r')
                .to_string();
            self.line(&line, &mut out);
        }
        self.line("", &mut out);
        out
    }

    fn line(&mut self, line: &str, out: &mut Vec<SseEvent>) {
        if line.is_empty() {
            if self.has_data || self.current.event.is_some() {
                out.push(std::mem::take(&mut self.current));
                self.has_data = false;
            }
            return;
        }
        if line.starts_with(':') {
            return;
        }
        let (field, value) = match line.find(':') {
            Some(i) => {
                let v = &line[i + 1..];
                (&line[..i], v.strip_prefix(' ').unwrap_or(v))
            }
            None => (line, ""),
        };
        match field {
            "event" => self.current.event = Some(value.to_string()),
            "data" => {
                if self.has_data {
                    self.current.data.push('\n');
                }
                self.current.data.push_str(value);
                self.has_data = true;
            }
            "id" => self.current.id = Some(value.to_string()),
            _ => {}
        }
    }
}

/// Turn a byte stream into a stream of SSE events.
pub fn sse_stream<S, E>(body: S) -> impl Stream<Item = Result<SseEvent, String>>
where
    S: Stream<Item = Result<Bytes, E>> + Unpin,
    E: std::fmt::Display,
{
    futures::stream::unfold(
        (
            body,
            SseParser::new(),
            std::collections::VecDeque::new(),
            false,
        ),
        |(mut body, mut parser, mut queue, mut done)| async move {
            loop {
                if let Some(ev) = queue.pop_front() {
                    return Some((Ok(ev), (body, parser, queue, done)));
                }
                if done {
                    return None;
                }
                match body.next().await {
                    Some(Ok(chunk)) => queue.extend(parser.feed(&chunk)),
                    Some(Err(e)) => {
                        done = true;
                        return Some((Err(e.to_string()), (body, parser, queue, done)));
                    }
                    None => {
                        done = true;
                        queue.extend(parser.finish());
                    }
                }
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parses_events_across_chunks() {
        let mut p = SseParser::new();
        let mut ev = p.feed(b"event: message_start\ndata: {\"a\"");
        assert!(ev.is_empty());
        ev.extend(p.feed(b":1}\n\n: comment\ndata: x\r\ndata: y\n\n"));
        assert_eq!(ev.len(), 2);
        assert_eq!(ev[0].event.as_deref(), Some("message_start"));
        assert_eq!(ev[0].data, "{\"a\":1}");
        assert_eq!(ev[1].data, "x\ny");
    }
    #[test]
    fn fragmented_events_match_whole_input() {
        let mut bytes = ": comment\r\nid: 42\r\nevent: go\ndata: 中文🙂\r\ndata: x\n\n\n\n"
            .as_bytes()
            .to_vec();
        bytes.extend_from_slice(b"data: bad\xff\n\ndata: end");
        let mut whole = SseParser::new();
        let mut expected = whole.feed(&bytes);
        expected.extend(whole.finish());
        for mut seed in 1..64usize {
            let mut p = SseParser::new();
            let mut out = vec![];
            let mut rest = bytes.as_slice();
            while !rest.is_empty() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let (head, tail) = rest.split_at((1 + seed % 13).min(rest.len()));
                out.extend(p.feed(head));
                rest = tail;
            }
            out.extend(p.finish());
            assert_eq!(out, expected);
        }
        whole.feed(&vec![b'x'; 262144]);
        whole.feed(b"\n");
        assert!(whole.buf.capacity() <= 65536);
    }

    #[test]
    fn finish_flushes() {
        let mut p = SseParser::new();
        assert!(p.feed(b"data: [DONE]").is_empty());
        assert_eq!(p.finish()[0].data, "[DONE]");
    }
}
