//! Server-sent events parsing over a streaming HTTP body.

use bytes::Bytes;
use futures::{Stream, StreamExt};

#[derive(Debug, Clone, PartialEq, Default)]
pub struct SseEvent {
    pub event: Option<String>,
    pub data: String,
    pub id: Option<String>,
}

const MAX_LINE: usize = 4 * 1024 * 1024;
const MAX_EVENT: usize = 8 * 1024 * 1024;

/// Incremental SSE parser. Feed bytes, get complete events.
#[derive(Default)]
pub struct SseParser {
    buf: Vec<u8>,
    current: SseEvent,
    has_data: bool,
    pending_cr: bool,
    failed: bool,
}

impl SseParser {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn feed(&mut self, chunk: &[u8]) -> Vec<SseEvent> {
        let mut out = vec![];
        if self.failed {
            return out;
        }
        let mut tail = chunk;
        while !tail.is_empty() {
            // CR 立即结束一行；只吞紧随其后的一个 LF，允许二者分属不同块。
            if std::mem::take(&mut self.pending_cr) {
                tail = tail.strip_prefix(b"\n").unwrap_or(tail);
            }
            let Some(pos) = tail.iter().position(|&b| matches!(b, b'\r' | b'\n')) else {
                break;
            };
            self.pending_cr = tail[pos] == b'\r';
            if self.buf.len().saturating_add(pos) > MAX_LINE {
                self.failed = true;
                return out;
            }
            let line = &tail[..pos];
            tail = &tail[pos + 1..];
            if self.buf.is_empty() {
                self.line(&String::from_utf8_lossy(line), &mut out);
            } else {
                let mut buf = std::mem::take(&mut self.buf);
                buf.extend_from_slice(line);
                self.line(&String::from_utf8_lossy(&buf), &mut out);
                buf.clear();
                if buf.capacity() > 65536 {
                    buf.shrink_to(65536);
                }
                self.buf = buf;
            }
            if self.failed {
                return out;
            }
        }
        if self.buf.len().saturating_add(tail.len()) > MAX_LINE {
            self.failed = true;
            return out;
        }
        self.buf.extend_from_slice(tail);
        out
    }

    pub fn exceeded_limit(&self) -> bool {
        self.failed
    }

    /// Flush a trailing event without a final blank line.
    pub fn finish(&mut self) -> Vec<SseEvent> {
        let mut out = vec![];
        self.pending_cr = false;
        if !self.buf.is_empty() {
            let line = std::mem::take(&mut self.buf);
            self.line(&String::from_utf8_lossy(&line), &mut out);
        }
        self.line("", &mut out);
        out
    }

    fn line(&mut self, line: &str, out: &mut Vec<SseEvent>) {
        if self.failed {
            return;
        }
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
        let size = self.current.data.len()
            + self.current.event.as_ref().map_or(0, String::len)
            + self.current.id.as_ref().map_or(0, String::len);
        let next = match field {
            "data" => size + value.len() + usize::from(self.has_data),
            "event" => size - self.current.event.as_ref().map_or(0, String::len) + value.len(),
            "id" => size - self.current.id.as_ref().map_or(0, String::len) + value.len(),
            _ => return,
        };
        if next > MAX_EVENT {
            self.failed = true;
            return;
        }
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
    // 即使传输层一次给出大量短事件，也只解析一小段后让消费者排空。
    let body = body.flat_map(|item| {
        let mut item = Some(item);
        futures::stream::iter(std::iter::from_fn(move || match item.take()? {
            Ok(mut b) => {
                let part = b.split_to(b.len().min(65536));
                if !b.is_empty() {
                    item = Some(Ok(b));
                }
                Some(Ok(part))
            }
            Err(e) => Some(Err(e)),
        }))
    });
    futures::stream::unfold(
        (
            Box::pin(body),
            SseParser::new(),
            std::collections::VecDeque::new(),
            false,
        ),
        |(mut body, mut parser, mut queue, mut done)| async move {
            loop {
                if let Some(ev) = queue.pop_front() {
                    return Some((Ok(ev), (body, parser, queue, done)));
                }
                if parser.exceeded_limit() {
                    return Some((
                        Err("SSE 行或事件超出输入预算".into()),
                        (body, SseParser::new(), queue, true),
                    ));
                }
                if done {
                    return None;
                }
                match body.next().await {
                    Some(Ok(chunk)) => queue.extend(parser.feed(&chunk)),
                    Some(Err(_)) => {
                        done = true;
                        return Some((
                            Err("upstream_stream_read_error".into()),
                            (body, parser, queue, done),
                        ));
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
    fn batch_51_sse_all_line_endings_at_every_chunk_boundary() {
        let bytes =
            "event: go\rdata: 一\r\ndata: 二\r\rdata: three\n\ndata: four\r\n\r\n".as_bytes();
        for i in 0..=bytes.len() {
            let mut p = SseParser::new();
            let mut events = p.feed(&bytes[..i]);
            events.extend(p.feed(&[]));
            events.extend(p.feed(&bytes[i..]));
            assert_eq!(
                events.iter().map(|e| e.data.as_str()).collect::<Vec<_>>(),
                ["一\n二", "three", "four"],
                "切点 {i}"
            );
            assert_eq!(events[0].event.as_deref(), Some("go"));
            assert!(p.finish().is_empty());
        }
        let mut p = SseParser::new();
        assert_eq!(p.feed(b"data: a\r\r").len(), 1);
    }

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

    #[tokio::test]
    async fn oversized_fragment_and_multi_line_event_are_terminal() {
        for chunk in [
            vec![b'x'; 4 * 1024 * 1024 + 1],
            [b"data: ".as_slice(), &vec![b'x'; 1024 * 1024], b"\n"]
                .concat()
                .repeat(9),
        ] {
            let body = futures::stream::iter([
                Ok::<_, String>(Bytes::from(chunk)),
                Ok(Bytes::from_static(b"\n\ndata: ignored\n\n")),
            ]);
            let mut events = Box::pin(sse_stream(body));
            assert!(events.next().await.unwrap().is_err());
            assert!(events.next().await.is_none());
        }
    }

    #[test]
    fn finish_flushes() {
        let mut p = SseParser::new();
        assert!(p.feed(b"data: [DONE]").is_empty());
        assert_eq!(p.finish()[0].data, "[DONE]");
    }
}
