//! AWS event stream framing (`application/vnd.amazon.eventstream`), as Bedrock streams responses.
//!
//! Each message: total length (u32), headers length (u32), prelude CRC32, headers, payload,
//! message CRC32 — all big-endian. A header is a name (u8 length), a type byte and a value.

/// One decoded message.
#[derive(Debug, Clone, PartialEq)]
pub struct Message {
    pub headers: Vec<(String, HeaderValue)>,
    pub payload: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum HeaderValue {
    Bool(bool),
    Byte(i8),
    Short(i16),
    Int(i32),
    Long(i64),
    Bytes(Vec<u8>),
    String(String),
    Timestamp(i64),
    Uuid([u8; 16]),
}

impl Message {
    /// A string header's value.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find_map(|(k, v)| match v {
            HeaderValue::String(s) if k == name => Some(s.as_str()),
            _ => None,
        })
    }
}

/// Buffers bytes and yields complete messages.
#[derive(Default)]
pub struct Decoder {
    buf: Vec<u8>,
}

const MAX_MESSAGE: usize = 16 * 1024 * 1024;

fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_be_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

impl Decoder {
    pub fn push(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    /// The next complete message, `None` when more bytes are needed.
    pub fn next_message(&mut self) -> Result<Option<Message>, String> {
        if self.buf.len() < 12 {
            return Ok(None);
        }
        let total = u32_at(&self.buf, 0) as usize;
        let headers_len = u32_at(&self.buf, 4) as usize;
        if !(16..=MAX_MESSAGE).contains(&total) || headers_len > total - 16 {
            return Err(format!("Invalid event stream frame (length {total})"));
        }
        if crc32fast::hash(&self.buf[..8]) != u32_at(&self.buf, 8) {
            return Err("Event stream prelude checksum mismatch".into());
        }
        if self.buf.len() < total {
            return Ok(None);
        }
        let frame: Vec<u8> = self.buf.drain(..total).collect();
        if crc32fast::hash(&frame[..total - 4]) != u32_at(&frame, total - 4) {
            return Err("Event stream message checksum mismatch".into());
        }
        let end = 12usize.checked_add(headers_len).ok_or("事件流帧头过长")?;
        let headers = parse_headers(&frame[12..end])?;
        let payload = frame[end..total - 4].to_vec();
        Ok(Some(Message { headers, payload }))
    }
}

fn parse_headers(mut b: &[u8]) -> Result<Vec<(String, HeaderValue)>, String> {
    let bad = || "Truncated event stream header".to_string();
    let take = |b: &mut &[u8], n: usize| -> Result<Vec<u8>, String> {
        if b.len() < n {
            return Err(bad());
        }
        let (h, t) = b.split_at(n);
        *b = t;
        Ok(h.to_vec())
    };
    let mut out = vec![];
    while !b.is_empty() {
        let n = take(&mut b, 1)?[0] as usize;
        let name = String::from_utf8_lossy(&take(&mut b, n)?).into_owned();
        let kind = take(&mut b, 1)?[0];
        let value = match kind {
            0 => HeaderValue::Bool(true),
            1 => HeaderValue::Bool(false),
            2 => HeaderValue::Byte(take(&mut b, 1)?[0] as i8),
            3 => HeaderValue::Short(i16::from_be_bytes(take(&mut b, 2)?.try_into().unwrap())),
            4 => HeaderValue::Int(i32::from_be_bytes(take(&mut b, 4)?.try_into().unwrap())),
            5 => HeaderValue::Long(i64::from_be_bytes(take(&mut b, 8)?.try_into().unwrap())),
            6 | 7 => {
                let len = u16::from_be_bytes(take(&mut b, 2)?.try_into().unwrap()) as usize;
                let v = take(&mut b, len)?;
                if kind == 6 {
                    HeaderValue::Bytes(v)
                } else {
                    HeaderValue::String(String::from_utf8_lossy(&v).into_owned())
                }
            }
            8 => HeaderValue::Timestamp(i64::from_be_bytes(take(&mut b, 8)?.try_into().unwrap())),
            9 => HeaderValue::Uuid(take(&mut b, 16)?.try_into().unwrap()),
            other => return Err(format!("Unknown event stream header type {other}")),
        };
        out.push((name, value));
    }
    Ok(out)
}

/// Encode a message with string headers (tests and mock servers).
pub fn encode(headers: &[(&str, &str)], payload: &[u8]) -> Vec<u8> {
    let mut h = vec![];
    for (k, v) in headers {
        h.push(k.len() as u8);
        h.extend_from_slice(k.as_bytes());
        h.push(7);
        h.extend_from_slice(&(v.len() as u16).to_be_bytes());
        h.extend_from_slice(v.as_bytes());
    }
    let total = 16 + h.len() + payload.len();
    let mut out = vec![];
    out.extend_from_slice(&(total as u32).to_be_bytes());
    out.extend_from_slice(&(h.len() as u32).to_be_bytes());
    out.extend_from_slice(&crc32fast::hash(&out[..8]).to_be_bytes());
    out.extend_from_slice(&h);
    out.extend_from_slice(payload);
    out.extend_from_slice(&crc32fast::hash(&out).to_be_bytes());
    out
}

/// An event message as Bedrock sends it.
pub fn encode_event(event: &str, payload: &serde_json::Value) -> Vec<u8> {
    encode(
        &[
            (":event-type", event),
            (":content-type", "application/json"),
            (":message-type", "event"),
        ],
        payload.to_string().as_bytes(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_51_invalid_frame_lengths_rejected_before_crc_and_slicing() {
        for (total, headers) in [
            (0u32, 0u32),
            (15, 0),
            (16, 1),
            (16, u32::MAX),
            (MAX_MESSAGE as u32, u32::MAX),
            (u32::MAX, 0),
        ] {
            let mut d = Decoder::default();
            d.push(&total.to_be_bytes());
            d.push(&headers.to_be_bytes());
            d.push(&[0; 4]);
            assert!(d.next_message().unwrap_err().contains("length"));
        }
    }

    #[test]
    fn round_trips_and_splits_frames() {
        let mut bytes = encode_event("messageStart", &serde_json::json!({"role": "assistant"}));
        bytes.extend(encode(
            &[
                (":message-type", "exception"),
                (":exception-type", "throttlingException"),
            ],
            b"{}",
        ));
        let mut d = Decoder::default();
        // Fed one byte at a time.
        let mut got = vec![];
        for b in &bytes {
            d.push(&[*b]);
            while let Some(m) = d.next_message().unwrap() {
                got.push(m);
            }
        }
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].header(":event-type"), Some("messageStart"));
        assert_eq!(got[0].payload, br#"{"role":"assistant"}"#);
        assert_eq!(
            got[1].header(":exception-type"),
            Some("throttlingException")
        );
        let mut broken = encode_event("x", &serde_json::json!({}));
        let n = broken.len();
        broken[n - 6] ^= 1;
        let mut d = Decoder::default();
        d.push(&broken);
        assert!(d.next_message().is_err());
    }
}
