//! 晚到的增量、终帧替换和签名与普通增量共享消息预算。
use super::{Content, CountBytes, StreamWriter, Value};
use crate::json_parse::parse_partial_json;

pub(crate) fn json_bytes(value: &(impl serde::Serialize + ?Sized)) -> usize {
    let mut n = CountBytes(0);
    if serde_json::to_writer(&mut n, value).is_err() {
        return usize::MAX;
    }
    n.0
}

impl StreamWriter {
    // 临时签名缓存也占用预算。移交给最终签名前释放对应的预留，避免多次计费。
    pub(crate) fn reserve_cache(&mut self, bytes: usize, reserved: &mut usize) -> bool {
        if !self.accept(bytes) {
            return false;
        }
        *reserved += bytes;
        true
    }

    pub(crate) fn release_cache(&mut self, reserved: &mut usize) {
        self.message_bytes = self.message_bytes.saturating_sub(std::mem::take(reserved));
    }

    pub(crate) fn append_closed_text(&mut self, index: usize, text: &str) {
        if !self.accept(text.len()) {
            return;
        }
        match self.partial.content.get_mut(index) {
            Some(Content::Text(t)) => t.text.push_str(text),
            Some(Content::Thinking(t)) => t.thinking.push_str(text),
            _ => {}
        }
    }

    pub(crate) fn replace_text(&mut self, index: usize, parts: &[&str], separator: &str) {
        let old = match self.partial.content.get(index) {
            Some(Content::Text(t)) => t.text.len(),
            Some(Content::Thinking(t)) => t.thinking.len(),
            _ => return,
        };
        let separators = separator
            .len()
            .saturating_mul(parts.len().saturating_sub(1));
        let len = parts
            .iter()
            .fold(separators, |n, s| n.saturating_add(s.len()));
        if !self.accept(len.saturating_sub(old)) {
            return;
        }
        match &mut self.partial.content[index] {
            Content::Text(t) => t.text = parts.join(separator),
            Content::Thinking(t) => t.thinking = parts.join(separator),
            _ => {}
        }
    }

    pub(crate) fn signature_at(
        &mut self,
        index: usize,
        bytes: usize,
        make: impl FnOnce() -> String,
    ) {
        let previous = match self.partial.content.get(index) {
            Some(Content::Text(t)) => &t.text_signature,
            Some(Content::Thinking(t)) => &t.thinking_signature,
            Some(Content::ToolCall(t)) => &t.thought_signature,
            _ => return,
        };
        if !self.accept(bytes.saturating_sub(previous.as_ref().map_or(0, String::len))) {
            return;
        }
        match &mut self.partial.content[index] {
            Content::Text(t) => t.text_signature = Some(make()),
            Content::Thinking(t) => t.thinking_signature = Some(make()),
            Content::ToolCall(t) => t.thought_signature = Some(make()),
            _ => {}
        }
    }

    pub(crate) fn thinking_signature_delta(&mut self, delta: &str) {
        let Some(index) = self.open_index() else {
            return;
        };
        if !self.accept(delta.len()) {
            return;
        }
        if let Content::Thinking(t) = &mut self.partial.content[index] {
            t.thinking_signature.get_or_insert_default().push_str(delta);
        }
    }

    pub(crate) fn tool_identity(
        &mut self,
        index: usize,
        id: Option<&str>,
        name: Option<&str>,
        namespace: Option<&str>,
    ) {
        let Some(Content::ToolCall(t)) = self.partial.content.get(index) else {
            return;
        };
        let id = id.filter(|_| t.id.is_empty());
        let name = name.filter(|_| t.name.is_empty());
        let extra = namespace
            .map_or(0, str::len)
            .saturating_sub(t.namespace.as_ref().map_or(0, String::len));
        if !self.accept(extra + id.map_or(0, str::len) + name.map_or(0, str::len)) {
            return;
        }
        if let Content::ToolCall(t) = &mut self.partial.content[index] {
            if let Some(v) = id {
                t.id = v.into();
            }
            if let Some(v) = name {
                t.name = v.into();
            }
            if let Some(v) = namespace {
                t.namespace = Some(v.into());
            }
        }
    }

    // 开放槽由普通流事件写入并计费；已关闭槽不再发事件，但必须先计费再扩大原文。
    pub(crate) fn tool_slot(&mut self, index: usize, raw: &mut String, text: &str, replace: bool) {
        if self.finished || (replace && raw == text) {
            return;
        }
        let open = self.open_index() == Some(index) && self.has_open_toolcall();
        if open {
            if !replace {
                self.toolcall_delta(text);
            } else if let Some(suffix) = text.strip_prefix(raw.as_str()) {
                self.toolcall_delta(suffix);
            } else {
                self.set_toolcall_json(text);
            }
            if self.finished {
                return;
            }
        } else if !self.accept(if replace {
            text.len().saturating_sub(raw.len())
        } else {
            text.len()
        }) {
            return;
        }
        if replace {
            raw.clear();
        }
        raw.push_str(text);
        if !open {
            if let Some(Content::ToolCall(t)) = self.partial.content.get_mut(index) {
                if let Some(v @ Value::Object(_)) = parse_partial_json(raw) {
                    t.arguments = v;
                }
            }
        }
    }

    // 自定义工具传输的是裸文本，实际参数还包括属性名、JSON 引号和转义字节。
    pub(crate) fn custom_slot(
        &mut self,
        index: usize,
        raw: &mut String,
        prop: &str,
        text: &str,
        replace: bool,
    ) {
        let Some(Content::ToolCall(t)) = self.partial.content.get(index) else {
            return;
        };
        let initial = t.arguments.get(prop).is_none();
        if !initial && replace && raw == text {
            return;
        }
        let overhead = if initial {
            json_bytes(prop).saturating_add(5)
        } else {
            0
        };
        let old = if replace { json_bytes(raw) } else { 2 };
        if !self.accept(overhead.saturating_add(json_bytes(text).saturating_sub(old))) {
            return;
        }
        if replace {
            raw.clear();
        }
        raw.push_str(text);
        if let Content::ToolCall(t) = &mut self.partial.content[index] {
            t.arguments = serde_json::json!({prop:raw});
        }
    }
}
