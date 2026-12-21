//! First prompt for non-interactive runs (port of `cli/initial-message.ts`).

use pi_ai::ImageContent;

#[derive(Debug, Default, Clone)]
pub struct InitialMessage {
    pub text: Option<String>,
    pub images: Vec<ImageContent>,
}

/// Join stdin, `@file` text and the first CLI message (which is removed from `messages`).
pub fn build_initial_message(
    messages: &mut Vec<String>,
    file_text: &str,
    file_images: Vec<ImageContent>,
    stdin_content: Option<&str>,
) -> InitialMessage {
    let mut parts: Vec<String> = Vec::new();
    if let Some(s) = stdin_content {
        parts.push(s.to_string());
    }
    if !file_text.is_empty() {
        parts.push(file_text.to_string());
    }
    if !messages.is_empty() {
        parts.push(messages.remove(0));
    }
    InitialMessage {
        text: (!parts.is_empty()).then(|| parts.concat()),
        images: file_images,
    }
}
