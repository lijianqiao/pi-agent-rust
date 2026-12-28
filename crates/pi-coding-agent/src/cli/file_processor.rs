//! `@file` arguments → text and image attachments (port of `cli/file-processor.ts`).

use crate::frontmatter::strip_bom;
use crate::image::prepare;
use crate::tools::mime::detect_supported_image_mime_type_from_file;
use crate::tools::path_utils::{resolve_path, resolve_read_path};
use base64::Engine;
use pi_ai::ImageContent;
use std::path::Path;

#[derive(Debug, Default, Clone)]
pub struct ProcessedFiles {
    pub text: String,
    pub images: Vec<ImageContent>,
}

/// Process `@file` arguments. `Err` holds the message to print before exiting with code 1.
pub fn process_file_arguments(file_args: &[String], cwd: &Path) -> Result<ProcessedFiles, String> {
    process_files(file_args, cwd, true)
}

pub fn process_files(
    file_args: &[String],
    cwd: &Path,
    auto_resize: bool,
) -> Result<ProcessedFiles, String> {
    let mut remaining = crate::input_limits::INPUT_BYTES;
    let mut out = ProcessedFiles::default();
    for arg in file_args {
        let resolved = resolve_read_path(arg, cwd);
        let abs = resolve_path(&resolved.to_string_lossy(), cwd);
        let shown = abs.display().to_string();
        let meta =
            std::fs::metadata(&abs).map_err(|_| format!("Error: File not found: {shown}"))?;
        if meta.len() == 0 {
            continue; // empty files are skipped
        }
        if !meta.is_file() || meta.len() > remaining as u64 {
            return Err(format!("附件不是普通文件或合计超过 32 MiB：{shown}"));
        }
        let bytes = std::fs::File::open(&abs)
            .and_then(|f| crate::input_limits::read_bytes(f, remaining))
            .map_err(|e| format!("Error: Could not read file {shown}: {e}"))?;
        remaining -= bytes.len();
        let mime = detect_supported_image_mime_type_from_file(&abs)
            .ok()
            .flatten();
        if let Some(mime) = mime {
            match prepare(&bytes, mime, auto_resize) {
                Err(message) => {
                    out.text
                        .push_str(&format!("<file name=\"{shown}\">{message}</file>\n"));
                }
                Ok(img) => {
                    out.images.push(ImageContent {
                        data: base64::engine::general_purpose::STANDARD.encode(&img.data),
                        mime_type: img.mime_type,
                    });
                    out.text.push_str(&format!(
                        "<file name=\"{shown}\">{}</file>\n",
                        img.hints.join("\n")
                    ));
                }
            }
        } else {
            let content = String::from_utf8_lossy(&bytes);
            out.text.push_str(&format!(
                "<file name=\"{shown}\">\n{}\n</file>\n",
                strip_bom(&content)
            ));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oversized_attachments_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let file = std::fs::File::create(dir.path().join("large.txt")).unwrap();
        file.set_len(32 * 1024 * 1024 + 1).unwrap();
        assert!(process_files(&["large.txt".into()], dir.path(), false).is_err());
    }

    #[test]
    fn image_file_respects_resize_setting() {
        let dir = tempfile::tempdir().unwrap();
        let args = ["capture.png".to_owned()];
        let path = dir.path().join(&args[0]);
        image::DynamicImage::new_rgba8(30, 3000)
            .save(&path)
            .unwrap();
        for (enabled, expected) in [(true, 2000), (false, 3000)] {
            let r = process_files(&args, dir.path(), enabled).unwrap();
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(&r.images[0].data)
                .unwrap();
            assert_eq!(image::load_from_memory(&bytes).unwrap().height(), expected);
            assert_eq!(r.text.contains("original 30x3000"), enabled);
        }
    }

    #[test]
    fn text_and_missing_files() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.txt"), "\u{feff}hello").unwrap();
        std::fs::write(dir.path().join("empty.txt"), "").unwrap();
        let r = process_file_arguments(&["a.txt".into(), "empty.txt".into()], dir.path()).unwrap();
        let p = dir.path().join("a.txt").display().to_string();
        assert_eq!(r.text, format!("<file name=\"{p}\">\nhello\n</file>\n"));
        let e = process_file_arguments(&["nope".into()], dir.path()).unwrap_err();
        assert!(e.starts_with("Error: File not found: "));
    }
}
