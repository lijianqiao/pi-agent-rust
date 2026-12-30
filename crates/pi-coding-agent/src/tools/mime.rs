//! Image type sniffing (port of `utils/mime.ts`): only formats models accept.

fn starts_with(b: &[u8], sig: &[u8]) -> bool {
    b.len() >= sig.len() && &b[..sig.len()] == sig
}
fn ascii_at(b: &[u8], off: usize, s: &str) -> bool {
    b.len() >= off + s.len() && &b[off..off + s.len()] == s.as_bytes()
}
fn u32be(b: &[u8], o: usize) -> u32 {
    u32::from_be_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn u32le(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

const PNG: [u8; 8] = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
pub const IMAGE_TYPE_SNIFF_BYTES: usize = 4100;

/// `image/jpeg|png|gif|webp|bmp` for supported images, `None` otherwise (incl. animated PNG).
pub fn detect_supported_image_mime_type(b: &[u8]) -> Option<&'static str> {
    if starts_with(b, &[0xff, 0xd8, 0xff]) {
        return if b.get(3) == Some(&0xf7) {
            None
        } else {
            Some("image/jpeg")
        };
    }
    if starts_with(b, &PNG) {
        let is_png = b.len() >= 16 && u32be(b, 8) == 13 && ascii_at(b, 12, "IHDR");
        return if is_png && !is_animated_png(b) {
            Some("image/png")
        } else {
            None
        };
    }
    if ascii_at(b, 0, "GIF87a") || ascii_at(b, 0, "GIF89a") {
        return Some("image/gif");
    }
    if ascii_at(b, 0, "RIFF") && ascii_at(b, 8, "WEBP") {
        return Some("image/webp");
    }
    if ascii_at(b, 0, "BM") && is_bmp(b) {
        return Some("image/bmp");
    }
    None
}

fn is_animated_png(b: &[u8]) -> bool {
    let mut off = 8usize;
    while off + 8 <= b.len() {
        let len = u32be(b, off) as usize;
        if ascii_at(b, off + 4, "acTL") {
            return true;
        }
        if ascii_at(b, off + 4, "IDAT") {
            return false;
        }
        let next = off + 8 + len + 4;
        if next <= off || next > b.len() {
            return false;
        }
        off = next;
    }
    false
}

fn is_bmp(b: &[u8]) -> bool {
    if b.len() < 26 {
        return false;
    }
    let declared = u32le(b, 2);
    let header = u32le(b, 14);
    declared >= 26 && matches!(header, 12 | 40 | 52 | 56 | 64 | 108 | 124)
}

pub fn detect_supported_image_mime_type_from_file(
    path: &std::path::Path,
) -> std::io::Result<Option<&'static str>> {
    sniff_image(&mut std::fs::File::open(path)?)
}

pub(super) fn sniff_image(f: &mut std::fs::File) -> std::io::Result<Option<&'static str>> {
    use std::io::{Read, Seek};
    let mut buf = vec![0u8; IMAGE_TYPE_SNIFF_BYTES];
    let mut n = 0;
    loop {
        let r = f.read(&mut buf[n..])?;
        if r == 0 {
            break;
        }
        n += r;
        if n == buf.len() {
            break;
        }
    }
    f.rewind()?;
    Ok(detect_supported_image_mime_type(&buf[..n]))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sniffs() {
        assert_eq!(
            detect_supported_image_mime_type(b"GIF89a...."),
            Some("image/gif")
        );
        assert_eq!(
            detect_supported_image_mime_type(&[0xff, 0xd8, 0xff, 0xe0]),
            Some("image/jpeg")
        );
        assert_eq!(detect_supported_image_mime_type(b"hello"), None);
    }
}
