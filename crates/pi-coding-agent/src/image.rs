//! Image attachments shared by @file and the read tool.
use image::{
    codecs::jpeg::JpegEncoder, imageops::FilterType, DynamicImage, ImageDecoder, ImageFormat,
    ImageReader,
};
use std::io::Cursor;

const MAX_SIDE: u32 = 2000;
const MAX_BASE64: usize = 9 * 1024 * 1024 / 2;
const OMITTED: &str = "[Image omitted: could not be resized below the inline image size limit.]";

pub struct ProcessedImage {
    pub data: Vec<u8>,
    pub mime_type: String,
    pub hints: Vec<String>,
}

pub fn process_image(bytes: &[u8], mime: &str) -> Result<ProcessedImage, String> {
    prepare(bytes, mime, true)
}

pub fn prepare(bytes: &[u8], mime: &str, auto_resize: bool) -> Result<ProcessedImage, String> {
    let supported = matches!(
        mime,
        "image/png" | "image/jpeg" | "image/gif" | "image/webp"
    );
    let fits = |n: usize| n.div_ceil(3) * 4 < MAX_BASE64;
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|_| OMITTED)?;
    let mut decoder = reader.into_decoder().map_err(|_| OMITTED)?;
    let (w, h) = decoder.dimensions();
    if supported && (!auto_resize || (w.max(h) <= MAX_SIDE && fits(bytes.len()))) {
        return Ok(ProcessedImage {
            data: bytes.to_vec(),
            mime_type: mime.into(),
            hints: vec![],
        });
    }
    if decoder.total_bytes() > 256 * 1024 * 1024 {
        return Err(OMITTED.into());
    }
    let orientation = decoder.orientation().map_err(|_| OMITTED)?;
    let mut img = DynamicImage::from_decoder(decoder).map_err(|_| OMITTED)?;
    img.apply_orientation(orientation);
    let (w, h) = (img.width(), img.height());
    if auto_resize && w.max(h) > MAX_SIDE {
        img = img.resize(MAX_SIDE, MAX_SIDE, FilterType::Triangle);
    }
    loop {
        let mut data = Vec::new();
        img.write_to(&mut Cursor::new(&mut data), ImageFormat::Png)
            .map_err(|_| OMITTED)?;
        let mut format = "image/png";
        if auto_resize && !fits(data.len()) && !img.color().has_alpha() {
            data.clear();
            JpegEncoder::new_with_quality(&mut data, 80)
                .encode_image(&img)
                .map_err(|_| OMITTED)?;
            format = "image/jpeg";
        }
        if !auto_resize || fits(data.len()) {
            let mut hints = vec![];
            if format != mime {
                hints.push(format!("[Image converted from {mime} to {format}.]"));
            }
            let (x, y) = (img.width(), img.height());
            if (w, h) != (x, y) {
                hints.push(format!("[Image: original {w}x{h}, displayed at {x}x{y}. Multiply coordinates by {:.2} to map to original image.]", w as f64 / x as f64));
            }
            return Ok(ProcessedImage {
                data,
                mime_type: format.into(),
                hints,
            });
        }
        if img.width().max(img.height()) <= 1 {
            return Err(OMITTED.into());
        }
        img = img.resize(
            (img.width() * 3 / 4).max(1),
            (img.height() * 3 / 4).max(1),
            FilterType::Triangle,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resize_preserves_aspect_and_can_be_disabled() {
        let mut buf = Cursor::new(Vec::new());
        DynamicImage::new_rgba8(4000, 40)
            .write_to(&mut buf, ImageFormat::Png)
            .unwrap();
        let bytes = buf.into_inner();
        let small = process_image(&bytes, "image/png").unwrap();
        assert_eq!(image::load_from_memory(&small.data).unwrap().width(), 2000);
        assert!(small.hints[0].contains("2000x20"));
        assert!(small.hints[0].contains("2.00"));
        assert_eq!(prepare(&bytes, "image/png", false).unwrap().data, bytes);
        assert!(process_image(b"oops", "image/png").is_err());
    }
}
