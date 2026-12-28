//! 在读入阶段执行预算，不能依靠解析或输出截断来限制输入。
use std::io::{self, Read};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt};

pub const INPUT_BYTES: usize = 32 * 1024 * 1024;
pub const PROTOCOL_BYTES: usize = 16 * 1024 * 1024;

pub fn read_bytes(reader: impl Read, limit: usize) -> io::Result<Vec<u8>> {
    let mut data = Vec::new();
    reader.take(limit as u64 + 1).read_to_end(&mut data)?;
    if data.len() > limit {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("输入超出剩余预算（{limit} 字节）"),
        ));
    }
    Ok(data)
}

/// 不计 LF 或 CRLF；超限后调用方必须关闭流，不得把尾部解释成下一条命令。
pub async fn read_line(
    reader: &mut (impl AsyncBufRead + Unpin),
    limit: usize,
) -> io::Result<Option<Vec<u8>>> {
    let mut data = Vec::new();
    if reader
        .take(limit as u64 + 2)
        .read_until(b'\n', &mut data)
        .await?
        == 0
    {
        return Ok(None);
    }
    if data.last() == Some(&b'\n') {
        data.pop();
        if data.last() == Some(&b'\r') {
            data.pop();
        }
    }
    if data.len() > limit {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("协议行超过 {limit} 字节"),
        ));
    }
    Ok(Some(data))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn line_budget_counts_bytes_and_reports_io_errors() {
        for end in ["", "\n", "\r\n"] {
            for n in [7, 8, 9] {
                let data = format!("{}{end}", "x".repeat(n));
                let mut input = data.as_bytes();
                let result = read_line(&mut input, 8).await;
                if n > 8 {
                    assert!(result.is_err());
                } else {
                    assert_eq!(result.unwrap().unwrap().len(), n);
                    assert!(read_line(&mut input, 8).await.unwrap().is_none());
                }
            }
        }
        assert!(read_line(&mut "中文".as_bytes(), 5).await.is_err());
        assert!(read_bytes(&b"abc"[..], 2).is_err());
    }
}
