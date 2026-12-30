//! 暂存文件和原文件都通过已打开的描述符检查，不按路径重开。
use anyhow::{ensure, Result};
use std::{fs::File, os::fd::AsRawFd};

#[cfg(target_os = "linux")]
pub(super) fn preserve(source: &File, staged: &File) -> Result<()> {
    use std::os::unix::fs::MetadataExt;
    const KEY: &std::ffi::CStr = c"system.posix_acl_access";
    fn read(file: &File) -> std::io::Result<Vec<u8>> {
        // Linux 单个扩展属性最多 64 KiB，避免查询大小和读取之间的竞争。
        let mut data = vec![0u8; 65536];
        // SAFETY: 句柄有效，属性键以 NUL 结尾，缓冲区在调用期间可写且大小匹配。
        let n = unsafe {
            libc::fgetxattr(
                file.as_raw_fd(),
                KEY.as_ptr(),
                data.as_mut_ptr().cast(),
                data.len(),
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            return match err.raw_os_error() {
                Some(libc::ENODATA | libc::ENOTSUP) => Ok(Vec::new()),
                _ => Err(err),
            };
        }
        data.truncate(n as usize);
        Ok(data)
    }
    let acl = read(source).map_err(|e| anyhow::anyhow!("无法读取源文件访问 ACL：{e}"))?;
    if !acl.is_empty() {
        let (src, dst) = (source.metadata()?, staged.metadata()?);
        ensure!(
            (src.uid(), src.gid()) == (dst.uid(), dst.gid()),
            "无法保留 ACL 的属主或属组，拒绝替换"
        );
    }
    if read(staged)? != acl {
        // SAFETY: 句柄有效，属性来自同一文件系统，键和缓冲区均在调用期间有效。
        let rc = unsafe {
            if acl.is_empty() {
                // 暂存文件可能继承了目录的默认 ACL，不能据此给原文件增加访问者。
                libc::fremovexattr(staged.as_raw_fd(), KEY.as_ptr())
            } else {
                libc::fsetxattr(
                    staged.as_raw_fd(),
                    KEY.as_ptr(),
                    acl.as_ptr().cast(),
                    acl.len(),
                    0,
                )
            }
        };
        ensure!(
            rc == 0,
            "无法保留访问 ACL：{}",
            std::io::Error::last_os_error()
        );
        ensure!(read(staged)? == acl, "暂存文件访问 ACL 校验失败");
    }
    Ok(())
}

#[cfg(target_os = "macos")]
pub(super) fn preserve(source: &File, staged: &File) -> Result<()> {
    unsafe extern "C" {
        fn acl_get_fd(fd: libc::c_int) -> *mut libc::c_void;
        fn acl_free(acl: *mut libc::c_void) -> libc::c_int;
    }
    for file in [source, staged] {
        // SAFETY: 传入借用期间有效的文件描述符；系统分配的非空 ACL 仅释放一次。
        let acl = unsafe { acl_get_fd(file.as_raw_fd()) };
        if !acl.is_null() {
            // SAFETY: acl 为上面的系统调用返回的非空对象，尚未释放。
            unsafe { acl_free(acl) };
            anyhow::bail!("检测到 macOS 扩展 ACL，无法保证保留，拒绝替换");
        }
        let err = std::io::Error::last_os_error();
        ensure!(
            matches!(err.raw_os_error(), Some(libc::ENOENT | libc::ENOTSUP)),
            "无法检测文件 ACL：{err}"
        );
    }
    Ok(())
}
