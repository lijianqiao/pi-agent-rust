//! 普通文件写入先在同目录完成，提交前再次核对读取版本；不拆分硬链接。
use anyhow::{ensure, Result};
use std::fs::{File, OpenOptions};
use std::io::{Seek, Write};
use std::path::{Path, PathBuf};
use tokio_util::sync::CancellationToken;

pub(super) struct Snapshot {
    path: PathBuf,
    target: PathBuf,
    file: Option<File>,
    pub bytes: Vec<u8>,
}

fn check_file(file: &File) -> Result<()> {
    let meta = file.metadata()?;
    ensure!(
        meta.is_file() && !meta.permissions().readonly(),
        "只能写入可写普通文件"
    );
    #[cfg(unix)]
    let links = std::os::unix::fs::MetadataExt::nlink(&meta);
    #[cfg(windows)]
    let links = winapi_util::file::information(file)?.number_of_links();
    #[cfg(any(unix, windows))]
    ensure!(links == 1, "文件存在硬链接，拒绝替换以免拆分链接");
    Ok(())
}

impl Snapshot {
    pub fn open(path: &Path, create: bool) -> Result<Self> {
        let target = match path.symlink_metadata() {
            Ok(_) => path.canonicalize()?,
            Err(e) if create && e.kind() == std::io::ErrorKind::NotFound => {
                let parent = path
                    .parent()
                    .ok_or_else(|| anyhow::anyhow!("无效文件路径"))?
                    .canonicalize()?;
                let target = parent.join(
                    path.file_name()
                        .ok_or_else(|| anyhow::anyhow!("无效文件名"))?,
                );
                return Ok(Self {
                    path: path.to_owned(),
                    target,
                    file: None,
                    bytes: vec![],
                });
            }
            Err(e) => return Err(e.into()),
        };
        ensure!(target.is_file(), "只能写入普通文件");
        let file = OpenOptions::new().read(true).write(true).open(&target)?;
        check_file(&file)?;
        let bytes = crate::input_limits::read_bytes(&file, crate::input_limits::INPUT_BYTES)?;
        Ok(Self {
            path: path.to_owned(),
            target,
            file: Some(file),
            bytes,
        })
    }

    fn check_delete_path(path: &Path) -> Result<()> {
        ensure!(!path.symlink_metadata()?.is_symlink(), "拒绝删除符号链接");
        Ok(())
    }

    pub(super) fn for_delete(path: &Path) -> Result<Self> {
        Self::check_delete_path(path)?;
        Self::open(path, false)
    }

    /// 新增操作不能在预检后悄悄转换成替换已有文件。
    pub(super) fn new_exclusive(path: &Path) -> Result<Self> {
        let snapshot = Self::open(path, true)?;
        ensure!(snapshot.file.is_none(), "文件已存在，拒绝覆盖");
        Ok(snapshot)
    }

    pub fn commit(self, data: &[u8], cancel: &CancellationToken) -> Result<()> {
        ensure!(!cancel.is_cancelled(), "Operation aborted");
        let dir = self
            .target
            .parent()
            .ok_or_else(|| anyhow::anyhow!("无效目标目录"))?;
        let mut temp = tempfile::NamedTempFile::new_in(dir)?;
        for chunk in data.chunks(65536) {
            ensure!(!cancel.is_cancelled(), "Operation aborted");
            temp.write_all(chunk)?;
        }
        if let Some(mut file) = self.file {
            file.try_lock()
                .map_err(|_| anyhow::anyhow!("文件正在由其他进程修改，请重新读取"))?;
            check_file(&file)?;
            let identity = same_file::Handle::from_file(file.try_clone()?)?;
            file.rewind()?;
            ensure!(
                crate::input_limits::read_bytes(&file, self.bytes.len())? == self.bytes,
                "文件内容已变化，请重新读取"
            );
            temp.as_file()
                .set_permissions(file.metadata()?.permissions())?;
            temp.as_file().sync_all()?;
            ensure!(
                self.path.canonicalize()? == self.target
                    && identity == same_file::Handle::from_path(&self.target)?,
                "文件已被替换，请重新读取"
            );
            ensure!(!cancel.is_cancelled(), "Operation aborted");
            replace(temp, &self.target)?;
        } else {
            temp.as_file().sync_all()?;
            ensure!(!cancel.is_cancelled(), "Operation aborted");
            temp.persist_noclobber(self.target)?;
        }
        Ok(())
    }

    /// 删除前复核文件身份与内容未变化，避免删掉外部并发更新的文件。
    pub fn remove(self, cancel: &CancellationToken) -> Result<()> {
        ensure!(!cancel.is_cancelled(), "Operation aborted");
        let mut file = self
            .file
            .ok_or_else(|| anyhow::anyhow!("文件不存在，无法删除"))?;
        file.try_lock()
            .map_err(|_| anyhow::anyhow!("文件正在由其他进程修改，请重新读取"))?;
        check_file(&file)?;
        let identity = same_file::Handle::from_file(file.try_clone()?)?;
        file.rewind()?;
        ensure!(
            crate::input_limits::read_bytes(&file, self.bytes.len())? == self.bytes,
            "文件内容已变化，请重新读取"
        );
        ensure!(
            self.path.canonicalize()? == self.target
                && identity == same_file::Handle::from_path(&self.target)?,
            "文件已被替换，请重新读取"
        );
        Self::check_delete_path(&self.path)?;
        ensure!(!cancel.is_cancelled(), "Operation aborted");
        // 只移除用户指定的目录项，不使用解引用后的路径执行删除。
        std::fs::remove_file(&self.path)?;
        Ok(())
    }
}

#[cfg(not(windows))]
pub(crate) fn replace(file: tempfile::NamedTempFile, target: &Path) -> Result<()> {
    file.persist(target)?;
    Ok(())
}

#[cfg(windows)]
pub(crate) fn replace(file: tempfile::NamedTempFile, target: &Path) -> Result<()> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn ReplaceFileW(
            old: *const u16,
            new: *const u16,
            backup: *const u16,
            flags: u32,
            exclude: *mut std::ffi::c_void,
            reserved: *mut std::ffi::c_void,
        ) -> i32;
    }
    let wide = |p: &Path| {
        p.as_os_str()
            .encode_wide()
            .chain(Some(0))
            .collect::<Vec<_>>()
    };
    let temp = file.into_temp_path();
    let (old, new) = (wide(target), wide(&temp));
    // SAFETY: 两个 UTF-16 路径均以 NUL 结尾且在调用期间有效；不用备份，保留位为空。
    // 不使用 IGNORE_ACL_ERRORS，无法合并原有 ACL 时必须报告失败。
    if unsafe {
        ReplaceFileW(
            old.as_ptr(),
            new.as_ptr(),
            std::ptr::null(),
            0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    } == 0
    {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stale_cancelled_and_racing_writes_preserve_bytes() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("data");
        let cancel = CancellationToken::new();
        let new = Snapshot::open(&p, true).unwrap();
        std::fs::write(&p, b"one").unwrap();
        assert!(new.commit(b"two", &cancel).is_err());
        let old = Snapshot::open(&p, false).unwrap();
        std::fs::write(&p, b"two").unwrap();
        assert!(old.commit(b"bad", &cancel).is_err());
        let old = Snapshot::open(&p, false).unwrap();
        cancel.cancel();
        assert!(old.commit(b"bad", &cancel).is_err());
        assert_eq!(std::fs::read(&p).unwrap(), b"two");
        assert_eq!(std::fs::read_dir(d.path()).unwrap().count(), 1);
    }
}
