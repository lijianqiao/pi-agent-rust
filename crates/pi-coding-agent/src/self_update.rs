//! 内置自更新与交互模式启动版本检查。
//!
//! ## 实现流程
//! 1. **版本解析与比较**：内置极简 SemVer 2.0.0 解析器（兼容 `v` 前缀、预发布与构建元数据），避免额外引入依赖。
//! 2. **Release 查询与受控下载**：通过独立的 `reqwest::Client` 请求 GitHub Releases API；生产环境强制 HTTPS，
//!    并通过自定义重定向策略将域名限制在 `api.github.com`、`github.com` 与 `*.githubusercontent.com`，
//!    同时对元数据（1 MiB）和安装包（128 MiB）施加严格大小上限。
//! 3. **完整性校验**：同步下载同版本的 `SHA256SUMS.txt`，边流式写入临时文件边计算 SHA-256；校验不通过立即中止。
//! 4. **安全解压与原子替换**：仅提取归档内预期路径下的单个 `pi` / `pi.exe` 到当前可执行文件同目录的临时文件，
//!    拒绝路径穿越、符号链接与超限解压。Unix 上设置 `0755` 后原子 `rename`；Windows 上先将运行中的旧 exe
//!    移到独立备份，再安装新 exe。失败时回滚，仅为成功安装后仍被占用的备份登记清理标记。
//! 5. **24 小时更新检查缓存**：交互模式启动时在后台检查 `<agent_dir>/update-check.json`，缓存未过期直接比对，
//!    过期则以 5 秒超时异步查询并在发现新版本时通知界面，网络失败静默忽略。

use crate::cli_feedback::Progress;
use crate::config::{get_update_check_path, VERSION};
use anyhow::{anyhow, bail, ensure, Context, Result};
use futures::StreamExt;
use reqwest::{redirect, Client, Url};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::fmt;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::time::Duration;
use tempfile::NamedTempFile;

pub const DEFAULT_REPO: &str = "lijianqiao/pi-agent-rust";
pub const DEFAULT_API_BASE: &str = "https://api.github.com";
pub const CHECKSUMS_ASSET_NAME: &str = "SHA256SUMS.txt";
pub const UPDATE_CHECK_TTL_SECS: i64 = 24 * 60 * 60;
pub const ENV_DISABLE_UPDATE_CHECK: &str = "PI_DISABLE_UPDATE_CHECK";

const MAX_META_BYTES: usize = 1024 * 1024;
const MAX_ARCHIVE_BYTES: u64 = 128 * 1024 * 1024;
const MAX_REDIRECTS: usize = 5;
const CHECK_TIMEOUT: Duration = Duration::from_secs(5);
const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(60);

/// `pi self-update` 运行选项。
#[derive(Debug, Clone, Default)]
pub struct SelfUpdateOptions {
    pub check_only: bool,
    pub tag: Option<String>,
    pub force: bool,
}

/// 自更新执行结果（用于 CLI 打印与测试断言）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpdateOutcome {
    AlreadyUpToDate {
        current: String,
        latest: String,
    },
    UpdateAvailable {
        current: String,
        latest: String,
    },
    DowngradeAvailable {
        warning: String,
    },
    Updated {
        from: String,
        to: String,
        exe_path: PathBuf,
    },
}

/// 目标平台归档格式。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchiveKind {
    TarGz,
    Zip,
}

/// 与 `.github/workflows/release.yml` 对应的平台产物信息。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReleaseTarget {
    pub triple: &'static str,
    pub archive_ext: &'static str,
    pub bin_name: &'static str,
    pub legacy_bin_name: &'static str,
    pub kind: ArchiveKind,
}

impl ReleaseTarget {
    pub fn archive_name(&self, tag: &str) -> String {
        format!("pi-rs-{tag}-{}.{}", self.triple, self.archive_ext)
    }

    pub fn legacy_archive_name(&self, tag: &str) -> String {
        format!("pi-{tag}-{}.{}", self.triple, self.archive_ext)
    }

    pub fn expected_entry_path(&self, tag: &str) -> String {
        format!("pi-rs-{tag}-{}/{}", self.triple, self.bin_name)
    }

    pub fn legacy_entry_path(&self, tag: &str) -> String {
        format!("pi-{tag}-{}/{}", self.triple, self.legacy_bin_name)
    }
}

/// 识别当前编译目标对应的 Release 产物规格。
pub fn current_target() -> Option<ReleaseTarget> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
    {
        Some(ReleaseTarget {
            triple: "x86_64-unknown-linux-gnu",
            archive_ext: "tar.gz",
            bin_name: "pi-rs",
            legacy_bin_name: "pi",
            kind: ArchiveKind::TarGz,
        })
    }
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        Some(ReleaseTarget {
            triple: "x86_64-pc-windows-msvc",
            archive_ext: "zip",
            bin_name: "pi-rs.exe",
            legacy_bin_name: "pi.exe",
            kind: ArchiveKind::Zip,
        })
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        Some(ReleaseTarget {
            triple: "aarch64-apple-darwin",
            archive_ext: "tar.gz",
            bin_name: "pi-rs",
            legacy_bin_name: "pi",
            kind: ArchiveKind::TarGz,
        })
    }
    #[cfg(not(any(
        all(target_os = "linux", target_arch = "x86_64", target_env = "gnu"),
        all(target_os = "windows", target_arch = "x86_64"),
        all(target_os = "macos", target_arch = "aarch64"),
    )))]
    {
        None
    }
}

/// 是否通过环境变量关闭了交互模式自动检查。
pub fn is_update_check_disabled_by_env() -> bool {
    std::env::var(ENV_DISABLE_UPDATE_CHECK)
        .ok()
        .is_some_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
}

/// 极简 SemVer 2.0.0 版本结构（用于比较发行版新旧，不引入额外依赖）。
#[derive(Debug, Clone, Eq)]
pub struct SemVer {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
    pre: Vec<PreId>,
    build: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PreId {
    Num(u64),
    Alpha(String),
}

impl Ord for PreId {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (PreId::Num(a), PreId::Num(b)) => a.cmp(b),
            (PreId::Num(_), PreId::Alpha(_)) => Ordering::Less,
            (PreId::Alpha(_), PreId::Num(_)) => Ordering::Greater,
            (PreId::Alpha(a), PreId::Alpha(b)) => a.cmp(b),
        }
    }
}

impl PartialOrd for PreId {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl SemVer {
    pub fn parse(raw: &str) -> Result<Self> {
        let s = raw.trim();
        let s = s.strip_prefix('v').unwrap_or(s);
        ensure!(!s.is_empty(), "Invalid version: {raw}");
        // 标签和归档名保留构建元数据，只有比较版本优先级时忽略它。
        let (without_build, build) = match s.split_once('+') {
            Some((a, b)) => (a, Some(b)),
            None => (s, None),
        };
        if let Some(b) = build {
            ensure!(
                !b.is_empty()
                    && b.split('.').all(|part| {
                        !part.is_empty()
                            && part.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-')
                    }),
                "Invalid build metadata in version: {raw}"
            );
        }
        let (core, pre_str) = match without_build.split_once('-') {
            Some((a, b)) => (a, Some(b)),
            None => (without_build, None),
        };
        let parts: Vec<&str> = core.split('.').collect();
        ensure!(parts.len() == 3, "Invalid version: {raw}");
        let parse_num = |p: &str| -> Result<u64> {
            ensure!(
                !p.is_empty()
                    && p.bytes().all(|c| c.is_ascii_digit())
                    && !(p.len() > 1 && p.starts_with('0')),
                "Invalid version: {raw}"
            );
            p.parse::<u64>()
                .with_context(|| format!("Invalid version: {raw}"))
        };
        let major = parse_num(parts[0])?;
        let minor = parse_num(parts[1])?;
        let patch = parse_num(parts[2])?;

        let mut pre = Vec::new();
        if let Some(ps) = pre_str {
            ensure!(!ps.is_empty(), "Invalid prerelease in version: {raw}");
            for part in ps.split('.') {
                ensure!(
                    !part.is_empty()
                        && part.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-'),
                    "Invalid prerelease in version: {raw}"
                );
                if part.bytes().all(|c| c.is_ascii_digit()) {
                    ensure!(
                        !(part.len() > 1 && part.starts_with('0')),
                        "Invalid numeric prerelease in version: {raw}"
                    );
                    pre.push(PreId::Num(part.parse::<u64>()?));
                } else {
                    pre.push(PreId::Alpha(part.to_owned()));
                }
            }
        }
        Ok(Self {
            major,
            minor,
            patch,
            pre,
            build: build.map(str::to_owned),
        })
    }

    pub fn tag(&self) -> String {
        format!("v{self}")
    }
}

impl fmt::Display for SemVer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)?;
        if !self.pre.is_empty() {
            f.write_str("-")?;
            for (i, id) in self.pre.iter().enumerate() {
                if i > 0 {
                    f.write_str(".")?;
                }
                match id {
                    PreId::Num(n) => write!(f, "{n}")?,
                    PreId::Alpha(s) => f.write_str(s)?,
                }
            }
        }
        if let Some(build) = &self.build {
            write!(f, "+{build}")?;
        }
        Ok(())
    }
}

impl PartialEq for SemVer {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Ord for SemVer {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.major, self.minor, self.patch)
            .cmp(&(other.major, other.minor, other.patch))
            .then_with(|| match (self.pre.is_empty(), other.pre.is_empty()) {
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Greater,
                (false, true) => Ordering::Less,
                (false, false) => self.pre.cmp(&other.pre),
            })
    }
}

impl PartialOrd for SemVer {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// 端点配置（生产固定指向 GitHub，测试注入本地 `127.0.0.1` 模拟服务器）。
#[derive(Debug, Clone)]
struct UpdateEndpoint {
    api_base: String,
    repo: String,
    allow_http_host: Option<String>,
}

impl Default for UpdateEndpoint {
    fn default() -> Self {
        Self {
            api_base: DEFAULT_API_BASE.to_owned(),
            repo: DEFAULT_REPO.to_owned(),
            allow_http_host: None,
        }
    }
}

impl UpdateEndpoint {
    fn release_url(&self, tag: Option<&str>) -> String {
        let base = self.api_base.trim_end_matches('/');
        match tag {
            Some(t) => format!("{base}/repos/{}/releases/tags/{t}", self.repo),
            None => format!("{base}/repos/{}/releases/latest", self.repo),
        }
    }
}

/// 检查 URL 是否属于受信任的 GitHub Release 域名与协议。
fn is_allowed_release_url(url: &Url, allow_http_host: Option<&str>) -> bool {
    if let Some(expected_host) = allow_http_host {
        return matches!(url.scheme(), "http" | "https") && url.host_str() == Some(expected_host);
    }
    if url.scheme() != "https" {
        return false;
    }
    let Some(host) = url.host_str() else {
        return false;
    };
    let host = host.to_ascii_lowercase();
    host == "api.github.com"
        || host == "github.com"
        || (host.ends_with(".githubusercontent.com") && host.len() > ".githubusercontent.com".len())
}

fn build_http_client(timeout: Duration, allow_http_host: Option<String>) -> Result<Client> {
    let policy_host = allow_http_host.clone();
    let policy = redirect::Policy::custom(move |attempt| {
        if attempt.previous().len() >= MAX_REDIRECTS {
            return attempt.error("Too many redirects while downloading release");
        }
        if !is_allowed_release_url(attempt.url(), policy_host.as_deref()) {
            let host = attempt.url().host_str().unwrap_or("<unknown>").to_owned();
            return attempt.error(format!("Blocked redirect to untrusted host: {host}"));
        }
        attempt.follow()
    });
    let mut builder = Client::builder()
        .user_agent(pi_ai::provider::user_agent(DEFAULT_API_BASE))
        .connect_timeout(Duration::from_secs(10))
        .timeout(timeout)
        .redirect(policy);
    if allow_http_host.is_some() {
        builder = builder.no_proxy();
    }
    Ok(builder.build()?)
}

#[derive(Debug, Deserialize)]
struct GitHubRelease {
    tag_name: String,
    #[serde(default)]
    assets: Vec<GitHubAsset>,
}

#[derive(Debug, Deserialize)]
struct GitHubAsset {
    name: String,
    browser_download_url: String,
}

async fn fetch_bounded_bytes(
    client: &Client,
    url: &str,
    allow_http_host: Option<&str>,
    max_bytes: usize,
    accept: &str,
) -> Result<Vec<u8>> {
    let parsed = Url::parse(url).with_context(|| format!("Invalid release URL: {url}"))?;
    ensure!(
        is_allowed_release_url(&parsed, allow_http_host),
        "Refusing to request untrusted release URL: {}",
        parsed.host_str().unwrap_or("<unknown>")
    );
    let resp = client.get(parsed).header("Accept", accept).send().await?;
    let status = resp.status();
    if status.as_u16() == 403 || status.as_u16() == 429 {
        bail!("GitHub API rate limit reached (HTTP {status}). Please try again later.");
    }
    if status.as_u16() == 404 {
        bail!("Release not found on GitHub (HTTP 404).");
    }
    ensure!(status.is_success(), "GitHub returned HTTP {status}");
    if let Some(len) = resp.content_length() {
        ensure!(
            len <= max_bytes as u64,
            "Response exceeds size limit ({max_bytes} bytes)"
        );
    }
    let mut buf = Vec::new();
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        ensure!(
            buf.len().saturating_add(chunk.len()) <= max_bytes,
            "Response exceeds size limit ({max_bytes} bytes)"
        );
        buf.extend_from_slice(&chunk);
    }
    Ok(buf)
}

async fn fetch_release(
    client: &Client,
    endpoint: &UpdateEndpoint,
    tag: Option<&str>,
) -> Result<GitHubRelease> {
    let url = endpoint.release_url(tag);
    let bytes = fetch_bounded_bytes(
        client,
        &url,
        endpoint.allow_http_host.as_deref(),
        MAX_META_BYTES,
        "application/vnd.github+json",
    )
    .await?;
    serde_json::from_slice(&bytes).context("Failed to parse GitHub release metadata")
}

/// 下载归档到临时文件，并流式计算其 SHA-256 十六进制摘要。
async fn download_archive_with_sha256(
    client: &Client,
    url: &str,
    allow_http_host: Option<&str>,
    max_bytes: u64,
) -> Result<(NamedTempFile, String)> {
    let parsed = Url::parse(url).with_context(|| format!("Invalid asset URL: {url}"))?;
    ensure!(
        is_allowed_release_url(&parsed, allow_http_host),
        "Refusing to download asset from untrusted host: {}",
        parsed.host_str().unwrap_or("<unknown>")
    );
    let resp = client
        .get(parsed)
        .header("Accept", "application/octet-stream")
        .send()
        .await?;
    let status = resp.status();
    ensure!(
        status.is_success(),
        "Failed to download release archive (HTTP {status})"
    );
    if let Some(len) = resp.content_length() {
        ensure!(
            len <= max_bytes,
            "Release archive exceeds size limit ({max_bytes} bytes)"
        );
    }

    let size = resp
        .content_length()
        .map(|n| format!(" / {:.1}", n as f64 / 1e6))
        .unwrap_or_default();
    let progress = Progress::new("Downloading update…");
    let mut last = 0;
    let temp = NamedTempFile::new().context("Failed to create temporary download file")?;
    let mut async_file = tokio::fs::File::from_std(temp.reopen()?);
    let mut hasher = Sha256::new();
    let mut total: u64 = 0;
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        total = total.saturating_add(chunk.len() as u64);
        ensure!(
            total <= max_bytes,
            "Release archive exceeds size limit ({max_bytes} bytes)"
        );
        if total - last >= 131072 {
            last = total;
            progress.update(format!(
                "Downloading update… {:.1}{size} MB",
                total as f64 / 1e6
            ));
        }
        hasher.update(&chunk);
        tokio::io::AsyncWriteExt::write_all(&mut async_file, &chunk).await?;
    }
    tokio::io::AsyncWriteExt::flush(&mut async_file).await?;
    drop(async_file);

    let digest = format!("{:x}", hasher.finalize());
    Ok((temp, digest))
}

/// 从 `SHA256SUMS.txt` 中解析目标归档的期望 SHA-256 摘要。
pub fn parse_sha256sums(content: &str, archive_name: &str) -> Result<String> {
    let mut found = None;
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.splitn(2, char::is_whitespace);
        let Some(hash) = parts.next() else { continue };
        let Some(rest) = parts.next() else { continue };
        let file = rest.trim().trim_start_matches('*').trim_start_matches("./");
        if file == archive_name {
            ensure!(
                hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()),
                "Invalid SHA-256 entry for {archive_name}"
            );
            ensure!(
                found.is_none(),
                "Duplicate SHA-256 entry for {archive_name}"
            );
            found = Some(hash.to_ascii_lowercase());
        }
    }
    found.ok_or_else(|| anyhow!("Checksum for {archive_name} not found in {CHECKSUMS_ASSET_NAME}"))
}

fn normalize_archive_entry_path(path: &Path) -> Option<String> {
    let mut segments = Vec::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(s) => segments.push(s.to_str()?),
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    if segments.is_empty() {
        None
    } else {
        Some(segments.join("/"))
    }
}

fn copy_bounded(reader: &mut dyn Read, writer: &mut dyn Write, max_bytes: u64) -> Result<u64> {
    let mut limited = reader.take(max_bytes.saturating_add(1));
    let copied = std::io::copy(&mut limited, writer)?;
    ensure!(
        copied <= max_bytes,
        "Extracted binary exceeds size limit ({max_bytes} bytes)"
    );
    ensure!(copied > 0, "Extracted binary is empty");
    writer.flush()?;
    Ok(copied)
}

/// 从已校验的归档中仅提取预期路径下的可执行文件到 `dest_dir` 内的临时文件。
fn extract_binary_to_dir(
    archive_path: &Path,
    kind: ArchiveKind,
    expected_entry: &str,
    dest_dir: &Path,
    max_bytes: u64,
) -> Result<NamedTempFile> {
    let mut staged = NamedTempFile::new_in(dest_dir).with_context(|| {
        format!(
            "Cannot write to installation directory {}. Check permissions or update manually.",
            dest_dir.display()
        )
    })?;
    match kind {
        ArchiveKind::TarGz => {
            let file = std::fs::File::open(archive_path)?;
            let decoder = flate2::read::GzDecoder::new(file);
            let mut archive = tar::Archive::new(
                decoder.take(max_bytes.saturating_mul(2).saturating_add(1024 * 1024)),
            );
            for (idx, entry) in archive.entries()?.enumerate() {
                ensure!(idx < 4096, "Too many archive entries");
                let mut entry = entry?;
                let path = entry.path()?;
                let Some(norm) = normalize_archive_entry_path(&path) else {
                    continue;
                };
                if norm != expected_entry {
                    continue;
                }
                ensure!(
                    entry.header().entry_type().is_file(),
                    "Refusing to extract non-regular file {expected_entry}"
                );
                copy_bounded(&mut entry, staged.as_file_mut(), max_bytes)?;
                return Ok(staged);
            }
            bail!("Binary {expected_entry} not found in archive");
        }
        ArchiveKind::Zip => {
            let file = std::fs::File::open(archive_path)?;
            let mut archive = zip::ZipArchive::new(file)?;
            ensure!(archive.len() <= 4096, "Too many archive entries");
            for i in 0..archive.len() {
                let mut entry = archive.by_index(i)?;
                let Some(enclosed) = entry.enclosed_name() else {
                    continue;
                };
                let Some(norm) = normalize_archive_entry_path(&enclosed) else {
                    continue;
                };
                if norm != expected_entry {
                    continue;
                }
                ensure!(
                    entry.is_file() && !entry.is_symlink(),
                    "Refusing to extract non-regular file {expected_entry}"
                );
                copy_bounded(&mut entry, staged.as_file_mut(), max_bytes)?;
                return Ok(staged);
            }
            bail!("Binary {expected_entry} not found in archive");
        }
    }
}

/// 将同目录下的临时二进制替换到 `exe_path`。
fn replace_executable(exe_path: &Path, staged: NamedTempFile) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(staged.path(), std::fs::Permissions::from_mode(0o755))?;
        staged.persist(exe_path).map_err(|e| {
            anyhow!(
                "Failed to replace {}: {}. Check permissions or update manually.",
                exe_path.display(),
                e.error
            )
        })?;
        Ok(())
    }
    #[cfg(windows)]
    {
        let mut name = exe_path
            .file_name()
            .context("无法确定当前程序文件名")?
            .to_owned();
        name.push(format!(".pi-rs-update.{}.old", uuid::Uuid::new_v4()));
        let backup = exe_path.with_file_name(name);
        let original = same_file::Handle::from_path(exe_path)?;
        std::fs::rename(exe_path, &backup).context("无法为当前程序创建更新备份")?;
        if let Err(err) = staged.persist_noclobber(exe_path) {
            ensure!(
                !exe_path.try_exists()? && same_file::Handle::from_path(&backup)? == original,
                "Installation target changed. Backup kept at {}",
                backup.display()
            );
            std::fs::rename(&backup, exe_path).with_context(|| {
                format!(
                    "安装失败（{}），无法回滚，原程序保留在 {}",
                    err.error,
                    backup.display()
                )
            })?;
            bail!("安装失败，已恢复原程序：{}", err.error);
        }
        // 只有安装成功才允许清理旧程序。未完成的更新保留备份以便手动恢复。
        if std::fs::remove_file(&backup).is_err() {
            let _ = std::fs::File::create_new(backup.with_extension("cleanup"));
        }
        Ok(())
    }
}

/// 仅清理 Windows 更新成功后记录的备份，保留所有来源不明的 .old 文件。
pub async fn cleanup_old_binary() {
    #[cfg(windows)]
    let _ = tokio::task::spawn_blocking(|| {
        let Ok(exe) = std::env::current_exe() else {
            return;
        };
        let exe = std::fs::canonicalize(&exe).unwrap_or(exe);
        cleanup_old_binary_at(&exe);
        // 没有成功标记的备份不自动执行、恢复或删除。原路径丢失时需从文档手工恢复。
        let unmarked = update_files(&exe, ".old").into_iter().find(|path| {
            !path
                .with_extension("cleanup")
                .symlink_metadata()
                .is_ok_and(|m| m.is_file())
        });
        if let Some(path) = unmarked {
            let _ = writeln!(
                std::io::stderr(),
                "警告：发现未标记的更新备份 {}。请核实来源及当前版本；如需恢复，\
                 请关闭所有实例，确认原程序路径空缺后再手动改回原名，勿覆盖现有文件。",
                path.display()
            );
        }
    })
    .await;
}

#[cfg(windows)]
pub(crate) fn backup_markers(exe_path: &Path) -> Vec<PathBuf> {
    update_files(exe_path, ".cleanup")
}

#[cfg(windows)]
fn update_files(exe_path: &Path, suffix: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Some(parent) = exe_path.parent() else {
        return out;
    };
    let Some(base) = exe_path.file_name().and_then(|n| n.to_str()) else {
        return out;
    };
    let prefix = format!("{base}.pi-rs-update.");
    let Ok(entries) = std::fs::read_dir(parent) else {
        return out;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(id) = name
            .to_str()
            .and_then(|n| n.strip_prefix(&prefix))
            .and_then(|n| n.strip_suffix(suffix))
        else {
            continue;
        };
        if !uuid::Uuid::try_parse(id).is_ok_and(|u| u.to_string() == id)
            || !entry.file_type().is_ok_and(|t| t.is_file())
        {
            continue;
        }
        out.push(entry.path());
    }
    out
}

#[cfg(windows)]
fn cleanup_old_binary_at(exe_path: &Path) {
    for marker in backup_markers(exe_path) {
        match std::fs::remove_file(marker.with_extension("old")) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => continue,
            _ => {
                let _ = std::fs::remove_file(marker);
            }
        }
    }
}

/// `<agent_dir>/update-check.json` 缓存格式。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
struct UpdateCheckCache {
    checked_at: i64,
    latest_version: String,
}

fn read_cache(path: &Path) -> Option<UpdateCheckCache> {
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

fn write_cache_atomic(path: &Path, latest_version: &str, now_secs: i64) {
    let Some(parent) = path.parent() else {
        return;
    };
    if std::fs::create_dir_all(parent).is_err() {
        return;
    }
    let payload = UpdateCheckCache {
        checked_at: now_secs,
        latest_version: latest_version.to_owned(),
    };
    let Ok(bytes) = serde_json::to_vec_pretty(&payload) else {
        return;
    };
    let Ok(mut tmp) = NamedTempFile::new_in(parent) else {
        return;
    };
    if tmp.write_all(&bytes).is_ok() && tmp.flush().is_ok() {
        let _ = tmp.persist(path);
    }
}

fn is_newer(current: &str, candidate: &str) -> bool {
    match (SemVer::parse(current), SemVer::parse(candidate)) {
        (Ok(c), Ok(l)) => l > c,
        _ => false,
    }
}

/// 交互模式启动时的后台版本检查：优先命中 24 小时本地缓存，网络异常静默返回 `None`。
pub async fn check_for_update_background(agent_dir: PathBuf) -> Option<String> {
    check_for_update_with(
        &agent_dir,
        VERSION,
        &UpdateEndpoint::default(),
        chrono::Utc::now().timestamp(),
    )
    .await
}

async fn check_for_update_with(
    agent_dir: &Path,
    current_version: &str,
    endpoint: &UpdateEndpoint,
    now_secs: i64,
) -> Option<String> {
    let cache_path = get_update_check_path(agent_dir);
    let read_path = cache_path.clone();
    if let Ok(Some(cache)) = tokio::task::spawn_blocking(move || read_cache(&read_path)).await {
        let age = now_secs - cache.checked_at;
        if (0..UPDATE_CHECK_TTL_SECS).contains(&age) {
            return is_newer(current_version, &cache.latest_version)
                .then_some(cache.latest_version);
        }
    }

    let client = build_http_client(CHECK_TIMEOUT, endpoint.allow_http_host.clone()).ok()?;
    let release = fetch_release(&client, endpoint, None).await.ok()?;
    let latest = SemVer::parse(&release.tag_name).ok()?.to_string();
    let write_path = cache_path;
    let latest_for_cache = latest.clone();
    let _ = tokio::task::spawn_blocking(move || {
        write_cache_atomic(&write_path, &latest_for_cache, now_secs);
    })
    .await;
    is_newer(current_version, &latest).then_some(latest)
}

/// 执行 `pi self-update` CLI 入口，返回退出码（0 成功，1 失败）。
pub async fn run_cli(opts: SelfUpdateOptions, agent_dir: &Path) -> i32 {
    let exe_path = match std::env::current_exe() {
        Ok(p) => std::fs::canonicalize(&p).unwrap_or(p),
        Err(e) => {
            eprintln!("Failed to locate current pi-rs executable: {e}");
            return 1;
        }
    };
    let Some(target) = current_target() else {
        eprintln!(
            "No prebuilt release binary is available for this platform.\n\
             Update from source with:\n  cargo install --locked --git https://github.com/{DEFAULT_REPO}.git pi-coding-agent --force"
        );
        return 1;
    };
    match perform_update(
        &opts,
        VERSION,
        target,
        &exe_path,
        agent_dir,
        &UpdateEndpoint::default(),
        verify_manifest,
    )
    .await
    {
        Ok(UpdateOutcome::AlreadyUpToDate { current, latest }) => {
            if opts.tag.is_some() {
                println!("当前版本 v{current}，指定版本 v{latest}。");
            } else {
                println!("pi-rs v{current} is already up to date (latest: v{latest}).");
            }
            0
        }
        Ok(UpdateOutcome::UpdateAvailable { current, latest }) => {
            if opts.tag.is_some() {
                println!("当前版本 v{current}，指定版本 v{latest}。运行 `pi-rs self-update --tag v{latest}` 安装。");
            } else {
                println!("Update available: v{current} -> v{latest}. Run `pi-rs self-update` to install.");
            }
            0
        }
        Ok(UpdateOutcome::DowngradeAvailable { warning }) => {
            println!("{warning}");
            0
        }
        Ok(UpdateOutcome::Updated { from, to, exe_path }) => {
            println!("Updated pi-rs: v{from} -> v{to} ({}).", exe_path.display());
            0
        }
        Err(e) => {
            eprintln!("Self-update failed: {e}");
            1
        }
    }
}

/// 首次信任来自用户独立安装的 GitHub CLI 和其 Sigstore 信任根。
/// 必须同时约束仓库、发布工作流和标签；--force 不能跳过此步骤。
async fn verify_manifest(bytes: Vec<u8>, tag: String) -> Result<()> {
    use std::process::Stdio;
    let text = std::str::from_utf8(&bytes)?;
    for script in ["install.ps1", "install.sh"] {
        parse_sha256sums(text, script)?;
    }
    let dir = tempfile::tempdir()?;
    let manifest = dir.path().join(CHECKSUMS_ASSET_NAME);
    std::fs::write(&manifest, bytes)?;
    let gh = std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default())
        .filter(|p| p.is_absolute())
        .map(|p| p.join(if cfg!(windows) { "gh.exe" } else { "gh" }))
        .find(|p| p.is_file())
        .context("需要独立安装支持 attestation verify 的 GitHub CLI，未执行更新")?;
    let mut command = tokio::process::Command::new(gh);
    command
        .current_dir(dir.path())
        .args([
            "attestation",
            "verify",
            CHECKSUMS_ASSET_NAME,
            "--repo",
            DEFAULT_REPO,
            "--signer-workflow",
            &format!("{DEFAULT_REPO}/.github/workflows/release.yml"),
            "--source-ref",
            &format!("refs/tags/{tag}"),
        ])
        .env("GH_HOST", "github.com")
        .env("GH_PROMPT_DISABLED", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    let status = tokio::time::timeout(DOWNLOAD_TIMEOUT, command.status())
        .await
        .context("发布证明验证超时")??;
    ensure!(
        status.success(),
        "无法验证发布清单来源。请检查 GitHub CLI、登录状态和发布证明；未执行安装"
    );
    Ok(())
}

async fn perform_update<F: std::future::Future<Output = Result<()>>>(
    opts: &SelfUpdateOptions,
    current_version: &str,
    target: ReleaseTarget,
    exe_path: &Path,
    agent_dir: &Path,
    endpoint: &UpdateEndpoint,
    verify_provenance: impl FnOnce(Vec<u8>, String) -> F,
) -> Result<UpdateOutcome> {
    let current = SemVer::parse(current_version)?;
    let requested_tag = match &opts.tag {
        Some(raw) => Some(SemVer::parse(raw)?.tag()),
        None => None,
    };

    let client = build_http_client(DOWNLOAD_TIMEOUT, endpoint.allow_http_host.clone())?;
    let check = Progress::new("Checking for updates…");
    let release = fetch_release(&client, endpoint, requested_tag.as_deref()).await?;
    drop(check);
    if let Some(tag) = &requested_tag {
        ensure!(
            release.tag_name == *tag,
            "GitHub 返回的发行标签与指定标签 {tag} 不符"
        );
    }
    let target_ver = SemVer::parse(&release.tag_name)
        .with_context(|| format!("Invalid release tag from GitHub: {}", release.tag_name))?;
    let target_tag = target_ver.tag();
    let cache_path = get_update_check_path(agent_dir);
    let now_secs = chrono::Utc::now().timestamp();

    // 查询的是最新发行版时顺手刷新本地缓存，避免已更新后交互模式仍显示过期提示。
    let update_cache = |ver: String| {
        let p = cache_path.clone();
        async move {
            let _ =
                tokio::task::spawn_blocking(move || write_cache_atomic(&p, &ver, now_secs)).await;
        }
    };

    if target_ver < current && (requested_tag.is_some() || opts.force) {
        let mut warning = format!("目标版本 {target_tag} 低于当前版本 v{current}。");
        if target_ver < SemVer::parse("0.1.3")? {
            warning.push_str("降级到 v0.1.3 之前的版本将改用 ~/.pi/agent，可能与原版 pi 共用配置，且不再支持 self-update。恢复新版需手动安装。");
        }
        if opts.check_only || !opts.force {
            warning.push_str(&format!(
                "确认降级请运行 pi-rs self-update --tag {target_tag} --force。"
            ));
            if opts.check_only {
                return Ok(UpdateOutcome::DowngradeAvailable { warning });
            }
            bail!("{warning}");
        }
        eprintln!("警告：{warning}");
    }

    let different_build =
        requested_tag.is_some() && target_ver == current && target_ver.build != current.build;
    if opts.check_only {
        if requested_tag.is_none() {
            update_cache(target_ver.to_string()).await;
        }
        return if target_ver > current || different_build {
            Ok(UpdateOutcome::UpdateAvailable {
                current: current.to_string(),
                latest: target_ver.to_string(),
            })
        } else {
            Ok(UpdateOutcome::AlreadyUpToDate {
                current: current.to_string(),
                latest: target_ver.to_string(),
            })
        };
    }

    let should_install = opts.force || target_ver > current || different_build;
    if !should_install {
        if requested_tag.is_none() {
            update_cache(target_ver.to_string()).await;
        }
        return Ok(UpdateOutcome::AlreadyUpToDate {
            current: current.to_string(),
            latest: target_ver.to_string(),
        });
    }

    let primary_archive = target.archive_name(&target_tag);
    let legacy_archive = target.legacy_archive_name(&target_tag);
    let (archive_asset, archive_name, expected_entry) = if let Some(a) =
        release.assets.iter().find(|a| a.name == primary_archive)
    {
        (a, primary_archive, target.expected_entry_path(&target_tag))
    } else if let Some(a) = release.assets.iter().find(|a| a.name == legacy_archive) {
        // 兼容 v0.1.0–v0.1.2 改名前以 `pi-v*` 命名的历史发行包。
        (a, legacy_archive, target.legacy_entry_path(&target_tag))
    } else {
        bail!(
            "Release {target_tag} does not include {primary_archive}. \
             Update from source with: cargo install --locked --git https://github.com/{}.git --tag {target_tag} pi-coding-agent --force",
            endpoint.repo
        );
    };
    let checksums_asset = release
        .assets
        .iter()
        .find(|a| a.name == CHECKSUMS_ASSET_NAME)
        .ok_or_else(|| anyhow!("Release {target_tag} is missing {CHECKSUMS_ASSET_NAME}"))?;

    let verify = Progress::new("Fetching checksums…");
    let checksums_bytes = fetch_bounded_bytes(
        &client,
        &checksums_asset.browser_download_url,
        endpoint.allow_http_host.as_deref(),
        MAX_META_BYTES,
        "text/plain",
    )
    .await?;
    let checksums_text =
        std::str::from_utf8(&checksums_bytes).context("SHA256SUMS.txt is not valid UTF-8")?;
    let expected_sha = parse_sha256sums(checksums_text, &archive_name)?;
    verify_provenance(checksums_bytes, target_tag.clone()).await?;

    drop(verify);
    let (downloaded_archive, actual_sha) = download_archive_with_sha256(
        &client,
        &archive_asset.browser_download_url,
        endpoint.allow_http_host.as_deref(),
        MAX_ARCHIVE_BYTES,
    )
    .await?;
    ensure!(
        actual_sha == expected_sha,
        "Checksum mismatch. Nothing was installed. SHA-256 verification failed for {archive_name} (expected {expected_sha}, got {actual_sha})"
    );

    let _install = Progress::new("Installing update…");
    let exe_owned = exe_path.to_path_buf();
    let dest_dir = exe_owned
        .parent()
        .ok_or_else(|| anyhow!("Executable has no parent directory: {}", exe_path.display()))?
        .to_path_buf();
    let kind = target.kind;

    tokio::task::spawn_blocking(move || -> Result<()> {
        let staged = extract_binary_to_dir(
            downloaded_archive.path(),
            kind,
            &expected_entry,
            &dest_dir,
            MAX_ARCHIVE_BYTES,
        )?;
        replace_executable(&exe_owned, staged)
    })
    .await??;

    if requested_tag.is_none() {
        update_cache(target_ver.to_string()).await;
    } else if target_ver > current {
        // 指定 tag 升级后若旧缓存记录了更小版本，不让缓存回退。
        let p = cache_path.clone();
        let tv = target_ver.to_string();
        let _ = tokio::task::spawn_blocking(move || {
            if read_cache(&p).is_none_or(|c| is_newer(&c.latest_version, &tv)) {
                write_cache_atomic(&p, &tv, now_secs);
            }
        })
        .await;
    }

    Ok(UpdateOutcome::Updated {
        from: current.to_string(),
        to: target_ver.to_string(),
        exe_path: exe_path.to_path_buf(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    fn make_tar_gz(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        let mut builder = tar::Builder::new(gz);
        for (name, data) in entries {
            let mut header = tar::Header::new_gnu();
            header.set_size(data.len() as u64);
            header.set_mode(0o755);
            header.set_cksum();
            builder.append_data(&mut header, *name, *data).unwrap();
        }
        builder.into_inner().unwrap().finish().unwrap()
    }

    fn make_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let cursor = std::io::Cursor::new(Vec::new());
        let mut writer = zip::ZipWriter::new(cursor);
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated);
        for (name, data) in entries {
            writer.start_file(*name, opts).unwrap();
            writer.write_all(data).unwrap();
        }
        writer.finish().unwrap().into_inner()
    }

    // 老版归档夹具只测试提取和替换，不连接线上证明服务。
    async fn perform_update(
        opts: &SelfUpdateOptions,
        version: &str,
        target: ReleaseTarget,
        exe: &Path,
        dir: &Path,
        endpoint: &UpdateEndpoint,
    ) -> Result<UpdateOutcome> {
        super::perform_update(opts, version, target, exe, dir, endpoint, |_, _| async {
            Ok(())
        })
        .await
    }

    fn sha256_hex(data: &[u8]) -> String {
        format!("{:x}", Sha256::digest(data))
    }

    async fn spawn_mock_server_on(
        listener: TcpListener,
        routes: HashMap<String, (u16, String, Vec<u8>)>,
    ) -> (String, Arc<AtomicUsize>) {
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_clone = hits.clone();
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let routes = routes.clone();
                let hits = hits_clone.clone();
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 4096];
                    let Ok(n) = socket.read(&mut buf).await else {
                        return;
                    };
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let path = req
                        .lines()
                        .next()
                        .and_then(|l| l.split_whitespace().nth(1))
                        .unwrap_or("/");
                    hits.fetch_add(1, Ordering::SeqCst);
                    let (status, ct, body) = routes.get(path).cloned().unwrap_or((
                        404,
                        "text/plain".into(),
                        b"not found".to_vec(),
                    ));
                    let header = if status == 302 {
                        let location = String::from_utf8_lossy(&body);
                        format!(
                            "HTTP/1.1 302 Found\r\nLocation: {location}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        )
                    } else {
                        format!(
                            "HTTP/1.1 {status} OK\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        )
                    };
                    let _ = socket.write_all(header.as_bytes()).await;
                    if status != 302 {
                        let _ = socket.write_all(&body).await;
                    }
                });
            }
        });
        (format!("http://{addr}"), hits)
    }

    async fn spawn_mock_server(
        routes: HashMap<String, (u16, String, Vec<u8>)>,
    ) -> (String, Arc<AtomicUsize>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        spawn_mock_server_on(listener, routes).await
    }

    #[tokio::test]
    async fn release_requests_use_the_external_provider_user_agent() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            let (socket, _) = listener.accept().await.unwrap();
            let mut lines = tokio::io::AsyncBufReadExt::lines(tokio::io::BufReader::new(socket));
            while let Some(line) = lines.next_line().await.unwrap() {
                if line.is_empty() {
                    break;
                }
                if let Some((key, value)) = line.split_once(':') {
                    if key.eq_ignore_ascii_case("user-agent") {
                        return value.trim().to_owned();
                    }
                }
            }
            panic!("缺少 User-Agent");
        });
        let client = build_http_client(CHECK_TIMEOUT, Some("127.0.0.1".into())).unwrap();
        let _ = client.get(format!("http://{addr}/")).send().await;
        assert_eq!(
            task.await.unwrap(),
            pi_ai::provider::user_agent(DEFAULT_API_BASE)
        );
    }

    #[test]
    fn semver_parsing_and_ordering() {
        let v11 = SemVer::parse("0.1.1").unwrap();
        let v12 = SemVer::parse("v0.1.2").unwrap();
        let v12_rc = SemVer::parse("v0.1.2-rc.1").unwrap();
        let v12_rc2 = SemVer::parse("v0.1.2-rc.2").unwrap();
        let v12_build = SemVer::parse("v0.1.2+abc.1").unwrap();
        assert!(v11 < v12_rc);
        assert!(v12_rc < v12_rc2);
        assert!(v12_rc2 < v12);
        assert_eq!(v12, v12_build);
        assert_eq!(v12_build.tag(), "v0.1.2+abc.1");
        assert_eq!(v12.tag(), "v0.1.2");

        for bad in ["", "v", "0.1", "0.1.2.3", "01.1.2", "../v0.1.2", "v0.1.2-"] {
            assert!(SemVer::parse(bad).is_err(), "expected error for {bad}");
        }
    }

    #[test]
    fn parses_sha256sums_and_rejects_invalid() {
        let hash = "a".repeat(64);
        let text = format!("{hash}  pi-v0.1.2-x86_64-pc-windows-msvc.zip\n");
        assert_eq!(
            parse_sha256sums(&text, "pi-v0.1.2-x86_64-pc-windows-msvc.zip").unwrap(),
            hash
        );
        let star = format!(
            "{} *./pi-v0.1.2-x86_64-unknown-linux-gnu.tar.gz\n",
            "B".repeat(64)
        );
        assert_eq!(
            parse_sha256sums(&star, "pi-v0.1.2-x86_64-unknown-linux-gnu.tar.gz").unwrap(),
            "b".repeat(64)
        );
        assert!(parse_sha256sums(&text, "missing.zip").is_err());
        assert!(parse_sha256sums("not-a-hash  a.zip", "a.zip").is_err());
        let line = format!("{}  a.zip\n", "a".repeat(64));
        assert!(parse_sha256sums(&line.repeat(2), "a.zip").is_err());
    }

    #[test]
    fn release_url_allowlist_blocks_untrusted_hosts_and_http() {
        let ok = [
            "https://api.github.com/repos/lijianqiao/pi-agent-rust/releases/latest",
            "https://github.com/lijianqiao/pi-agent-rust/releases/download/v0.1.2/a.zip",
            "https://objects.githubusercontent.com/github-production-release-asset/1",
            "https://release-assets.githubusercontent.com/a",
        ];
        for u in ok {
            assert!(is_allowed_release_url(&Url::parse(u).unwrap(), None), "{u}");
        }
        let bad = [
            "http://github.com/lijianqiao/pi-agent-rust",
            "https://evil.example/github.com",
            "https://evilgithubusercontent.com/a",
            "https://githubusercontent.com/a",
            "https://127.0.0.1/a",
        ];
        for u in bad {
            assert!(
                !is_allowed_release_url(&Url::parse(u).unwrap(), None),
                "{u}"
            );
        }
    }

    #[test]
    fn extracts_zip_and_tar_gz_and_blocks_traversal() {
        let dir = tempfile::tempdir().unwrap();

        let zip_bytes = make_zip(&[
            ("../escape.exe", b"evil"),
            ("pi-v0.1.2-x86_64-pc-windows-msvc/pi.exe", b"NEW-WIN-BIN"),
        ]);
        let zip_path = dir.path().join("win.zip");
        std::fs::write(&zip_path, &zip_bytes).unwrap();
        let staged = extract_binary_to_dir(
            &zip_path,
            ArchiveKind::Zip,
            "pi-v0.1.2-x86_64-pc-windows-msvc/pi.exe",
            dir.path(),
            1024,
        )
        .unwrap();
        assert_eq!(std::fs::read(staged.path()).unwrap(), b"NEW-WIN-BIN");
        assert!(!dir.path().join("escape.exe").exists());

        let tgz_bytes = make_tar_gz(&[("pi-v0.1.2-x86_64-unknown-linux-gnu/pi", b"NEW-UNIX-BIN")]);
        let tgz_path = dir.path().join("linux.tar.gz");
        std::fs::write(&tgz_path, &tgz_bytes).unwrap();
        let staged = extract_binary_to_dir(
            &tgz_path,
            ArchiveKind::TarGz,
            "pi-v0.1.2-x86_64-unknown-linux-gnu/pi",
            dir.path(),
            1024,
        )
        .unwrap();
        assert_eq!(std::fs::read(staged.path()).unwrap(), b"NEW-UNIX-BIN");

        // 超出大小上限必须报错。
        let err = extract_binary_to_dir(
            &tgz_path,
            ArchiveKind::TarGz,
            "pi-v0.1.2-x86_64-unknown-linux-gnu/pi",
            dir.path(),
            4,
        )
        .unwrap_err();
        assert!(err.to_string().contains("size limit"));
    }

    #[tokio::test]
    async fn full_update_verifies_checksum_replaces_binary_and_rejects_tampering() {
        let target = ReleaseTarget {
            triple: "x86_64-pc-windows-msvc",
            archive_ext: "zip",
            bin_name: "pi-rs.exe",
            legacy_bin_name: "pi.exe",
            kind: ArchiveKind::Zip,
        };
        let archive_name = target.archive_name("v0.1.2");
        let entry_path = target.expected_entry_path("v0.1.2");
        let archive_bytes = make_zip(&[(&entry_path, b"BINARY-0.1.2")]);
        let good_sha = sha256_hex(&archive_bytes);
        let sums_good = format!("{good_sha}  {archive_name}\n");
        let sums_bad = format!("{}  {archive_name}\n", "0".repeat(64));

        // 1. 校验失败场景：不得改动本地原文件。
        let bad_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let bad_base = format!("http://{}", bad_listener.local_addr().unwrap());
        let bad_release = serde_json::json!({
            "tag_name": "v0.1.2",
            "assets": [
                { "name": archive_name, "browser_download_url": format!("{bad_base}/dl/{archive_name}") },
                { "name": CHECKSUMS_ASSET_NAME, "browser_download_url": format!("{bad_base}/dl/{CHECKSUMS_ASSET_NAME}") }
            ]
        })
        .to_string();
        let mut bad_routes: HashMap<String, (u16, String, Vec<u8>)> = HashMap::new();
        bad_routes.insert(
            format!("/repos/{DEFAULT_REPO}/releases/latest"),
            (200, "application/json".into(), bad_release.into_bytes()),
        );
        bad_routes.insert(
            format!("/dl/{archive_name}"),
            (
                200,
                "application/octet-stream".into(),
                archive_bytes.clone(),
            ),
        );
        bad_routes.insert(
            format!("/dl/{CHECKSUMS_ASSET_NAME}"),
            (200, "text/plain".into(), sums_bad.into_bytes()),
        );
        let (bad_base, _) = spawn_mock_server_on(bad_listener, bad_routes).await;

        let dir = tempfile::tempdir().unwrap();
        let exe = dir.path().join("pi.exe");
        let agent_dir = dir.path().join("agent");
        std::fs::write(&exe, b"BINARY-0.1.1").unwrap();

        let bad_ep = UpdateEndpoint {
            api_base: bad_base,
            repo: DEFAULT_REPO.into(),
            allow_http_host: Some("127.0.0.1".into()),
        };
        let rejected = super::perform_update(
            &SelfUpdateOptions::default(),
            "0.1.1",
            target,
            &exe,
            &agent_dir,
            &bad_ep,
            |bytes, tag| async move {
                assert_eq!(tag, "v0.1.2");
                assert!(!bytes.is_empty());
                bail!("模拟证明不可用")
            },
        )
        .await
        .unwrap_err();
        assert!(rejected.to_string().contains("模拟证明不可用"));
        assert_eq!(std::fs::read(&exe).unwrap(), b"BINARY-0.1.1");
        let err = perform_update(
            &SelfUpdateOptions::default(),
            "0.1.1",
            target,
            &exe,
            &agent_dir,
            &bad_ep,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("SHA-256 verification failed"));
        assert_eq!(std::fs::read(&exe).unwrap(), b"BINARY-0.1.1");

        // 2. 正常校验 + --check + 正式替换 + cleanup_old_binary。
        let good_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let good_base = format!("http://{}", good_listener.local_addr().unwrap());
        let release_json = serde_json::json!({
            "tag_name": "v0.1.2",
            "assets": [
                { "name": archive_name, "browser_download_url": format!("{good_base}/dl/{archive_name}") },
                { "name": CHECKSUMS_ASSET_NAME, "browser_download_url": format!("{good_base}/dl/{CHECKSUMS_ASSET_NAME}") }
            ]
        })
        .to_string();
        let mut good_routes: HashMap<String, (u16, String, Vec<u8>)> = HashMap::new();
        good_routes.insert(
            format!("/repos/{DEFAULT_REPO}/releases/latest"),
            (200, "application/json".into(), release_json.into_bytes()),
        );
        good_routes.insert(
            format!("/dl/{archive_name}"),
            (200, "application/octet-stream".into(), archive_bytes),
        );
        good_routes.insert(
            format!("/dl/{CHECKSUMS_ASSET_NAME}"),
            (200, "text/plain".into(), sums_good.into_bytes()),
        );
        let (good_base, _) = spawn_mock_server_on(good_listener, good_routes).await;

        let good_ep = UpdateEndpoint {
            api_base: good_base,
            repo: DEFAULT_REPO.into(),
            allow_http_host: Some("127.0.0.1".into()),
        };

        let checked = perform_update(
            &SelfUpdateOptions {
                check_only: true,
                ..Default::default()
            },
            "0.1.1",
            target,
            &exe,
            &agent_dir,
            &good_ep,
        )
        .await
        .unwrap();
        assert_eq!(
            checked,
            UpdateOutcome::UpdateAvailable {
                current: "0.1.1".into(),
                latest: "0.1.2".into(),
            }
        );
        assert_eq!(std::fs::read(&exe).unwrap(), b"BINARY-0.1.1");

        let updated = perform_update(
            &SelfUpdateOptions::default(),
            "0.1.1",
            target,
            &exe,
            &agent_dir,
            &good_ep,
        )
        .await
        .unwrap();
        assert_eq!(
            updated,
            UpdateOutcome::Updated {
                from: "0.1.1".into(),
                to: "0.1.2".into(),
                exe_path: exe.clone(),
            }
        );
        assert_eq!(std::fs::read(&exe).unwrap(), b"BINARY-0.1.2");

        // 已是最新时直接返回 AlreadyUpToDate。
        let same = perform_update(
            &SelfUpdateOptions::default(),
            "0.1.2",
            target,
            &exe,
            &agent_dir,
            &good_ep,
        )
        .await
        .unwrap();
        assert_eq!(
            same,
            UpdateOutcome::AlreadyUpToDate {
                current: "0.1.2".into(),
                latest: "0.1.2".into(),
            }
        );
    }

    #[cfg(windows)]
    #[test]
    fn cleanup_preserves_untracked_backups() {
        let dir = tempfile::tempdir().unwrap();
        let exe = dir.path().join("pi-rs.exe");
        for suffix in [".old", ".old.manual", ".old.9999"] {
            let user_file = dir.path().join(format!("pi-rs.exe{suffix}"));
            std::fs::write(&user_file, b"user").unwrap();
            cleanup_old_binary_at(&exe);
            assert_eq!(std::fs::read(user_file).unwrap(), b"user");
        }
        let backup = dir.path().join(format!(
            "pi-rs.exe.pi-rs-update.{}.old",
            uuid::Uuid::new_v4()
        ));
        std::fs::write(&backup, b"original").unwrap();
        cleanup_old_binary_at(&exe);
        assert!(backup.exists());
        let marker = backup.with_extension("cleanup");
        std::fs::File::create_new(&marker).unwrap();
        cleanup_old_binary_at(&exe);
        assert!(!backup.exists() && !marker.exists());
    }

    #[tokio::test]
    async fn pinned_tag_retains_build_and_rejects_substitution() {
        let tag = "v0.1.2+abc.1";
        let mut routes = HashMap::new();
        for (requested, returned) in [(tag, tag), ("v0.1.2+other", tag)] {
            routes.insert(
                format!("/repos/{DEFAULT_REPO}/releases/tags/{requested}"),
                (
                    200,
                    "application/json".into(),
                    serde_json::json!({"tag_name":returned})
                        .to_string()
                        .into_bytes(),
                ),
            );
        }
        let (api_base, _) = spawn_mock_server(routes).await;
        let endpoint = UpdateEndpoint {
            api_base,
            repo: DEFAULT_REPO.into(),
            allow_http_host: Some("127.0.0.1".into()),
        };
        let dir = tempfile::tempdir().unwrap();
        let exe = dir.path().join("test");
        let mut opts = SelfUpdateOptions {
            check_only: true,
            tag: Some(tag.into()),
            force: false,
        };
        let target = current_target().unwrap_or(ReleaseTarget {
            triple: "test",
            archive_ext: "zip",
            bin_name: "pi-rs",
            legacy_bin_name: "pi",
            kind: ArchiveKind::Zip,
        });
        let result = perform_update(&opts, "0.1.1", target, &exe, dir.path(), &endpoint)
            .await
            .unwrap();
        assert_eq!(
            result,
            UpdateOutcome::UpdateAvailable {
                current: "0.1.1".into(),
                latest: "0.1.2+abc.1".into()
            }
        );
        let result = perform_update(&opts, "0.1.2+abc.2", target, &exe, dir.path(), &endpoint)
            .await
            .unwrap();
        assert!(matches!(result, UpdateOutcome::UpdateAvailable { .. }));
        opts.tag = Some("v0.1.2+other".into());
        let err = perform_update(&opts, "0.1.1", target, &exe, dir.path(), &endpoint)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("v0.1.2+other"));
    }

    #[tokio::test]
    async fn background_check_caches_for_24h_and_silences_errors() {
        let mut routes = HashMap::new();
        routes.insert(
            format!("/repos/{DEFAULT_REPO}/releases/latest"),
            (
                200,
                "application/json".into(),
                serde_json::json!({"tag_name": "v0.1.3", "assets": []})
                    .to_string()
                    .into_bytes(),
            ),
        );
        let (base, hits) = spawn_mock_server(routes).await;
        let ep = UpdateEndpoint {
            api_base: base,
            repo: DEFAULT_REPO.into(),
            allow_http_host: Some("127.0.0.1".into()),
        };
        let dir = tempfile::tempdir().unwrap();
        let agent = dir.path().join("agent");
        let t0 = 1_700_000_000;

        // 首次检查命中网络并写入缓存。
        let found = check_for_update_with(&agent, "0.1.2", &ep, t0).await;
        assert_eq!(found.as_deref(), Some("0.1.3"));
        assert_eq!(hits.load(Ordering::SeqCst), 1);

        // 24 小时内命中缓存，不再发 HTTP 请求。
        let cached = check_for_update_with(&agent, "0.1.2", &ep, t0 + 3600).await;
        assert_eq!(cached.as_deref(), Some("0.1.3"));
        assert_eq!(hits.load(Ordering::SeqCst), 1);

        // 已更新到 0.1.3 后，命中缓存返回 None。
        let none = check_for_update_with(&agent, "0.1.3", &ep, t0 + 3600).await;
        assert_eq!(none, None);
        assert_eq!(hits.load(Ordering::SeqCst), 1);

        // 超过 24 小时重新请求。
        let refreshed =
            check_for_update_with(&agent, "0.1.2", &ep, t0 + UPDATE_CHECK_TTL_SECS + 1).await;
        assert_eq!(refreshed.as_deref(), Some("0.1.3"));
        assert_eq!(hits.load(Ordering::SeqCst), 2);

        // 网络错误静默返回 None。
        let dead_ep = UpdateEndpoint {
            api_base: "http://127.0.0.1:1".into(),
            repo: DEFAULT_REPO.into(),
            allow_http_host: Some("127.0.0.1".into()),
        };
        let dir2 = tempfile::tempdir().unwrap();
        assert_eq!(
            check_for_update_with(dir2.path(), "0.1.2", &dead_ep, t0).await,
            None
        );
    }

    #[tokio::test]
    async fn redirect_to_untrusted_host_is_blocked() {
        let mut routes: HashMap<String, (u16, String, Vec<u8>)> = HashMap::new();
        routes.insert(
            format!("/repos/{DEFAULT_REPO}/releases/latest"),
            (302, String::new(), b"https://evil.example/payload".to_vec()),
        );
        let (base, _) = spawn_mock_server(routes).await;
        let ep = UpdateEndpoint {
            api_base: base,
            repo: DEFAULT_REPO.into(),
            allow_http_host: Some("127.0.0.1".into()),
        };
        let client = build_http_client(CHECK_TIMEOUT, ep.allow_http_host.clone()).unwrap();
        let err = fetch_release(&client, &ep, None).await.unwrap_err();
        let chain = format!("{err:#}");
        assert!(
            chain.contains("Blocked redirect to untrusted host"),
            "{chain}"
        );
    }

    #[tokio::test]
    async fn updates_from_legacy_pi_archive_name() {
        let target = ReleaseTarget {
            triple: "x86_64-pc-windows-msvc",
            archive_ext: "zip",
            bin_name: "pi-rs.exe",
            legacy_bin_name: "pi.exe",
            kind: ArchiveKind::Zip,
        };
        let legacy_archive = target.legacy_archive_name("v0.1.2");
        let legacy_entry = target.legacy_entry_path("v0.1.2");
        let archive_bytes = make_zip(&[(&legacy_entry, b"LEGACY-0.1.2")]);
        let sums = format!("{}  {legacy_archive}\n", sha256_hex(&archive_bytes));

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let release_json = serde_json::json!({
            "tag_name": "v0.1.2",
            "assets": [
                { "name": legacy_archive, "browser_download_url": format!("{base}/dl/{legacy_archive}") },
                { "name": CHECKSUMS_ASSET_NAME, "browser_download_url": format!("{base}/dl/{CHECKSUMS_ASSET_NAME}") }
            ]
        })
        .to_string();
        let mut routes: HashMap<String, (u16, String, Vec<u8>)> = HashMap::new();
        routes.insert(
            format!("/repos/{DEFAULT_REPO}/releases/tags/v0.1.2"),
            (200, "application/json".into(), release_json.into_bytes()),
        );
        routes.insert(
            format!("/dl/{legacy_archive}"),
            (200, "application/octet-stream".into(), archive_bytes),
        );
        routes.insert(
            format!("/dl/{CHECKSUMS_ASSET_NAME}"),
            (200, "text/plain".into(), sums.into_bytes()),
        );
        let (base, hits) = spawn_mock_server_on(listener, routes).await;

        let dir = tempfile::tempdir().unwrap();
        let exe = dir.path().join("pi-rs.exe");
        std::fs::write(&exe, b"OLD").unwrap();
        let ep = UpdateEndpoint {
            api_base: base,
            repo: DEFAULT_REPO.into(),
            allow_http_host: Some("127.0.0.1".into()),
        };
        let opts = SelfUpdateOptions {
            tag: Some("v0.1.2".into()),
            ..Default::default()
        };
        let err = perform_update(&opts, "0.1.3", target, &exe, dir.path(), &ep)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("--force") && err.to_string().contains("~/.pi/agent"));
        assert_eq!(std::fs::read(&exe).unwrap(), b"OLD");
        let check = SelfUpdateOptions {
            check_only: true,
            ..opts.clone()
        };
        let result = perform_update(&check, "0.1.3", target, &exe, dir.path(), &ep)
            .await
            .unwrap();
        assert!(
            matches!(result, UpdateOutcome::DowngradeAvailable { warning } if warning.contains("--force"))
        );
        assert_eq!(hits.load(Ordering::SeqCst), 2);
        assert_eq!(std::fs::read(&exe).unwrap(), b"OLD");
        let forced = SelfUpdateOptions {
            force: true,
            ..opts
        };
        let result = perform_update(&forced, "0.1.3", target, &exe, dir.path(), &ep)
            .await
            .unwrap();
        assert!(matches!(result, UpdateOutcome::Updated { .. }));
        assert_eq!(std::fs::read(&exe).unwrap(), b"LEGACY-0.1.2");

        let outcome = perform_update(
            &SelfUpdateOptions {
                tag: Some("v0.1.2".into()),
                ..Default::default()
            },
            "0.1.1",
            target,
            &exe,
            &dir.path().join("agent"),
            &ep,
        )
        .await
        .unwrap();
        assert_eq!(
            outcome,
            UpdateOutcome::Updated {
                from: "0.1.1".into(),
                to: "0.1.2".into(),
                exe_path: exe.clone(),
            }
        );
        assert_eq!(std::fs::read(&exe).unwrap(), b"LEGACY-0.1.2");
    }
}
