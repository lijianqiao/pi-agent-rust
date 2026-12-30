//! 内置自更新与交互模式启动版本检查。
//!
//! ## 实现流程
//! 1. **版本解析与比较**：内置极简 SemVer 2.0.0 解析器（兼容 `v` 前缀、预发布与构建元数据），避免额外引入依赖。
//! 2. **Release 查询与受控下载**：通过独立的 `reqwest::Client` 匿名请求 GitHub Releases API；生产环境强制 HTTPS，
//!    并通过自定义重定向策略将域名限制在 `api.github.com`、`github.com` 与 `*.githubusercontent.com`，
//!    同时对元数据（1 MiB）、随包 Sigstore 证明（256 KiB）和安装包（128 MiB）施加各自严格的大小上限，
//!    拒绝重复或缺失附件，不读取用户 GitHub 凭据。
//! 3. **原生离线 Sigstore 验源与完整性校验**：使用官方 `sigstore-verify` 与随程序固定的 Sigstore Public Good
//!    信任根离线验证 `SHA256SUMS.txt.sigstore.json`（签名、Fulcio 证书链、SCT、Rekor 透明日志与受信时间），
//!    核对 GitHub Actions OIDC 签发者、仓库、`.github/workflows/release.yml`、精确标签引用、`github-hosted` 运行器与
//!    SLSA 构建来源，并要求唯一 `SHA256SUMS.txt` 主体摘要与原始字节一致；不定位或调用 PATH 中的 `gh`。
//!    仅当用户显式指定早于 `v0.3.1` 且无随包证明的历史标签时，才回退到用户独立安装的 `gh attestation verify`。
//!    验源通过后才解析唯一目标条目并下载归档，边流式写入临时文件边计算 SHA-256；任一步失败均中止且绝不降级为仅校验哈希。
//! 4. **安全解压、版本核验与原子替换**：仅提取归档内预期路径下的单个 `pi-rs` / `pi-rs.exe`（历史包 `pi` / `pi.exe`）
//!    到当前可执行文件同目录的临时文件，拒绝路径穿越、符号链接与超限解压；关闭写句柄后执行 `--version` 核验候选程序
//!    版本与平台匹配，再执行原子替换（Windows 保留回滚备份与成功清理标记）。
//! 5. **24 小时更新检查缓存**：交互模式启动时在后台检查 `<agent_dir>/update-check.json`，缓存未过期直接比对，
//!    过期则以 5 秒超时异步查询并在发现新版本时通知界面，网络失败静默忽略。

use crate::cli_feedback::Progress;
use crate::config::{get_update_check_path, VERSION};
use anyhow::{anyhow, bail, ensure, Context, Result};
use futures::StreamExt;
use once_cell::sync::Lazy;
use reqwest::{redirect, Client, Url};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sigstore_trust_root::{TrustedRoot, SIGSTORE_PRODUCTION_TRUSTED_ROOT};
use sigstore_types::{Bundle, SignatureContent};
use sigstore_verify::{IdentityMatcher, VerificationPolicy, Verifier};
use std::cmp::Ordering;
use std::fmt;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::time::Duration;
use tempfile::{NamedTempFile, TempPath};

pub const DEFAULT_REPO: &str = "lijianqiao/pi-agent-rust";
pub const DEFAULT_API_BASE: &str = "https://api.github.com";
pub const CHECKSUMS_ASSET_NAME: &str = "SHA256SUMS.txt";
pub const ATTESTATION_BUNDLE_ASSET_NAME: &str = "SHA256SUMS.txt.sigstore.json";
pub const UPDATE_CHECK_TTL_SECS: i64 = 24 * 60 * 60;
pub const ENV_DISABLE_UPDATE_CHECK: &str = "PI_DISABLE_UPDATE_CHECK";

const MAX_META_BYTES: usize = 1024 * 1024;
const MAX_ATTESTATION_BUNDLE_BYTES: usize = 256 * 1024;
const MAX_ARCHIVE_BYTES: u64 = 128 * 1024 * 1024;
const MAX_REDIRECTS: usize = 5;
const CHECK_TIMEOUT: Duration = Duration::from_secs(5);
const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(60);
const CANDIDATE_CHECK_TIMEOUT: Duration = Duration::from_secs(10);

const NATIVE_ATTESTATION_MIN_CORE: (u64, u64, u64) = (0, 3, 1);
const GITHUB_ACTIONS_OIDC_ISSUER: &str = "https://token.actions.githubusercontent.com";
const RELEASE_WORKFLOW_PATH: &str = ".github/workflows/release.yml";
const IN_TOTO_PAYLOAD_TYPE: &str = "application/vnd.in-toto+json";
const IN_TOTO_STATEMENT_V1: &str = "https://in-toto.io/Statement/v1";
const SLSA_PROVENANCE_V1: &str = "https://slsa.dev/provenance/v1";
const GITHUB_WORKFLOW_BUILD_TYPE_V1: &str = "https://actions.github.io/buildtypes/workflow/v1";

static EMBEDDED_SIGSTORE_TRUSTED_ROOT: Lazy<Result<TrustedRoot, String>> = Lazy::new(|| {
    TrustedRoot::from_json(SIGSTORE_PRODUCTION_TRUSTED_ROOT)
        .map_err(|e| format!("无法加载内置 Sigstore 信任根：{e}"))
});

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
        bail!("GitHub 匿名请求触发限流（HTTP {status}），请稍后重试。");
    }
    if status.as_u16() == 404 {
        bail!("GitHub 发行资源不存在（HTTP 404）。");
    }
    ensure!(
        status.is_success(),
        "GitHub 网络请求失败（HTTP {status}）。"
    );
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
    if status.as_u16() == 403 || status.as_u16() == 429 {
        bail!("GitHub 匿名下载触发限流（HTTP {status}），请稍后重试。");
    }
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

/// 从已校验的归档中仅提取预期路径下的可执行文件到 `dest_dir` 内的临时路径（关闭写句柄以便校验版本）。
fn extract_binary_to_dir(
    archive_path: &Path,
    kind: ArchiveKind,
    expected_entry: &str,
    dest_dir: &Path,
    max_bytes: u64,
) -> Result<TempPath> {
    let mut staged = tempfile::Builder::new()
        .prefix(".pi-rs-stage-")
        .suffix(if cfg!(windows) { ".exe" } else { "" })
        .tempfile_in(dest_dir)
        .with_context(|| {
            format!(
                "Cannot write to installation directory {}. Check permissions or update manually.",
                dest_dir.display()
            )
        })?;
    let finish = |staged: NamedTempFile| -> Result<TempPath> {
        staged.as_file().sync_all()?;
        let path = staged.into_temp_path();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))?;
        }
        Ok(path)
    };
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
                return finish(staged);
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
                return finish(staged);
            }
            bail!("Binary {expected_entry} not found in archive");
        }
    }
}

/// 在替换当前程序之前核验已解压候选可执行文件的 `--version` 输出与目标版本完全一致。
async fn verify_staged_binary_version(
    staged_path: PathBuf,
    expected_version: String,
) -> Result<()> {
    use std::process::Stdio;
    let mut cmd = tokio::process::Command::new(&staged_path);
    cmd.arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let output = tokio::time::timeout(CANDIDATE_CHECK_TIMEOUT, cmd.output())
        .await
        .context("候选程序版本核验超时，未替换当前程序")?
        .context("无法运行候选程序进行版本与平台核验，未替换当前程序")?;
    ensure!(
        output.status.success(),
        "候选程序 `--version` 返回非零退出码（{}），未替换当前程序",
        output.status
    );
    let actual = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    ensure!(
        actual == expected_version,
        "候选程序版本不符（预期 {expected_version}，实际 {actual}），未替换当前程序"
    );
    Ok(())
}

/// 将同目录下的临时二进制替换到 `exe_path`。
fn replace_executable(exe_path: &Path, staged: TempPath) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&staged, std::fs::Permissions::from_mode(0o755))?;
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
        verify_manifest_provenance,
        verify_staged_binary_version,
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

/// 发布清单验源上下文（供原生 Sigstore 验源与显式历史标签回退共用）。
#[derive(Debug, Clone)]
struct ProvenanceInput {
    manifest_bytes: Vec<u8>,
    bundle_bytes: Option<Vec<u8>>,
    repo: String,
    tag: String,
    target_ver: SemVer,
    explicit_tag: bool,
}

fn is_legacy_gh_fallback_eligible(explicit_tag: bool, target_ver: &SemVer) -> bool {
    explicit_tag
        && (target_ver.major, target_ver.minor, target_ver.patch) < NATIVE_ATTESTATION_MIN_CORE
}

fn find_unique_asset<'a>(assets: &'a [GitHubAsset], name: &str) -> Result<Option<&'a GitHubAsset>> {
    let mut found = None;
    for asset in assets {
        if asset.name == name {
            ensure!(found.is_none(), "发行元数据包含重复附件 {name}，已中止更新");
            found = Some(asset);
        }
    }
    Ok(found)
}

/// 核验已由 Sigstore 密码学校验通过的 in-toto Statement v1 / SLSA Provenance v1 载荷，
/// 绑定仓库、发布工作流、精确标签，并要求 `SHA256SUMS.txt` 主体唯一且摘要与原始字节一致。
fn verify_in_toto_slsa_statement(
    statement_bytes: &[u8],
    manifest_sha256: &str,
    repo: &str,
    tag: &str,
) -> Result<()> {
    let stmt: serde_json::Value =
        serde_json::from_slice(statement_bytes).context("发布证明中的 in-toto 声明 JSON 无效")?;
    ensure!(
        stmt.get("_type").and_then(|v| v.as_str()) == Some(IN_TOTO_STATEMENT_V1),
        "发布证明签名载荷类型无效（非 in-toto Statement v1）"
    );
    ensure!(
        stmt.get("predicateType").and_then(|v| v.as_str()) == Some(SLSA_PROVENANCE_V1),
        "发布证明构建来源类型无效（非 SLSA Provenance v1）"
    );

    let expected_repo_uri = format!("https://github.com/{repo}");
    let expected_ref = format!("refs/tags/{tag}");
    let expected_builder_id = format!("{expected_repo_uri}/{RELEASE_WORKFLOW_PATH}@{expected_ref}");

    let predicate = stmt
        .get("predicate")
        .and_then(|v| v.as_object())
        .ok_or_else(|| anyhow!("发布证明缺少 SLSA predicate 对象"))?;
    let build_def = predicate
        .get("buildDefinition")
        .and_then(|v| v.as_object())
        .ok_or_else(|| anyhow!("发布证明缺少 SLSA buildDefinition"))?;
    ensure!(
        build_def.get("buildType").and_then(|v| v.as_str()) == Some(GITHUB_WORKFLOW_BUILD_TYPE_V1),
        "发布来源身份不符：构建类型不是 GitHub Actions workflow v1"
    );
    let workflow = build_def
        .get("externalParameters")
        .and_then(|v| v.get("workflow"))
        .and_then(|v| v.as_object())
        .ok_or_else(|| anyhow!("发布来源身份不符：缺少 workflow 构建参数"))?;
    ensure!(
        workflow.get("repository").and_then(|v| v.as_str()) == Some(expected_repo_uri.as_str()),
        "发布来源身份不符：SLSA 构建仓库与 {expected_repo_uri} 不一致"
    );
    ensure!(
        workflow.get("path").and_then(|v| v.as_str()) == Some(RELEASE_WORKFLOW_PATH),
        "发布来源身份不符：SLSA 工作流路径不是 {RELEASE_WORKFLOW_PATH}"
    );
    ensure!(
        workflow.get("ref").and_then(|v| v.as_str()) == Some(expected_ref.as_str()),
        "发布来源身份不符：SLSA 标签引用不是 {expected_ref}"
    );
    ensure!(
        predicate
            .get("runDetails")
            .and_then(|v| v.get("builder"))
            .and_then(|v| v.get("id"))
            .and_then(|v| v.as_str())
            == Some(expected_builder_id.as_str()),
        "发布来源身份不符：SLSA builder id 与预期发布工作流不一致"
    );

    let subjects = stmt
        .get("subject")
        .and_then(|v| v.as_array())
        .ok_or_else(|| anyhow!("发布证明缺少 subject 主体列表"))?;
    let mut matching_digests = Vec::new();
    for subject in subjects {
        if subject.get("name").and_then(|v| v.as_str()) == Some(CHECKSUMS_ASSET_NAME) {
            let digest = subject
                .get("digest")
                .and_then(|v| v.get("sha256"))
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("发布证明中 {CHECKSUMS_ASSET_NAME} 主体缺少 sha256 摘要"))?;
            matching_digests.push(digest);
        }
    }
    ensure!(
        !matching_digests.is_empty(),
        "发布清单摘要不符：发布证明主体中未包含 {CHECKSUMS_ASSET_NAME}"
    );
    ensure!(
        matching_digests.len() == 1,
        "发布证明无效：签名主体包含重复的 {CHECKSUMS_ASSET_NAME} 条目"
    );
    let signed_digest = matching_digests[0];
    ensure!(
        signed_digest.len() == 64
            && signed_digest.bytes().all(|b| b.is_ascii_hexdigit())
            && signed_digest.eq_ignore_ascii_case(manifest_sha256),
        "发布清单摘要不符：已签 {CHECKSUMS_ASSET_NAME} 摘要与下载字节不一致"
    );
    Ok(())
}

/// 基于指定 Sigstore 信任根执行原生离线验源（用于生产内置根验证与测试反例验证）。
fn verify_sigstore_bundle_with_root(
    manifest_bytes: &[u8],
    bundle_bytes: &[u8],
    repo: &str,
    tag: &str,
    trusted_root: &TrustedRoot,
) -> Result<()> {
    let manifest_text =
        std::str::from_utf8(manifest_bytes).context("SHA256SUMS.txt is not valid UTF-8")?;
    for script in ["install.ps1", "install.sh"] {
        parse_sha256sums(manifest_text, script)?;
    }

    let bundle_text = std::str::from_utf8(bundle_bytes)
        .context("发布证明无效：SHA256SUMS.txt.sigstore.json 不是有效 UTF-8")?;
    let trimmed = bundle_text.trim();
    ensure!(
        !trimmed.is_empty(),
        "发布证明无效：SHA256SUMS.txt.sigstore.json 为空"
    );
    // 严格要求单个 JSON 对象，拒绝多行拼接或尾部垃圾字节。
    let raw_json: serde_json::Value = serde_json::from_str(trimmed)
        .context("发布证明无效：SHA256SUMS.txt.sigstore.json 不是合法单个 JSON 对象")?;
    ensure!(
        raw_json.is_object(),
        "发布证明无效：SHA256SUMS.txt.sigstore.json 顶层必须是 JSON 对象"
    );

    let bundle = Bundle::from_json(trimmed)
        .map_err(|e| anyhow!("发布证明签名、证书链或透明日志无效（解析 Bundle 失败）：{e}"))?;
    let verifier = Verifier::new(trusted_root)
        .map_err(|e| anyhow!("发布证明校验器初始化失败（信任根无效）：{e}"))?;

    let expected_repo_uri = format!("https://github.com/{repo}");
    let expected_ref = format!("refs/tags/{tag}");
    let expected_san = format!("{expected_repo_uri}/{RELEASE_WORKFLOW_PATH}@{expected_ref}");
    let policy = VerificationPolicy::new(
        IdentityMatcher::Uri(expected_san.clone()),
        GITHUB_ACTIONS_OIDC_ISSUER,
    );

    let verified = match verifier.verify(manifest_bytes, &bundle, &policy) {
        Ok(res) => res,
        Err(sigstore_verify::Error::IdentityMismatch { .. })
        | Err(sigstore_verify::Error::IssuerMismatch { .. }) => {
            bail!("发布来源身份不符：证书 SAN 或 OIDC 签发者与 {expected_san} 不匹配；未执行安装");
        }
        Err(sigstore_verify::Error::ArtifactMismatch { .. }) => {
            bail!("发布清单摘要不符：{CHECKSUMS_ASSET_NAME} 原始内容与签名证明不一致；未执行安装");
        }
        Err(err) => {
            bail!("发布证明签名、证书链或透明日志无效：{err}；未执行安装");
        }
    };

    ensure!(
        verified.certificate_verified()
            && verified.sct_verified()
            && verified.tlog_verified()
            && verified.identity_policy_checked()
            && !verified.verified_timestamps().is_empty(),
        "发布证明签名、证书链或透明日志无效：缺少完整的证书链、SCT、透明日志或受信时间证据"
    );

    let cert = verified
        .certificate()
        .ok_or_else(|| anyhow!("发布证明签名、证书链或透明日志无效：缺少签名证书信息"))?;
    let ci = &cert.ci_claims;
    ensure!(
        ci.build_signer_uri.as_deref() == Some(expected_san.as_str())
            && ci.build_config_uri.as_deref() == Some(expected_san.as_str())
            && ci.source_repository_uri.as_deref() == Some(expected_repo_uri.as_str())
            && ci.source_repository_ref.as_deref() == Some(expected_ref.as_str())
            && ci.runner_environment.as_deref() == Some("github-hosted"),
        "发布来源身份不符：Fulcio 证书 CI 声明（仓库、标签、工作流或运行器环境）与预期不一致；未执行安装"
    );

    let SignatureContent::DsseEnvelope(envelope) = &bundle.content else {
        bail!("发布证明签名、证书链或透明日志无效：证明内容不是 DSSE 信封");
    };
    ensure!(
        envelope.payload_type == IN_TOTO_PAYLOAD_TYPE,
        "发布证明签名、证书链或透明日志无效：DSSE payloadType 不是 {IN_TOTO_PAYLOAD_TYPE}"
    );
    let manifest_sha256 = format!("{:x}", Sha256::digest(manifest_bytes));
    verify_in_toto_slsa_statement(envelope.payload.as_bytes(), &manifest_sha256, repo, tag)
}

fn verify_sigstore_bundle_native(
    manifest_bytes: &[u8],
    bundle_bytes: &[u8],
    repo: &str,
    tag: &str,
) -> Result<()> {
    let trusted_root = EMBEDDED_SIGSTORE_TRUSTED_ROOT
        .as_ref()
        .map_err(|e| anyhow!("{e}"))?;
    verify_sigstore_bundle_with_root(manifest_bytes, bundle_bytes, repo, tag, trusted_root)
}

async fn verify_manifest_with_gh_using(
    gh_path: &Path,
    bytes: &[u8],
    repo: &str,
    tag: &str,
) -> Result<()> {
    use std::process::Stdio;
    let text = std::str::from_utf8(bytes)?;
    for script in ["install.ps1", "install.sh"] {
        parse_sha256sums(text, script)?;
    }
    let dir = tempfile::tempdir()?;
    let manifest = dir.path().join(CHECKSUMS_ASSET_NAME);
    std::fs::write(&manifest, bytes)?;
    let mut command = tokio::process::Command::new(gh_path);
    command
        .current_dir(dir.path())
        .args([
            "attestation",
            "verify",
            CHECKSUMS_ASSET_NAME,
            "--repo",
            repo,
            "--signer-workflow",
            &format!("{repo}/{RELEASE_WORKFLOW_PATH}"),
            "--source-ref",
            &format!("refs/tags/{tag}"),
            "--deny-self-hosted-runners",
            "--cert-oidc-issuer",
            GITHUB_ACTIONS_OIDC_ISSUER,
        ])
        .env("GH_HOST", "github.com")
        .env("GH_PROMPT_DISABLED", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    let status = tokio::time::timeout(DOWNLOAD_TIMEOUT, command.status())
        .await
        .context("历史版本发布证明验证超时")??;
    ensure!(
        status.success(),
        "无法通过 GitHub CLI 验证历史版本 {tag} 的发布清单来源。请检查 GitHub CLI、登录状态和发布证明；未执行安装"
    );
    Ok(())
}

/// 仅用于显式指定早于 `v0.3.1` 且不含随包证明的历史版本回退。
async fn verify_manifest_with_gh_in_path(
    bytes: &[u8],
    repo: &str,
    tag: &str,
    path_env: Option<&std::ffi::OsStr>,
) -> Result<()> {
    let gh = std::env::split_paths(path_env.unwrap_or_default())
        .filter(|p| p.is_absolute())
        .map(|p| p.join(if cfg!(windows) { "gh.exe" } else { "gh" }))
        .find(|p| p.is_file())
        .context(format!(
            "历史版本 {tag} 未附带 {ATTESTATION_BUNDLE_ASSET_NAME}，回退校验需要独立安装支持 attestation verify 的 GitHub CLI；未执行更新"
        ))?;
    verify_manifest_with_gh_using(&gh, bytes, repo, tag).await
}

async fn verify_manifest_provenance_with_path(
    input: ProvenanceInput,
    path_env: Option<&std::ffi::OsStr>,
) -> Result<()> {
    if let Some(bundle_bytes) = input.bundle_bytes {
        let manifest_bytes = input.manifest_bytes;
        let repo = input.repo;
        let tag = input.tag;
        return tokio::task::spawn_blocking(move || {
            verify_sigstore_bundle_native(&manifest_bytes, &bundle_bytes, &repo, &tag)
        })
        .await?;
    }
    if is_legacy_gh_fallback_eligible(input.explicit_tag, &input.target_ver) {
        return verify_manifest_with_gh_in_path(
            &input.manifest_bytes,
            &input.repo,
            &input.tag,
            path_env,
        )
        .await;
    }
    bail!(
        "发布证明缺失：发行版 {} 缺少 {}；未执行安装，不自动降级为仅校验 SHA-256。",
        input.tag,
        ATTESTATION_BUNDLE_ASSET_NAME
    );
}

/// 正式验源入口：有随包证明时全程走原生 Rust 离线 Sigstore 校验（绝不定位或调用 `gh`）；
/// 仅当显式指定早于 `v0.3.1` 且缺少随包证明的历史标签时才回退至独立 `gh`。
async fn verify_manifest_provenance(input: ProvenanceInput) -> Result<()> {
    let path_env = std::env::var_os("PATH");
    verify_manifest_provenance_with_path(input, path_env.as_deref()).await
}

#[allow(clippy::too_many_arguments)]
async fn perform_update<FP, FC>(
    opts: &SelfUpdateOptions,
    current_version: &str,
    target: ReleaseTarget,
    exe_path: &Path,
    agent_dir: &Path,
    endpoint: &UpdateEndpoint,
    verify_provenance: impl FnOnce(ProvenanceInput) -> FP,
    verify_candidate: impl FnOnce(PathBuf, String) -> FC,
) -> Result<UpdateOutcome>
where
    FP: std::future::Future<Output = Result<()>>,
    FC: std::future::Future<Output = Result<()>>,
{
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
    let primary_asset = find_unique_asset(&release.assets, &primary_archive)?;
    let legacy_asset = find_unique_asset(&release.assets, &legacy_archive)?;
    let (archive_asset, archive_name, expected_entry) = match (primary_asset, legacy_asset) {
        (Some(_), Some(_)) => bail!(
            "Release {target_tag} contains ambiguous archive assets ({primary_archive} and {legacy_archive})"
        ),
        (Some(a), None) => (a, primary_archive, target.expected_entry_path(&target_tag)),
        // 兼容 v0.1.0–v0.1.2 改名前以 `pi-v*` 命名的历史发行包。
        (None, Some(a)) => (a, legacy_archive, target.legacy_entry_path(&target_tag)),
        (None, None) => bail!(
            "Release {target_tag} does not include {primary_archive}. \
             Update from source with: cargo install --locked --git https://github.com/{}.git --tag {target_tag} pi-coding-agent --force",
            endpoint.repo
        ),
    };
    let checksums_asset = find_unique_asset(&release.assets, CHECKSUMS_ASSET_NAME)?
        .ok_or_else(|| anyhow!("Release {target_tag} is missing {CHECKSUMS_ASSET_NAME}"))?;
    let bundle_asset = find_unique_asset(&release.assets, ATTESTATION_BUNDLE_ASSET_NAME)?;

    let verify = Progress::new("Verifying release provenance…");
    let checksums_bytes = fetch_bounded_bytes(
        &client,
        &checksums_asset.browser_download_url,
        endpoint.allow_http_host.as_deref(),
        MAX_META_BYTES,
        "text/plain",
    )
    .await?;
    let bundle_bytes = match bundle_asset {
        Some(asset) => Some(
            fetch_bounded_bytes(
                &client,
                &asset.browser_download_url,
                endpoint.allow_http_host.as_deref(),
                MAX_ATTESTATION_BUNDLE_BYTES,
                "application/json",
            )
            .await
            .context("下载随包发布证明失败")?,
        ),
        None => None,
    };

    // 先完成发布证明验源，通过后再解析目标校验和并下载安装包。
    verify_provenance(ProvenanceInput {
        manifest_bytes: checksums_bytes.clone(),
        bundle_bytes,
        repo: endpoint.repo.clone(),
        tag: target_tag.clone(),
        target_ver: target_ver.clone(),
        explicit_tag: requested_tag.is_some(),
    })
    .await?;

    let checksums_text =
        std::str::from_utf8(&checksums_bytes).context("SHA256SUMS.txt is not valid UTF-8")?;
    let expected_sha = parse_sha256sums(checksums_text, &archive_name)?;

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

    let staged = tokio::task::spawn_blocking(move || -> Result<TempPath> {
        extract_binary_to_dir(
            downloaded_archive.path(),
            kind,
            &expected_entry,
            &dest_dir,
            MAX_ARCHIVE_BYTES,
        )
    })
    .await??;

    let expected_version = target_ver.to_string();
    verify_candidate(staged.to_path_buf(), expected_version).await?;

    tokio::task::spawn_blocking(move || replace_executable(&exe_owned, staged)).await??;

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

    // 老版归档夹具只测试提取和替换，不连接线上证明服务，也不执行假二进制。
    async fn perform_update(
        opts: &SelfUpdateOptions,
        version: &str,
        target: ReleaseTarget,
        exe: &Path,
        dir: &Path,
        endpoint: &UpdateEndpoint,
    ) -> Result<UpdateOutcome> {
        super::perform_update(
            opts,
            version,
            target,
            exe,
            dir,
            endpoint,
            |_| async { Ok(()) },
            |_, _| async { Ok(()) },
        )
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
        assert_eq!(std::fs::read(&*staged).unwrap(), b"NEW-WIN-BIN");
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
        assert_eq!(std::fs::read(&*staged).unwrap(), b"NEW-UNIX-BIN");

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
            |input| async move {
                assert_eq!(input.tag, "v0.1.2");
                assert!(!input.manifest_bytes.is_empty());
                bail!("模拟证明不可用")
            },
            |_, _| async { Ok(()) },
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

    const REAL_V0_3_0_MANIFEST: &[u8] =
        include_bytes!("../tests/fixtures/sigstore/v0.3.0-SHA256SUMS.txt");
    const REAL_V0_3_0_BUNDLE: &[u8] =
        include_bytes!("../tests/fixtures/sigstore/v0.3.0-SHA256SUMS.txt.sigstore.json");

    async fn spawn_counted_mock_server_on(
        listener: TcpListener,
        routes: HashMap<String, (u16, String, Vec<u8>)>,
    ) -> (String, Arc<std::sync::Mutex<HashMap<String, usize>>>) {
        let addr = listener.local_addr().unwrap();
        let counts: Arc<std::sync::Mutex<HashMap<String, usize>>> =
            Arc::new(std::sync::Mutex::new(HashMap::new()));
        let counts_clone = counts.clone();
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let routes = routes.clone();
                let counts = counts_clone.clone();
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
                        .unwrap_or("/")
                        .to_owned();
                    *counts.lock().unwrap().entry(path.clone()).or_default() += 1;
                    let (status, ct, body) = routes.get(&path).cloned().unwrap_or((
                        404,
                        "text/plain".into(),
                        b"not found".to_vec(),
                    ));
                    let header = format!(
                        "HTTP/1.1 {status} OK\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = socket.write_all(header.as_bytes()).await;
                    let _ = socket.write_all(&body).await;
                });
            }
        });
        (format!("http://{addr}"), counts)
    }

    #[test]
    fn d4_native_sigstore_verifies_real_v0_3_0_bundle_and_distinguishes_all_failures() {
        use base64::Engine as _;

        // 正例：真实 v0.3.0 公开清单 + 随包证明完全离线验证通过。
        verify_sigstore_bundle_native(
            REAL_V0_3_0_MANIFEST,
            REAL_V0_3_0_BUNDLE,
            DEFAULT_REPO,
            "v0.3.0",
        )
        .unwrap();

        // 反例 1：清单改动 1 字节 -> 明确归类为清单摘要不符。
        let mut tampered_manifest = REAL_V0_3_0_MANIFEST.to_vec();
        tampered_manifest[0] = if tampered_manifest[0] == b'0' {
            b'1'
        } else {
            b'0'
        };
        let err = verify_sigstore_bundle_native(
            &tampered_manifest,
            REAL_V0_3_0_BUNDLE,
            DEFAULT_REPO,
            "v0.3.0",
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("发布清单摘要不符"),
            "unexpected manifest tamper error: {err}"
        );

        // 反例 2：错误仓库 / 错误标签 -> 明确归类为身份不符（与单纯签名损坏区分）。
        let wrong_repo = verify_sigstore_bundle_native(
            REAL_V0_3_0_MANIFEST,
            REAL_V0_3_0_BUNDLE,
            "other-org/pi-agent-rust",
            "v0.3.0",
        )
        .unwrap_err();
        assert!(
            wrong_repo.to_string().contains("发布来源身份不符"),
            "unexpected wrong repo error: {wrong_repo}"
        );
        let wrong_tag = verify_sigstore_bundle_native(
            REAL_V0_3_0_MANIFEST,
            REAL_V0_3_0_BUNDLE,
            DEFAULT_REPO,
            "v0.3.1",
        )
        .unwrap_err();
        assert!(
            wrong_tag.to_string().contains("发布来源身份不符"),
            "unexpected wrong tag error: {wrong_tag}"
        );

        // 反例 3：篡改 DSSE 签名字节 -> 归类为签名/证书/日志无效（非身份不符）。
        let mut sig_json: serde_json::Value = serde_json::from_slice(REAL_V0_3_0_BUNDLE).unwrap();
        let orig_sig = sig_json["dsseEnvelope"]["signatures"][0]["sig"]
            .as_str()
            .unwrap();
        let mut sig_bytes = base64::engine::general_purpose::STANDARD
            .decode(orig_sig)
            .unwrap();
        let last = sig_bytes.len() - 1;
        sig_bytes[last] ^= 0xff;
        sig_json["dsseEnvelope"]["signatures"][0]["sig"] =
            serde_json::Value::String(base64::engine::general_purpose::STANDARD.encode(&sig_bytes));
        let bad_sig_err = verify_sigstore_bundle_native(
            REAL_V0_3_0_MANIFEST,
            &serde_json::to_vec(&sig_json).unwrap(),
            DEFAULT_REPO,
            "v0.3.0",
        )
        .unwrap_err();
        assert!(
            bad_sig_err
                .to_string()
                .contains("发布证明签名、证书链或透明日志无效"),
            "unexpected bad sig error: {bad_sig_err}"
        );
        assert!(!bad_sig_err.to_string().contains("发布来源身份不符"));

        // 反例 4：篡改 Rekor 透明日志证明（inclusionProof rootHash）-> 拒绝。
        let mut tlog_json: serde_json::Value = serde_json::from_slice(REAL_V0_3_0_BUNDLE).unwrap();
        tlog_json["verificationMaterial"]["tlogEntries"][0]["inclusionProof"]["rootHash"] =
            serde_json::Value::String(base64::engine::general_purpose::STANDARD.encode([0u8; 32]));
        let bad_tlog_err = verify_sigstore_bundle_native(
            REAL_V0_3_0_MANIFEST,
            &serde_json::to_vec(&tlog_json).unwrap(),
            DEFAULT_REPO,
            "v0.3.0",
        )
        .unwrap_err();
        assert!(
            bad_tlog_err
                .to_string()
                .contains("发布证明签名、证书链或透明日志无效"),
            "unexpected bad tlog error: {bad_tlog_err}"
        );

        // 反例 5：破坏签名证书字节 -> 拒绝。
        let mut cert_json: serde_json::Value = serde_json::from_slice(REAL_V0_3_0_BUNDLE).unwrap();
        cert_json["verificationMaterial"]["certificate"]["rawBytes"] = serde_json::Value::String(
            base64::engine::general_purpose::STANDARD.encode(b"bad-cert"),
        );
        let bad_cert_err = verify_sigstore_bundle_native(
            REAL_V0_3_0_MANIFEST,
            &serde_json::to_vec(&cert_json).unwrap(),
            DEFAULT_REPO,
            "v0.3.0",
        )
        .unwrap_err();
        assert!(
            bad_cert_err
                .to_string()
                .contains("发布证明签名、证书链或透明日志无效"),
            "unexpected bad cert error: {bad_cert_err}"
        );

        // 反例 6：使用无 Fulcio/Rekor 权威的空信任根 -> 拒绝。
        let empty_root = TrustedRoot::from_json(
            r#"{"mediaType":"application/vnd.dev.sigstore.trustedroot+json;version=0.1","tlogs":[],"certificateAuthorities":[],"ctlogs":[],"timestampAuthorities":[]}"#,
        )
        .unwrap();
        let bad_root_err = verify_sigstore_bundle_with_root(
            REAL_V0_3_0_MANIFEST,
            REAL_V0_3_0_BUNDLE,
            DEFAULT_REPO,
            "v0.3.0",
            &empty_root,
        )
        .unwrap_err();
        assert!(
            bad_root_err
                .to_string()
                .contains("发布证明签名、证书链或透明日志无效"),
            "unexpected bad root error: {bad_root_err}"
        );

        // 反例 7：损坏 JSON 或拼接多行 JSONL -> 拒绝。
        assert!(verify_sigstore_bundle_native(
            REAL_V0_3_0_MANIFEST,
            b"{not-json",
            DEFAULT_REPO,
            "v0.3.0"
        )
        .is_err());
        let mut two_lines = REAL_V0_3_0_BUNDLE.to_vec();
        two_lines.extend_from_slice(REAL_V0_3_0_BUNDLE);
        assert!(verify_sigstore_bundle_native(
            REAL_V0_3_0_MANIFEST,
            &two_lines,
            DEFAULT_REPO,
            "v0.3.0"
        )
        .is_err());

        // 反例 8：SLSA/in-toto 声明级检查：重复 SHA256SUMS.txt 主体、缺失主体、错误工作流路径均拒绝。
        let manifest_sha = sha256_hex(REAL_V0_3_0_MANIFEST);
        let bundle_obj: serde_json::Value = serde_json::from_slice(REAL_V0_3_0_BUNDLE).unwrap();
        let payload_b64 = bundle_obj["dsseEnvelope"]["payload"].as_str().unwrap();
        let payload_bytes = base64::engine::general_purpose::STANDARD
            .decode(payload_b64)
            .unwrap();
        verify_in_toto_slsa_statement(&payload_bytes, &manifest_sha, DEFAULT_REPO, "v0.3.0")
            .unwrap();

        let mut dup_stmt: serde_json::Value = serde_json::from_slice(&payload_bytes).unwrap();
        let first_subject = dup_stmt["subject"][0].clone();
        dup_stmt["subject"]
            .as_array_mut()
            .unwrap()
            .push(first_subject);
        let dup_err = verify_in_toto_slsa_statement(
            &serde_json::to_vec(&dup_stmt).unwrap(),
            &manifest_sha,
            DEFAULT_REPO,
            "v0.3.0",
        )
        .unwrap_err();
        assert!(dup_err.to_string().contains("重复"), "{dup_err}");

        let mut missing_stmt: serde_json::Value = serde_json::from_slice(&payload_bytes).unwrap();
        missing_stmt["subject"]
            .as_array_mut()
            .unwrap()
            .retain(|s| s["name"].as_str() != Some(CHECKSUMS_ASSET_NAME));
        assert!(verify_in_toto_slsa_statement(
            &serde_json::to_vec(&missing_stmt).unwrap(),
            &manifest_sha,
            DEFAULT_REPO,
            "v0.3.0",
        )
        .is_err());

        let mut bad_wf: serde_json::Value = serde_json::from_slice(&payload_bytes).unwrap();
        bad_wf["predicate"]["buildDefinition"]["externalParameters"]["workflow"]["path"] =
            serde_json::Value::String(".github/workflows/evil.yml".into());
        let bad_wf_err = verify_in_toto_slsa_statement(
            &serde_json::to_vec(&bad_wf).unwrap(),
            &manifest_sha,
            DEFAULT_REPO,
            "v0.3.0",
        )
        .unwrap_err();
        assert!(
            bad_wf_err.to_string().contains("发布来源身份不符"),
            "{bad_wf_err}"
        );
    }

    #[tokio::test]
    async fn d4_native_path_never_spawns_sentinel_gh_and_blocks_archive_on_proof_failure() {
        let target = ReleaseTarget {
            triple: "x86_64-pc-windows-msvc",
            archive_ext: "zip",
            bin_name: "pi-rs.exe",
            legacy_bin_name: "pi.exe",
            kind: ArchiveKind::Zip,
        };

        // 在隔离目录放置哨兵假 gh：一旦被执行就写入标记文件（或无法运行直接报错）。
        let sentinel_dir = tempfile::tempdir().unwrap();
        let sentinel_marker = sentinel_dir.path().join("gh-was-invoked.marker");
        let sentinel_gh = sentinel_dir
            .path()
            .join(if cfg!(windows) { "gh.exe" } else { "gh" });
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::write(
                &sentinel_gh,
                format!(
                    "#!/bin/sh\necho called > \"{}\"\nexit 0\n",
                    sentinel_marker.display()
                ),
            )
            .unwrap();
            std::fs::set_permissions(&sentinel_gh, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        #[cfg(windows)]
        {
            // 在 Windows 上编译一个极小真实 .exe 哨兵，若被调用会创建 marker 文件并退出 99。
            let cs = format!(
                "using System.IO; public class Sentinel {{ public static int Main() {{ File.WriteAllText(@\"{}\", \"called\"); return 99; }} }}",
                sentinel_marker.display()
            );
            let ps = format!(
                "Add-Type -OutputAssembly '{}' -OutputType ConsoleApplication -TypeDefinition @'\n{}\n'@",
                sentinel_gh.display(),
                cs
            );
            let out = std::process::Command::new("powershell.exe")
                .args(["-NoProfile", "-NonInteractive", "-Command", &ps])
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "failed to build sentinel gh.exe: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        let sentinel_path_env = sentinel_dir.path().as_os_str().to_os_string();

        // 1) 正例（原生验源路径）：真实 v0.3.0 清单 + 证明通过离线验证且哨兵 gh 零调用。
        let archive_name = target.archive_name("v0.3.0");
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let rel_json = serde_json::json!({
            "tag_name": "v0.3.0",
            "assets": [
                { "name": archive_name, "browser_download_url": format!("{base}/dl/{archive_name}") },
                { "name": CHECKSUMS_ASSET_NAME, "browser_download_url": format!("{base}/dl/{CHECKSUMS_ASSET_NAME}") },
                { "name": ATTESTATION_BUNDLE_ASSET_NAME, "browser_download_url": format!("{base}/dl/{ATTESTATION_BUNDLE_ASSET_NAME}") }
            ]
        })
        .to_string();
        let mut routes = HashMap::new();
        routes.insert(
            format!("/repos/{DEFAULT_REPO}/releases/latest"),
            (200, "application/json".into(), rel_json.into_bytes()),
        );
        routes.insert(
            format!("/dl/{CHECKSUMS_ASSET_NAME}"),
            (200, "text/plain".into(), REAL_V0_3_0_MANIFEST.to_vec()),
        );
        routes.insert(
            format!("/dl/{ATTESTATION_BUNDLE_ASSET_NAME}"),
            (200, "application/json".into(), REAL_V0_3_0_BUNDLE.to_vec()),
        );
        routes.insert(
            format!("/dl/{archive_name}"),
            (
                200,
                "application/octet-stream".into(),
                b"wrong-archive-bytes".to_vec(),
            ),
        );
        let (base, counts) = spawn_counted_mock_server_on(listener, routes).await;
        let ep = UpdateEndpoint {
            api_base: base,
            repo: DEFAULT_REPO.into(),
            allow_http_host: Some("127.0.0.1".into()),
        };

        let dir = tempfile::tempdir().unwrap();
        let exe = dir.path().join("pi-rs.exe");
        let agent_dir = dir.path().join("agent");
        std::fs::write(&exe, b"ORIGINAL-BIN").unwrap();

        // --check 不下载清单、证明或归档。
        let check_res = super::perform_update(
            &SelfUpdateOptions {
                check_only: true,
                ..Default::default()
            },
            "0.2.1",
            target,
            &exe,
            &agent_dir,
            &ep,
            |input| {
                let p = sentinel_path_env.clone();
                async move { verify_manifest_provenance_with_path(input, Some(p.as_os_str())).await }
            },
            |_, _| async { Ok(()) },
        )
        .await
        .unwrap();
        assert_eq!(
            check_res,
            UpdateOutcome::UpdateAvailable {
                current: "0.2.1".into(),
                latest: "0.3.0".into(),
            }
        );
        assert_eq!(
            counts
                .lock()
                .unwrap()
                .get(&format!("/dl/{archive_name}"))
                .copied()
                .unwrap_or(0),
            0
        );
        assert_eq!(
            counts
                .lock()
                .unwrap()
                .get(&format!("/dl/{ATTESTATION_BUNDLE_ASSET_NAME}"))
                .copied()
                .unwrap_or(0),
            0
        );

        // 真正更新流程：原生 Sigstore 验源通过（哨兵 gh 未被触发）→ 下载归档 → 归档摘要不符中止且原程序未动。
        let err = super::perform_update(
            &SelfUpdateOptions::default(),
            "0.2.1",
            target,
            &exe,
            &agent_dir,
            &ep,
            |input| {
                let p = sentinel_path_env.clone();
                async move { verify_manifest_provenance_with_path(input, Some(p.as_os_str())).await }
            },
            |_, _| async { Ok(()) },
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("SHA-256 verification failed"),
            "expected archive checksum mismatch after native attestation passed, got: {err}"
        );
        assert!(
            !sentinel_marker.exists(),
            "native verification path must NEVER execute gh"
        );
        assert_eq!(
            counts
                .lock()
                .unwrap()
                .get(&format!("/dl/{archive_name}"))
                .copied()
                .unwrap_or(0),
            1
        );
        assert_eq!(std::fs::read(&exe).unwrap(), b"ORIGINAL-BIN");

        // 2) 反例：v0.3.1 缺失随包证明（即便带 --force）-> 绝不回退 gh、绝不下载归档、原程序未动。
        let archive_31 = target.archive_name("v0.3.1");
        let l2 = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let b2 = format!("http://{}", l2.local_addr().unwrap());
        let rel_missing = serde_json::json!({
            "tag_name": "v0.3.1",
            "assets": [
                { "name": archive_31, "browser_download_url": format!("{b2}/dl/{archive_31}") },
                { "name": CHECKSUMS_ASSET_NAME, "browser_download_url": format!("{b2}/dl/{CHECKSUMS_ASSET_NAME}") }
            ]
        })
        .to_string();
        let mut r2 = HashMap::new();
        r2.insert(
            format!("/repos/{DEFAULT_REPO}/releases/tags/v0.3.1"),
            (200, "application/json".into(), rel_missing.into_bytes()),
        );
        r2.insert(
            format!("/dl/{CHECKSUMS_ASSET_NAME}"),
            (200, "text/plain".into(), REAL_V0_3_0_MANIFEST.to_vec()),
        );
        r2.insert(
            format!("/dl/{archive_31}"),
            (
                200,
                "application/octet-stream".into(),
                b"should-never-download".to_vec(),
            ),
        );
        let (b2, c2) = spawn_counted_mock_server_on(l2, r2).await;
        let ep2 = UpdateEndpoint {
            api_base: b2,
            repo: DEFAULT_REPO.into(),
            allow_http_host: Some("127.0.0.1".into()),
        };
        let miss_err = super::perform_update(
            &SelfUpdateOptions {
                tag: Some("v0.3.1".into()),
                force: true,
                check_only: false,
            },
            "0.3.0",
            target,
            &exe,
            &agent_dir,
            &ep2,
            |input| {
                let p = sentinel_path_env.clone();
                async move { verify_manifest_provenance_with_path(input, Some(p.as_os_str())).await }
            },
            |_, _| async { Ok(()) },
        )
        .await
        .unwrap_err();
        assert!(miss_err.to_string().contains("发布证明缺失"), "{miss_err}");
        assert!(
            !sentinel_marker.exists(),
            "v0.3.1 must never fall back to gh"
        );
        assert_eq!(
            c2.lock()
                .unwrap()
                .get(&format!("/dl/{archive_31}"))
                .copied()
                .unwrap_or(0),
            0,
            "archive must not be downloaded when provenance fails"
        );
        assert_eq!(std::fs::read(&exe).unwrap(), b"ORIGINAL-BIN");

        // 3) 反例：随包证明超限（> 256 KiB）& 重复附件 & 限流 429 -> 均不下载归档、原程序未动。
        let l3 = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let b3 = format!("http://{}", l3.local_addr().unwrap());
        let rel_big = serde_json::json!({
            "tag_name": "v0.3.1",
            "assets": [
                { "name": archive_31, "browser_download_url": format!("{b3}/dl/{archive_31}") },
                { "name": CHECKSUMS_ASSET_NAME, "browser_download_url": format!("{b3}/dl/{CHECKSUMS_ASSET_NAME}") },
                { "name": ATTESTATION_BUNDLE_ASSET_NAME, "browser_download_url": format!("{b3}/dl/{ATTESTATION_BUNDLE_ASSET_NAME}") }
            ]
        })
        .to_string();
        let rel_dup = serde_json::json!({
            "tag_name": "v0.3.2",
            "assets": [
                { "name": target.archive_name("v0.3.2"), "browser_download_url": format!("{b3}/dl/a.zip") },
                { "name": CHECKSUMS_ASSET_NAME, "browser_download_url": format!("{b3}/dl/{CHECKSUMS_ASSET_NAME}") },
                { "name": ATTESTATION_BUNDLE_ASSET_NAME, "browser_download_url": format!("{b3}/dl/b1.json") },
                { "name": ATTESTATION_BUNDLE_ASSET_NAME, "browser_download_url": format!("{b3}/dl/b2.json") }
            ]
        })
        .to_string();
        let mut r3 = HashMap::new();
        r3.insert(
            format!("/repos/{DEFAULT_REPO}/releases/tags/v0.3.1"),
            (200, "application/json".into(), rel_big.into_bytes()),
        );
        r3.insert(
            format!("/repos/{DEFAULT_REPO}/releases/tags/v0.3.2"),
            (200, "application/json".into(), rel_dup.into_bytes()),
        );
        r3.insert(
            format!("/repos/{DEFAULT_REPO}/releases/tags/v0.3.3"),
            (429, "application/json".into(), b"rate limit".to_vec()),
        );
        r3.insert(
            format!("/dl/{CHECKSUMS_ASSET_NAME}"),
            (200, "text/plain".into(), REAL_V0_3_0_MANIFEST.to_vec()),
        );
        r3.insert(
            format!("/dl/{ATTESTATION_BUNDLE_ASSET_NAME}"),
            (
                200,
                "application/json".into(),
                vec![b' '; MAX_ATTESTATION_BUNDLE_BYTES + 1],
            ),
        );
        r3.insert(
            format!("/dl/{archive_31}"),
            (200, "application/octet-stream".into(), b"never".to_vec()),
        );
        let (b3, c3) = spawn_counted_mock_server_on(l3, r3).await;
        let ep3 = UpdateEndpoint {
            api_base: b3,
            repo: DEFAULT_REPO.into(),
            allow_http_host: Some("127.0.0.1".into()),
        };

        let big_err = super::perform_update(
            &SelfUpdateOptions {
                tag: Some("v0.3.1".into()),
                ..Default::default()
            },
            "0.3.0",
            target,
            &exe,
            &agent_dir,
            &ep3,
            verify_manifest_provenance,
            |_, _| async { Ok(()) },
        )
        .await
        .unwrap_err();
        assert!(format!("{big_err:#}").contains("size limit"), "{big_err:#}");
        assert_eq!(
            c3.lock()
                .unwrap()
                .get(&format!("/dl/{archive_31}"))
                .copied()
                .unwrap_or(0),
            0
        );

        let dup_err = super::perform_update(
            &SelfUpdateOptions {
                tag: Some("v0.3.2".into()),
                ..Default::default()
            },
            "0.3.0",
            target,
            &exe,
            &agent_dir,
            &ep3,
            verify_manifest_provenance,
            |_, _| async { Ok(()) },
        )
        .await
        .unwrap_err();
        assert!(dup_err.to_string().contains("重复附件"), "{dup_err}");

        let rl_err = super::perform_update(
            &SelfUpdateOptions {
                tag: Some("v0.3.3".into()),
                ..Default::default()
            },
            "0.3.0",
            target,
            &exe,
            &agent_dir,
            &ep3,
            verify_manifest_provenance,
            |_, _| async { Ok(()) },
        )
        .await
        .unwrap_err();
        assert!(rl_err.to_string().contains("限流"), "{rl_err}");
        assert_eq!(std::fs::read(&exe).unwrap(), b"ORIGINAL-BIN");

        // 4) 历史标签显式回退资格与取消/候选版本不符均保持原程序未动。
        assert!(!is_legacy_gh_fallback_eligible(
            false,
            &SemVer::parse("0.3.0").unwrap()
        ));
        assert!(is_legacy_gh_fallback_eligible(
            true,
            &SemVer::parse("0.3.0").unwrap()
        ));
        assert!(is_legacy_gh_fallback_eligible(
            true,
            &SemVer::parse("0.2.1").unwrap()
        ));
        assert!(!is_legacy_gh_fallback_eligible(
            true,
            &SemVer::parse("0.3.1-rc.1").unwrap()
        ));
        assert!(!is_legacy_gh_fallback_eligible(
            true,
            &SemVer::parse("0.3.1").unwrap()
        ));

        // 显式指定历史标签 v0.3.0 且无随包证明时走独立 gh 回退：验证哨兵 gh 确被调用且失败时拒绝安装。
        let legacy_err = verify_manifest_provenance_with_path(
            ProvenanceInput {
                manifest_bytes: REAL_V0_3_0_MANIFEST.to_vec(),
                bundle_bytes: None,
                repo: DEFAULT_REPO.into(),
                tag: "v0.3.0".into(),
                target_ver: SemVer::parse("0.3.0").unwrap(),
                explicit_tag: true,
            },
            Some(sentinel_path_env.as_os_str()),
        )
        .await;
        assert!(
            sentinel_marker.exists(),
            "explicit legacy tag < v0.3.1 should invoke gh fallback"
        );
        #[cfg(windows)]
        assert!(legacy_err.is_err());
        #[cfg(unix)]
        assert!(legacy_err.is_ok());

        // 5) 候选二进制版本校验失败时清理暂存并保留原程序。
        let entry_path = target.expected_entry_path("v0.3.1");
        let zip_bytes = make_zip(&[(&entry_path, b"NOT-A-VALID-BINARY")]);
        let sums = format!(
            "{}  {archive_31}\n{}  install.ps1\n{}  install.sh\n",
            sha256_hex(&zip_bytes),
            "a".repeat(64),
            "b".repeat(64),
        );
        let l4 = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let b4 = format!("http://{}", l4.local_addr().unwrap());
        let rel4 = serde_json::json!({
            "tag_name": "v0.3.1",
            "assets": [
                { "name": archive_31, "browser_download_url": format!("{b4}/dl/{archive_31}") },
                { "name": CHECKSUMS_ASSET_NAME, "browser_download_url": format!("{b4}/dl/{CHECKSUMS_ASSET_NAME}") }
            ]
        })
        .to_string();
        let mut r4 = HashMap::new();
        r4.insert(
            format!("/repos/{DEFAULT_REPO}/releases/latest"),
            (200, "application/json".into(), rel4.into_bytes()),
        );
        r4.insert(
            format!("/dl/{CHECKSUMS_ASSET_NAME}"),
            (200, "text/plain".into(), sums.into_bytes()),
        );
        r4.insert(
            format!("/dl/{archive_31}"),
            (200, "application/octet-stream".into(), zip_bytes),
        );
        let (b4, _) = spawn_counted_mock_server_on(l4, r4).await;
        let ep4 = UpdateEndpoint {
            api_base: b4,
            repo: DEFAULT_REPO.into(),
            allow_http_host: Some("127.0.0.1".into()),
        };
        let cand_err = super::perform_update(
            &SelfUpdateOptions::default(),
            "0.3.0",
            target,
            &exe,
            &agent_dir,
            &ep4,
            |_| async { Ok(()) },
            verify_staged_binary_version,
        )
        .await
        .unwrap_err();
        assert!(
            cand_err.to_string().contains("候选程序"),
            "expected candidate binary check failure: {cand_err}"
        );
        assert_eq!(std::fs::read(&exe).unwrap(), b"ORIGINAL-BIN");

        // 6) 请求中途取消（drop future）不会改动原程序。
        let hang_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let hang_addr = hang_listener.local_addr().unwrap();
        let _hang_server = tokio::spawn(async move {
            if let Ok((_socket, _)) = hang_listener.accept().await {
                tokio::time::sleep(Duration::from_secs(30)).await;
            }
        });
        let hang_ep = UpdateEndpoint {
            api_base: format!("http://{hang_addr}"),
            repo: DEFAULT_REPO.into(),
            allow_http_host: Some("127.0.0.1".into()),
        };
        let timed_out = tokio::time::timeout(
            Duration::from_millis(80),
            super::perform_update(
                &SelfUpdateOptions::default(),
                "0.3.0",
                target,
                &exe,
                &agent_dir,
                &hang_ep,
                verify_manifest_provenance,
                verify_staged_binary_version,
            ),
        )
        .await;
        assert!(timed_out.is_err());
        assert_eq!(std::fs::read(&exe).unwrap(), b"ORIGINAL-BIN");
    }
}
