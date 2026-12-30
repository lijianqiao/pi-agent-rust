//! Path resolution for tools (port of `core/tools/path-utils.ts` + `utils/paths.ts`).
//!
//! Tools that need an existing file try several spellings of the path the model wrote:
//! as written, macOS screenshot `AM/PM` with a narrow no-break space, NFD accents, curly
//! apostrophes, and the same with Unicode spaces replaced by plain ones.

use std::path::{Component, Path, PathBuf};
use unicode_normalization::UnicodeNormalization;

pub fn home_dir() -> PathBuf {
    ["HOME", "USERPROFILE"]
        .into_iter()
        .filter_map(std::env::var_os)
        .find(|p| !p.is_empty())
        .map(PathBuf::from)
        .or_else(dirs::home_dir)
        .unwrap_or_else(|| PathBuf::from("/"))
}

/// `~` expansion and `file://` URL decoding; otherwise the path as written.
pub fn normalize_path(input: &str) -> String {
    if input == "~" {
        return home_dir().to_string_lossy().into_owned();
    }
    let relative = input.strip_prefix("~/");
    #[cfg(windows)]
    let relative = relative.or_else(|| input.strip_prefix("~\\"));
    if let Some(rest) = relative {
        return home_dir().join(rest).to_string_lossy().into_owned();
    }
    if let Some(rest) = input.strip_prefix("file://") {
        // file:///abs/path or file://host/path (host ignored on unix)
        let path = if rest.starts_with('/') {
            rest.to_string()
        } else {
            rest.find('/')
                .map(|i| rest[i..].to_string())
                .unwrap_or_default()
        };
        return percent_decode(&path);
    }
    input.to_string()
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && bytes[i + 1].is_ascii_hexdigit()
            && bytes[i + 2].is_ascii_hexdigit()
        {
            if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Lexically normalize `.` and `..` like Node's `path.resolve`.
pub fn lexical_normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    // at root: stay
                }
                if out.as_os_str().is_empty() {
                    out.push("/");
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    if out.as_os_str().is_empty() {
        out.push("/");
    }
    out
}

/// Resolve `input` against `base_dir` (absolute paths stay absolute).
pub fn resolve_path(input: &str, base_dir: &Path) -> PathBuf {
    let normalized = normalize_path(input);
    let p = Path::new(&normalized);
    if p.is_absolute() {
        lexical_normalize(p)
    } else {
        let base = normalize_path(&base_dir.to_string_lossy());
        lexical_normalize(&Path::new(&base).join(p))
    }
}

/// What `write` creates: the path as written, resolved against cwd.
pub fn resolve_to_cwd(file_path: &str, cwd: &Path) -> PathBuf {
    resolve_path(file_path, cwd)
}

/// One spelling of a path and where it places.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathCandidate {
    pub spelling: String,
    pub absolute_path: PathBuf,
}

const UNICODE_SPACES: &[char] = &[
    '\u{00A0}', '\u{2000}', '\u{2001}', '\u{2002}', '\u{2003}', '\u{2004}', '\u{2005}', '\u{2006}',
    '\u{2007}', '\u{2008}', '\u{2009}', '\u{200A}', '\u{202F}', '\u{205F}', '\u{3000}',
];

fn variants(p: &str) -> Vec<String> {
    let decomposed: String = p.nfd().collect();
    let ampm = regex::Regex::new(r"(?i) (AM|PM)\.").unwrap();
    vec![
        p.to_string(),
        ampm.replace_all(p, "\u{202F}$1.").into_owned(),
        decomposed.clone(),
        p.replace('\'', "\u{2019}"),
        decomposed.replace('\'', "\u{2019}"),
    ]
}

fn forms(p: &str) -> Vec<String> {
    let plain: String = p
        .chars()
        .map(|c| if UNICODE_SPACES.contains(&c) { ' ' } else { c })
        .collect();
    let mut v = variants(p);
    v.extend(variants(&plain));
    v
}

/// Places a path may name, in the order tried; deduplicated by place, first is as written.
pub fn read_candidates(file_path: &str, cwd: &Path) -> Vec<PathCandidate> {
    let mut out: Vec<PathCandidate> = vec![];
    for spelling in forms(file_path) {
        let absolute_path = resolve_to_cwd(&spelling, cwd);
        if !out.iter().any(|c| c.absolute_path == absolute_path) {
            out.push(PathCandidate {
                spelling,
                absolute_path,
            });
        }
    }
    out
}

/// The first candidate naming a local entry (by `symlink_metadata`), else the path as written.
/// 打开前拒绝特殊文件，打开后再检查句柄，防止路径在检查后被换成管道。
pub(super) fn open_read_file(
    candidates: &[PathCandidate],
) -> std::io::Result<(PathCandidate, std::fs::File)> {
    let candidate = find_file(candidates)?;
    let path = &candidate.absolute_path;
    let unsupported =
        || std::io::Error::new(std::io::ErrorKind::InvalidInput, "read 只支持普通文件");
    if !path.metadata()?.is_file() {
        return Err(unsupported());
    }
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NONBLOCK | libc::O_NOCTTY);
    }
    let file = options.open(path)?;
    if !file.metadata()?.is_file() {
        return Err(unsupported());
    }
    Ok((candidate, file))
}

/// Returns the candidate, or an error for a failure other than absence.
pub fn find_file(candidates: &[PathCandidate]) -> Result<PathCandidate, std::io::Error> {
    let written = candidates[0].clone();
    if candidates.len() > 1 {
        let mut found = None;
        for c in candidates {
            match std::fs::symlink_metadata(&c.absolute_path) {
                Ok(_) => {
                    found = Some(c.clone());
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => {
                    return Err(std::io::Error::new(
                        e.kind(),
                        format!("Could not check {}: {e}", c.absolute_path.display()),
                    ))
                }
            }
        }
        let c = found.unwrap_or(written);
        std::fs::metadata(&c.absolute_path)
            .map_err(|e| io_error_like_node(e, &c.absolute_path, "access"))?;
        return Ok(c);
    }
    std::fs::metadata(&written.absolute_path)
        .map_err(|e| io_error_like_node(e, &written.absolute_path, "access"))?;
    Ok(written)
}

/// Format an io error the way Node does (`ENOENT: no such file or directory, access '/x'`).
pub fn io_error_like_node(e: std::io::Error, path: &Path, syscall: &str) -> std::io::Error {
    let (code, text) = match e.kind() {
        std::io::ErrorKind::NotFound => ("ENOENT", "no such file or directory"),
        std::io::ErrorKind::PermissionDenied => ("EACCES", "permission denied"),
        std::io::ErrorKind::AlreadyExists => ("EEXIST", "file already exists"),
        _ => return e,
    };
    std::io::Error::new(
        e.kind(),
        format!("{code}: {text}, {syscall} '{}'", path.display()),
    )
}

/// First local place of `file_path` (for CLI `@file` arguments).
pub fn resolve_read_path(file_path: &str, cwd: &Path) -> PathBuf {
    let candidates = read_candidates(file_path, cwd);
    candidates
        .iter()
        .find(|c| match std::fs::symlink_metadata(&c.absolute_path) {
            Ok(_) => true,
            Err(e) => e.kind() != std::io::ErrorKind::NotFound,
        })
        .unwrap_or(&candidates[0])
        .absolute_path
        .clone()
}

/// Shorten a path under the home directory to `~/...`.
pub fn shorten_home_path(path: &str) -> String {
    shorten_under(path, &home_dir().to_string_lossy())
}

fn shorten_under(path: &str, home: &str) -> String {
    let normalized = |s: &str| {
        if cfg!(windows) {
            s.replace('\\', "/")
        } else {
            s.to_owned()
        }
    };
    let full = normalized(path);
    let base = normalized(home);
    let base = base.trim_end_matches('/');
    // 主目录缺失时的根目录兜底不能匹配整个文件系统。
    if base.is_empty() || (cfg!(windows) && base.len() == 2 && base.ends_with(':')) {
        return path.to_owned();
    }
    let Some(prefix) = full.get(..base.len()) else {
        return path.to_owned();
    };
    if prefix != base && !(cfg!(windows) && prefix.eq_ignore_ascii_case(base)) {
        return path.to_owned();
    }
    match &full[base.len()..] {
        "" | "/" => "~".into(),
        rest if rest.starts_with('/') => format!("~{rest}"),
        _ => path.to_owned(),
    }
}

/// Path relative to cwd if inside, else absolute; always with `/`.
pub fn format_path_relative_to_cwd_or_absolute(file_path: &str, cwd: &Path) -> String {
    let abs = resolve_path(file_path, cwd);
    let cwd = resolve_path(&cwd.to_string_lossy(), Path::new("/"));
    match abs.strip_prefix(&cwd) {
        Ok(rel) if rel.as_os_str().is_empty() => ".".into(),
        Ok(rel) => rel.to_string_lossy().replace('\\', "/"),
        Err(_) => abs.to_string_lossy().replace('\\', "/"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_home_does_not_shorten_absolute_paths() {
        for home in ["", "/"] {
            assert_eq!(shorten_under("/etc/hosts", home), "/etc/hosts");
            assert_eq!(shorten_under("/", home), "/");
        }
        #[cfg(windows)]
        assert_eq!(
            shorten_under(r"C:\Windows\System32", r"C:\"),
            r"C:\Windows\System32"
        );
    }

    #[cfg(windows)]
    #[test]
    fn windows_home_respects_separator_and_component_boundary() {
        let home = r"C:\Users\Alice\";
        assert_eq!(
            shorten_under(r"c:\users/Alice\项目\src", home),
            "~/项目/src"
        );
        assert_eq!(shorten_under("C:/Users/alice", home), "~");
        assert_eq!(shorten_under("C:/Users/Alice2", home), "C:/Users/Alice2");
        assert_eq!(normalize_path(r"~\src"), normalize_path("~/src"));
    }

    #[test]
    fn resolves_and_expands() {
        let cwd = Path::new("/work/proj");
        assert_eq!(
            resolve_to_cwd("a/../b.txt", cwd),
            PathBuf::from("/work/proj/b.txt")
        );
        assert_eq!(resolve_to_cwd("/etc/x", cwd), PathBuf::from("/etc/x"));
        assert_eq!(
            resolve_to_cwd("file:///tmp/a%20b", cwd),
            PathBuf::from("/tmp/a b")
        );
        assert!(resolve_to_cwd("~/x", cwd).ends_with("x"));
        assert_eq!(
            format_path_relative_to_cwd_or_absolute("src/a.rs", cwd),
            "src/a.rs"
        );
        assert_eq!(
            format_path_relative_to_cwd_or_absolute("/other", cwd),
            "/other"
        );
    }

    #[test]
    fn candidates_cover_screenshot_names() {
        let c = read_candidates("Screenshot 2024 at 1.00.00 PM.png", Path::new("/d"));
        assert_eq!(c[0].spelling, "Screenshot 2024 at 1.00.00 PM.png");
        assert!(c.iter().any(|x| x.spelling.contains("\u{202F}PM.")));
        let c = read_candidates("a\u{3000}b", Path::new("/d"));
        assert!(c.iter().any(|x| x.spelling == "a b"));
    }

    #[test]
    fn finds_alternate_spelling() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("x\u{202F}PM.png"), "1").unwrap();
        let c = read_candidates("x PM.png", dir.path());
        let f = find_file(&c).unwrap();
        assert!(f.spelling.contains('\u{202F}'));
        let missing = find_file(&read_candidates("nope.txt", dir.path())).unwrap_err();
        assert!(missing.to_string().starts_with("ENOENT"));
    }
}

#[test]
fn percent_decode_preserves_malformed_unicode() {
    assert_eq!(percent_decode("%中%F文%20%"), "%中%F文 %");
}
