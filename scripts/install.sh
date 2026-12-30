#!/bin/sh
# 只运行已通过发布证明验证的脚本，详见 README。兼容 POSIX sh。
set -eu
export GH_HOST=github.com GH_PROMPT_DISABLED=1
repo=lijianqiao/pi-agent-rust
dir=${PI_RS_INSTALL_DIR:-$HOME/.local/bin}
fail() { printf 'Error: %s\n' "$*" >&2; exit 1; }
classify_gh_fail() {
    default_msg=$1
    log_file=$2
    if grep -Eiq 'not logged|auth login|GH_TOKEN|HTTP 401|HTTP 403|HTTP 429|rate limit|authentication' "$log_file" 2>/dev/null; then
        fail 'GitHub CLI authentication or rate-limit error. Check "gh auth status" (or retry later); nothing installed.'
    fi
    if grep -Eiq 'dial tcp|i/o timeout|timed out|could not connect|temporary failure|network|TLS|EOF|no such host|connection refused' "$log_file" 2>/dev/null; then
        fail 'Network error contacting GitHub; nothing installed.'
    fi
    fail "$default_msg"
}
case "$dir" in /*) ;; *) fail 'PI_RS_INSTALL_DIR must be absolute' ;; esac
case "$dir" in *:*|*"'"*|*[[:cntrl:]]*) fail 'Invalid PATH directory' ;; esac
os=$(uname -s)
case "$os:$(uname -m)" in
    Linux:x86_64|Linux:amd64) target=x86_64-unknown-linux-gnu ;;
    Darwin:arm64|Darwin:aarch64) target=aarch64-apple-darwin ;;
    *) fail 'Unsupported target. Build from source instead.' ;;
esac
command -v gh >/dev/null 2>&1 || fail 'GitHub CLI (gh) is not installed (note: Git and GitHub CLI are different tools). Install GitHub CLI first or build from verified source (see README).'
gh_help=$(gh attestation verify --help 2>&1) || fail 'Installed GitHub CLI (gh) does not support attestation verification. Upgrade GitHub CLI and retry.'
case "$gh_help" in
    *--signer-workflow*--source-ref*|*--source-ref*--signer-workflow*) ;;
    *) fail 'Installed GitHub CLI (gh) is too old (missing --signer-workflow / --source-ref). Upgrade GitHub CLI and retry.' ;;
esac
work=$(mktemp -d)
stage=''
cleanup() { rm -rf "$work"; if [ -n "$stage" ]; then rm -f "$stage"; fi; }
trap cleanup EXIT
trap 'exit 1' INT TERM HUP
gh_log=$work/gh.log
tag=${PI_RS_VERSION:-}
if [ -z "$tag" ]; then
    if ! tag=$(gh release view --repo "$repo" --json tagName --jq .tagName 2>"$gh_log"); then
        classify_gh_fail 'Cannot resolve release tag.' "$gh_log"
    fi
fi
tag=v${tag#v}
case "$tag" in *[!0-9A-Za-z.+-]*) fail 'Invalid release tag' ;; esac
printf '%s\n' "$tag" | grep -Eq '^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(-[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*)?(\+[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*)?$' || fail 'Invalid release tag'
archive=pi-rs-$tag-$target.tar.gz
if ! gh release download "$tag" --repo "$repo" --pattern SHA256SUMS.txt --dir "$work" >"$gh_log" 2>&1; then
    classify_gh_fail 'Missing release manifest.' "$gh_log"
fi
if ! gh attestation verify "$work/SHA256SUMS.txt" --repo "$repo" --signer-workflow "$repo/.github/workflows/release.yml" --source-ref "refs/tags/$tag" >"$gh_log" 2>&1; then
    classify_gh_fail 'Release provenance verification failed; nothing installed.' "$gh_log"
fi
expected=$(awk -v asset="$archive" '($2 == asset || $2 == "*" asset) && NF==2 {n++; hash=$1} END {if(n!=1 || length(hash)!=64 || hash~/[^0-9a-fA-F]/) exit 1; print tolower(hash)}' "$work/SHA256SUMS.txt") || fail 'Missing, duplicate or invalid checksum'
if ! gh release download "$tag" --repo "$repo" --pattern "$archive" --dir "$work" >"$gh_log" 2>&1; then
    classify_gh_fail 'Archive download failed.' "$gh_log"
fi
if command -v sha256sum >/dev/null 2>&1; then
    actual=$(sha256sum "$work/$archive")
else
    actual=$(shasum -a 256 "$work/$archive")
fi
[ "${actual%% *}" = "$expected" ] || fail 'Archive checksum mismatch'
entry=pi-rs-$tag-$target/pi-rs
tar -xzf "$work/$archive" -C "$work" "$entry"
[ -f "$work/$entry" ] && [ ! -L "$work/$entry" ] || fail 'Invalid archive entry'
mkdir -p "$dir"
dest=$dir/pi-rs
[ ! -L "$dest" ] || fail 'Refusing to replace a symbolic link'
stage=$(mktemp "$dir/.pi-rs.XXXXXXXX")
install -m 755 "$work/$entry" "$stage"
version=$("$stage" --version) || fail 'Candidate cannot run on this platform; check the GNU runtime.'
[ "$version" = "${tag#v}" ] || fail 'Candidate version mismatch'
if [ -e "$dest" ]; then
    [ -f "$dest" ] && [ -x "$dest" ] || fail 'Destination is not an executable file'
    old=$("$dest" --version) || fail 'Cannot verify installed version'
    # 版本相同可重装；预发布标签不同且核心版本相同则保守地要求确认。
    if ! awk -v a="$old" -v b="$version" 'BEGIN {
        sub(/\+.*/,"",a); sub(/\+.*/,"",b); if(a==b) exit 0;
        split(a,x,/[.-]/); split(b,y,/[.-]/);
        for(i=1;i<=3;i++){if(x[i]!~/^[0-9]+$/) exit 1; if(x[i]+0!=y[i]+0) exit (x[i]+0>y[i]+0)}
        exit (b~/-/)
    }'; then
        printf 'Possible downgrade: %s -> %s\n' "$old" "$version" >&2
        [ "${PI_RS_ALLOW_DOWNGRADE:-}" = 1 ] || fail 'Set PI_RS_ALLOW_DOWNGRADE=1 to confirm.'
    fi
fi
mv -f "$stage" "$dest"
stage=''
printf 'Installed %s at %s\n' "$version" "$dest"
case ":$PATH:" in
    *":$dir:"*) ;;
    *)
        rc=''
        shell=${SHELL:-sh}
        case "${shell##*/}" in
            zsh) rc=$HOME/.zshrc ;;
            bash) rc=$HOME/.bashrc; if [ "$os" = Darwin ] && [ ! -f "$rc" ]; then rc=$HOME/.bash_profile; fi ;;
            sh|dash) rc=$HOME/.profile ;;
        esac
        line="export PATH='$dir':\$PATH"
        if [ -n "$rc" ] && [ "${PI_RS_NO_PATH:-}" != 1 ]; then
            if grep -Fqx "$line" "$rc" 2>/dev/null || printf '\n%s\n' "$line" >> "$rc"; then
                printf 'Open a new terminal to load %s.\n' "$rc"
            else
                printf '程序已安装至 %s，仅 PATH 更新失败。请手动将以下命令加入 %s：\n%s\n' "$dest" "$rc" "$line" >&2
            fi
        else
            printf 'Add %s to PATH manually.\n' "$dir"
        fi ;;
esac
resolved=$(command -v pi-rs || true)
if [ "$resolved" != "$dest" ]; then printf 'Warning: current shell resolves pi-rs to %s. Check PATH in a new terminal.\n' "${resolved:-<not found>}" >&2; fi
