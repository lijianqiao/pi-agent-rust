#!/bin/sh
# 离线发行夹具：仅在临时目录内模拟 GitHub CLI、目标平台和候选程序。
set -eu
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export HOME="$work/home" SHELL=/bin/bash PI_RS_VERSION=0.3.1 PI_RS_INSTALL_DIR="$work/install dir" FIXTURE="$work"
mkdir -p "$HOME" "$work/bin" "$work/nogh-bin" "$work/install dir"
printf '# %s\n' "$PI_RS_INSTALL_DIR" > "$HOME/.bashrc"
printf '%s\n' '#!/bin/sh' 'case "$1" in -s) echo Linux;; -m) echo x86_64;; esac' > "$work/bin/uname"
cp "$work/bin/uname" "$work/nogh-bin/uname"
cat > "$work/bin/gh" <<'EOF'
#!/bin/sh
set -eu
case "$1:$2:${3:-}" in
    attestation:verify:--help)
        if [ "${OLD_GH:-}" = yes ]; then
            echo 'unknown command "attestation" for "gh"' >&2
            exit 1
        fi
        if [ "${OLD_GH:-}" = no-flags ]; then
            echo 'Usage: gh attestation verify [file] --repo'
            exit 0
        fi
        echo 'Flags: --repo --signer-workflow --source-ref'
        exit 0
        ;;
esac
if [ -n "${OLD_GH:-}" ]; then
    echo bad > "$FIXTURE/download-ran.marker"
    exit 3
fi
case "$1:$2" in
    attestation:verify)
        if [ "${AUTH_ERR:-}" = yes ]; then
            echo 'HTTP 401: not logged into any GitHub hosts' >&2
            exit 1
        fi
        if [ "${NET_ERR:-}" = yes ]; then
            echo 'dial tcp: i/o timeout' >&2
            exit 1
        fi
        test "${REJECT:-}" != yes && test "$9" = refs/tags/v0.3.1
        ;;
    release:download)
        cp "$FIXTURE/$7" "$9/"
        ;;
    *) exit 2 ;;
esac
EOF
chmod +x "$work/bin/gh" "$work/bin/uname" "$work/nogh-bin/uname"
base=pi-rs-v0.3.1-x86_64-unknown-linux-gnu
mkdir "$work/$base"
printf '%s\n' '#!/bin/sh' 'echo 0.3.1' > "$work/$base/pi-rs"
tar -czf "$work/$base.tar.gz" -C "$work" "$base"
(cd "$work" && sha256sum "$base.tar.gz" > SHA256SUMS.txt)
installer=$(dirname "$0")/../install.sh

# 1) 缺少 gh：仅提供最小 POSIX 工具目录（不含 gh），下载前即清晰报错且不安装。
for tool in sh grep awk mktemp rm mkdir cp mv chmod tar sha256sum shasum install printf cat; do
    p=$(command -v "$tool" || true)
    if [ -n "$p" ] && [ ! -e "$work/nogh-bin/$tool" ]; then ln -s "$p" "$work/nogh-bin/$tool"; fi
done
if PATH="$work/nogh-bin" sh "$installer" >"$work/nogh.log" 2>&1; then echo 'expected missing gh failure' >&2; exit 1; fi
grep -F 'GitHub CLI (gh) is not installed' "$work/nogh.log"
test ! -e "$PI_RS_INSTALL_DIR/pi-rs"

export PATH="$work/bin:$PATH"
run() { sh "$installer"; }
reject_with() {
    pattern=$1
    if run >"$work/err.log" 2>&1; then echo "expected failure matching $pattern" >&2; exit 1; fi
    grep -F "$pattern" "$work/err.log" >/dev/null || { echo "unexpected error output:" >&2; cat "$work/err.log" >&2; exit 1; }
}

# 2) 旧版 gh（无 attestation 或缺少必要参数）：下载前即失败，不得触发下载。
OLD_GH=yes reject_with 'does not support attestation verification'
OLD_GH=no-flags reject_with 'too old'
test ! -e "$work/download-ran.marker"

# 3) 认证错误、网络错误与验源失败分别提示，且不安装。
AUTH_ERR=yes reject_with 'authentication or rate-limit error'
NET_ERR=yes reject_with 'Network error contacting GitHub'
REJECT=yes reject_with 'Release provenance verification failed'
PI_RS_VERSION='../wrong' reject_with 'Invalid release tag'
test ! -e "$PI_RS_INSTALL_DIR/pi-rs"

# 4) 降级拦截与显式确认。
printf '%s\n' '#!/bin/sh' 'echo 0.4.0' > "$PI_RS_INSTALL_DIR/pi-rs"
chmod +x "$PI_RS_INSTALL_DIR/pi-rs"
reject_with 'PI_RS_ALLOW_DOWNGRADE=1'
test "$("$PI_RS_INSTALL_DIR/pi-rs" --version)" = 0.4.0
PI_RS_ALLOW_DOWNGRADE=1 run
run
test "$(grep -c '^export PATH=' "$HOME/.bashrc")" = 1
sh -c '. "$HOME/.bashrc"; test "$(command -v pi-rs)" = "$PI_RS_INSTALL_DIR/pi-rs" && test "$(pi-rs --version)" = 0.3.1'

# 5) 用目录模拟无法追加的启动文件；即使以 root 执行也会失败，但已安装程序保持完好。
mv "$HOME/.bashrc" "$HOME/backup"
mkdir "$HOME/.bashrc"
run >"$work/path.log" 2>&1
grep -F "程序已安装至 $PI_RS_INSTALL_DIR/pi-rs，仅 PATH 更新失败" "$work/path.log"
grep -F "export PATH='$PI_RS_INSTALL_DIR':\$PATH" "$work/path.log"
grep -F 'current shell resolves pi-rs' "$work/path.log"
test "$("$PI_RS_INSTALL_DIR/pi-rs" --version)" = 0.3.1

# 6) 归档被篡改时拒绝安装并保留旧程序。
printf 'tampered' >> "$work/$base.tar.gz"
reject_with 'Archive checksum mismatch'
test "$("$PI_RS_INSTALL_DIR/pi-rs" --version)" = 0.3.1
