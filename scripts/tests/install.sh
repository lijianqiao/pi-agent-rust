#!/bin/sh
# 离线发行夹具：仅在临时目录内模拟 curl、可选 GitHub CLI、目标平台和候选程序。
set -eu
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export HOME="$work/home" SHELL=/bin/bash PI_RS_INSTALL_DIR="$work/install dir" FIXTURE="$work"
mkdir -p "$HOME" "$work/bin" "$work/nogh-bin" "$work/install dir"
printf '# %s\n' "$PI_RS_INSTALL_DIR" > "$HOME/.bashrc"
printf '%s\n' '#!/bin/sh' 'case "$1" in -s) echo Linux;; -m) echo x86_64;; esac' > "$work/bin/uname"
cp "$work/bin/uname" "$work/nogh-bin/uname"

cat > "$work/bin/curl" <<'EOF'
#!/bin/sh
set -eu
out=''
url=''
is_head=0
while [ "$#" -gt 0 ]; do
    case "$1" in
        -o) out=$2; shift 2 ;;
        -H|-w) shift 2 ;;
        *I*) is_head=1; shift ;;
        http://*|https://*) url=$1; shift ;;
        *) shift ;;
    esac
done
if [ -n "${OLD_GH:-}" ]; then
    echo bad > "$FIXTURE/download-ran.marker"
    exit 3
fi
case "$url" in
    https://api.github.com/repos/lijianqiao/pi-agent-rust/releases/latest)
        if [ "${MOCK_API_RATE_LIMIT:-}" = yes ]; then exit 22; fi
        printf '{"tag_name":"v0.3.1"}\n'
        ;;
    https://github.com/lijianqiao/pi-agent-rust/releases/latest)
        [ "$is_head" = 1 ] || exit 2
        printf 'https://github.com/lijianqiao/pi-agent-rust/releases/tag/v0.3.1'
        ;;
    https://github.com/lijianqiao/pi-agent-rust/releases/download/v0.3.1/*)
        name=${url##*/}
        [ -n "$out" ] || exit 2
        cp "$FIXTURE/$name" "$out"
        ;;
    *) exit 22 ;;
esac
EOF
cp "$work/bin/curl" "$work/nogh-bin/curl"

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
    *) exit 2 ;;
esac
EOF
chmod +x "$work/bin/curl" "$work/nogh-bin/curl" "$work/bin/gh" "$work/bin/uname" "$work/nogh-bin/uname"

base=pi-rs-v0.3.1-x86_64-unknown-linux-gnu
mkdir "$work/$base"
printf '%s\n' '#!/bin/sh' 'echo 0.3.1' > "$work/$base/pi-rs"
tar -czf "$work/$base.tar.gz" -C "$work" "$base"
(cd "$work" && sha256sum "$base.tar.gz" > SHA256SUMS.txt)
installer=$(dirname "$0")/../install.sh

for tool in sh grep sed head awk mktemp rm mkdir cp mv chmod tar gzip sha256sum shasum install printf cat; do
    p=$(command -v "$tool" || true)
    if [ -n "$p" ] && [ ! -e "$work/nogh-bin/$tool" ]; then ln -s "$p" "$work/nogh-bin/$tool"; fi
done

# 1) 默认免 gh 路径：完全不含 gh 的最小 PATH，覆盖 API 解析 latest 与 API 限流回退重定向。
PATH="$work/nogh-bin" sh "$installer"
test "$("$PI_RS_INSTALL_DIR/pi-rs" --version)" = 0.3.1
test "$(grep -c '^export PATH=' "$HOME/.bashrc")" = 1
sh -c '. "$HOME/.bashrc"; test "$(command -v pi-rs)" = "$PI_RS_INSTALL_DIR/pi-rs" && test "$(pi-rs --version)" = 0.3.1'

PATH="$work/nogh-bin" MOCK_API_RATE_LIMIT=yes sh "$installer"
test "$("$PI_RS_INSTALL_DIR/pi-rs" --version)" = 0.3.1

# 2) 非法 tag、降级拦截与显式确认（依然免 gh）。
reject_with() {
    pattern=$1
    shift
    if "$@" >"$work/err.log" 2>&1; then echo "expected failure matching $pattern" >&2; exit 1; fi
    grep -F "$pattern" "$work/err.log" >/dev/null || { echo "unexpected error output:" >&2; cat "$work/err.log" >&2; exit 1; }
}

reject_with 'Invalid release tag' env PATH="$work/nogh-bin" PI_RS_VERSION='../wrong' sh "$installer"

printf '%s\n' '#!/bin/sh' 'echo 0.4.0' > "$PI_RS_INSTALL_DIR/pi-rs"
chmod +x "$PI_RS_INSTALL_DIR/pi-rs"
reject_with 'PI_RS_ALLOW_DOWNGRADE=1' env PATH="$work/nogh-bin" PI_RS_VERSION=0.3.1 sh "$installer"
test "$("$PI_RS_INSTALL_DIR/pi-rs" --version)" = 0.4.0
PATH="$work/nogh-bin" PI_RS_VERSION=0.3.1 PI_RS_ALLOW_DOWNGRADE=1 sh "$installer"
test "$("$PI_RS_INSTALL_DIR/pi-rs" --version)" = 0.3.1

# 3) 显式开启 PI_RS_VERIFY_PROVENANCE=1：覆盖缺 gh、旧 gh、认证/网络/验源失败及正常通过。
rm -f "$PI_RS_INSTALL_DIR/pi-rs"
reject_with 'PI_RS_VERIFY_PROVENANCE=1 requires GitHub CLI' env PATH="$work/nogh-bin" PI_RS_VERSION=0.3.1 PI_RS_VERIFY_PROVENANCE=1 sh "$installer"
test ! -e "$PI_RS_INSTALL_DIR/pi-rs"

export PATH="$work/bin:$PATH"
export PI_RS_VERSION=0.3.1
reject_with 'does not support attestation verification' env PI_RS_VERIFY_PROVENANCE=1 OLD_GH=yes sh "$installer"
reject_with 'too old' env PI_RS_VERIFY_PROVENANCE=1 OLD_GH=no-flags sh "$installer"
test ! -e "$work/download-ran.marker"

reject_with 'authentication or rate-limit error' env PI_RS_VERIFY_PROVENANCE=1 AUTH_ERR=yes sh "$installer"
reject_with 'Network error contacting GitHub' env PI_RS_VERIFY_PROVENANCE=1 NET_ERR=yes sh "$installer"
reject_with 'Release provenance verification failed' env PI_RS_VERIFY_PROVENANCE=1 REJECT=yes sh "$installer"
test ! -e "$PI_RS_INSTALL_DIR/pi-rs"

PI_RS_VERIFY_PROVENANCE=1 sh "$installer"
test "$("$PI_RS_INSTALL_DIR/pi-rs" --version)" = 0.3.1

# 4) 用目录模拟无法追加的启动文件；即使以 root 执行也会失败，但已安装程序保持完好。
mv "$HOME/.bashrc" "$HOME/backup"
mkdir "$HOME/.bashrc"
PATH="$work/nogh-bin" PI_RS_VERSION=0.3.1 sh "$installer" >"$work/path.log" 2>&1
grep -F "程序已安装至 $PI_RS_INSTALL_DIR/pi-rs，仅 PATH 更新失败" "$work/path.log"
grep -F "export PATH='$PI_RS_INSTALL_DIR':\$PATH" "$work/path.log"
grep -F 'current shell resolves pi-rs' "$work/path.log"
test "$("$PI_RS_INSTALL_DIR/pi-rs" --version)" = 0.3.1

# 5) 归档被篡改时拒绝安装并保留旧程序。
printf 'tampered' >> "$work/$base.tar.gz"
reject_with 'Archive checksum mismatch' env PATH="$work/nogh-bin" PI_RS_VERSION=0.3.1 sh "$installer"
test "$("$PI_RS_INSTALL_DIR/pi-rs" --version)" = 0.3.1
