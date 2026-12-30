#!/bin/sh
# 离线发行夹具：仅在临时目录内模拟 GitHub CLI、目标平台和候选程序。
set -eu
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export HOME="$work/home" SHELL=/bin/bash PATH="$work/bin:$PATH" PI_RS_VERSION=0.1.7 PI_RS_INSTALL_DIR="$work/install dir" FIXTURE="$work"
mkdir -p "$HOME" "$work/bin" "$work/install dir"
printf '# %s\n' "$PI_RS_INSTALL_DIR" > "$HOME/.bashrc"
printf '%s\n' '#!/bin/sh' 'case "$1" in -s) echo Linux;; -m) echo x86_64;; esac' > "$work/bin/uname"
printf '%s\n' '#!/bin/sh' 'set -eu' 'case "$1:$2" in' 'attestation:verify) test "${REJECT:-}" != yes && test "$9" = refs/tags/v0.1.7;;' 'release:download) cp "$FIXTURE/$7" "$9/";;' '*) exit 2;;' 'esac' > "$work/bin/gh"
chmod +x "$work/bin/gh" "$work/bin/uname"
base=pi-rs-v0.1.7-x86_64-unknown-linux-gnu
mkdir "$work/$base"
printf '%s\n' '#!/bin/sh' 'echo 0.1.7' > "$work/$base/pi-rs"
tar -czf "$work/$base.tar.gz" -C "$work" "$base"
(cd "$work" && sha256sum "$base.tar.gz" > SHA256SUMS.txt)
installer=$(dirname "$0")/../install.sh
run() { sh "$installer"; }
reject() { if run; then echo 'expected failure' >&2; exit 1; fi; }
REJECT=yes reject
PI_RS_VERSION='../wrong' reject
test ! -e "$PI_RS_INSTALL_DIR/pi-rs"
printf '%s\n' '#!/bin/sh' 'echo 0.2.0' > "$PI_RS_INSTALL_DIR/pi-rs"
chmod +x "$PI_RS_INSTALL_DIR/pi-rs"
reject
test "$("$PI_RS_INSTALL_DIR/pi-rs" --version)" = 0.2.0
PI_RS_ALLOW_DOWNGRADE=1 run
run
test "$(grep -c '^export PATH=' "$HOME/.bashrc")" = 1
sh -c '. "$HOME/.bashrc"; test "$(command -v pi-rs)" = "$PI_RS_INSTALL_DIR/pi-rs" && test "$(pi-rs --version)" = 0.1.7'
# 用目录模拟无法追加的启动文件；即使以 root 执行也会失败。
mv "$HOME/.bashrc" "$HOME/backup"
mkdir "$HOME/.bashrc"
run >"$work/path.log" 2>&1
grep -F "程序已安装至 $PI_RS_INSTALL_DIR/pi-rs，仅 PATH 更新失败" "$work/path.log"
grep -F "export PATH='$PI_RS_INSTALL_DIR':\$PATH" "$work/path.log"
grep -F 'current shell resolves pi-rs' "$work/path.log"
test "$("$PI_RS_INSTALL_DIR/pi-rs" --version)" = 0.1.7
printf 'tampered' >> "$work/$base.tar.gz"
reject
test "$("$PI_RS_INSTALL_DIR/pi-rs" --version)" = 0.1.7
