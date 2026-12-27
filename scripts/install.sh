#!/bin/sh
# pi-rs Linux / macOS 一键安装脚本（POSIX sh）
# 实现流程：
# 1. 检测操作系统与 CPU 架构，映射到对应的 GitHub Release 发行包目标三元组。
# 2. 解析目标版本号（优先读取 PI_RS_VERSION，否则查询 GitHub 最新 Release）。
# 3. 下载对应 .tar.gz 压缩包与 SHA256SUMS.txt，校验 SHA-256 后解压安装到 ~/.local/bin（或 PI_RS_INSTALL_DIR）。
# 4. 若安装目录尚未在 PATH 中，幂等追加 export PATH 到对应 Shell 配置文件并提示生效命令。

set -eu

REPO="lijianqiao/pi-agent-rust"
INSTALL_DIR="${PI_RS_INSTALL_DIR:-$HOME/.local/bin}"

OS="$(uname -s)"
ARCH="$(uname -m)"

case "${OS}:${ARCH}" in
    Linux:x86_64|Linux:amd64)
        TARGET="x86_64-unknown-linux-gnu"
        ;;
    Darwin:arm64|Darwin:aarch64)
        TARGET="aarch64-apple-darwin"
        ;;
    *)
        echo "Unsupported platform: ${OS} ${ARCH}." >&2
        echo "Prebuilt binaries currently support Linux x86_64 and macOS Apple Silicon (arm64)." >&2
        echo "Build from source with: cargo install --locked --path crates/pi-coding-agent" >&2
        exit 1
        ;;
esac

if ! command -v curl >/dev/null 2>&1; then
    echo "Error: curl is required to download pi-rs." >&2
    exit 1
fi

if [ -n "${PI_RS_VERSION:-}" ]; then
    TAG="$PI_RS_VERSION"
    case "$TAG" in
        v*) ;;
        *) TAG="v$TAG" ;;
    esac
else
    TAG="$(curl -fsSL -H 'User-Agent: pi-rs-installer' "https://api.github.com/repos/${REPO}/releases/latest" \
        | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' \
        | head -n 1)"
fi

case "$TAG" in
    v[0-9]*.[0-9]*.[0-9]*) ;;
    *)
        echo "Error: could not resolve a valid release tag (got: '$TAG')." >&2
        exit 1
        ;;
esac

ARCHIVE="pi-rs-${TAG}-${TARGET}.tar.gz"
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT INT TERM

echo "Downloading pi-rs ${TAG} (${TARGET})..."
curl -fsSL -o "${TMP_DIR}/${ARCHIVE}" "${BASE_URL}/${ARCHIVE}"
curl -fsSL -o "${TMP_DIR}/SHA256SUMS.txt" "${BASE_URL}/SHA256SUMS.txt"

EXPECTED="$(awk -v file="$ARCHIVE" '$2 == file || $2 == "*" file { print tolower($1); exit }' "${TMP_DIR}/SHA256SUMS.txt")"
if [ -z "$EXPECTED" ]; then
    echo "Error: checksum entry for ${ARCHIVE} not found in SHA256SUMS.txt." >&2
    exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
    ACTUAL="$(sha256sum "${TMP_DIR}/${ARCHIVE}" | awk '{ print tolower($1) }')"
elif command -v shasum >/dev/null 2>&1; then
    ACTUAL="$(shasum -a 256 "${TMP_DIR}/${ARCHIVE}" | awk '{ print tolower($1) }')"
else
    echo "Error: sha256sum or shasum is required to verify the download." >&2
    exit 1
fi

if [ "$ACTUAL" != "$EXPECTED" ]; then
    echo "Error: SHA-256 verification failed for ${ARCHIVE}." >&2
    echo "  expected: ${EXPECTED}" >&2
    echo "  actual:   ${ACTUAL}" >&2
    exit 1
fi

tar -xzf "${TMP_DIR}/${ARCHIVE}" -C "$TMP_DIR"
BIN_SRC="${TMP_DIR}/pi-rs-${TAG}-${TARGET}/pi-rs"
if [ ! -f "$BIN_SRC" ]; then
    echo "Error: extracted archive does not contain pi-rs." >&2
    exit 1
fi

mkdir -p "$INSTALL_DIR"
install -m 755 "$BIN_SRC" "${INSTALL_DIR}/pi-rs"

# 若安装目录尚未在当前 PATH 中，幂等写入对应 Shell 配置文件
case ":${PATH}:" in
    *":${INSTALL_DIR}:"*)
        PATH_UPDATED=0
        ;;
    *)
        SHELL_NAME="$(basename "${SHELL:-sh}")"
        case "$SHELL_NAME" in
            zsh)  RC_FILE="$HOME/.zshrc" ;;
            bash)
                if [ "$OS" = "Darwin" ] && [ ! -f "$HOME/.bashrc" ]; then
                    RC_FILE="$HOME/.bash_profile"
                else
                    RC_FILE="$HOME/.bashrc"
                fi
                ;;
            *)    RC_FILE="$HOME/.profile" ;;
        esac
        EXPORT_LINE="export PATH=\"${INSTALL_DIR}:\$PATH\""
        if [ ! -f "$RC_FILE" ] || ! grep -Fq "$INSTALL_DIR" "$RC_FILE"; then
            printf '\n%s\n' "$EXPORT_LINE" >> "$RC_FILE"
            echo "Added ${INSTALL_DIR} to ${RC_FILE}."
        fi
        PATH_UPDATED=1
        ;;
esac

INSTALLED_VER="$("${INSTALL_DIR}/pi-rs" --version)"
echo "Installed pi-rs ${INSTALLED_VER} to ${INSTALL_DIR}/pi-rs"
if [ "$PATH_UPDATED" -eq 1 ]; then
    echo "Restart your terminal or run: source ${RC_FILE}"
fi
echo "Run 'pi-rs --help' to get started."
