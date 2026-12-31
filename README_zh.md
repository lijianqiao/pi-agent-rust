# pi-agent-rust

[English](README.md) | 简体中文

用 Rust 编写的终端编程助手（`pi-rs`）。你可以让 `pi-rs` 解释代码、编辑文件、运行命令，也可以通过 JSON 事件流或 RPC 把它接入脚本和其他应用。

本项目是 Mario Zechner 和 Earendil Inc. 开发的 [pi](https://github.com/badlogic/pi-mono) 的 Rust 重写版，目标是兼容原版的会话、设置与凭据格式，并保持工具行为和事件顺序一致。

## 目录

- [主要功能](#主要功能)
- [安装](#安装)
- [快速开始](#快速开始)
- [使用方法](#使用方法)
- [配置](#配置)
- [开发与测试](#开发与测试)
- [参与贡献](#参与贡献)
- [许可证与致谢](#许可证与致谢)

## 主要功能

- **切换模型**：支持 OpenAI、Anthropic、Google、Azure OpenAI、Mistral、Amazon Bedrock 和 Google Vertex AI 等服务，也可以配置自定义端点。
- **探索不同方案**：从历史消息创建分支，在会话树中切换分支，恢复已保存的会话，或将对话导出为 HTML。
- **选择工具**：默认启用 `read`、`bash`、`edit` 和 `write`。也可按需启用内置的 `grep`、`find`、`ls`、`codemode` 和多文件 `apply_patch`，搜索不依赖外部 `rg` 或 `fd`。
- **扩展能力**：加载技能、提示模板、扩展和模型上下文协议（MCP）服务器。

## 安装

### 一键安装预编译版（推荐）

一行命令自动下载最新发行版、通过 HTTPS 校验 `SHA256SUMS.txt` 摘要与候选程序版本、防误降级原子替换，并将 `pi-rs` 加入用户级 `PATH`——**无需安装 GitHub CLI（`gh`）、登录 GitHub 或配置 Rust 环境**：

- **Windows（PowerShell）**：

```powershell
irm https://github.com/lijianqiao/pi-agent-rust/releases/latest/download/install.ps1 | iex
```

- **Linux（x64）/ macOS（Apple Silicon）**：

```sh
curl -fsSL https://github.com/lijianqiao/pi-agent-rust/releases/latest/download/install.sh | sh
```

如需指定版本，可在执行前设置环境变量 `PI_RS_VERSION=v0.3.1`。安装完成后运行 `pi-rs --version` 验证（若其他终端尚未识别，重新打开终端或按提示 `source` 配置文件即可）。

如果手动下载了 `.zip` / `.tar.gz` 压缩包，请核对 `SHA256SUMS.txt` 后将解压出的 `pi-rs` 放入已在 `PATH` 中的目录（如 Linux/macOS 的 `~/.local/bin`），或在 Windows「系统属性 → 环境变量 → 用户变量 → Path」中添加所在目录即可。

<details>
<summary>高安全构建证明核验（可选，适用于有供应链审计要求的环境）</summary>

默认一行安装依赖 GitHub HTTPS 证书链与 `SHA256SUMS.txt` 校验。如果你希望在首次安装时就额外核验 Sigstore 构建证明，可独立安装新版 [GitHub CLI（`gh`）](https://cli.github.com/)（注意：**Git 与 GitHub CLI 不是同一程序**），先固定标签验证脚本再以 `PI_RS_VERIFY_PROVENANCE=1` 执行：

- **Windows（PowerShell）**：

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $tag = 'v0.3.1'
    $script = Join-Path $env:TEMP ("pi-rs-" + [guid]::NewGuid() + ".ps1")
    $previousVer = $env:PI_RS_VERSION
    $previousVerify = $env:PI_RS_VERIFY_PROVENANCE
    try {
        Invoke-WebRequest "https://github.com/lijianqiao/pi-agent-rust/releases/download/$tag/install.ps1" -OutFile $script -UseBasicParsing
        gh attestation verify $script `
          --repo lijianqiao/pi-agent-rust `
          --signer-workflow lijianqiao/pi-agent-rust/.github/workflows/release.yml `
          --source-ref "refs/tags/$tag"
        if ($LASTEXITCODE -ne 0) { throw '安装脚本验源失败，已停止。' }
        $env:PI_RS_VERSION = $tag
        $env:PI_RS_VERIFY_PROVENANCE = '1'
        & $script
    } finally {
        $env:PI_RS_VERSION = $previousVer
        $env:PI_RS_VERIFY_PROVENANCE = $previousVerify
        Remove-Item -LiteralPath $script -Force -ErrorAction SilentlyContinue
    }
}
```

- **Linux（x64）/ macOS（Apple Silicon）**：

```sh
(
  TAG=v0.3.1
  SCRIPT="$(mktemp)" || exit 1
  trap 'rm -f "$SCRIPT"' EXIT
  curl -fsSL "https://github.com/lijianqiao/pi-agent-rust/releases/download/$TAG/install.sh" -o "$SCRIPT" || exit 1
  gh attestation verify "$SCRIPT" \
    --repo lijianqiao/pi-agent-rust \
    --signer-workflow lijianqiao/pi-agent-rust/.github/workflows/release.yml \
    --source-ref "refs/tags/$TAG" || exit 1
  PI_RS_VERSION="$TAG" PI_RS_VERIFY_PROVENANCE=1 sh "$SCRIPT"
)
```

</details>

#### 自更新与从 `v0.2.1` / `v0.3.0` 升级说明

- **从 `v0.3.1` 起**：`pi-rs self-update` 使用内置 Rust 原生 Sigstore 校验随包证明 `SHA256SUMS.txt.sigstore.json`（基于内嵌 Sigstore Public Good 信任根），日常更新公开版本**不再需要安装 `gh`、登录 GitHub 账号或配置 token**。（匿名访问若触发 GitHub 限流，请稍后重试；`/share` 等其他功能对 `gh` 的依赖保持不变。）
- **从 `v0.2.1` / `v0.3.0` 升至 `v0.3.1`**：
  - **未安装 `gh`（最简单）**：直接重跑一次上方的一行安装命令即可原地覆盖升级到 `v0.3.1`，升级完成后后续日常更新直接走 `pi-rs self-update`（全程免 `gh` 且自带 Sigstore 强验源）。
  - **本机已装新版 `gh`**：也可直接运行 `pi-rs self-update --tag v0.3.1`（或从已验证源码构建）。
- **显式指定 `v0.3.1` 之前的历史标签**：早于 `v0.3.1` 的发行版不含 `SHA256SUMS.txt.sigstore.json`，仅当显式指定历史标签（如 `pi-rs self-update --tag v0.3.0 --force`）时才回退到独立 `gh attestation verify`。`v0.3.1` 及之后版本若缺少或证明无效，绝不回退 `gh` 或降级为仅校验 SHA-256。

### 从源码构建

请先安装 [Rust 与 Cargo](https://rustup.rs/) **1.89 或更高版本**，以及用于编译 QuickJS 的 C 工具链。Windows 用户建议安装 [Git for Windows](https://gitforwindows.org/) 以使用 Git Bash；使用 MSVC 工具链时还需安装 Visual Studio C++ 生成工具。

在仓库根目录执行：

```sh
cargo build --release --locked
```

Linux 和 macOS 的可执行文件为 `target/release/pi-rs`，Windows 为 `target\release\pi-rs.exe`。如果希望在任意目录使用 `pi-rs` 命令，也可以直接通过 Cargo 安装：

```sh
cargo install --locked --path crates/pi-coding-agent
pi-rs --help
```

由于可执行文件名为 `pi-rs` 且全局目录默认使用 `~/.pi-rs/agent`，可以与原版 Node.js `pi` 并存而不会产生 `PATH` 或配置冲突。在 PowerShell 中也可以直接运行本地构建产物 `.\target\release\pi-rs.exe --help`。

## 快速开始

### 不使用 API 密钥试运行

内置的 `faux` 测试提供商会回显输入，不会请求模型服务。安装 `pi-rs` 后，在任意目录执行：

```sh
pi-rs --model faux/faux-1 --no-project --no-extensions --no-mcp --no-session -p "hello"
```

预期输出：`faux: hello`。（若直接从源码运行且未将 `pi-rs` 加入 `PATH`，可将命令开头的 `pi-rs` 替换为 `cargo run --locked -q -p pi-coding-agent --`。）

### 连接真实模型

可以登录支持的提供商，也可以通过环境变量配置 API 密钥。以使用 ChatGPT 账户为例：

```sh
pi-rs login openai-codex
pi-rs --list-models
pi-rs
```

在编辑器中输入 `/model` 打开模型列表，按 **↑ / ↓** 移动、**Enter** 确认、**Esc** 取消。也可以从 `--list-models` 的输出中选择提供商和模型 ID，用 `pi-rs --model <provider>/<id>` 指定启动模型。

## 使用方法

| 任务 | 命令 |
| --- | --- |
| 启动交互式会话 | `pi-rs` |
| 针对文件提问，输出结果后退出 | `pi-rs -p "@Cargo.toml" "列出工作区成员"` |
| 继续最近一次会话 | `pi-rs --continue` |
| 从列表选择历史会话 | `pi-rs --resume` |
| 逐行输出 JSON 事件 | `pi-rs --mode json "解释项目目录结构"` |
| 通过标准输入和输出提供 RPC 接口 | `pi-rs --mode rpc` |
| 将已保存的会话导出为 HTML | `pi-rs --export session.jsonl session.html` |
| 检查或更新到最新发行版 | `pi-rs self-update`（支持 `--check`、`--tag vX.Y.Z`、`--force`） |
| 卸载当前程序 | `pi-rs uninstall`（仅交互终端） |

先用 `pi-rs self-update --check --tag <TAG>` 查看指定版本。降级需要显式添加 `--force`。v0.1.3 之前的版本默认使用 `~/.pi/agent`，可能与原版 pi 共用配置，且不支持自更新。要恢复新版，请手动安装。

在终端运行 `pi-rs uninstall`，用方向键或数字选择，再按回车。默认选项 1 仅卸载当前程序，保留配置、凭据和历史会话。选项 2 会先列出将清理的内容。输入 `y` 或 `yes` 并回车才会删除，直接回车或按 Esc 取消。

清理仅限默认 `~/.pi-rs/agent` 下可识别的专属文件、受管包缓存整树目录（包含其中的手工添加或修改文件）及已标记的更新备份。原版 `~/.pi`、项目 `.pi`、自定义外部目录、手写技能和受管缓存之外的未知文件会保留。Windows 会在程序退出后尝试删除可执行文件，请按提示检查残留文件。通过 Cargo、Homebrew 或 Scoop 安装的程序请使用原包管理器卸载。

安装包、更新和卸载耗时较长时，终端会显示单行进度。重定向输出和 CI 模式不显示动态进度。

### 交互命令

| 命令 | 用途 |
| --- | --- |
| `/model`、`/thinking` | 选择模型或调整思考等级。 |
| `/scoped-models` | 选择使用 **Ctrl+P** 和 **Ctrl+Shift+P** 循环切换的模型。 |
| `/settings`、`/hotkeys` | 修改偏好设置，或查看当前生效的快捷键。 |
| `/tree`、`/fork` | 在会话树中切换分支，或从历史消息创建新会话。 |
| `/compact` | 将较早的消息压缩为摘要，腾出上下文空间。 |
| `/reload` | 重新加载设置、快捷键、技能、提示模板、主题和上下文文件。 |

## 配置

默认配置目录为 `~/.pi-rs/agent`（与原版 `~/.pi/agent` 独立隔离）。通过 `--agent-dir` 或环境变量 `PI_RS_AGENT_DIR` 可以指定其他目录（未设置时兼容回退 `PI_CODING_AGENT_DIR`）。仓库内的项目级目录仍兼容读取 `.pi/`，可直接复用已有项目的技能、提示模板与 MCP 配置。

可用 `PI_RS_SESSION_DIR` 单独指定会话根目录，未设置时回退到 `PI_CODING_AGENT_SESSION_DIR`。各项目的会话保存在根目录下各自的子目录中。`--session-dir` 或 `sessionDir` 指定的目录优先，直接存放会话文件。

| 配置目录下的路径 | 用途 |
| --- | --- |
| `settings.json` | 全局偏好设置。已信任项目的 `.pi/settings.json` 中的同名设置优先。 |
| `keybindings.json` | 编辑器、菜单和应用快捷键。 |
| `models.json` | 自定义提供商和模型配置。 |
| `auth.json` | 本机保存的凭据，请妥善保管。 |
| `sessions/` | 以 JSONL 格式保存的会话。 |

常用的 API 密钥环境变量包括 `OPENAI_API_KEY`、`ANTHROPIC_API_KEY` 和 `GEMINI_API_KEY`。不要将凭据写入源码，也不要提交 `auth.json`。

交互模式启动时会在后台检查 GitHub 最新发行版（结果在 `update-check.json` 缓存 24 小时），有新版时在顶部标题行给出提示。可在 `/settings` 中关闭 **Check for updates**、在全局 `settings.json` 中设置 `"checkForUpdates": false`，或设置环境变量 `PI_DISABLE_UPDATE_CHECK=1`。

### 效率模式、工具和传输

输入 `/settings`，在 **Thinking level** 下方选择对应项。每次操作自动写入当前 agent 目录下的 `settings.json`。退出主菜单后，程序会在空闲时一次应用有效变更。受信任项目的设置、命令行限制和运行时覆盖仍然有效。如果已保存但应用失败，请按提示检查后执行 `/reload`。

| 设置 | 默认值 | 操作 |
| --- | --- | --- |
| Compact threshold | `Default` | 回车循环切换 `Default`（按 `contextWindow - reserveTokens`）、`90%`、`80%`、`60%`、`50%`（写入 `compaction.triggerPercent`）。生效阈值为 `min(floor(contextWindow * triggerPercent), contextWindow - reserveTokens)`；手动配置的自定义比例在未切换前保持原值。 |
| Efficiency mode | `off` | 回车切换并行与检索提示、Codemode 短签名、验证警告、停滞提示和 Codex SSE Zstd。部分开启显示 `custom`，回车后全部开启。关闭会将这六项全部设为关闭。观测日志和批次诊断独立控制。 |
| Tools | `0/5` | 回车进入，↑↓ 移动，空格或回车勾选 `grep`、`find`、`ls`、`codemode`、`apply_patch`，Esc 返回。新安装默认启用 `read`、`bash`、`edit`、`write`。 |
| Transport | `auto` | 回车依次切换 `auto`、`sse`、`websocket`。Codex 在自动模式下使用 SSE。未编入 WebSocket 的构建会跳过该项。 |

发行包编入 `codex-zstd` 和 `codex-ws`，源码构建可加 `--features codex-zstd,codex-ws`。压缩仅作用于符合条件的 Codex SSE 请求。要恢复初始工具选择，可以删除全局 `defaultTools` 后执行 `/reload`。这也会删除自定义白名单。

### 技能目录

同名技能按下列顺序保留首个。pi-rs 保留了已有来源的优先级，与原版 pi 的项目优先顺序有差异。

1. 当前 agent 目录的 `skills/`，通常是 `~/.pi-rs/agent/skills/`。
2. 受信任项目当前目录的 `.pi/skills/`，随后是原有设置路径及显式 `--skill` 路径。
3. 受信任项目当前目录的 `.pi-rs/skills/`。这里只发现技能。
4. 受信任项目的 `.agents/skills/`，从当前目录向上搜索到最近的 Git 根目录，包含 worktree 根目录。没有仓库时查到文件系统根。
5. 用户目录 `~/.agents/skills/`。自定义 agent 目录或使用 `--no-project` 时仍有效。

共享目录使用 `名称/SKILL.md`。升级后，已有共享技能的名称、描述和路径可能进入模型请求。设置 `disable-model-invocation: true` 可从清单隐藏技能，仍可输入 `/skill:名称` 手动调用。要排除用户共享技能 `demo`，可在全局 `skills` 数组中加入 `"!skills/demo"`。修改后执行 `/reload`。用 `--no-project` 跳过项目自动发现，或用 `--no-skills` 跳过默认目录和配置路径，保留显式 `--skill`。

**打开不熟悉的仓库前**，请先检查项目配置、扩展和 MCP 服务器。助手可以使用当前用户的权限修改文件、执行命令。如果只想查看代码，可以限制内置工具，并跳过项目资源、扩展和 MCP：

```sh
pi-rs --no-project --no-extensions --no-mcp --tools read,grep,find,ls
```

该命令只限制可用工具，不提供操作系统级沙箱。分享会话导出文件前，请检查其中是否包含敏感信息。

## 开发与测试

| Crate | 职责 |
| --- | --- |
| [pi-ai](crates/pi-ai/) | 提供商适配器、模型目录和流式事件 |
| [pi-agent](crates/pi-agent/) | Agent 循环、状态管理和工具校验 |
| [pi-tui](crates/pi-tui/) | 终端渲染、编辑器和键盘输入 |
| [pi-mcp](crates/pi-mcp/) | MCP 客户端、JSON-RPC 和传输层 |
| [pi-coding-agent](crates/pi-coding-agent/) | `pi-rs` 可执行程序、会话、配置和扩展 |

```sh
cargo fmt --all -- --check
cargo build --workspace --locked
cargo test --workspace --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
```

提供商测试使用模拟响应和本地测试数据。请将 OpenSSL CLI（`openssl`）加入 `PATH`，用于 Google Vertex AI 服务账号 JWT 测试（运行时通过 `openssl genpkey` 在内存中生成临时 RSA 密钥）。要运行进程、扩展和 MCP 的集成测试，还请将 Bash、Python 3（`python3`）和 Node.js 22.7+（`node`）加入 `PATH`。缺少相应运行时时，部分集成测试会跳过。

## 参与贡献

报告问题时，请提供操作系统、终端、`pi-rs --version` 输出、复现步骤、预期结果和实际结果，并移除凭据和私密会话内容。修改代码时，请补充回归测试并运行上述检查。

## 许可证与致谢

pi-agent-rust 采用 [MIT 许可证](LICENSE)。版权所有 © 2026 lijianqiao。

随附第三方组件的完整版权声明与许可证全文见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)：

- 原版 [pi](https://github.com/badlogic/pi-mono)：MIT，版权所有 © 2026 Earendil Inc.。
- [内置模型目录](crates/pi-ai/data/) 基于 `@earendil-works/pi-ai@1.10.0`（MIT），包含 Anthropic 1.11.0 等上游同步及局部兼容修订（共 44 份目录、43 个聊天提供商）。
- [HTML 导出模板](crates/pi-coding-agent/assets/export-html/) 来自原版 pi（MIT）。随附库保留各自的许可证声明：highlight.js（BSD-3-Clause）、marked 和 marked-cjk-friendly（MIT）。
