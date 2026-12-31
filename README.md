# pi-agent-rust

English | [简体中文](README_zh.md)

A terminal coding agent written in Rust (`pi-rs`). Ask `pi-rs` to explain a codebase, edit files, or run commands. Use the interactive editor for day-to-day work, or run the same agent from scripts over JSON or RPC.

This project reimplements [pi](https://github.com/badlogic/pi-mono) by Mario Zechner and Earendil Inc. It aims to preserve the original session, settings, and credential formats, tool behavior, and event order.

## Table of contents

- [pi-agent-rust](#pi-agent-rust)
  - [Table of contents](#table-of-contents)
  - [Features](#features)
  - [Installation](#installation)
    - [Prebuilt binary (recommended)](#prebuilt-binary-recommended)
    - [Build from source](#build-from-source)
  - [Quick start](#quick-start)
    - [Try it without an API key](#try-it-without-an-api-key)
    - [Connect a model](#connect-a-model)
  - [Usage](#usage)
    - [Interactive commands](#interactive-commands)
  - [Configuration](#configuration)
  - [Development](#development)
  - [Contributing](#contributing)
  - [License and attribution](#license-and-attribution)

## Features

- **Work across providers.** Choose models from OpenAI, Anthropic, Google, Azure OpenAI, Mistral, Amazon Bedrock, and Google Vertex AI, or configure a custom endpoint.
- **Explore a different approach.** Branch from an earlier message, switch branches, resume a saved session, or export a conversation to HTML.
- **Choose the tools.** The default tools are `read`, `bash`, `edit`, and `write`. Built-in `grep`, `find`, `ls`, `codemode`, and multi-file `apply_patch` are also available on demand. Search does not require `rg` or `fd`.
- **Extend the agent.** Load skills, prompt templates, extensions, and Model Context Protocol (MCP) servers.

## Installation

### Prebuilt binary (recommended)

Install the latest release with one command — **no GitHub CLI (`gh`), GitHub account, or Rust toolchain required**. The installer downloads the release over HTTPS, verifies the `SHA256SUMS.txt` digest and candidate binary version, protects against accidental downgrades, and adds `pi-rs` to your user `PATH`:

- **Windows (PowerShell)**:

```powershell
irm https://github.com/lijianqiao/pi-agent-rust/releases/latest/download/install.ps1 | iex
```

- **Linux (x64) / macOS (Apple Silicon)**:

```sh
curl -fsSL https://github.com/lijianqiao/pi-agent-rust/releases/latest/download/install.sh | sh
```

To install a specific version, set `PI_RS_VERSION=v0.3.3` before running the command. After installation, run `pi-rs --version` (open a new terminal or `source` your shell profile if another shell does not see it yet).

If you downloaded a `.zip` or `.tar.gz` archive manually instead, verify its SHA-256 against `SHA256SUMS.txt`, put `pi-rs` in any folder already on `PATH` (for example `~/.local/bin` on Linux/macOS), or add that folder to your User `Path` in Windows Environment Variables.

<details>
<summary>Optional: Verify build provenance with GitHub CLI before installing</summary>

The default one-line installer relies on GitHub HTTPS and `SHA256SUMS.txt`. If your environment requires cryptographic Sigstore build-provenance verification on first install, install a recent [GitHub CLI (`gh`)](https://cli.github.com/) with `attestation verify` support (Git and GitHub CLI are different tools) and run:

- **Windows (PowerShell)**:

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $tag = 'v0.3.3'
    $script = Join-Path $env:TEMP ("pi-rs-" + [guid]::NewGuid() + ".ps1")
    $previousVer = $env:PI_RS_VERSION
    $previousVerify = $env:PI_RS_VERIFY_PROVENANCE
    try {
        Invoke-WebRequest "https://github.com/lijianqiao/pi-agent-rust/releases/download/$tag/install.ps1" -OutFile $script -UseBasicParsing
        gh attestation verify $script `
          --repo lijianqiao/pi-agent-rust `
          --signer-workflow lijianqiao/pi-agent-rust/.github/workflows/release.yml `
          --source-ref "refs/tags/$tag"
        if ($LASTEXITCODE -ne 0) { throw 'Installer verification failed.' }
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

- **Linux (x64) / macOS (Apple Silicon)**:

```sh
(
  TAG=v0.3.3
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

#### Self-updating and migrating from `v0.2.1` / `v0.3.0`

- **Starting with `v0.3.1`**: `pi-rs self-update` verifies each public release's attached `SHA256SUMS.txt.sigstore.json` natively in Rust against the embedded Sigstore public-good trust root — **no GitHub CLI (`gh`), GitHub account, or token is required** for day-to-day public updates. (If anonymous GitHub requests hit rate limits, wait and retry. Other features such as `/share` that depend on `gh` are unchanged.)
- **Upgrading from `v0.2.1` or `v0.3.0` to `v0.3.1+`**:
  - **Without `gh` (easiest)**: simply re-run the one-line install command above once to upgrade in place to the latest release; after that, future `pi-rs self-update` runs verify Sigstore provenance natively without `gh`.
  - **With a recent `gh` already installed**: you can also run `pi-rs self-update --tag v0.3.3` directly (or build from verified source).
- **Explicit historical tags before `v0.3.1`**: releases older than `v0.3.1` do not ship `SHA256SUMS.txt.sigstore.json`; requesting one explicitly (`pi-rs self-update --tag v0.3.0 --force`) falls back to independent `gh attestation verify`. Releases `v0.3.1+` never fall back to `gh` or hash-only verification.

### Build from source

From the repository root, use [Rust and Cargo](https://rustup.rs/) **1.89 or later** and a C toolchain to build QuickJS. On Windows, install [Git for Windows](https://gitforwindows.org/) for Git Bash and the Visual Studio C++ Build Tools for the MSVC toolchain.

```sh
cargo build --release --locked
```

The executable is `target/release/pi-rs` on Linux and macOS, or `target\release\pi-rs.exe` on Windows. To install the `pi-rs` command on your Cargo path instead:

```sh
cargo install --locked --path crates/pi-coding-agent
pi-rs --help
```

Because the binary is named `pi-rs` and stores global state in `~/.pi-rs/agent`, it can coexist alongside the original Node.js `pi` without `PATH` or config collisions. In PowerShell, you can also run the local build directly with `.\target\release\pi-rs.exe --help`.

## Quick start

### Try it without an API key

The built-in `faux` provider echoes your prompt without contacting a model service. After installing `pi-rs`, run:

```sh
pi-rs --model faux/faux-1 --no-project --no-extensions --no-mcp --no-session -p "hello"
```

Expected output: `faux: hello`. (If running from source without `pi-rs` on `PATH`, replace `pi-rs` with `cargo run --locked -q -p pi-coding-agent --`.)

### Connect a model

Sign in with a supported provider, or set its API key in your environment. For example, to use a ChatGPT account:

```sh
pi-rs login openai-codex
pi-rs --list-models
pi-rs
```

In the editor, type `/model` to pick a model. Use **↑ / ↓** to move, **Enter** to confirm, and **Esc** to cancel. To select a model at startup, use `pi-rs --model <provider>/<id>` with a pair from `--list-models`.

## Usage

| Task | Command |
| --- | --- |
| Start an interactive session | `pi-rs` |
| Ask a question about a file and exit | `pi-rs -p "@Cargo.toml" "List the workspace members"` |
| Continue the latest session | `pi-rs --continue` |
| Choose a saved session | `pi-rs --resume` |
| Stream events as JSON lines | `pi-rs --mode json "Explain the project layout"` |
| Serve RPC over standard input and output | `pi-rs --mode rpc` |
| Export a saved conversation | `pi-rs --export session.jsonl session.html` |
| Check for or install a new release | `pi-rs self-update` (or `pi-rs self-update --check`, `--tag vX.Y.Z`) |
| Uninstall this copy | `pi-rs uninstall` (interactive terminal only) |

Use `pi-rs self-update --check --tag <TAG>` to inspect a specific release. Downgrades require `--force`. Releases before v0.1.3 default to `~/.pi/agent`, which may share configuration with the original pi, and lack self-update. Install a newer release manually to restore it.

Run `pi-rs uninstall` in a terminal. Choose with the arrow keys or 1/2, then press Enter. Option 1 removes only this executable and keeps settings, credentials, and sessions. Option 2 previews the cleanup. Type `y` or `yes` and press Enter to confirm. Press Enter alone or Esc to cancel at confirmation.

Cleanup covers recognized files in the default `~/.pi-rs/agent`, whole managed package cache directories (including manual edits or extra files placed inside those caches), and marked update backups. It keeps the original `~/.pi`, project `.pi`, external directories, custom skills, and unknown files outside managed caches. Windows schedules removal after exit. Check the displayed path if a file remains. For Cargo, Homebrew, or Scoop installations, use the original package manager.

Slow package installs, updates, and uninstalls display a single progress line in interactive terminals. Redirected output and CI runs omit dynamic progress.

### Interactive commands

| Command | Action |
| --- | --- |
| `/model`, `/thinking` | Select a model or its reasoning level. |
| `/scoped-models` | Choose which models **Ctrl+P** and **Ctrl+Shift+P** cycle through. |
| `/settings`, `/hotkeys` | Change preferences or inspect active keybindings. |
| `/tree`, `/fork` | Navigate branches or start a new session from a previous message. |
| `/compact` | Summarize older messages to free up context. |
| `/reload` | Reload settings, keybindings, skills, templates, themes, and context files. |

## Configuration

The agent directory defaults to `~/.pi-rs/agent` (isolated from the original `pi`'s `~/.pi/agent`). Override it with `--agent-dir` or `PI_RS_AGENT_DIR` (falls back to `PI_CODING_AGENT_DIR` when `PI_RS_AGENT_DIR` is unset). Project-local configuration still reads `.pi/` inside repositories so existing project skills, prompts, and MCP files work out of the box.

Set `PI_RS_SESSION_DIR` to override the session root, with `PI_CODING_AGENT_SESSION_DIR` as a fallback. Each project gets a subdirectory under that root. An explicit `--session-dir` or `sessionDir` takes precedence and stores session files directly in that directory.

| Path in the agent directory | Purpose |
| --- | --- |
| `settings.json` | Global preferences. Trusted project settings in `.pi/settings.json` take precedence. |
| `keybindings.json` | Editor, menu, and application shortcuts. |
| `models.json` | Custom providers and model overrides. |
| `auth.json` | Stored credentials. Keep this file private. |
| `sessions/` | Saved JSONL conversations. |

Common API key variables include `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, and `GEMINI_API_KEY`. Never put credentials in source files or commit `auth.json`.

In interactive mode, `pi-rs` checks GitHub Releases in the background (cached for 24 hours in `update-check.json`) and shows a header notice when a newer version is available. To disable automatic update checks, toggle **Check for updates** in `/settings`, set `"checkForUpdates": false` in global `settings.json`, or set `PI_DISABLE_UPDATE_CHECK=1`.

### Efficiency, tools and transport

Open `/settings` and move down from **Thinking level**. Each change saves to the current agent directory’s `settings.json`. Leaving the main menu applies the effective changes together when idle. Trusted project settings, command-line restrictions and runtime overrides still apply. If a saved change cannot be applied, check the warning and run `/reload`.

| Setting | Default | Controls |
| --- | --- | --- |
| Compact threshold | `Default` | Enter cycles through `Default` (`contextWindow - reserveTokens`), `90%`, `80%`, `60%`, and `50%` (`compaction.triggerPercent`). Effective threshold uses `min(floor(contextWindow * triggerPercent), contextWindow - reserveTokens)`. Custom ratios in `settings.json` stay untouched until explicitly changed. |
| Efficiency mode | `off` | Enter toggles parallel and search guidance, inline Codemode signatures, verification warnings, stall hints and Codex SSE Zstd. Mixed selections show `custom`. Enter turns all six on. Turning it off clears all six. Telemetry and automatic diagnostics stay independent. |
| Tools | `0/5` | Enter opens the checklist. Use ↑/↓ and Space or Enter to toggle `grep`, `find`, `ls`, `codemode` and `apply_patch`. Esc returns to Settings. New installations start with `read`, `bash`, `edit` and `write`. |
| Transport | `auto` | Enter cycles through `auto`, `sse` and `websocket`. Codex uses SSE in auto mode. Builds without WebSocket support skip that choice. |

Release builds include `codex-zstd` and `codex-ws`. For source builds add `--features codex-zstd,codex-ws`. Compression applies only to eligible Codex SSE requests. To restore the original tool selection, remove the global `defaultTools` key and run `/reload`. This also removes a custom whitelist.

### Skill discovery

The first skill with a given name wins. pi-rs keeps its existing precedence when adding shared skills, which differs from upstream pi’s project-first order.

1. `skills/` under the agent directory, normally `~/.pi-rs/agent/skills/`.
2. Trusted current project’s `.pi/skills/`, then existing configured and explicit `--skill` paths.
3. Trusted current project’s `.pi-rs/skills/`. Only skills are discovered here.
4. Trusted project’s `.agents/skills/`, nearest first through the closest Git root (including worktrees), or the filesystem root if there is no repository.
5. `~/.agents/skills/` even with a custom agent directory or `--no-project`.

Use `name/SKILL.md` in shared directories. After upgrading, existing shared names, descriptions and paths may appear in model requests. A skill marked `disable-model-invocation: true` stays off that list and can still be invoked with `/skill:name`. To exclude the shared user skill `demo`, add `"!skills/demo"` to the global `skills` array. Run `/reload` after changes. Use `--no-project` to skip automatic project discovery or `--no-skills` to skip defaults and settings while retaining explicit `--skill` paths.

**Before opening an unfamiliar repository**, review its project settings, extensions, and MCP servers. The agent can change files and execute commands with your permissions. To limit the built-in tools to inspection and skip project resources, extensions, and MCP, run:

```sh
pi-rs --no-project --no-extensions --no-mcp --tools read,grep,find,ls
```

This limits available tools; it is not an operating-system sandbox. Review session exports before sharing them.

## Development

| Crate | Responsibility |
| --- | --- |
| [pi-ai](crates/pi-ai/) | Provider adapters, model catalog, and streaming events |
| [pi-agent](crates/pi-agent/) | Agent loop, state, and tool validation |
| [pi-tui](crates/pi-tui/) | Terminal rendering, editor, and input handling |
| [pi-mcp](crates/pi-mcp/) | MCP client, JSON-RPC, and transports |
| [pi-coding-agent](crates/pi-coding-agent/) | `pi-rs` executable, sessions, configuration, and extensions |

```sh
cargo fmt --all -- --check
cargo build --workspace --locked
cargo test --workspace --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
```

Provider tests use simulated responses and local fixtures. Put OpenSSL CLI (`openssl`) on `PATH` for the Google Vertex AI service-account JWT tests (they generate an in-memory temporary RSA key via `openssl genpkey`), and put Bash, Python 3 (`python3`), and Node.js 22.7+ (`node`) on `PATH` for the process, extension, and MCP integration tests. Some runtime integration tests skip when a runtime is unavailable.

## Contributing

For a bug report, include the operating system, terminal, `pi-rs --version`, reproduction steps, and expected and actual results. Remove credentials and private session content. For code changes, add a regression test and run the checks above.

## License and attribution

pi-agent-rust is licensed under the [MIT License](LICENSE). Copyright © 2026 lijianqiao.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full copyright notices and license texts of bundled third-party components:

- Original [pi](https://github.com/badlogic/pi-mono): MIT, copyright © 2026 Earendil Inc.
- The [built-in model catalog](crates/pi-ai/data/) is based on `@earendil-works/pi-ai@1.10.0` (MIT), with subsequent upstream syncs (including Anthropic 1.11.0) and local compatibility updates (44 catalog files, 43 chat providers).
- The [HTML export template](crates/pi-coding-agent/assets/export-html/) comes from pi (MIT). Its bundled libraries retain their own license notices: highlight.js (BSD-3-Clause), marked and marked-cjk-friendly (MIT).
