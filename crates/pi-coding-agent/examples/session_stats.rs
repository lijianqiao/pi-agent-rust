//! 仓库内离线会话统计入口，不加载应用设置或凭据。
use clap::{Parser, ValueEnum};
use pi_coding_agent::session_metrics::{summarize, Options};
use std::path::PathBuf;

#[derive(Clone, ValueEnum)]
enum Format {
    Markdown,
    Json,
}

#[derive(Parser)]
#[command(about = "只读统计指定会话的单条分支，区间包含首尾两项")]
struct Args {
    /// 会话 JSONL 文件
    path: PathBuf,
    /// 分支尾条目 ID，默认取最后一条
    #[arg(long)]
    leaf: Option<String>,
    /// 起始条目 ID
    #[arg(long)]
    from: Option<String>,
    /// 结束条目 ID
    #[arg(long)]
    to: Option<String>,
    /// 估算头尾截断、可见重读与压缩回本轮数
    #[arg(long)]
    what_if: bool,
    /// 可选的观测目录，按会话 ID 查找同名 JSONL
    #[arg(long)]
    telemetry_dir: Option<PathBuf>,
    /// 输出格式
    #[arg(long, value_enum, default_value = "markdown")]
    format: Format,
}

fn main() -> anyhow::Result<()> {
    let a = Args::parse();
    let report = summarize(
        &a.path,
        &Options {
            leaf: a.leaf,
            from: a.from,
            to: a.to,
            what_if: a.what_if,
            telemetry_dir: a.telemetry_dir,
        },
    )
    .map_err(anyhow::Error::msg)?;
    match a.format {
        Format::Json => println!("{}", serde_json::to_string_pretty(&report)?),
        Format::Markdown => {
            let data = serde_json::to_value(&report)?;
            println!("| 指标 | 数值（null 表示证据不足） |\n|---|---:|");
            if let Some(fields) = data.as_object() {
                for (key, value) in fields {
                    if let Some(group) = value.as_object() {
                        for (name, n) in group {
                            println!("| {key}.{name} | {n} |");
                        }
                    } else {
                        println!("| {key} | {value} |");
                    }
                }
            }
        }
    }
    Ok(())
}
