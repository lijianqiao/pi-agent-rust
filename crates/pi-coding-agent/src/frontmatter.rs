//! YAML frontmatter（移植自 `utils/frontmatter.ts`）。
//!
//! ## 实现流程
//! 1. 去除文件开头 UTF-8 BOM 并统一换行为 `\n`，提取 `---` 分隔的前置 YAML 与正文。
//! 2. 使用纯 Rust 的 `yaml-rust2` 解析单文档 YAML，避免依赖已停止维护的 `serde_yaml` / `unsafe-libyaml`。
//! 3. 将 `Yaml` 节点转换为 `serde_json::Value`，顶层映射作为 `frontmatter` 返回；语法错误保留行列定位。

use serde_json::{Map, Number, Value};
use yaml_rust2::{Yaml, YamlLoader};

pub struct ParsedFrontmatter {
    pub frontmatter: Map<String, Value>,
    pub body: String,
}

pub fn strip_bom(s: &str) -> &str {
    s.strip_prefix('\u{FEFF}').unwrap_or(s)
}

fn extract(content: &str) -> (Option<String>, String) {
    let normalized = strip_bom(content).replace("\r\n", "\n").replace('\r', "\n");
    if !normalized.starts_with("---") {
        return (None, normalized);
    }
    match normalized[3..].find("\n---") {
        None => (None, normalized),
        Some(i) => {
            let end = i + 3;
            let yaml = normalized.get(4..end).unwrap_or("").to_string();
            (Some(yaml), normalized[end + 4..].trim().to_string())
        }
    }
}

fn yaml_key_to_string(key: Yaml) -> anyhow::Result<String> {
    match key {
        Yaml::String(s) | Yaml::Real(s) => Ok(s),
        Yaml::Integer(i) => Ok(i.to_string()),
        Yaml::Boolean(b) => Ok(b.to_string()),
        Yaml::Null => Ok("null".to_string()),
        other => anyhow::bail!("Unsupported YAML mapping key: {other:?}"),
    }
}

fn yaml_to_json(node: Yaml) -> anyhow::Result<Value> {
    match node {
        Yaml::Real(s) => Ok(s
            .parse::<f64>()
            .ok()
            .and_then(Number::from_f64)
            .map(Value::Number)
            .unwrap_or(Value::String(s))),
        Yaml::Integer(i) => Ok(Value::Number(i.into())),
        Yaml::String(s) => Ok(Value::String(s)),
        Yaml::Boolean(b) => Ok(Value::Bool(b)),
        Yaml::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(yaml_to_json(item)?);
            }
            Ok(Value::Array(out))
        }
        Yaml::Hash(entries) => {
            let mut map = Map::with_capacity(entries.len());
            for (k, v) in entries {
                map.insert(yaml_key_to_string(k)?, yaml_to_json(v)?);
            }
            Ok(Value::Object(map))
        }
        Yaml::Null | Yaml::BadValue => Ok(Value::Null),
        Yaml::Alias(_) => anyhow::bail!("Unsupported YAML alias in frontmatter"),
    }
}

/// Parse `---\nyaml\n---\nbody`. Errors when the YAML is invalid.
pub fn parse_frontmatter(content: &str) -> anyhow::Result<ParsedFrontmatter> {
    let (yaml, body) = extract(content);
    let Some(yaml) = yaml.filter(|y| !y.is_empty()) else {
        return Ok(ParsedFrontmatter {
            frontmatter: Default::default(),
            body,
        });
    };
    let mut docs = YamlLoader::load_from_str(&yaml)?;
    if docs.len() > 1 {
        anyhow::bail!("Expected a single YAML document in frontmatter");
    }
    let frontmatter = match docs.pop() {
        Some(doc) => yaml_to_json(doc)?.as_object().cloned().unwrap_or_default(),
        None => Default::default(),
    };
    Ok(ParsedFrontmatter { frontmatter, body })
}

pub fn strip_frontmatter(content: &str) -> String {
    parse_frontmatter(content)
        .map(|p| p.body)
        .unwrap_or_else(|_| extract(content).1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses() {
        let p = parse_frontmatter("---\nname: x\ndescription: \"d\"\n---\n\nbody\n").unwrap();
        assert_eq!(p.frontmatter["name"], "x");
        assert_eq!(p.body, "body");
        let p = parse_frontmatter("no fm").unwrap();
        assert!(p.frontmatter.is_empty());
    }

    #[test]
    fn parses_quotes_multiline_types_arrays_and_unicode() {
        let doc = "\u{FEFF}---\r\nname: \"技能-中文\"\r\ndescription: |\r\n  第一行说明\r\n  第二行：含引号 'a' 与 \"b\"\r\nfolded: >\r\n  hello\r\n  world\r\nenabled: true\r\nretries: 3\r\nratio: 1.5\r\ntags:\r\n  - rust\r\n  - 调试\r\n---\r\n\r\n正文内容\r\n";
        let p = parse_frontmatter(doc).unwrap();
        assert_eq!(p.frontmatter["name"], "技能-中文");
        assert_eq!(
            p.frontmatter["description"],
            "第一行说明\n第二行：含引号 'a' 与 \"b\"\n"
        );
        assert_eq!(p.frontmatter["folded"], "hello world\n");
        assert_eq!(p.frontmatter["enabled"], json!(true));
        assert_eq!(p.frontmatter["retries"], json!(3));
        assert_eq!(p.frontmatter["ratio"], json!(1.5));
        assert_eq!(p.frontmatter["tags"], json!(["rust", "调试"]));
        assert_eq!(p.body, "正文内容");
    }

    #[test]
    fn reports_error_location_on_invalid_yaml() {
        let err = parse_frontmatter("---\nname: ok\nbad: [1, 2\n---\nbody")
            .err()
            .unwrap()
            .to_string();
        assert!(
            err.contains("line") || err.contains("column"),
            "unexpected error: {err}"
        );
    }
}
