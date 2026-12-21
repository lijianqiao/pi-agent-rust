//! YAML frontmatter (port of `utils/frontmatter.ts`).

use serde_json::Value;

pub struct ParsedFrontmatter {
    pub frontmatter: serde_json::Map<String, Value>,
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

/// Parse `---\nyaml\n---\nbody`. Errors when the YAML is invalid.
pub fn parse_frontmatter(content: &str) -> anyhow::Result<ParsedFrontmatter> {
    let (yaml, body) = extract(content);
    let Some(yaml) = yaml.filter(|y| !y.is_empty()) else {
        return Ok(ParsedFrontmatter {
            frontmatter: Default::default(),
            body,
        });
    };
    let v: serde_yaml::Value = serde_yaml::from_str(&yaml)?;
    let json = serde_json::to_value(v)?;
    Ok(ParsedFrontmatter {
        frontmatter: json.as_object().cloned().unwrap_or_default(),
        body,
    })
}

pub fn strip_frontmatter(content: &str) -> String {
    parse_frontmatter(content)
        .map(|p| p.body)
        .unwrap_or_else(|_| extract(content).1)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parses() {
        let p = parse_frontmatter("---\nname: x\ndescription: \"d\"\n---\n\nbody\n").unwrap();
        assert_eq!(p.frontmatter["name"], "x");
        assert_eq!(p.body, "body");
        let p = parse_frontmatter("no fm").unwrap();
        assert!(p.frontmatter.is_empty());
    }
}
