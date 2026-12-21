//! `--list-models [search]` (port of `cli/list-models.ts`).

use crate::auth_guidance::format_no_models_available_message;
use crate::model_registry::ModelRegistry;
use pi_ai::Model;

/// 200000 → "200K", 1000000 → "1M", 1500 → "1.5K".
pub fn format_token_count(count: u64) -> String {
    let fmt = |v: f64, unit: &str| {
        if v.fract() == 0.0 {
            format!("{}{unit}", v as u64)
        } else {
            format!("{v:.1}{unit}")
        }
    };
    if count >= 1_000_000 {
        fmt(count as f64 / 1_000_000.0, "M")
    } else if count >= 1_000 {
        fmt(count as f64 / 1_000.0, "K")
    } else {
        count.to_string()
    }
}

/// The table `--list-models` prints (without the trailing newline).
pub fn list_models_output(models: &[Model], search: Option<&str>) -> String {
    if models.is_empty() {
        return format_no_models_available_message();
    }
    let mut filtered: Vec<Model> = match search {
        Some(q) if !q.is_empty() => {
            pi_tui::fuzzy::fuzzy_filter(models, q, |m| format!("{} {}", m.provider, m.id))
        }
        _ => models.to_vec(),
    };
    if filtered.is_empty() {
        return format!("No models matching \"{}\"", search.unwrap_or(""));
    }
    filtered.sort_by(|a, b| {
        a.provider
            .to_lowercase()
            .cmp(&b.provider.to_lowercase())
            .then_with(|| a.id.to_lowercase().cmp(&b.id.to_lowercase()))
    });
    let header = [
        "provider", "model", "context", "max-out", "thinking", "images",
    ];
    let rows: Vec<[String; 6]> = filtered
        .iter()
        .map(|m| {
            [
                m.provider.clone(),
                m.id.clone(),
                format_token_count(m.context_window),
                format_token_count(m.max_tokens),
                if m.reasoning { "yes" } else { "no" }.to_string(),
                if m.input.iter().any(|i| i == "image") {
                    "yes"
                } else {
                    "no"
                }
                .to_string(),
            ]
        })
        .collect();
    let mut widths = header.map(|h| h.len());
    for r in &rows {
        for (w, c) in widths.iter_mut().zip(r.iter()) {
            *w = (*w).max(c.chars().count());
        }
    }
    let line = |cells: Vec<&str>| {
        cells
            .iter()
            .zip(widths.iter())
            .map(|(c, w)| format!("{c:<w$}"))
            .collect::<Vec<_>>()
            .join("  ")
    };
    let mut out = vec![line(header.to_vec())];
    for r in &rows {
        out.push(line(r.iter().map(|s| s.as_str()).collect()));
    }
    out.join("\n")
}

pub fn list_models(registry: &ModelRegistry, search: Option<&str>) {
    println!("{}", list_models_output(&registry.available(), search));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_counts() {
        assert_eq!(format_token_count(1_000_000), "1M");
        assert_eq!(format_token_count(1_500_000), "1.5M");
        assert_eq!(format_token_count(200_000), "200K");
        assert_eq!(format_token_count(999), "999");
        assert!(list_models_output(&[], None).starts_with("No models available."));
    }
}
