//! 提供商选择顺序，不加载模型目录。

use std::cmp::Ordering;

pub const PREFERRED_PROVIDER_IDS: [&str; 2] = ["radius", "openrouter"];

pub fn is_preferred_provider(id: &str) -> bool {
    PREFERRED_PROVIDER_IDS.contains(&id)
}

pub fn compare_providers(a: &str, b: &str) -> Ordering {
    let rank = |id: &str| {
        PREFERRED_PROVIDER_IDS
            .iter()
            .position(|p| *p == id)
            .unwrap_or(PREFERRED_PROVIDER_IDS.len())
    };
    rank(a).cmp(&rank(b)).then_with(|| a.cmp(b))
}

#[test]
fn preferred_first_then_alphabetical() {
    let mut ids = ["zai", "openrouter", "anthropic", "radius"];
    ids.sort_by(|a, b| compare_providers(a, b));
    assert_eq!(ids, ["radius", "openrouter", "anthropic", "zai"]);
    assert!(is_preferred_provider(ids[0]));
    assert!(!is_preferred_provider(ids[2]));
}
