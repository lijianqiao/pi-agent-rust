//! 交互模式的应用快捷键。旧版短名只在读取时迁移，不改写用户文件。
use pi_tui::keybindings::{
    tui_keybindings, KeybindingDefinition, KeybindingsConfig, KeybindingsManager,
};
use serde_json::Value;
use std::path::Path;

const ACTIONS: &[(&str, &str, &str, &str)] = &[
    ("app.interrupt", "interrupt", "escape", "取消或中止"),
    ("app.clear", "clear", "ctrl+c", "清空编辑器，连按两次退出"),
    ("app.exit", "exit", "ctrl+d", "编辑器为空时退出"),
    (
        "app.thinking.cycle",
        "cycleThinkingLevel",
        "shift+tab",
        "切换思考等级",
    ),
    (
        "app.model.cycleForward",
        "cycleModelForward",
        "ctrl+p",
        "下一个模型",
    ),
    (
        "app.model.cycleBackward",
        "cycleModelBackward",
        "shift+ctrl+p",
        "上一个模型",
    ),
    ("app.model.select", "selectModel", "ctrl+l", "选择模型"),
    (
        "app.tools.expand",
        "expandTools",
        "ctrl+o",
        "展开或折叠工具输出",
    ),
    (
        "app.thinking.toggle",
        "toggleThinking",
        "ctrl+t",
        "显示或隐藏思考内容",
    ),
    (
        "app.message.followUp",
        "followUp",
        "alt+enter",
        "排队发送后续消息",
    ),
    ("app.message.dequeue", "dequeue", "alt+up", "取回排队消息"),
];

fn parse(bytes: &[u8]) -> Result<KeybindingsConfig, String> {
    let bytes = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes);
    let map: serde_json::Map<String, Value> = serde_json::from_slice(bytes).map_err(|e| {
        format!(
            "键绑定文件不是有效的 JSON 对象（第 {} 行，第 {} 列）",
            e.line(),
            e.column()
        )
    })?;
    let mut result = KeybindingsConfig::new();
    for (name, value) in &map {
        let id = match name.as_str() {
            "selectDown" => "tui.select.down",
            "selectUp" => "tui.select.up",
            "selectConfirm" => "tui.select.confirm",
            "selectCancel" => "tui.select.cancel",
            _ => ACTIONS
                .iter()
                .find(|a| a.1 == name)
                .map_or(name.as_str(), |a| a.0),
        };
        if id != name && map.contains_key(id) {
            continue;
        }
        let keys = match value {
            Value::Null => None,
            Value::String(k) => Some(vec![k.clone()]),
            Value::Array(keys) if keys.iter().all(Value::is_string) => Some(
                keys.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect(),
            ),
            _ => return Err("键绑定必须是字符串、字符串数组或 null".into()),
        };
        result.insert(id.to_owned(), keys);
    }
    Ok(result)
}

fn manager(config: KeybindingsConfig) -> KeybindingsManager {
    let mut defs = tui_keybindings();
    defs.extend(
        ACTIONS
            .iter()
            .map(|&(id, _, key, description)| KeybindingDefinition::new(id, &[key], description)),
    );
    KeybindingsManager::new(defs, config)
}

pub(crate) fn load_and_install_keybindings(agent_dir: &Path) -> Option<String> {
    let loaded = match std::fs::read(agent_dir.join("keybindings.json")) {
        Ok(bytes) => parse(&bytes),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(KeybindingsConfig::new()),
        Err(e) => Err(format!("读取键绑定失败：{e}")),
    };
    let (config, warning) = match loaded {
        Ok(config) => (config, None),
        Err(e) => (
            KeybindingsConfig::new(),
            Some(format!("keybindings.json：{e}，已恢复默认键位")),
        ),
    };
    pi_tui::set_keybindings(manager(config));
    warning
}

pub(crate) fn label(kb: &KeybindingsManager, id: &str) -> String {
    let keys = kb.get_keys(id);
    if keys.is_empty() {
        "未绑定".into()
    } else {
        keys.join(" / ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn powershell_bom_and_legacy_selection_keys() {
        let kb = manager(
            parse(b"\xef\xbb\xbf{\"selectDown\":\"ctrl+k\",\"selectModel\":\"ctrl+n\"}").unwrap(),
        );
        assert!(kb.matches("\x0b", "tui.select.down"));
        assert!(kb.matches("\x0e", "app.model.select"));
    }

    #[test]
    fn legacy_aliases_null_arrays_and_invalid_input() {
        let kb = manager(parse(br#"{"selectModel":"ctrl+n","expandTools":"ctrl+x","app.tools.expand":null,"app.clear":[],"tui.select.down":["down","ctrl+j"]}"#).unwrap());
        assert!(kb.matches("\x0e", "app.model.select"));
        assert!(!kb.matches("\x0c", "app.model.select"));
        assert!(kb.matches("\x0f", "app.tools.expand"));
        assert!(kb.matches("\n", "tui.select.down"));
        assert_eq!(label(&kb, "app.clear"), "未绑定");
        assert!(parse(br#"{"bad":[1]}"#).is_err());
        assert!(parse(b"{").is_err());
    }
}
