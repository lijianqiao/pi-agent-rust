//! Settings: global `~/.pi/agent/settings.json` deep-merged with project `.pi/settings.json`
//! (port of `core/settings-manager.ts`).
//!
//! Settings are kept as JSON so unknown keys survive round trips. Writes only touch the
//! fields this session changed, re-reading the file under a lock first, so two pi processes
//! editing different settings don't clobber each other.

use crate::config::{get_agent_dir, CONFIG_DIR_NAME};
use crate::frontmatter::strip_bom;
use crate::tools::path_utils::normalize_path;
use pi_ai::ThinkingLevel;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

pub const DEFAULT_TOOL_NAMES: &[&str] = &["read", "bash", "edit", "write"];

pub mod defaults {
    pub const COMPACTION_ENABLED: bool = true;
    pub const COMPACTION_RESERVE_TOKENS: u64 = 16384;
    pub const COMPACTION_KEEP_RECENT_TOKENS: u64 = 20000;
    pub const BRANCH_SUMMARY_RESERVE_TOKENS: u64 = 16384;
    pub const RETRY_ENABLED: bool = true;
    pub const RETRY_MAX_RETRIES: u64 = 3;
    pub const RETRY_BASE_DELAY_MS: u64 = 2000;
    pub const RETRY_MAX_AGENT_DELAY_MS: u64 = 60_000;
    pub const PROVIDER_MAX_RETRY_DELAY_MS: u64 = 60_000;
    pub const STEERING_MODE: &str = "one-at-a-time";
    pub const FOLLOW_UP_MODE: &str = "one-at-a-time";
    pub const TRANSPORT: &str = "auto";
    pub const CHECK_FOR_UPDATES: bool = true;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    Global,
    Project,
}

fn is_obj(v: &Value) -> bool {
    v.is_object()
}

fn parse_trigger_percent_value(v: &Value, what: &str) -> anyhow::Result<Option<f64>> {
    if v.is_null() {
        return Ok(None);
    }
    if let Some(pct) = v.as_f64() {
        if pct.is_finite() && pct > 0.0 && pct < 1.0 {
            return Ok(Some(pct));
        }
    }
    anyhow::bail!(
        "Invalid {what} setting: {v}. Expected null or a number strictly between 0 and 1 (e.g. 0.8 for 80%)."
    )
}

/// Recursive merge: objects merge, everything else is replaced by the override.
pub fn deep_merge(base: &Value, over: &Value) -> Value {
    match (base, over) {
        (Value::Object(b), Value::Object(o)) => {
            let mut out = b.clone();
            for (k, ov) in o {
                let merged = match b.get(k) {
                    Some(bv) if is_obj(bv) && is_obj(ov) => deep_merge(bv, ov),
                    _ => ov.clone(),
                };
                out.insert(k.clone(), merged);
            }
            Value::Object(out)
        }
        _ => over.clone(),
    }
}

pub fn is_tool_modifier(e: &str) -> bool {
    e.starts_with('+') || e.starts_with('-')
}

/// Validate a `--tools` style list; returns the problem, if any.
pub fn get_tool_list_error(entries: &[String]) -> Option<String> {
    let mods: Vec<&String> = entries.iter().filter(|e| is_tool_modifier(e)).collect();
    if mods.is_empty() {
        return None;
    }
    if mods.len() < entries.len() {
        return Some("tool names cannot be mixed with +name or -name entries".into());
    }
    mods.iter()
        .find(|e| e.contains('*'))
        .map(|p| format!("+name and -name entries take exact tool names, not patterns: {p}"))
}

/// Apply `+name` / `-name` entries to `base` in order.
pub fn apply_tool_modifiers(base: &[String], entries: &[String]) -> Vec<String> {
    let mut tools = base.to_vec();
    for e in entries.iter().filter(|e| is_tool_modifier(e)) {
        let name = &e[1..];
        let idx = tools.iter().position(|t| t == name);
        if e.starts_with('+') && idx.is_none() && !name.is_empty() {
            tools.push(name.to_string());
        } else if e.starts_with('-') {
            if let Some(i) = idx {
                tools.remove(i);
            }
        }
    }
    tools
}

fn resolve_default_tools(entries: &[String]) -> Vec<String> {
    let plain: Vec<String> = entries
        .iter()
        .filter(|e| !is_tool_modifier(e))
        .cloned()
        .collect();
    let base = if !plain.is_empty() || entries.is_empty() {
        plain
    } else {
        DEFAULT_TOOL_NAMES.iter().map(|s| s.to_string()).collect()
    };
    apply_tool_modifiers(&base, entries)
}

/// Merge two layers; `defaultTools` lists of only modifiers append instead of replace.
pub fn merge_settings(base: &Value, over: &Value) -> Value {
    let mut merged = deep_merge(base, over);
    if let (Some(Value::Array(b)), Some(Value::Array(o))) =
        (base.get("defaultTools"), over.get("defaultTools"))
    {
        if !o.is_empty()
            && o.iter()
                .all(|v| v.as_str().map(is_tool_modifier).unwrap_or(false))
        {
            let mut all = b.clone();
            all.extend(o.iter().cloned());
            merged["defaultTools"] = Value::Array(all);
        }
    }
    merged
}

/// Upgrade legacy keys (queueMode, websockets, showCacheMissNotices, skills object).
pub fn migrate_settings(mut s: Map<String, Value>) -> Map<String, Value> {
    if s.contains_key("queueMode") && !s.contains_key("steeringMode") {
        let v = s.remove("queueMode").unwrap();
        s.insert("steeringMode".into(), v);
    }
    if !s.contains_key("transport") {
        if let Some(Value::Bool(b)) = s.get("websockets").cloned() {
            s.insert(
                "transport".into(),
                json!(if b { "websocket" } else { "sse" }),
            );
            s.remove("websockets");
        }
    }
    if let Some(Value::Bool(shown)) = s.get("showCacheMissNotices").cloned() {
        let mut notices = json!({"cacheMisses": shown, "cacheWarming": shown, "compactionCosts": shown, "reasoningDrops": shown});
        if let Some(Value::Object(existing)) = s.get("notices") {
            for (k, v) in existing {
                notices[k] = v.clone();
            }
        }
        s.insert("notices".into(), notices);
    }
    s.remove("showCacheMissNotices");
    if let Some(Value::Object(skills)) = s.get("skills").cloned() {
        if let Some(e) = skills.get("enableSkillCommands") {
            if !s.contains_key("enableSkillCommands") {
                s.insert("enableSkillCommands".into(), e.clone());
            }
        }
        match skills.get("customDirectories") {
            Some(Value::Array(a)) if !a.is_empty() => {
                s.insert("skills".into(), Value::Array(a.clone()));
            }
            _ => {
                s.remove("skills");
            }
        }
    }
    s
}

fn load_file(path: &Path) -> (Value, Option<String>) {
    match std::fs::read_to_string(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (json!({}), None),
        Err(e) => (
            json!({}),
            Some(format!("无法读取设置 {}：{e}", path.display())),
        ),
        Ok(c) => match serde_json::from_str::<Value>(strip_bom(&c)) {
            Ok(Value::Object(m)) => (Value::Object(migrate_settings(m)), None),
            Ok(_) => (
                json!({}),
                Some(format!(
                    "Invalid settings file {}: expected an object",
                    path.display()
                )),
            ),
            Err(e) => (
                json!({}),
                Some(format!("Failed to parse {}: {e}", path.display())),
            ),
        },
    }
}

#[derive(Clone)]
pub struct SettingsManager {
    global_path: Option<PathBuf>,
    project_path: Option<PathBuf>,
    global: Value,
    project: Value,
    merged: Value,
    overrides: Value,
    /// Top-level fields changed this session, with the nested keys changed (empty = whole field).
    modified: BTreeMap<Scope2, BTreeMap<String, BTreeSet<String>>>,
    pub errors: Vec<String>,
    global_load_error: bool,
    project_load_error: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Scope2 {
    Global,
    Project,
}

const EFFICIENCY_KEYS: [&str; 6] = [
    "parallelPromptRules",
    "searchPromptRules",
    "codemodeInlineSignatures",
    "verificationTracker",
    "stallHints",
    "codexZstd",
];

impl SettingsManager {
    pub(crate) fn efficiency_flags(&self, global: bool) -> [bool; 6] {
        let source = if global { &self.global } else { &self.merged };
        EFFICIENCY_KEYS.map(|key| source["experimental"][key].as_bool().unwrap_or(false))
    }

    pub(crate) fn efficiency_mode(&self, global: bool) -> &'static str {
        match self.efficiency_flags(global) {
            [true, true, true, true, true, true] => "on",
            [false, false, false, false, false, false] => "off",
            _ => "custom",
        }
    }

    pub(crate) fn toggle_efficiency(&mut self) {
        let enable = self.efficiency_mode(true) != "on";
        for key in EFFICIENCY_KEYS {
            self.stage(Scope::Global, "experimental", Some(key), json!(enable));
        }
        self.remerge();
        self.save(Scope2::Global);
    }

    pub fn create(cwd: &Path, agent_dir: Option<&Path>) -> Self {
        Self::for_project(cwd, agent_dir, true)
    }

    pub fn for_project(cwd: &Path, agent_dir: Option<&Path>, trusted: bool) -> Self {
        let agent_dir = agent_dir
            .map(Path::to_path_buf)
            .unwrap_or_else(get_agent_dir);
        let gp = agent_dir.join("settings.json");
        let pp = cwd.join(CONFIG_DIR_NAME).join("settings.json");
        let (g, ge) = load_file(&gp);
        let (p, pe) = if trusted {
            load_file(&pp)
        } else {
            (json!({}), None)
        };
        let mut m = SettingsManager {
            global_path: Some(gp),
            project_path: trusted.then_some(pp),
            global: g,
            project: p,
            merged: json!({}),
            overrides: json!({}),
            modified: BTreeMap::new(),
            errors: ge.iter().chain(pe.iter()).cloned().collect(),
            global_load_error: ge.is_some(),
            project_load_error: pe.is_some(),
        };
        m.remerge();
        m.validate_compaction_trigger_percents();
        m
    }

    /// Settings that never touch disk.
    pub fn in_memory(global: Value) -> Self {
        let mut m = SettingsManager {
            global_path: None,
            project_path: None,
            global: Value::Object(migrate_settings(
                global.as_object().cloned().unwrap_or_default(),
            )),
            project: json!({}),
            merged: json!({}),
            overrides: json!({}),
            modified: BTreeMap::new(),
            errors: vec![],
            global_load_error: false,
            project_load_error: false,
        };
        m.remerge();
        m.validate_compaction_trigger_percents();
        m
    }

    fn remerge(&mut self) {
        self.merged = merge_settings(
            &merge_settings(&self.global, &self.project),
            &self.overrides,
        );
    }

    /// Runtime overrides (e.g. from CLI flags) layered over both files, never saved.
    pub fn apply_overrides(&mut self, overrides: Value) {
        self.overrides = merge_settings(&self.overrides, &overrides);
        self.remerge();
    }

    pub fn reload(&mut self) {
        self.errors.clear();
        if let Some(p) = &self.global_path {
            let (g, e) = load_file(p);
            self.global_load_error = e.is_some();
            if let Some(error) = e {
                self.errors.push(error);
            } else {
                self.global = g;
            }
        }
        if let Some(p) = &self.project_path {
            let (pr, e) = load_file(p);
            self.project_load_error = e.is_some();
            if let Some(error) = e {
                self.errors.push(error);
            } else {
                self.project = pr;
            }
        }
        self.modified.clear();
        self.remerge();
        self.validate_compaction_trigger_percents();
    }

    fn validate_compaction_trigger_percents(&mut self) {
        if let Some(v) = self
            .merged
            .get("compaction")
            .and_then(|c| c.get("triggerPercent"))
        {
            if let Err(e) = parse_trigger_percent_value(v, "compaction.triggerPercent") {
                self.errors.push(e.to_string());
            }
        }
        if let Some(overrides) = self
            .merged
            .get("compaction")
            .and_then(|c| c.get("modelOverrides"))
        {
            if let Some(map) = overrides.as_object() {
                for (key, entry) in map {
                    if !entry.is_object() {
                        self.errors.push(format!(
                            "Invalid compaction.modelOverrides[\"{key}\"] setting: {entry}. Expected an object."
                        ));
                        continue;
                    }
                    if let Some(v) = entry.get("triggerPercent") {
                        let path = format!("compaction.modelOverrides[\"{key}\"].triggerPercent");
                        if let Err(e) = parse_trigger_percent_value(v, &path) {
                            self.errors.push(e.to_string());
                        }
                    }
                }
            } else if !overrides.is_null() {
                self.errors.push(format!(
                    "Invalid compaction.modelOverrides setting: {overrides}. Expected an object."
                ));
            }
        }
    }

    pub fn settings(&self) -> &Value {
        &self.merged
    }
    pub fn global_load_failed(&self) -> bool {
        self.global_load_error
    }
    pub fn global_settings(&self) -> &Value {
        &self.global
    }
    pub fn project_settings(&self) -> &Value {
        &self.project
    }

    fn get(&self, path: &[&str]) -> Option<&Value> {
        let mut v = &self.merged;
        for k in path {
            v = v.get(*k)?;
        }
        (!v.is_null()).then_some(v)
    }
    fn get_str(&self, path: &[&str]) -> Option<String> {
        self.get(path).and_then(|v| v.as_str()).map(String::from)
    }
    fn get_bool(&self, path: &[&str], d: bool) -> bool {
        self.get(path).and_then(|v| v.as_bool()).unwrap_or(d)
    }
    fn get_u64(&self, path: &[&str], d: u64) -> u64 {
        self.get(path).and_then(|v| v.as_u64()).unwrap_or(d)
    }
    fn get_strings(&self, key: &str) -> Vec<String> {
        self.get(&[key])
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Set `field` (or `field.nested`) in a scope and persist just that change.
    pub fn set(&mut self, scope: Scope, field: &str, nested: Option<&str>, value: Value) {
        let s = self.stage(scope, field, nested, value);
        self.remerge();
        self.save(s);
    }

    fn stage(&mut self, scope: Scope, field: &str, nested: Option<&str>, value: Value) -> Scope2 {
        let (target, s2) = match scope {
            Scope::Global => (&mut self.global, Scope2::Global),
            Scope::Project => (&mut self.project, Scope2::Project),
        };
        if !target.is_object() {
            *target = json!({});
        }
        match nested {
            None => {
                if value.is_null() {
                    target.as_object_mut().unwrap().remove(field);
                } else {
                    target[field] = value;
                }
            }
            Some(n) => {
                if !target.get(field).map(is_obj).unwrap_or(false) {
                    target[field] = json!({});
                }
                target[field][n] = value;
            }
        }
        let entry = self
            .modified
            .entry(s2)
            .or_default()
            .entry(field.to_string())
            .or_default();
        if let Some(n) = nested {
            entry.insert(n.to_string());
        } else {
            entry.clear();
        }
        s2
    }

    fn save(&mut self, s2: Scope2) {
        let (path, snapshot, load_err) = match s2 {
            Scope2::Global => (
                self.global_path.clone(),
                self.global.clone(),
                self.global_load_error,
            ),
            Scope2::Project => (
                self.project_path.clone(),
                self.project.clone(),
                self.project_load_error,
            ),
        };
        // Never overwrite a file we couldn't parse.
        let (Some(path), false) = (path, load_err) else {
            return;
        };
        let modified = self.modified.get(&s2).cloned().unwrap_or_default();
        if let Err(e) = persist(&path, &snapshot, &modified) {
            self.errors
                .push(format!("Failed to save {}: {e}", path.display()));
        } else {
            self.modified.remove(&s2);
        }
    }

    // ---- typed accessors -------------------------------------------------------------

    pub fn session_dir(&self) -> Option<String> {
        self.get_str(&["sessionDir"]).map(|s| normalize_path(&s))
    }
    pub fn default_provider(&self) -> Option<String> {
        self.get_str(&["defaultProvider"])
    }
    pub fn default_model(&self) -> Option<String> {
        self.get_str(&["defaultModel"])
    }
    pub fn set_default_model_and_provider(&mut self, provider: &str, model: &str) {
        self.stage(Scope::Global, "defaultProvider", None, json!(provider));
        self.set(Scope::Global, "defaultModel", None, json!(model));
    }
    pub fn default_thinking_level(&self) -> Option<ThinkingLevel> {
        self.get(&["defaultThinkingLevel"])
            .and_then(|v| serde_json::from_value(v.clone()).ok())
    }
    pub fn set_default_thinking_level(&mut self, level: ThinkingLevel) {
        self.set(
            Scope::Global,
            "defaultThinkingLevel",
            None,
            serde_json::to_value(level).unwrap(),
        );
    }
    /// Per-model default thinking level (`"provider/modelId"` keys).
    pub fn model_thinking_level(&self, provider: &str, id: &str) -> Option<ThinkingLevel> {
        self.get(&["modelThinkingLevels", &format!("{provider}/{id}")])
            .and_then(|v| serde_json::from_value(v.clone()).ok())
    }
    pub fn is_overridden_by_project(&self, field: &str, nested: Option<&str>) -> bool {
        if field == "checkForUpdates" {
            return false;
        }
        let Some(value) = self.project.get(field) else {
            return false;
        };
        match nested {
            Some(key) => value.get(key).is_some_and(|v| !v.is_null()),
            None => !value.is_null(),
        }
    }
    pub fn set_steering_mode(&mut self, mode: &str) {
        self.set(Scope::Global, "steeringMode", None, json!(mode));
    }
    pub fn set_follow_up_mode(&mut self, mode: &str) {
        self.set(Scope::Global, "followUpMode", None, json!(mode));
    }
    pub fn set_hide_thinking_block(&mut self, hide: bool) {
        self.set(Scope::Global, "hideThinkingBlock", None, json!(hide));
    }
    pub fn steering_mode(&self) -> String {
        self.get_str(&["steeringMode"])
            .filter(|s| s == "all")
            .unwrap_or_else(|| defaults::STEERING_MODE.into())
    }
    pub fn follow_up_mode(&self) -> String {
        self.get_str(&["followUpMode"])
            .filter(|s| s == "all")
            .unwrap_or_else(|| defaults::FOLLOW_UP_MODE.into())
    }
    pub(crate) fn global_transport(&self) -> &str {
        self.global["transport"]
            .as_str()
            .unwrap_or(defaults::TRANSPORT)
    }

    pub(crate) fn cycle_transport(&mut self, ws: bool) {
        let next = match self.global_transport() {
            "auto" => "sse",
            "sse" if ws => "websocket",
            _ => "auto",
        };
        self.set(Scope::Global, "transport", None, json!(next));
    }

    pub fn transport(&self) -> String {
        self.get_str(&["transport"])
            .unwrap_or_else(|| defaults::TRANSPORT.into())
    }
    pub fn theme(&self) -> Option<String> {
        self.get_str(&["theme"])
    }
    pub fn set_theme(&mut self, theme: &str) {
        self.set(Scope::Global, "theme", None, json!(theme));
    }
    pub fn compaction_enabled(&self) -> bool {
        self.get_bool(&["compaction", "enabled"], defaults::COMPACTION_ENABLED)
    }
    pub fn set_compaction_enabled(&mut self, enabled: bool) {
        self.set(Scope::Global, "compaction", Some("enabled"), json!(enabled));
    }
    fn compaction_token(
        &self,
        field: &str,
        model: Option<(&str, &str)>,
        default: u64,
    ) -> anyhow::Result<u64> {
        let check = |v: &Value, what: &str| -> anyhow::Result<u64> {
            v.as_u64().ok_or_else(|| {
                anyhow::anyhow!(
                    "Invalid {what} setting: {v}. Expected a non-negative safe integer."
                )
            })
        };
        let ordinary = match self.get(&["compaction", field]) {
            Some(v) => Some(check(v, &format!("compaction.{field}"))?),
            None => None,
        };
        let mut over = None;
        if let Some((p, id)) = model {
            let key = format!("{p}/{id}");
            if let Some(entry) = self.get(&["compaction", "modelOverrides", &key]) {
                if !entry.is_object() {
                    anyhow::bail!("Invalid compaction.modelOverrides[\"{key}\"] setting: {entry}. Expected an object.");
                }
                if let Some(v) = entry.get(field) {
                    over = Some(check(
                        v,
                        &format!("compaction.modelOverrides[\"{key}\"].{field}"),
                    )?);
                }
            }
        }
        Ok(over.or(ordinary).unwrap_or(default))
    }
    pub fn compaction_reserve_tokens(&self, model: Option<(&str, &str)>) -> anyhow::Result<u64> {
        self.compaction_token("reserveTokens", model, defaults::COMPACTION_RESERVE_TOKENS)
    }
    pub fn compaction_keep_recent_tokens(
        &self,
        model: Option<(&str, &str)>,
    ) -> anyhow::Result<u64> {
        self.compaction_token(
            "keepRecentTokens",
            model,
            defaults::COMPACTION_KEEP_RECENT_TOKENS,
        )
    }

    /// 读取生效的压缩百分比阈值（支持全局、项目及 `modelOverrides`；缺失继承，显式 `null` 表示仅按保留量）。
    pub fn compaction_trigger_percent(
        &self,
        model: Option<(&str, &str)>,
    ) -> anyhow::Result<Option<f64>> {
        let ordinary = match self
            .merged
            .get("compaction")
            .and_then(|c| c.get("triggerPercent"))
        {
            Some(v) => parse_trigger_percent_value(v, "compaction.triggerPercent")?,
            None => None,
        };
        if let Some((p, id)) = model {
            let key = format!("{p}/{id}");
            if let Some(entry) = self
                .merged
                .get("compaction")
                .and_then(|c| c.get("modelOverrides"))
                .and_then(|m| m.get(&key))
            {
                if !entry.is_object() {
                    anyhow::bail!(
                        "Invalid compaction.modelOverrides[\"{key}\"] setting: {entry}. Expected an object."
                    );
                }
                if let Some(v) = entry.get("triggerPercent") {
                    let path = format!("compaction.modelOverrides[\"{key}\"].triggerPercent");
                    return parse_trigger_percent_value(v, &path);
                }
            }
        }
        Ok(ordinary)
    }

    /// 仅读取全局 `compaction.triggerPercent`（供 `/settings` 展示与切换）。
    pub fn global_compaction_trigger_percent(&self) -> anyhow::Result<Option<f64>> {
        match self
            .global
            .get("compaction")
            .and_then(|c| c.get("triggerPercent"))
        {
            Some(v) => parse_trigger_percent_value(v, "compaction.triggerPercent"),
            None => Ok(None),
        }
    }

    /// 说明当前生效的 `triggerPercent` 覆盖来源（`"model"` / `"project"` / `"override"`）。
    pub fn compaction_trigger_percent_override_source(
        &self,
        model: Option<(&str, &str)>,
    ) -> Option<&'static str> {
        if let Some((p, id)) = model {
            let key = format!("{p}/{id}");
            let has_model_override = self
                .merged
                .get("compaction")
                .and_then(|c| c.get("modelOverrides"))
                .and_then(|m| m.get(&key))
                .and_then(|e| e.as_object())
                .is_some_and(|e| e.contains_key("triggerPercent"));
            if has_model_override {
                return Some("model");
            }
        }
        if self
            .overrides
            .get("compaction")
            .and_then(|c| c.as_object())
            .is_some_and(|c| c.contains_key("triggerPercent"))
        {
            return Some("override");
        }
        if self
            .project
            .get("compaction")
            .and_then(|c| c.as_object())
            .is_some_and(|c| c.contains_key("triggerPercent"))
        {
            return Some("project");
        }
        None
    }

    /// 锁内重读全局 `settings.json` 并写入或清除 `compaction.triggerPercent`，保留其余字段与覆盖项。
    pub fn set_compaction_trigger_percent(&mut self, value: Option<f64>) -> Result<(), String> {
        if let Some(pct) = value {
            if !(pct.is_finite() && pct > 0.0 && pct < 1.0) {
                return Err(format!(
                    "Invalid compaction.triggerPercent setting: {pct}. Expected null or a number strictly between 0 and 1 (e.g. 0.8 for 80%)."
                ));
            }
        }
        if self.global_load_error {
            return Err("全局设置读取失败，未修改压缩阈值".into());
        }
        let apply = |current: &mut Map<String, Value>| -> anyhow::Result<()> {
            match value {
                Some(pct) => {
                    let mut comp = current
                        .get("compaction")
                        .and_then(|v| v.as_object())
                        .cloned()
                        .unwrap_or_default();
                    comp.insert("triggerPercent".into(), json!(pct));
                    current.insert("compaction".into(), Value::Object(comp));
                }
                None => {
                    if let Some(comp) = current
                        .get_mut("compaction")
                        .and_then(|v| v.as_object_mut())
                    {
                        comp.remove("triggerPercent");
                        if comp.is_empty() {
                            current.remove("compaction");
                        }
                    }
                }
            }
            Ok(())
        };
        if let Some(path) = &self.global_path {
            let latest = update_settings_file(path, apply).map_err(|e| e.to_string())?;
            if let Some(comp) = latest.get("compaction").cloned() {
                self.global["compaction"] = comp;
            } else if let Some(obj) = self.global.as_object_mut() {
                obj.remove("compaction");
            }
        } else {
            apply(self.global.as_object_mut().ok_or("无效设置")?).map_err(|e| e.to_string())?;
        }
        self.remerge();
        Ok(())
    }

    /// 供 `/settings` 菜单按预设循环切换全局 `compaction.triggerPercent`。
    pub fn cycle_compaction_trigger_percent(&mut self) -> Result<Option<f64>, String> {
        const PRESETS: [f64; 4] = [0.9, 0.8, 0.6, 0.5];
        let current = self
            .global_compaction_trigger_percent()
            .map_err(|e| e.to_string())?;
        let next = match current {
            None => Some(0.9),
            Some(p) => PRESETS.into_iter().find(|&preset| p - preset > 1e-9),
        };
        self.set_compaction_trigger_percent(next)?;
        Ok(next)
    }
    pub fn branch_summary_reserve_tokens(&self) -> u64 {
        self.get_u64(
            &["branchSummary", "reserveTokens"],
            defaults::BRANCH_SUMMARY_RESERVE_TOKENS,
        )
    }
    pub fn branch_summary_skip_prompt(&self) -> bool {
        self.get_bool(&["branchSummary", "skipPrompt"], false)
    }
    pub fn retry_enabled(&self) -> bool {
        self.get_bool(&["retry", "enabled"], defaults::RETRY_ENABLED)
    }
    pub fn set_retry_enabled(&mut self, enabled: bool) {
        self.set(Scope::Global, "retry", Some("enabled"), json!(enabled));
    }
    pub fn retry_max_retries(&self) -> u64 {
        self.get_u64(&["retry", "maxRetries"], defaults::RETRY_MAX_RETRIES)
    }
    pub fn retry_base_delay_ms(&self) -> u64 {
        self.get_u64(&["retry", "baseDelayMs"], defaults::RETRY_BASE_DELAY_MS)
    }
    pub fn retry_max_agent_delay_ms(&self) -> u64 {
        self.get_u64(
            &["retry", "maxAgentDelayMs"],
            defaults::RETRY_MAX_AGENT_DELAY_MS,
        )
    }
    pub fn provider_max_retry_delay_ms(&self) -> u64 {
        self.get(&["retry", "provider", "maxRetryDelayMs"])
            .or_else(|| self.get(&["retry", "maxDelayMs"]))
            .and_then(|v| v.as_u64())
            .unwrap_or(defaults::PROVIDER_MAX_RETRY_DELAY_MS)
    }
    pub fn provider_timeout_ms(&self) -> Option<u64> {
        self.get(&["retry", "provider", "timeoutMs"])
            .and_then(|v| v.as_u64())
    }
    pub fn hide_thinking_block(&self) -> bool {
        self.get_bool(&["hideThinkingBlock"], false)
    }
    pub fn shell_path(&self) -> Option<String> {
        self.get_str(&["shellPath"]).map(|s| normalize_path(&s))
    }
    pub fn shell_command_prefix(&self) -> Option<String> {
        self.get_str(&["shellCommandPrefix"])
    }
    /// `false`, `true` or `"header"`.
    pub fn quiet_startup(&self) -> Value {
        self.get(&["quietStartup"]).cloned().unwrap_or(json!(false))
    }
    pub fn enable_skill_commands(&self) -> bool {
        self.get_bool(&["enableSkillCommands"], true)
    }
    // 资源列表必须在合并前按各自配置文件定位；内存设置和命令行覆盖没有磁盘基准。
    fn resource_paths(&self, key: &str) -> Vec<String> {
        self.resolve_resources(key, false)
    }
    pub(crate) fn discover_extensions(&self) -> Vec<String> {
        self.resolve_resources("extensions", true)
    }
    fn resolve_resources(&self, key: &str, discover_extensions: bool) -> Vec<String> {
        if self.global_path.is_none() || self.overrides.get(key).is_some() {
            return self.get_strings(key);
        }
        let mut paths = Vec::new();
        for (config, file) in [
            (&self.project, &self.project_path),
            (&self.global, &self.global_path),
        ] {
            let Some(base) = file.as_deref().and_then(Path::parent) else {
                continue;
            };
            let items = config
                .get(key)
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or_default();
            for path in
                crate::resource_loader::local_resources(base, key, items, discover_extensions)
            {
                let path = path.display().to_string();
                if !paths.contains(&path) {
                    paths.push(path);
                }
            }
        }
        paths
    }
    pub fn skill_paths(&self) -> Vec<String> {
        self.resource_paths("skills")
    }
    pub fn prompt_template_paths(&self) -> Vec<String> {
        self.resource_paths("prompts")
    }
    pub fn theme_paths(&self) -> Vec<String> {
        let mut paths = self.resource_paths("themes");
        if let Some(base) = self.project_path.as_deref().and_then(Path::parent) {
            let dir = base.join("themes");
            if dir.is_dir() {
                let items = self
                    .project
                    .get("themes")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                let mut entries = vec![json!("themes")];
                entries.extend(
                    items
                        .into_iter()
                        .filter(|v| v.as_str().is_some_and(|s| s.starts_with(['+', '-', '!']))),
                );
                for path in crate::resource_loader::local_resources(base, "themes", &entries, false)
                {
                    let path = path.display().to_string();
                    if !paths.contains(&path) {
                        paths.push(path);
                    }
                }
            }
        }
        paths
    }
    pub fn extension_paths(&self) -> Vec<String> {
        self.resource_paths("extensions")
    }
    pub fn packages(&self) -> Vec<Value> {
        self.get(&["packages"])
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default()
    }
    pub fn enabled_models(&self) -> Option<Vec<String>> {
        self.get(&["enabledModels"])
            .map(|_| self.get_strings("enabledModels"))
    }
    pub fn set_enabled_models(&mut self, patterns: Option<Vec<String>>) {
        self.set(
            Scope::Global,
            "enabledModels",
            None,
            patterns.map(|p| json!(p)).unwrap_or(Value::Null),
        );
    }
    pub(crate) fn global_tools(&self) -> Result<Vec<String>, String> {
        match self.global.get("defaultTools") {
            None | Some(Value::Null) => {
                Ok(DEFAULT_TOOL_NAMES.iter().map(|s| s.to_string()).collect())
            }
            Some(v) => {
                let entries: Vec<String> = serde_json::from_value(v.clone())
                    .map_err(|_| "defaultTools 必须为字符串数组")?;
                if let Some(problem) = get_tool_list_error(&entries) {
                    return Err(problem);
                }
                Ok(resolve_default_tools(&entries))
            }
        }
    }

    pub(crate) fn toggle_tool(&mut self, name: &str) -> Result<(), String> {
        let enable = !self.global_tools()?.iter().any(|s| s == name);
        if self.global_load_error {
            return Err("全局设置读取失败，未修改工具".into());
        }
        let apply = |current: &mut Map<String, Value>| -> anyhow::Result<()> {
            let mut entries: Vec<String> = match current.get("defaultTools") {
                None | Some(Value::Null) => vec![],
                Some(v) => serde_json::from_value(v.clone())?,
            };
            if let Some(problem) = get_tool_list_error(&entries) {
                return Err(anyhow::Error::msg(problem));
            }
            let modifiers = entries.iter().any(|s| is_tool_modifier(s))
                || current.get("defaultTools").is_none_or(Value::is_null);
            entries.retain(|s| s.trim_start_matches(['+', '-']) != name);
            if modifiers {
                if enable != DEFAULT_TOOL_NAMES.contains(&name) {
                    entries.push(format!("{}{name}", if enable { '+' } else { '-' }));
                }
            } else if enable {
                entries.push(name.to_owned());
            }
            if modifiers && entries.is_empty() {
                current.remove("defaultTools");
            } else {
                current.insert("defaultTools".into(), json!(entries));
            }
            Ok(())
        };
        if let Some(path) = &self.global_path {
            let latest = update_settings_file(path, apply).map_err(|e| e.to_string())?;
            self.global["defaultTools"] =
                latest.get("defaultTools").cloned().unwrap_or(Value::Null);
            if self.global["defaultTools"].is_null() {
                self.global.as_object_mut().unwrap().remove("defaultTools");
            }
        } else {
            apply(self.global.as_object_mut().ok_or("无效设置")?).map_err(|e| e.to_string())?;
        }
        self.remerge();
        Ok(())
    }

    /// The resolved `defaultTools` selection; `None` when no layer sets it.
    pub fn default_tools(&self) -> Option<Vec<String>> {
        self.get(&["defaultTools"])
            .map(|_| resolve_default_tools(&self.get_strings("defaultTools")))
    }
    pub fn image_auto_resize(&self) -> bool {
        self.get_bool(&["images", "autoResize"], true)
    }
    pub fn block_images(&self) -> bool {
        self.get_bool(&["images", "blockImages"], false)
    }
    pub fn thinking_budgets(&self) -> Option<pi_ai::ThinkingBudgets> {
        self.get(&["thinkingBudgets"])
            .and_then(|v| serde_json::from_value(v.clone()).ok())
    }
    pub fn double_escape_action(&self) -> String {
        self.get_str(&["doubleEscapeAction"])
            .unwrap_or_else(|| "tree".into())
    }
    pub fn last_changelog_version(&self) -> Option<String> {
        self.get_str(&["lastChangelogVersion"])
    }
    /// 是否在交互模式启动时自动检查新版本（仅读取全局设置，不被项目设置覆盖）。
    pub fn check_for_updates(&self) -> bool {
        self.global
            .get("checkForUpdates")
            .and_then(|v| v.as_bool())
            .unwrap_or(defaults::CHECK_FOR_UPDATES)
    }
    pub fn set_check_for_updates(&mut self, enabled: bool) {
        self.set(Scope::Global, "checkForUpdates", None, json!(enabled));
    }
    pub fn editor_padding_x(&self) -> u64 {
        self.get_u64(&["editorPaddingX"], 0)
    }
    pub fn autocomplete_max_visible(&self) -> u64 {
        self.get_u64(&["autocompleteMaxVisible"], 5)
    }
    pub fn code_block_indent(&self) -> String {
        self.get_str(&["markdown", "codeBlockIndent"])
            .unwrap_or_else(|| "  ".into())
    }

    /// 读取 `experimental.<key>` 布尔开关；缺失或类型非布尔值时一律关闭。
    fn experimental_flag(&self, key: &str) -> bool {
        self.get(&["experimental", key])
            .and_then(Value::as_bool)
            .unwrap_or(false)
    }

    pub fn experimental_parallel_prompt_rules(&self) -> bool {
        self.experimental_flag("parallelPromptRules")
    }
    pub fn experimental_search_prompt_rules(&self) -> bool {
        self.experimental_flag("searchPromptRules")
    }
    pub fn experimental_codemode_inline_signatures(&self) -> bool {
        self.experimental_flag("codemodeInlineSignatures")
    }
    pub fn experimental_verification_tracker(&self) -> bool {
        self.experimental_flag("verificationTracker")
    }
    /// `cacheTelemetry` 仅允许由用户全局设置或显式运行时覆盖开启，项目文件不可自行启用。
    pub fn experimental_cache_telemetry(&self) -> bool {
        if let Some(v) = self
            .overrides
            .get("experimental")
            .and_then(|e| e.get("cacheTelemetry"))
        {
            return v.as_bool().unwrap_or(false);
        }
        self.global
            .get("experimental")
            .and_then(|e| e.get("cacheTelemetry"))
            .and_then(Value::as_bool)
            .unwrap_or(false)
    }
    pub fn experimental_stall_hints(&self) -> bool {
        self.experimental_flag("stallHints")
    }
    pub fn experimental_batch_diagnostics(&self) -> bool {
        self.experimental_flag("batchDiagnostics")
    }
    pub fn experimental_codex_zstd(&self) -> bool {
        self.experimental_flag("codexZstd")
    }

    /// 仅读取受信任项目 `.pi/settings.json` 中的显式诊断命令；未信任项目始终返回 `None`。
    pub fn project_diagnostics_command(&self) -> Option<String> {
        self.project
            .get("diagnostics")
            .and_then(|d| d.get("command"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
    }

    /// 受信任项目诊断命令超时（秒），非法值回退为 30 秒。
    pub fn project_diagnostics_timeout_secs(&self) -> f64 {
        self.project
            .get("diagnostics")
            .and_then(|d| d.get("timeoutSecs"))
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(30.0)
    }
}

/// Write only the modified fields into the current file contents, under a lock.
pub(crate) fn persist(
    path: &Path,
    snapshot: &Value,
    modified: &BTreeMap<String, BTreeSet<String>>,
) -> anyhow::Result<()> {
    update_settings_file(path, |current| {
        for (field, nested) in modified {
            let value = snapshot.get(field).cloned().unwrap_or(Value::Null);
            if !nested.is_empty() && value.is_object() {
                let mut base = current
                    .get(field)
                    .and_then(|v| v.as_object())
                    .cloned()
                    .unwrap_or_default();
                for k in nested {
                    base.insert(k.clone(), value.get(k).cloned().unwrap_or(Value::Null));
                }
                current.insert(field.clone(), Value::Object(base));
            } else if value.is_null() {
                current.remove(field);
            } else {
                current.insert(field.clone(), value);
            }
        }
        Ok(())
    })
    .map(|_| ())
}

fn update_settings_file(
    path: &Path,
    update: impl FnOnce(&mut Map<String, Value>) -> anyhow::Result<()>,
) -> anyhow::Result<Map<String, Value>> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let lock = PathBuf::from(format!("{}.lock", path.display()));
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        match std::fs::create_dir(&lock) {
            Ok(()) => break,
            Err(e)
                if e.kind() == std::io::ErrorKind::AlreadyExists
                    && std::time::Instant::now() < deadline =>
            {
                std::thread::sleep(std::time::Duration::from_millis(10))
            }
            Err(e) => return Err(e.into()),
        }
    }
    let owner = lock.join(format!(
        "owner-{}-{}",
        std::process::id(),
        uuid::Uuid::new_v4()
    ));
    let result = (|| -> anyhow::Result<Map<String, Value>> {
        std::fs::File::create_new(&owner)?;
        let mut current = match std::fs::read_to_string(path) {
            Ok(c) if !c.trim().is_empty() => migrate_settings(
                serde_json::from_str::<Value>(strip_bom(&c))?
                    .as_object()
                    .cloned()
                    .unwrap_or_default(),
            ),
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
            _ => Map::new(),
        };
        update(&mut current)?;
        let mut temp = tempfile::NamedTempFile::new_in(path.parent().unwrap_or(Path::new(".")))?;
        serde_json::to_writer_pretty(temp.as_file_mut(), &current)?;
        temp.persist(path)?;
        Ok(current)
    })();
    let _ = std::fs::remove_file(owner);
    let _ = std::fs::remove_dir(&lock);
    result
}

/// 会话和交互编辑器共享的设置。
pub struct SharedSettings(std::sync::RwLock<SettingsManager>);

impl SharedSettings {
    pub fn new(manager: SettingsManager) -> Self {
        Self(std::sync::RwLock::new(manager))
    }
    pub fn read(&self) -> std::sync::RwLockReadGuard<'_, SettingsManager> {
        self.0.read().unwrap()
    }
    pub fn write(&self) -> std::sync::RwLockWriteGuard<'_, SettingsManager> {
        self.0.write().unwrap()
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn reload_keeps_last_valid_defaults_and_honors_project_trust() {
        let d = tempfile::tempdir().unwrap();
        let agent = d.path().join("agent");
        let project = d.path().join(".pi");
        std::fs::create_dir_all(&agent).unwrap();
        std::fs::create_dir_all(&project).unwrap();
        let global = agent.join("settings.json");
        std::fs::write(&global, r#"{"retry":{"enabled":false}}"#).unwrap();
        std::fs::write(
            project.join("settings.json"),
            r#"{"retry":{"enabled":true}}"#,
        )
        .unwrap();
        let mut trusted = super::SettingsManager::for_project(d.path(), Some(&agent), true);
        let mut untrusted = super::SettingsManager::for_project(d.path(), Some(&agent), false);
        std::fs::write(&global, "{").unwrap();
        trusted.reload();
        untrusted.reload();
        assert!(trusted.is_overridden_by_project("retry", Some("enabled")));
        assert!(!trusted.is_overridden_by_project("retry", Some("maxRetries")));
        assert!(trusted.retry_enabled());
        assert!(!untrusted.retry_enabled());
        assert!(untrusted.global_load_failed());
        untrusted.set_retry_enabled(true);
        assert_eq!(std::fs::read_to_string(global).unwrap(), "{");
    }

    use super::*;

    #[test]
    fn batch_11_empty_project_tools_override_any_global_list() {
        for inherited in [json!(["read", "bash"]), json!(["+grep", "-bash"])] {
            let merged = merge_settings(
                &json!({"defaultTools": inherited}),
                &json!({"defaultTools": []}),
            );
            assert_eq!(merged["defaultTools"], json!([]));
        }
    }

    #[test]
    fn merge_and_tools() {
        let g = json!({"defaultTools": ["read", "bash"], "compaction": {"enabled": false, "reserveTokens": 100}});
        let p = json!({"defaultTools": ["+grep", "-bash"], "compaction": {"reserveTokens": 200}});
        let m = merge_settings(&g, &p);
        assert_eq!(
            m["compaction"],
            json!({"enabled": false, "reserveTokens": 200})
        );
        assert_eq!(
            resolve_default_tools(&["read".into(), "bash".into(), "+grep".into(), "-bash".into()]),
            vec!["read", "grep"]
        );
        assert_eq!(
            resolve_default_tools(&["+ls".into()]),
            vec!["read", "bash", "edit", "write", "ls"]
        );
        assert!(get_tool_list_error(&["read".into(), "+ls".into()]).is_some());
        let mig = migrate_settings(json!({"queueMode": "all", "websockets": true, "skills": {"customDirectories": ["/s"]}}).as_object().cloned().unwrap());
        assert_eq!(
            Value::Object(mig),
            json!({"steeringMode": "all", "transport": "websocket", "skills": ["/s"]})
        );
    }

    #[test]
    fn filters_are_not_extension_executables() {
        let d = tempfile::tempdir().unwrap();
        let root = d.path();
        std::fs::create_dir_all(root.join("plugins")).unwrap();
        for name in ["one.js", "two.js", "three.js"] {
            std::fs::write(root.join("plugins").join(name), b"").unwrap();
        }
        std::fs::create_dir_all(root.join("extensions")).unwrap();
        std::fs::write(root.join("extensions/skip.js"), b"").unwrap();
        let config = json!({"extensions":["plugins","!*.js","+plugins/one.js","+plugins/two.js","-plugins/two.js"]});
        std::fs::write(root.join("settings.json"), config.to_string()).unwrap();
        let settings = SettingsManager::for_project(root, Some(root), false);
        assert_eq!(
            settings.extension_paths(),
            [root.join("plugins").join("one.js").display().to_string()]
        );
        assert_eq!(settings.discover_extensions(), settings.extension_paths());
    }

    #[test]
    fn resource_paths_follow_settings_files_on_reload() {
        let root = tempfile::tempdir().unwrap();
        let agent = root.path().join("agent");
        std::fs::create_dir_all(&agent).unwrap();
        let config = json!({"extensions":["entry.js"],"skills":["local"],"themes":["mine.json"]});
        std::fs::write(agent.join("settings.json"), config.to_string()).unwrap();
        for project in ["one", "two"] {
            let cwd = root.path().join(project);
            let pi = cwd.join(".pi");
            std::fs::create_dir_all(&pi).unwrap();
            std::fs::write(pi.join("settings.json"), config.to_string()).unwrap();
            for trusted in [false, true] {
                let mut settings = SettingsManager::for_project(&cwd, Some(&agent), trusted);
                settings.reload();
                let expected = |name: &str| {
                    let mut paths = vec![];
                    if trusted {
                        paths.push(pi.join(name).display().to_string());
                    }
                    paths.push(agent.join(name).display().to_string());
                    paths
                };
                assert_eq!(settings.extension_paths(), expected("entry.js"));
                assert_eq!(settings.skill_paths(), expected("local"));
                assert_eq!(settings.theme_paths(), expected("mine.json"));
            }
        }
    }

    #[test]
    fn failed_model_pair_is_retried_as_one_change() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("settings.json");
        let open = || SettingsManager::create(root.path(), Some(root.path()));
        let mut settings = open();
        std::fs::write(&path, b"{").unwrap();
        settings.set_default_model_and_provider("faux", "faux-1");
        assert_eq!(settings.errors.len(), 1);
        assert_eq!(std::fs::read(&path).unwrap(), b"{");
        std::fs::write(&path, b"{}").unwrap();
        settings.set_retry_enabled(false);
        let saved = open();
        assert_eq!(saved.default_provider().as_deref(), Some("faux"));
        assert_eq!(saved.default_model().as_deref(), Some("faux-1"));
        assert!(settings.modified.is_empty());
    }

    #[test]
    fn batch_23_toggle_merges_intent_under_lock() {
        let d = tempfile::tempdir().unwrap();
        let open = || SettingsManager::create(d.path(), Some(d.path()));
        let (mut a, mut b, mut c) = (open(), open(), open());
        a.toggle_tool("grep").unwrap();
        b.toggle_tool("find").unwrap();
        c.toggle_tool("grep").unwrap();
        for m in [b, c, open()] {
            let selected = m.global_tools().unwrap();
            assert!(selected.iter().any(|x| x == "grep"));
            assert!(selected.iter().any(|x| x == "find"));
        }
    }

    #[test]
    fn interleaved_saves_do_not_replay_old_fields() {
        let root = tempfile::tempdir().unwrap();
        let open = || SettingsManager::create(root.path(), Some(root.path()));
        let (mut a, mut b) = (open(), open());
        a.set(Scope::Global, "theme", None, json!("dark"));
        b.set(Scope::Global, "theme", None, json!("light"));
        a.set(Scope::Global, "retry", Some("enabled"), json!(false));
        assert_eq!(open().theme().as_deref(), Some("light"));
    }

    #[test]
    fn persist_only_modified_fields() {
        let d = tempfile::tempdir().unwrap();
        let agent = d.path().join("agent");
        std::fs::create_dir_all(&agent).unwrap();
        std::fs::write(
            agent.join("settings.json"),
            r#"{"theme":"dark","compaction":{"keepRecentTokens":5}}"#,
        )
        .unwrap();
        let mut s = SettingsManager::create(d.path(), Some(&agent));
        // Another process edits the file meanwhile.
        std::fs::write(
            agent.join("settings.json"),
            r#"{"theme":"light","compaction":{"keepRecentTokens":5},"other":1}"#,
        )
        .unwrap();
        s.set_default_model_and_provider("anthropic", "claude-x");
        s.set_compaction_enabled(false);
        let file: Value =
            serde_json::from_str(&std::fs::read_to_string(agent.join("settings.json")).unwrap())
                .unwrap();
        assert_eq!(file["theme"], "light");
        assert_eq!(file["other"], 1);
        assert_eq!(file["defaultModel"], "claude-x");
        assert_eq!(
            file["compaction"],
            json!({"keepRecentTokens": 5, "enabled": false})
        );
        assert_eq!(s.compaction_keep_recent_tokens(None).unwrap(), 5);
        assert_eq!(s.compaction_reserve_tokens(None).unwrap(), 16384);
        assert!(!s.compaction_enabled());
    }

    #[test]
    fn check_for_updates_is_global_only() {
        let d = tempfile::tempdir().unwrap();
        let agent = d.path().join("agent");
        let project = d.path().join(".pi");
        std::fs::create_dir_all(&agent).unwrap();
        std::fs::create_dir_all(&project).unwrap();
        std::fs::write(
            project.join("settings.json"),
            r#"{"checkForUpdates":false}"#,
        )
        .unwrap();

        let mut s = SettingsManager::create(d.path(), Some(&agent));
        assert!(s.check_for_updates());
        assert!(!s.is_overridden_by_project("checkForUpdates", None));
        s.set_check_for_updates(false);
        assert!(!s.check_for_updates());
        let saved: Value =
            serde_json::from_str(&std::fs::read_to_string(agent.join("settings.json")).unwrap())
                .unwrap();
        assert_eq!(saved["checkForUpdates"], json!(false));
    }

    #[test]
    fn transport_support_and_overrides() {
        let mut m = SettingsManager::in_memory(json!({}));
        m.apply_overrides(json!({"transport":"sse"}));
        for (ws, expected) in [
            (true, "sse"),
            (true, "websocket"),
            (true, "auto"),
            (false, "sse"),
            (false, "auto"),
        ] {
            m.cycle_transport(ws);
            assert_eq!(m.global_transport(), expected);
            assert_eq!(m.transport(), "sse");
        }
    }

    #[test]
    fn optional_tools_preserve_original_selection() {
        for (before, key, after) in [
            (Value::Null, "grep", json!(["+grep"])),
            (json!(["+grep"]), "grep", Value::Null),
            (
                json!(["-bash", "+find"]),
                "ls",
                json!(["-bash", "+find", "+ls"]),
            ),
            (
                json!(["read", "write"]),
                "grep",
                json!(["read", "write", "grep"]),
            ),
            (json!(["grep"]), "grep", json!([])),
            (json!([]), "find", json!(["find"])),
            (
                json!(["-bash", "+grep", "-grep"]),
                "grep",
                json!(["-bash", "+grep"]),
            ),
        ] {
            let mut m = SettingsManager::in_memory(json!({"defaultTools":before}));
            m.toggle_tool(key).unwrap();
            assert_eq!(m.global["defaultTools"], after);
        }
        let mut m = SettingsManager::in_memory(json!({"defaultTools":["bash","+grep"]}));
        assert!(m.toggle_tool("find").is_err());
        assert_eq!(m.global["defaultTools"], json!(["bash", "+grep"]));
    }

    #[test]
    fn efficiency_updates_only_six_global_fields() {
        let dir = tempfile::tempdir().unwrap();
        let agent = dir.path().join("agent");
        std::fs::create_dir_all(&agent).unwrap();
        std::fs::create_dir_all(dir.path().join(".pi")).unwrap();
        let path = agent.join("settings.json");
        std::fs::write(&path,r#"{"experimental":{"cacheTelemetry":true,"parallelPromptRules":true,"batchDiagnostics":true,"future":7},"transport":"sse"}"#).unwrap();
        let project = dir.path().join(".pi/settings.json");
        let raw = r#"{"experimental":{"parallelPromptRules":false}}"#;
        std::fs::write(&project, raw).unwrap();
        let load = || SettingsManager::create(dir.path(), Some(&agent));
        let mut m = load();
        assert_eq!(m.efficiency_mode(true), "custom");
        m.toggle_efficiency();
        let mut m = load();
        assert_eq!(m.efficiency_mode(true), "on");
        assert_eq!(m.efficiency_mode(false), "custom");
        m.toggle_efficiency();
        let m = load();
        assert_eq!(m.efficiency_mode(true), "off");
        assert!(m.experimental_cache_telemetry() && m.experimental_batch_diagnostics());
        assert_eq!(m.global["experimental"]["future"], 7);
        assert_eq!(m.transport(), "sse");
        assert_eq!(std::fs::read_to_string(project).unwrap(), raw);
    }

    #[test]
    fn experimental_flags_default_off_types_scopes_and_roundtrip() {
        let d = tempfile::tempdir().unwrap();
        let agent = d.path().join("agent");
        let project = d.path().join(".pi");
        std::fs::create_dir_all(&agent).unwrap();
        std::fs::create_dir_all(&project).unwrap();

        // 默认全关，且非法类型均回退为 false；未知键保留。
        std::fs::write(
            agent.join("settings.json"),
            r#"{"experimental":{"parallelPromptRules":"true","searchPromptRules":1,"unknownFlag":42,"stallHints":true}}"#,
        )
        .unwrap();
        std::fs::write(
            project.join("settings.json"),
            r#"{"experimental":{"searchPromptRules":true,"cacheTelemetry":true,"batchDiagnostics":true},"diagnostics":{"command":"cargo check --message-format=short","timeoutSecs":15}}"#,
        )
        .unwrap();

        // 未信任项目：项目开关与诊断命令一律隔离。
        let untrusted = SettingsManager::for_project(d.path(), Some(&agent), false);
        assert!(!untrusted.experimental_parallel_prompt_rules());
        assert!(!untrusted.experimental_search_prompt_rules());
        assert!(!untrusted.experimental_codemode_inline_signatures());
        assert!(!untrusted.experimental_verification_tracker());
        assert!(!untrusted.experimental_cache_telemetry());
        assert!(untrusted.experimental_stall_hints());
        assert!(!untrusted.experimental_batch_diagnostics());
        assert!(!untrusted.experimental_codex_zstd());
        assert_eq!(untrusted.project_diagnostics_command(), None);

        // 受信任项目：普通开关生效，但 cacheTelemetry 仍不得由项目启用。
        let mut trusted = SettingsManager::for_project(d.path(), Some(&agent), true);
        assert!(!trusted.experimental_parallel_prompt_rules());
        assert!(trusted.experimental_search_prompt_rules());
        assert!(!trusted.experimental_cache_telemetry());
        assert!(trusted.experimental_batch_diagnostics());
        assert_eq!(
            trusted.project_diagnostics_command().as_deref(),
            Some("cargo check --message-format=short")
        );
        assert_eq!(trusted.project_diagnostics_timeout_secs(), 15.0);

        // 运行时覆盖生效且不落盘，保存其他设置时保留未知字段。
        trusted.apply_overrides(json!({
            "experimental": {
                "cacheTelemetry": true,
                "codexZstd": true,
                "stallHints": false
            }
        }));
        assert!(trusted.experimental_cache_telemetry());
        assert!(trusted.experimental_codex_zstd());
        assert!(!trusted.experimental_stall_hints());

        trusted.set_retry_enabled(false);
        let saved: Value =
            serde_json::from_str(&std::fs::read_to_string(agent.join("settings.json")).unwrap())
                .unwrap();
        assert_eq!(saved["experimental"]["unknownFlag"], json!(42));
        assert!(saved["experimental"].get("cacheTelemetry").is_none());
        assert!(saved["experimental"].get("codexZstd").is_none());
    }

    #[test]
    fn e01_compaction_trigger_percent_layers_validation_and_persistence() {
        let d = tempfile::tempdir().unwrap();
        let agent = d.path().join("agent");
        let project = d.path().join(".pi");
        std::fs::create_dir_all(&agent).unwrap();
        std::fs::create_dir_all(&project).unwrap();
        let global_file = agent.join("settings.json");

        // 1) 全局、项目、modelOverrides 继承与显式 null 清除覆盖
        std::fs::write(
            &global_file,
            r#"{"compaction":{"reserveTokens":16384,"triggerPercent":0.8,"modelOverrides":{"p/m1":{"triggerPercent":0.5},"p/m2":{"triggerPercent":null},"p/m3":{"reserveTokens":54000}}}}"#,
        )
        .unwrap();
        std::fs::write(
            project.join("settings.json"),
            r#"{"compaction":{"triggerPercent":0.6}}"#,
        )
        .unwrap();

        let s = SettingsManager::for_project(d.path(), Some(&agent), true);
        assert!(s.errors.is_empty(), "{:?}", s.errors);
        assert_eq!(s.global_compaction_trigger_percent().unwrap(), Some(0.8));
        assert_eq!(s.compaction_trigger_percent(None).unwrap(), Some(0.6));
        assert_eq!(
            s.compaction_trigger_percent(Some(("p", "m1"))).unwrap(),
            Some(0.5)
        );
        assert_eq!(
            s.compaction_trigger_percent(Some(("p", "m2"))).unwrap(),
            None
        );
        // m3 缺失 triggerPercent 时继承上层生效值（项目 0.6）
        assert_eq!(
            s.compaction_trigger_percent(Some(("p", "m3"))).unwrap(),
            Some(0.6)
        );
        assert_eq!(
            s.compaction_trigger_percent_override_source(Some(("p", "m1"))),
            Some("model")
        );
        assert_eq!(
            s.compaction_trigger_percent_override_source(Some(("p", "m3"))),
            Some("project")
        );

        // 2) 非法配置在加载与重载时报告具体配置路径，不静默吞掉
        std::fs::write(
            project.join("settings.json"),
            r#"{"compaction":{"triggerPercent":90,"modelOverrides":{"p/bad":{"triggerPercent":1.0}}}}"#,
        )
        .unwrap();
        let bad = SettingsManager::for_project(d.path(), Some(&agent), true);
        assert!(
            bad.errors
                .iter()
                .any(|e| e.contains("compaction.triggerPercent")),
            "{:?}",
            bad.errors
        );
        assert!(
            bad.errors
                .iter()
                .any(|e| e.contains("compaction.modelOverrides[\"p/bad\"].triggerPercent")),
            "{:?}",
            bad.errors
        );
        assert!(bad.compaction_trigger_percent(None).is_err());

        // 3) 锁内重读保存与循环切换：保留同文件其他字段，None 移除全局键，手填非法值拒绝写盘
        std::fs::write(
            &global_file,
            r#"{"compaction":{"reserveTokens":16384,"modelOverrides":{"p/m1":{"triggerPercent":0.5}}}}"#,
        )
        .unwrap();
        let mut a = SettingsManager::for_project(d.path(), Some(&agent), false);
        let mut b = SettingsManager::for_project(d.path(), Some(&agent), false);
        assert_eq!(a.cycle_compaction_trigger_percent().unwrap(), Some(0.9));
        // 并发另一实例修改无关字段后，a 再切换仍保留对方改动
        b.set_retry_enabled(false);
        assert_eq!(a.cycle_compaction_trigger_percent().unwrap(), Some(0.8));
        assert_eq!(a.cycle_compaction_trigger_percent().unwrap(), Some(0.6));
        assert_eq!(a.cycle_compaction_trigger_percent().unwrap(), Some(0.5));
        assert_eq!(a.cycle_compaction_trigger_percent().unwrap(), None);
        let saved: Value =
            serde_json::from_str(&std::fs::read_to_string(&global_file).unwrap()).unwrap();
        assert!(saved["compaction"].get("triggerPercent").is_none());
        assert_eq!(saved["compaction"]["reserveTokens"], json!(16384));
        assert_eq!(
            saved["compaction"]["modelOverrides"]["p/m1"]["triggerPercent"],
            json!(0.5)
        );
        assert_eq!(saved["retry"]["enabled"], json!(false));

        // 4) 非法设置拒绝落盘
        assert!(a.set_compaction_trigger_percent(Some(90.0)).is_err());
        assert!(a.set_compaction_trigger_percent(Some(0.0)).is_err());
        assert!(a.set_compaction_trigger_percent(Some(1.0)).is_err());
        let saved_after: Value =
            serde_json::from_str(&std::fs::read_to_string(&global_file).unwrap()).unwrap();
        assert_eq!(saved_after, saved);
    }
}
