//! 按提供商而不是 API 协议注册默认模型。回调只读取已缓存的推荐，不执行 I/O。
use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, LazyLock, RwLock};

pub trait ProviderDefaultModel: Send + Sync {
    fn provider_id(&self) -> &str;
    fn default_model_id(&self) -> Option<String>;
}

type Defaults = HashMap<String, Arc<dyn ProviderDefaultModel>>;
static DEFAULTS: LazyLock<RwLock<Defaults>> = LazyLock::new(RwLock::default);

/// 将外部回调隔离在注册表锁之外，异常或空白均视作未提供。
pub fn read_recommendation(provider: &dyn ProviderDefaultModel) -> Option<String> {
    let id = catch_unwind(AssertUnwindSafe(|| provider.default_model_id())).ok()??;
    let trimmed = id.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

pub fn register_provider_default(provider: Arc<dyn ProviderDefaultModel>) {
    let Ok(id) = catch_unwind(AssertUnwindSafe(|| provider.provider_id().to_owned())) else {
        return;
    };
    let _old = DEFAULTS.write().unwrap().insert(id, provider);
}

pub fn get_provider_default(provider_id: &str) -> Option<Arc<dyn ProviderDefaultModel>> {
    DEFAULTS.read().unwrap().get(provider_id).cloned()
}

pub fn recommended_default_model_id(provider_id: &str) -> Option<String> {
    read_recommendation(get_provider_default(provider_id)?.as_ref())
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Source(&'static str);
    impl ProviderDefaultModel for Source {
        fn provider_id(&self) -> &str {
            "test-default"
        }
        fn default_model_id(&self) -> Option<String> {
            assert_ne!(self.0, "panic");
            Some(self.0.to_owned())
        }
    }
    #[test]
    fn isolates_panics_and_ignores_blank_ids() {
        for id in ["", "  ", "panic"] {
            register_provider_default(Arc::new(Source(id)));
            assert_eq!(recommended_default_model_id("test-default"), None);
        }
    }
}
