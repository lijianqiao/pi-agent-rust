//! Per-file mutation queue (port of `file-mutation-queue.ts`).
//!
//! `edit` and `write` on the same file run one after another even when the agent loop executes
//! tool calls in parallel; different files still run concurrently. Keyed by real path.

use once_cell::sync::Lazy;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tokio::sync::Mutex as AsyncMutex;

#[derive(Clone, Eq, Hash, PartialEq)]
enum Key {
    Path(PathBuf),
    File(Arc<same_file::Handle>),
}

static QUEUES: Lazy<Mutex<HashMap<Key, Arc<AsyncMutex<()>>>>> =
    Lazy::new(|| Mutex::new(HashMap::new()));

fn queue_key(path: &Path) -> PathBuf {
    for parent in path.ancestors() {
        if let Ok(base) = parent.canonicalize() {
            return if path == parent {
                base
            } else {
                base.join(path.strip_prefix(parent).unwrap())
            };
        }
    }
    super::path_utils::lexical_normalize(path)
}

/// Run `f` once every earlier mutation of the same file has finished.
pub async fn with_file_mutation_queue<T, F, Fut>(path: &Path, f: F) -> T
where
    F: FnOnce() -> Fut,
    Fut: std::future::Future<Output = T>,
{
    let path_lock = Queue::get(Key::Path(queue_key(path)));
    let _path_guard = path_lock.lock.lock().await;
    let file = same_file::Handle::from_path(path)
        .ok()
        .map(|h| Queue::get(Key::File(Arc::new(h))));
    let _file_guard = match &file {
        Some(q) => Some(q.lock.lock().await),
        None => None,
    };
    f().await
}

struct Queue {
    key: Key,
    lock: Arc<AsyncMutex<()>>,
}

impl Queue {
    fn get(key: Key) -> Self {
        let lock = QUEUES
            .lock()
            .unwrap()
            .entry(key.clone())
            .or_default()
            .clone();
        Self { key, lock }
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        // Drop the entry when nobody else holds or waits on it.
        let mut map = QUEUES.lock().unwrap();
        if Arc::strong_count(&self.lock) == 2 {
            map.remove(&self.key);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[tokio::test]
    async fn same_file_is_serialized() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("f.txt");
        std::fs::write(&p, "").unwrap();
        let alias = dir.path().join("alias.txt");
        std::fs::hard_link(&p, &alias).unwrap();
        let active = Arc::new(AtomicUsize::new(0));
        let max = Arc::new(AtomicUsize::new(0));
        let mut handles = vec![];
        for i in 0..5 {
            let p = if i % 2 == 0 { &alias } else { &p };
            let (p, active, max) = ((*p).clone(), active.clone(), max.clone());
            handles.push(tokio::spawn(async move {
                with_file_mutation_queue(&p, || async {
                    let n = active.fetch_add(1, Ordering::SeqCst) + 1;
                    max.fetch_max(n, Ordering::SeqCst);
                    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                    active.fetch_sub(1, Ordering::SeqCst);
                })
                .await
            }));
        }
        for h in handles {
            h.await.unwrap();
        }
        assert_eq!(max.load(Ordering::SeqCst), 1);
    }
}
