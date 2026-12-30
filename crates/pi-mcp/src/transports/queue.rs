//! 数据有界排队，关闭通过独立令牌发出，不等待队列腾出空间。
use super::TransportEvent;
use crate::jsonrpc::{JsonRpcId, JsonRpcMessage, McpError};
use serde_json::Value;
use std::sync::Arc;
use tokio::sync::{mpsc, OwnedSemaphorePermit, Semaphore};
use tokio_util::sync::CancellationToken;

const MAX_EVENTS: usize = 256;
const MAX_BYTES: usize = 32 * 1024 * 1024;

type Queued = (TransportEvent, OwnedSemaphorePermit);

#[derive(Clone)]
pub struct TransportEventSender {
    tx: mpsc::Sender<Queued>,
    budget: Arc<Semaphore>,
    pub(super) closed: CancellationToken,
}

pub struct TransportEvents {
    rx: mpsc::Receiver<Queued>,
    closed: CancellationToken,
    finished: bool,
}

pub fn event_channel() -> (TransportEventSender, TransportEvents) {
    channel_with_close(CancellationToken::new())
}

pub(super) fn channel_with_close(
    closed: CancellationToken,
) -> (TransportEventSender, TransportEvents) {
    let (tx, rx) = mpsc::channel(MAX_EVENTS);
    (
        TransportEventSender {
            tx,
            budget: Arc::new(Semaphore::new(MAX_BYTES)),
            closed: closed.clone(),
        },
        TransportEvents {
            rx,
            closed,
            finished: false,
        },
    )
}

// 对已解析的对象计费，避免重新序列化和复制大段工具输出。
fn value_size(v: &Value) -> usize {
    let extra = match v {
        Value::String(s) => s.len(),
        Value::Array(a) => a.iter().map(value_size).sum(),
        Value::Object(o) => o
            .iter()
            .map(|(k, v)| size_of::<String>() + k.len() + value_size(v))
            .sum(),
        _ => 0,
    };
    size_of::<Value>() + extra
}

fn weight(event: &TransportEvent) -> usize {
    let id_len = |id: &JsonRpcId| match id {
        JsonRpcId::Str(s) => s.len(),
        JsonRpcId::Num(_) => 0,
    };
    let params = |p: &Option<Value>| p.as_ref().map_or(0, value_size);
    size_of::<TransportEvent>()
        + match event {
            TransportEvent::Message(JsonRpcMessage::Notification(n)) => {
                n.method.len() + params(&n.params)
            }
            TransportEvent::Message(JsonRpcMessage::Request(r)) => {
                id_len(&r.id) + r.method.len() + params(&r.params)
            }
            TransportEvent::Message(JsonRpcMessage::Response(r)) => {
                id_len(&r.id)
                    + match &r.result {
                        Ok(v) => value_size(v),
                        Err(e) => e.message.len() + params(&e.data),
                    }
            }
            TransportEvent::Error(e) => match e {
                McpError::Rpc { message, data, .. } => message.len() + params(data),
                McpError::Http { body, message, .. } => body.len() + message.len(),
                McpError::AuthRequired {
                    www_authenticate,
                    body,
                } => body.len() + www_authenticate.as_ref().map_or(0, String::len),
                McpError::SessionExpired { body } => body.len(),
                _ => e.to_string().len(),
            },
            TransportEvent::Closed => 0,
        }
}

impl TransportEventSender {
    pub fn close(&self) {
        self.closed.cancel();
    }

    fn charge(&self, event: &TransportEvent) -> Result<u32, McpError> {
        let n = weight(event);
        if n > MAX_BYTES {
            self.close();
            return Err(McpError::other("MCP 解析后事件超过队列字节上限"));
        }
        Ok(n as u32)
    }

    pub async fn send(
        &self,
        event: TransportEvent,
        cancel: &CancellationToken,
    ) -> Result<(), McpError> {
        if matches!(event, TransportEvent::Closed) {
            self.close();
            return Ok(());
        }
        let n = self.charge(&event)?;
        tokio::select! {
            biased;
            _ = self.closed.cancelled()=>Err(McpError::closed()),
            _ = cancel.cancelled()=>Err(McpError::aborted()),
            r = async {
                let permit = self.budget.clone().acquire_many_owned(n).await.map_err(|_|McpError::closed())?;
                self.tx.send((event,permit)).await.map_err(|_|McpError::closed())
            } => r,
        }
    }

    /// 仅供同步内存测试端使用；过载明确断开，不截掉响应后继续等待。
    pub(super) fn send_mock(&self, event: TransportEvent) {
        let Ok(n) = self.charge(&event) else { return };
        let Ok(permit) = self.budget.clone().try_acquire_many_owned(n) else {
            return self.close();
        };
        if self.tx.try_send((event, permit)).is_err() {
            self.close()
        }
    }
}

impl TransportEvents {
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.rx.len()
    }

    /// 在关闭时停止接纳数据，已入队的回答仍按顺序交付，最后只报告一次 Closed。
    pub async fn recv(&mut self) -> Option<TransportEvent> {
        if self.finished {
            return None;
        }
        let next = tokio::select! {
            biased;
            _=self.closed.cancelled()=>{
                self.rx.close();
                self.rx.recv().await
            }
            next=self.rx.recv()=>next,
        };
        match next {
            Some((event, _)) => Some(event),
            None => {
                self.finished = true;
                Some(TransportEvent::Closed)
            }
        }
    }
}

impl Drop for TransportEvents {
    fn drop(&mut self) {
        self.closed.cancel();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn batch_33_queue_bytes_cancel_and_release_on_receive() {
        let (mut tx, mut rx) = event_channel();
        let event = TransportEvent::Message(JsonRpcMessage::notification(
            "progress",
            Some(serde_json::json!({"chunk":"x".repeat(2048)})),
        ));
        tx.budget = Arc::new(Semaphore::new(4096));
        let cancel = CancellationToken::new();
        tx.send(event.clone(), &cancel).await.unwrap();
        let pending = tx.send(event.clone(), &cancel);
        tokio::pin!(pending);
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(20), &mut pending)
                .await
                .is_err()
        );
        cancel.cancel();
        assert!(matches!(pending.await, Err(McpError::Aborted(_))));
        assert_eq!(rx.len(), 1);
        assert!(matches!(rx.recv().await, Some(TransportEvent::Message(_))));
        assert_eq!(tx.budget.available_permits(), 4096);
        tx.send(event, &CancellationToken::new()).await.unwrap();
        tx.close();
        assert!(matches!(rx.recv().await, Some(TransportEvent::Message(_))));
        assert!(matches!(rx.recv().await, Some(TransportEvent::Closed)));
        assert!(rx.recv().await.is_none());
    }
}
