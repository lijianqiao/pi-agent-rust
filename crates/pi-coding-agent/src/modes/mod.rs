pub mod interactive;
pub mod json_event;
mod output;
pub mod print_mode;
pub mod rpc_mode;
pub mod runtime;

/// 前端持有后台命令，关闭后未轮询的任务不能再启动。
#[derive(Default)]
struct BackgroundTasks {
    jobs: tokio::task::JoinSet<()>,
    stop: tokio_util::sync::CancellationToken,
}

impl BackgroundTasks {
    fn spawn(
        &mut self,
        handle: &tokio::runtime::Handle,
        task: impl std::future::Future<Output = ()> + Send + 'static,
    ) {
        while self.jobs.try_join_next().is_some() {}
        let stop = self.stop.clone();
        if !stop.is_cancelled() {
            self.jobs.spawn_on(
                async move {
                    if !stop.is_cancelled() {
                        task.await;
                    }
                },
                handle,
            );
        }
    }

    fn stop(&self, session: &crate::session::AgentSession) {
        self.stop.cancel();
        session.stop_background_work();
    }

    async fn drain(&mut self) {
        let wait = async { while self.jobs.join_next().await.is_some() {} };
        if tokio::time::timeout(std::time::Duration::from_secs(3), wait)
            .await
            .is_err()
        {
            self.jobs.abort_all();
            let _ =
                tokio::time::timeout(std::time::Duration::from_millis(500), self.jobs.shutdown())
                    .await;
        }
    }
}
