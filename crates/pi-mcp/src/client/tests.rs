use super::*;
use crate::transports::http::{StreamableHttpOptions, StreamableHttpTransport};
use crate::transports::memory::{in_memory_pair, InMemoryServer};
use crate::transports::stdio::{StdioTransport, StdioTransportOptions};
use std::path::PathBuf;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mock_server.py")
}

fn have_python() -> bool {
    std::process::Command::new("python3")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

fn result(id: &JsonRpcId, v: Value) -> JsonRpcMessage {
    JsonRpcMessage::Response(crate::jsonrpc::JsonRpcResponse {
        id: id.clone(),
        result: Ok(v),
    })
}

async fn next_request(server: &mut InMemoryServer) -> crate::jsonrpc::JsonRpcRequest {
    match server.recv().await.unwrap() {
        JsonRpcMessage::Request(r) => r,
        other => panic!("expected a request, got {other:?}"),
    }
}

/// Plays the server's side of the handshake.
async fn handshake(server: &mut InMemoryServer) {
    let init = next_request(server).await;
    assert_eq!(init.method, "initialize");
    server.send(result(
        &init.id,
        json!({"protocolVersion": "2025-06-18", "capabilities": {"tools": {}},
               "serverInfo": {"name": "mem", "version": "0"}, "instructions": "hi"}),
    ));
    assert_eq!(
        server.recv().await.unwrap().method(),
        Some("notifications/initialized")
    );
}

async fn connected(options: McpClientOptions) -> (McpClient, InMemoryServer) {
    let (transport, mut server) = in_memory_pair();
    let client = McpClient::new(options);
    let c2 = client.clone();
    let connect = tokio::spawn(async move { c2.connect(Arc::new(transport)).await });
    handshake(&mut server).await;
    connect.await.unwrap().unwrap();
    (client, server)
}

#[tokio::test]
async fn handshake_pagination_progress_and_server_requests() {
    let mut o = McpClientOptions::new("test", "1");
    o.roots = Some(vec![Root {
        uri: "file:///w".into(),
        name: None,
    }]);
    let (client, mut server) = connected(o).await;
    assert_eq!(client.server_info().unwrap().name, "mem");
    assert_eq!(client.instructions().as_deref(), Some("hi"));
    assert_eq!(client.state(), ClientState::Connected);

    // Pagination across two pages.
    let c2 = client.clone();
    let list = tokio::spawn(async move { c2.list_tools(&RequestOptions::default()).await });
    let r = next_request(&mut server).await;
    server.send(result(
        &r.id,
        json!({"tools": [{"name": "a", "inputSchema": {"type": "object"}}], "nextCursor": "x"}),
    ));
    let r = next_request(&mut server).await;
    assert_eq!(r.params.as_ref().unwrap()["cursor"], "x");
    server.send(result(
        &r.id,
        json!({"tools": [{"name": "b", "inputSchema": {"type": "object"}}], "nextCursor": null}),
    ));
    let tools = list.await.unwrap().unwrap();
    assert_eq!(
        tools.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(),
        ["a", "b"]
    );

    // Progress re-arms the timeout and reaches the callback.
    let seen = Arc::new(Mutex::new(Vec::new()));
    let s2 = seen.clone();
    let c2 = client.clone();
    let call = tokio::spawn(async move {
        let opts = RequestOptions {
            timeout: Some(Duration::from_millis(300)),
            on_progress: Some(Arc::new(move |p: &ProgressNotification| {
                s2.lock().unwrap().push(p.progress)
            })),
            ..Default::default()
        };
        c2.call_tool("slow", None, &opts).await
    });
    let r = next_request(&mut server).await;
    let token = r.params.as_ref().unwrap()["_meta"]["progressToken"].clone();
    for i in 1..=3 {
        tokio::time::sleep(Duration::from_millis(200)).await;
        server.send(JsonRpcMessage::notification(
            "notifications/progress",
            Some(json!({"progressToken": token, "progress": i})),
        ));
    }
    server.send(result(
        &r.id,
        json!({"content": [{"type": "text", "text": "ok"}]}),
    ));
    let res = call.await.unwrap().unwrap();
    assert_eq!(*seen.lock().unwrap(), [1.0, 2.0, 3.0]);
    assert!(!res.is_error());

    // The server asks for roots; unknown methods get -32601.
    server.send(JsonRpcMessage::request(
        JsonRpcId::Num(77),
        "roots/list",
        None,
    ));
    let JsonRpcMessage::Response(resp) = server.recv().await.unwrap() else {
        panic!()
    };
    assert_eq!(resp.result.unwrap()["roots"][0]["uri"], "file:///w");
    server.send(JsonRpcMessage::request(
        JsonRpcId::Num(78),
        "sampling/createMessage",
        None,
    ));
    let JsonRpcMessage::Response(resp) = server.recv().await.unwrap() else {
        panic!()
    };
    assert_eq!(resp.result.unwrap_err().code, error_codes::METHOD_NOT_FOUND);

    // Notifications reach listeners.
    let got = Arc::new(AtomicBool::new(false));
    let g2 = got.clone();
    client.on_notification("notifications/tools/list_changed", move |_| {
        g2.store(true, Ordering::SeqCst)
    });
    server.send(JsonRpcMessage::notification(
        "notifications/tools/list_changed",
        None,
    ));
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(got.load(Ordering::SeqCst));

    // A dropped connection fails pending requests and fires on_close.
    let closed = Arc::new(AtomicBool::new(false));
    let cl = closed.clone();
    client.on_close(move || cl.store(true, Ordering::SeqCst));
    let c2 = client.clone();
    let pending = tokio::spawn(async move { c2.ping(&RequestOptions::default()).await });
    let _ = server.recv().await;
    server.close();
    assert!(pending.await.unwrap().unwrap_err().is_connection_lost());
    assert!(closed.load(Ordering::SeqCst));
    assert_eq!(client.state(), ClientState::Closed);
}

#[tokio::test]
async fn timeouts_and_cancellation_tell_the_server() {
    let (client, mut server) = connected(McpClientOptions::new("test", "1")).await;
    let opts = RequestOptions {
        timeout: Some(Duration::from_millis(50)),
        ..Default::default()
    };
    let err = client.request("never", None, &opts).await.unwrap_err();
    assert!(matches!(err, McpError::Timeout(50)));
    let r = next_request(&mut server).await;
    let JsonRpcMessage::Notification(n) = server.recv().await.unwrap() else {
        panic!()
    };
    assert_eq!(n.method, "notifications/cancelled");
    assert_eq!(n.params.unwrap()["requestId"], r.id.to_value());

    let cancel = CancellationToken::new();
    let c2 = client.clone();
    let token = cancel.clone();
    let call = tokio::spawn(async move {
        c2.request("slow", None, &RequestOptions::with_cancel(token))
            .await
    });
    let _ = server.recv().await;
    cancel.cancel();
    assert!(matches!(
        call.await.unwrap().unwrap_err(),
        McpError::Aborted(_)
    ));
    assert_eq!(
        server.recv().await.unwrap().method(),
        Some("notifications/cancelled")
    );
    client.close().await;
}

#[tokio::test]
async fn stateless_servers_are_discovered() {
    let (transport, mut server) = in_memory_pair();
    let client = McpClient::new(McpClientOptions::new("test", "1"));
    let c2 = client.clone();
    let connect = tokio::spawn(async move { c2.connect(Arc::new(transport)).await });
    // Reject initialize with a code only the stateless revision uses.
    let init = next_request(&mut server).await;
    server.send(JsonRpcMessage::Response(crate::jsonrpc::JsonRpcResponse {
        id: init.id,
        result: Err(crate::jsonrpc::JsonRpcErrorObject {
            code: -32022,
            message: "use 2026-07-28".into(),
            data: None,
        }),
    }));
    let d = next_request(&mut server).await;
    assert_eq!(d.method, "server/discover");
    server.send(result(
        &d.id,
        json!({"supportedVersions": ["2026-07-28"], "capabilities": {"tools": {}},
               "serverInfo": {"name": "sl", "version": "2"}}),
    ));
    let init = connect.await.unwrap().unwrap();
    assert_eq!(init.protocol_version, STATELESS_PROTOCOL_VERSION);
    assert!(client.is_stateless());

    // Requests carry the metadata; an input_required result is answered and the call sent again.
    client.set_request_handler("elicitation/create", |_, _| async {
        Ok(json!({"action": "accept", "content": {"ok": true}}))
    });
    let c2 = client.clone();
    let call = tokio::spawn(async move {
        c2.call_tool("ask", Some(json!({"q": 1})), &RequestOptions::default())
            .await
    });
    let r = next_request(&mut server).await;
    let p = r.params.unwrap();
    assert_eq!(
        p["_meta"]["io.modelcontextprotocol/protocolVersion"],
        "2026-07-28"
    );
    server.send(result(
        &r.id,
        json!({"resultType": "input_required", "inputRequests": {"e": {"method": "elicitation/create"}}, "requestState": "s1"}),
    ));
    let r = next_request(&mut server).await;
    let p = r.params.unwrap();
    assert_eq!(p["requestState"], "s1");
    assert_eq!(p["inputResponses"]["e"]["action"], "accept");
    assert_eq!(p["arguments"]["q"], 1);
    server.send(result(
        &r.id,
        json!({"content": [{"type": "text", "text": "fine"}]}),
    ));
    assert_eq!(call.await.unwrap().unwrap().content.len(), 1);
    client.close().await;
}

async fn exercise_mock(client: &McpClient) {
    let o = RequestOptions::default();
    let tools = client.list_tools(&o).await.unwrap();
    assert_eq!(tools.len(), 5, "both pages");
    let r = client
        .call_tool("echo", Some(json!({"text": "hi"})), &o)
        .await
        .unwrap();
    assert_eq!(serde_json::to_value(&r.content).unwrap()[0]["text"], "hi");
    let r = client
        .call_tool("add", Some(json!({"a": 2, "b": 3})), &o)
        .await
        .unwrap();
    assert_eq!(r.structured_content.unwrap()["sum"], 5);
    assert!(client.call_tool("fail", None, &o).await.unwrap().is_error());
    let err = client.call_tool("nope", None, &o).await.unwrap_err();
    assert_eq!(err.code(), Some(-32602));
    let seen = Arc::new(Mutex::new(0));
    let s2 = seen.clone();
    let po = RequestOptions {
        on_progress: Some(Arc::new(move |_: &ProgressNotification| {
            *s2.lock().unwrap() += 1
        })),
        ..Default::default()
    };
    client.call_tool("progress", None, &po).await.unwrap();
    assert_eq!(*seen.lock().unwrap(), 2);
    let res = client.list_resources(&o).await.unwrap();
    assert_eq!(res[0].uri, "mem://hello");
    let read = client.read_resource("mem://hello", &o).await.unwrap();
    assert_eq!(
        serde_json::to_value(&read).unwrap()["contents"][0]["text"],
        "hello resource"
    );
}

#[cfg(windows)]
#[tokio::test]
async fn windows_stdio_node_handshake_and_eof() {
    if !std::process::Command::new("node")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
    {
        eprintln!("跳过：未安装 Node");
        return;
    }
    let script = r#"
        const lines = require('node:readline').createInterface({input:process.stdin});
        lines.on('line', line => {
            const req = JSON.parse(line);
            if (req.method === 'initialize') {
                const result = {protocolVersion:req.params.protocolVersion, capabilities:{}, serverInfo:{name:'pipe',version:'1'}};
                console.log(JSON.stringify({jsonrpc:'2.0', id:req.id, result}));
            }
        });
        lines.on('close', () => console.error('stdin closed'));
    "#;
    let transport = Arc::new(StdioTransport::new(StdioTransportOptions {
        command: "node".into(),
        args: vec!["-e".into(), script.into()],
        ..Default::default()
    }));
    let client = McpClient::new(McpClientOptions::new("test", "1"));
    let init = client.connect(transport.clone()).await.unwrap();
    assert_eq!(init.server_info.name, "pipe");
    tokio::time::timeout(Duration::from_secs(3), client.close())
        .await
        .unwrap();
    // stderr 的读取任务可能稍晚于进程退出信号完成。
    tokio::time::timeout(Duration::from_secs(1), async {
        while !transport
            .stderr_tail()
            .unwrap_or_default()
            .contains("stdin closed")
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("服务未确认 stdin 关闭");
}

#[tokio::test]
async fn stdio_transport_talks_to_a_real_process() {
    if !have_python() {
        eprintln!("skipped: python3 not found");
        return;
    }
    let mut o = McpClientOptions::new("test", "1");
    o.roots = Some(vec![Root {
        uri: "file:///proj".into(),
        name: None,
    }]);
    let client = McpClient::new(o);
    let transport = Arc::new(StdioTransport::new(StdioTransportOptions {
        command: "python3".into(),
        args: vec![fixture().to_string_lossy().into_owned()],
        ..Default::default()
    }));
    let init = client.connect(transport.clone()).await.unwrap();
    assert_eq!(init.server_info.name, "mock");
    exercise_mock(&client).await;
    // The server asks the client (roots/list) in the middle of a tool call.
    let r = client
        .call_tool("roots", None, &RequestOptions::default())
        .await
        .unwrap();
    assert_eq!(
        serde_json::to_value(&r.content).unwrap()[0]["text"],
        "file:///proj"
    );
    assert!(client.stderr_tail().unwrap().contains("mock server ready"));
    let started = std::time::Instant::now();
    client.close().await;
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "closing stdin ends the server quickly"
    );
    assert!(transport
        .send(
            JsonRpcMessage::notification("x", None),
            SendOptions::default()
        )
        .await
        .is_err());

    // A command that does not exist fails to connect.
    let bad = McpClient::new(McpClientOptions::new("t", "1"));
    let t = Arc::new(StdioTransport::new(StdioTransportOptions {
        command: "pi-no-such-mcp-server".into(),
        ..Default::default()
    }));
    assert!(matches!(bad.connect(t).await.unwrap_err(), McpError::Io(_)));
}

#[tokio::test]
async fn streamable_http_transport_with_sessions_sse_and_auth() {
    if !have_python() {
        eprintln!("skipped: python3 not found");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let port_file = dir.path().join("port");
    let mut child = tokio::process::Command::new("python3")
        .arg(fixture())
        .arg("--http")
        .arg(&port_file)
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let mut port = String::new();
    for _ in 0..100 {
        if let Ok(p) = std::fs::read_to_string(&port_file) {
            if !p.is_empty() {
                port = p;
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let url = format!("http://127.0.0.1:{port}/mcp");

    // Without the token: authorization is required.
    let client = McpClient::new(McpClientOptions::new("test", "1"));
    let err = client
        .connect(Arc::new(StreamableHttpTransport::new(
            StreamableHttpOptions::new(&url),
        )))
        .await
        .unwrap_err();
    assert!(matches!(err, McpError::AuthRequired { .. }), "{err:?}");

    let mut o = StreamableHttpOptions::new(&url);
    o.headers
        .push(("Authorization".into(), "Bearer secret".into()));
    let transport = Arc::new(StreamableHttpTransport::new(o));
    let client = McpClient::new(McpClientOptions::new("test", "1"));
    client.connect(transport.clone()).await.unwrap();
    assert_eq!(transport.session_id().as_deref(), Some("session-1"));
    exercise_mock(&client).await; // `progress` answers with an SSE stream
    client.close().await;
    child.kill().await.ok();
}
