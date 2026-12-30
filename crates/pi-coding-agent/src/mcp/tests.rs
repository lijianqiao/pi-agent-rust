//! MCP end to end on the faux provider, against the Python mock server of pi-mcp's tests.

use super::*;
use crate::extensions::tests::{session_with, tool_call, tool_results};
use crate::extensions::ExtensionRunner;
use pi_ai::providers::faux::FauxResponse;

#[test]
fn root_uri_round_trip() {
    let check = |path: &Path| {
        let uri = root_uri(path).ok().unwrap();
        let url = reqwest::Url::parse(&uri).unwrap();
        assert!(url.fragment().is_none() && url.query().is_none(), "{uri}");
        assert_eq!(url.to_file_path().unwrap(), path);
    };
    check(&std::env::temp_dir().join("中文 #100%"));
    #[cfg(windows)]
    check(Path::new(r"\\server\share\含 空格#%"));
    #[cfg(unix)]
    check(Path::new("/tmp/中文 ?#%"));
}

fn mock_server() -> Option<String> {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../pi-mcp/tests/fixtures/mock_server.py");
    let python = std::process::Command::new("python3")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());
    (python && path.exists()).then(|| path.display().to_string())
}

/// An MCP extension with one stdio server named `mock` and the given extra config fields.
fn extension(script: &str, extra: Value) -> Arc<McpExtension> {
    let mut server = json!({ "command": "python3", "args": [script] });
    if let (Some(s), Some(e)) = (server.as_object_mut(), extra.as_object()) {
        s.extend(e.clone());
    }
    let text = json!({ "mcpServers": { "mock": server } }).to_string();
    let config = McpConfig::parse_str(&text, "test mcp.json");
    assert!(config.errors.is_empty(), "{:?}", config.errors);
    McpExtension::from_config(config, &std::env::temp_dir(), Duration::from_secs(10)).unwrap()
}

#[test]
fn bm25_prefers_the_named_tool() {
    let def = |name: &str, description: &str| ToolDef {
        name: name.into(),
        description: description.into(),
        parameters: json!({"type": "object"}),
        ..Default::default()
    };
    let tools = vec![
        def("mcp__gh__create_issue", "Create a GitHub issue"),
        def("mcp__gh__list_pulls", "List pull requests"),
        def("mcp__fs__readFile", "Read a file from disk"),
    ];
    let hits = bm25_search(&tools, "read file", 8);
    assert_eq!(hits[0].name, "mcp__fs__readFile");
    assert_eq!(hits.len(), 1);
    assert_eq!(
        bm25_search(&tools, "pull requests", 1)[0].name,
        "mcp__gh__list_pulls"
    );
    assert!(bm25_search(&tools, "weather", 8).is_empty());
    assert_eq!(tokens("mcp__fs__readFile"), ["mcp", "fs", "read", "file"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn direct_tools_resources_and_status() {
    let Some(script) = mock_server() else { return };
    let mcp = extension(&script, json!({ "exposure": "direct" }));
    let runner = ExtensionRunner::new(vec![mcp.clone() as Arc<dyn Extension>]);
    let (s, faux, _dir) = session_with(
        runner,
        vec![
            tool_call("1", "mcp__mock__echo", json!({"text": "hi from mcp"})),
            tool_call("2", "mcp__mock__add", json!({"a": 2, "b": 3})),
            tool_call("3", "mcp__mock__fail", json!({})),
            tool_call(
                "4",
                "read_mcp_resource",
                json!({"server": "mock", "uri": "mem://hello"}),
            ),
            tool_call("5", "list_mcp_resources", json!({})),
            FauxResponse::text("done"),
        ],
    );
    s.start_extensions("startup").await;
    // The first prompt waits for servers with direct tools, so their tools are declared.
    s.prompt("use the tools", vec![]).await.unwrap();
    let active = s.tool_names_active();
    for t in [
        "mcp__mock__echo",
        "mcp__mock__add",
        "mcp__mock__fail",
        "read_mcp_resource",
    ] {
        assert!(active.contains(&t.to_string()), "{t} not in {active:?}");
    }
    // Nothing is deferred, so there is nothing to search.
    assert!(!active.contains(&TOOL_SEARCH_TOOL.to_string()));

    let results = tool_results(&s);
    assert_eq!(
        results[0],
        ("mcp__mock__echo".into(), "hi from mcp".into(), false)
    );
    assert_eq!(results[1], ("mcp__mock__add".into(), "5".into(), false));
    assert_eq!(
        results[2],
        ("mcp__mock__fail".into(), "it failed".into(), true)
    );
    assert_eq!(
        results[3],
        ("read_mcp_resource".into(), "hello resource".into(), false)
    );
    assert!(
        results[4].1.contains("\"uri\": \"mem://hello\""),
        "{}",
        results[4].1
    );
    assert!(results[4].1.contains("\"server\": \"mock\""));
    assert_eq!(faux.requests.lock().unwrap().len(), 6);

    let status = mcp.status().await;
    assert!(status.starts_with("mock: connected, "), "{status}");
    assert!(status.contains("mcp__mock__echo [direct]"));
    s.extensions.shutdown().await;
    assert!(mcp.server("mock").unwrap().client().is_none());
}

#[tokio::test(flavor = "multi_thread")]
async fn deferred_tools_load_through_tool_search() {
    let Some(script) = mock_server() else { return };
    let mcp = extension(
        &script,
        json!({ "exposure":"deferred", "toolExposure": { "add": "hidden" } }),
    );
    let runner = ExtensionRunner::new(vec![mcp.clone() as Arc<dyn Extension>]);
    let (s, _faux, _dir) = session_with(
        runner,
        vec![
            tool_call("1", "tool_search", json!({"query": "echo text"})),
            tool_call("2", "mcp__mock__echo", json!({"text": "loaded"})),
            FauxResponse::text("done"),
        ],
    );
    s.start_extensions("startup").await;
    // Wait for the connection (the first prompt does not wait for deferred servers).
    mcp.wait_for_all().await;
    let active = s.tool_names_active();
    assert!(active.contains(&TOOL_SEARCH_TOOL.to_string()), "{active:?}");
    assert!(!active.contains(&"mcp__mock__echo".to_string()));
    // Hidden tools are not registered at all.
    assert!(!s
        .extensions
        .tool_defs()
        .iter()
        .any(|d| d.name == "mcp__mock__add"));

    s.prompt("echo something", vec![]).await.unwrap();
    let results = tool_results(&s);
    assert_eq!(results[0].0, TOOL_SEARCH_TOOL);
    assert!(
        results[0].1.starts_with("Loaded 1 tool."),
        "{}",
        results[0].1
    );
    assert!(results[0].1.contains("- mcp__mock__echo: Echo text back"));
    assert_eq!(
        results[1],
        ("mcp__mock__echo".into(), "loaded".into(), false)
    );
    assert!(s
        .tool_names_active()
        .contains(&"mcp__mock__echo".to_string()));
    s.extensions.shutdown().await;
}

/// 首次列工具前已建立会话；不论失败、主动关闭还是连接任务被丢弃，均应收到 DELETE。
async fn check_unregistered_session_cleanup(abort: Option<bool>) {
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/mcp", listener.local_addr().unwrap());
    let text = json!({"mcpServers":{"mock":{"url":url}}}).to_string();
    let ext = McpExtension::from_config(
        McpConfig::parse_str(&text, "test"),
        &std::env::temp_dir(),
        Duration::from_secs(2),
    )
    .unwrap();
    let server = ext.servers[0].clone();
    let task = tokio::spawn({
        let (ext, server) = (ext.clone(), server.clone());
        async move { ext.connect(server).await }
    });
    let mut listed = false;
    tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            let mut sock = BufReader::new(listener.accept().await.unwrap().0);
            let mut headers = String::new();
            while !headers.ends_with("\r\n\r\n") {
                assert_ne!(sock.read_line(&mut headers).await.unwrap(), 0);
            }
            let delete = headers.starts_with("DELETE ");
            let (status, body) = if delete {
                assert!(listed && headers.to_lowercase().contains("mcp-session-id: test-session"));
                (204,String::new())
            } else if headers.starts_with("GET ") {
                (405,String::new())
            } else {
                let len = headers.to_lowercase().lines().find_map(|l|l.strip_prefix("content-length: ").and_then(|n|n.parse().ok())).unwrap();
                let mut data=vec![0;len];
                sock.read_exact(&mut data).await.unwrap();
                let req:Value=serde_json::from_slice(&data).unwrap();
                let id = &req["id"];
                match req["method"].as_str().unwrap() {
                    "initialize" => (200, json!({"jsonrpc":"2.0","id":id,"result":{"protocolVersion":"2025-06-18","capabilities":{"tools":{}},"serverInfo":{"name":"mock","version":"1"}}}).to_string()),
                    "notifications/initialized" => (202,String::new()),
                    "tools/list" => {
                        listed=true;
                        if let Some(kill) = abort {
                            if kill { task.abort(); } else { ext.shutdown.cancel(); }
                            continue;
                        }
                        (200, json!({"jsonrpc":"2.0","id":id,"error":{"code":-32603,"message":"test"}}).to_string())
                    }
                    _ => unreachable!(),
                }
            };
            sock.write_all(format!("HTTP/1.1 {status} Test\r\nMcp-Session-Id: test-session\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).as_bytes()).await.unwrap();
            if delete { break; }
        }
    }).await.expect("未登记的 MCP 会话必须主动关闭");
    assert_eq!(task.await.is_err(), abort == Some(true));
    assert!(server.client().is_none());
}

#[tokio::test]
async fn batch_33_first_list_error_closes_session() {
    check_unregistered_session_cleanup(None).await;
}

#[tokio::test]
async fn batch_33_cancelled_or_dropped_discovery_closes_session() {
    check_unregistered_session_cleanup(Some(false)).await;
    check_unregistered_session_cleanup(Some(true)).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn broken_servers_are_reported() {
    let text = json!({ "mcpServers": {
        "gone": { "command": "/definitely/not/a/program" },
        "off": { "command": "x", "enabled": false }
    }})
    .to_string();
    let mcp = McpExtension::from_config(
        McpConfig::parse_str(&text, "t"),
        &std::env::temp_dir(),
        Duration::from_secs(5),
    )
    .unwrap();
    let me = mcp.clone();
    let gone = mcp.server("gone").unwrap().clone();
    me.connect(gone).await;
    let problems = mcp.problems();
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert!(problems[0].starts_with("MCP server \"gone\" failed"));
    let status = mcp.status().await;
    assert!(status.contains("off: disabled"), "{status}");
    assert!(
        McpExtension::from_config(McpConfig::default(), Path::new("/"), Duration::ZERO).is_none()
    );
}
