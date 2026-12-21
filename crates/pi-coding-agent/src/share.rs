//! Export to a temporary file, then let the authenticated GitHub CLI upload it.
use crate::session::AgentSession;
use std::path::PathBuf;
use tokio::process::Command;

pub fn export(session: &AgentSession, path: Option<&str>) -> Result<PathBuf, String> {
    let theme = session.settings.read().theme();
    crate::export_html::export_session_to_html(
        &session.session_manager.lock().unwrap(),
        Some(&session.agent.system_prompt()),
        None,
        path,
        theme.as_deref(),
    )
}

pub async fn share(session: &AgentSession) -> anyhow::Result<String> {
    let dir = tempfile::tempdir()?;
    let file = dir.path().join("session.html");
    export(session, file.to_str()).map_err(anyhow::Error::msg)?;
    upload(Command::new("gh"), &file).await
}

async fn upload(mut cmd: Command, file: &std::path::Path) -> anyhow::Result<String> {
    let output = cmd
        .args(["gist", "create", "--public=false"])
        .arg(file)
        .stdin(std::process::Stdio::null())
        .kill_on_drop(true)
        .output()
        .await?;
    if !output.status.success() {
        anyhow::bail!(
            "gh gist create: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    links(std::str::from_utf8(&output.stdout)?.trim())
}

fn links(url: &str) -> anyhow::Result<String> {
    let id = url
        .strip_prefix("https://gist.github.com/")
        .and_then(|path| path.rsplit('/').next())
        .filter(|id| !id.is_empty() && id.bytes().all(|b| b.is_ascii_hexdigit()))
        .ok_or_else(|| anyhow::anyhow!("Invalid gist URL returned by gh"))?;
    let viewer =
        std::env::var("PI_SHARE_VIEWER_URL").unwrap_or_else(|_| "https://pi.dev/session/".into());
    Ok(format!("{viewer}#{id}\nGist: {url}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn upload_requests_a_secret_gist_and_propagates_errors() {
        // Use a local child process in place of gh. It cannot access a real account.
        if !std::process::Command::new("python3")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            return;
        }
        let d = tempfile::tempdir().unwrap();
        let file = d.path().join("session.html");
        std::fs::write(&file, "fixture").unwrap();
        let mut cmd = Command::new("python3");
        cmd.args([
            "-c",
            r#"import sys,pathlib
assert sys.argv[1:4] == ['gist','create','--public=false']
assert pathlib.Path(sys.argv[4]).read_text() == 'fixture'
print('https://gist.github.com/dev/abc123')"#,
        ]);
        assert!(upload(cmd, &file).await.unwrap().contains("#abc123"));
        let mut cmd = Command::new("python3");
        cmd.args(["-c", "import sys; sys.exit('not signed in')"]);
        assert!(upload(cmd, &file)
            .await
            .unwrap_err()
            .to_string()
            .contains("not signed in"));
    }

    #[test]
    fn viewer_uses_only_the_gist_id() {
        assert!(links("https://gist.github.com/user/123abc")
            .unwrap()
            .contains("#123abc\n"));
        assert!(links("https://github.com/123abc").is_err());
        assert!(links("https://gist.github.com/user/").is_err());
    }
}
