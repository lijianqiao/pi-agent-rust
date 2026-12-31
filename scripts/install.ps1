# PowerShell 5.1+ installer for pi-rs (pure ASCII, no BOM for `irm | iex`).
# Default flow uses HTTPS + SHA256SUMS.txt with no GitHub CLI (gh) dependency.
# Set PI_RS_VERIFY_PROVENANCE=1 to additionally require `gh attestation verify`.
$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
$Repo = 'lijianqiao/pi-agent-rust'
$Target = 'x86_64-pc-windows-msvc'
$Headers = @{ 'User-Agent' = 'pi-rs-installer' }
$VerifyProvenance = ($env:PI_RS_VERIFY_PROVENANCE -eq '1')
$InstallDir = if ($env:PI_RS_INSTALL_DIR) { $env:PI_RS_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA 'Programs\pi-rs' }
if ($InstallDir -notmatch '^[A-Za-z]:[\\/]' -or $InstallDir -match '[;\x00-\x1f]') { throw 'Invalid absolute installation directory' }
$InstallDir = [IO.Path]::GetFullPath($InstallDir)
$arch = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
if ($arch -ne 'AMD64') { throw 'Prebuilt Windows binaries require AMD64.' }

function Invoke-Gh {
    param([string]$GhExe, [string[]]$GhArgs)
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $out = (& $GhExe @GhArgs 2>&1 | Out-String)
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    return @{ Code = $code; Output = $out }
}

function Throw-GhError {
    param([string]$DefaultMsg, [string]$Output)
    if ($Output -match 'not logged|auth login|GH_TOKEN|HTTP 401|HTTP 403|HTTP 429|rate limit|authentication') {
        throw 'GitHub CLI authentication or rate-limit error. Check "gh auth status" (or retry later); nothing installed.'
    }
    if ($Output -match 'dial tcp|i/o timeout|timed out|could not connect|network|TLS|EOF|no such host|connection refused') {
        throw 'Network error contacting GitHub; nothing installed.'
    }
    throw $DefaultMsg
}

function Test-TransientFileLock {
    param($Exception)
    $cur = $Exception
    while ($cur) {
        if ($cur -is [UnauthorizedAccessException]) { return $true }
        if ($cur -is [IO.IOException]) {
            $code = $cur.HResult -band 0xFFFF
            if ($code -eq 5 -or $code -eq 32 -or $code -eq 33 -or $code -eq 1175 -or $code -eq 1176 -or $code -eq 1177) {
                return $true
            }
        }
        $cur = $cur.InnerException
    }
    return $false
}

function Invoke-FileOpWithRetry {
    param([scriptblock]$Action, [string]$BusyMessage)
    $delays = @(50, 100, 150, 200, 250, 300, 400, 500, 500, 500)
    for ($attempt = 0; ; $attempt++) {
        try {
            & $Action
            return
        } catch {
            if (!(Test-TransientFileLock $_.Exception)) { throw }
            if ($attempt -ge $delays.Length) { throw $BusyMessage }
            [Threading.Thread]::Sleep($delays[$attempt])
        }
    }
}

$gh = $null
if ($VerifyProvenance) {
    $ghCmd = Get-Command gh.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (!$ghCmd) {
        throw 'PI_RS_VERIFY_PROVENANCE=1 requires GitHub CLI (gh). Note: Git and GitHub CLI are different tools. Install GitHub CLI (for example: winget install --id GitHub.cli -e), reopen your terminal, and retry.'
    }
    $gh = $ghCmd.Source
}

$oldHost = $env:GH_HOST
$oldPrompt = $env:GH_PROMPT_DISABLED
$TmpDir = $null
$Stage = $null
try {
    if ($VerifyProvenance) {
        $env:GH_HOST = 'github.com'
        $env:GH_PROMPT_DISABLED = '1'
        $helpRes = Invoke-Gh $gh @('attestation', 'verify', '--help')
        if ($helpRes.Code -ne 0 -or $helpRes.Output -notmatch '--signer-workflow' -or $helpRes.Output -notmatch '--source-ref') {
            throw 'Installed GitHub CLI (gh) is too old and does not support required attestation verify flags (--signer-workflow, --source-ref). Upgrade GitHub CLI (for example: winget upgrade --id GitHub.cli) and retry.'
        }
    }

    $Tag = $env:PI_RS_VERSION
    if (!$Tag) {
        try {
            $rel = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo/releases/latest" -Headers $Headers
            if ($rel -and $rel.tag_name) { $Tag = ([string]$rel.tag_name).Trim() }
        } catch {
            $Tag = $null
        }
        if (!$Tag) {
            try {
                $resp = Invoke-WebRequest -Uri "https://github.com/$Repo/releases/latest" -Method Head -Headers $Headers -UseBasicParsing
                $finalUrl = $null
                if ($resp -and $resp.BaseResponse) {
                    if ($resp.BaseResponse.PSObject.Properties['ResponseUri'] -and $resp.BaseResponse.ResponseUri) {
                        $finalUrl = [string]$resp.BaseResponse.ResponseUri.AbsoluteUri
                    } elseif ($resp.BaseResponse.PSObject.Properties['RequestMessage'] -and $resp.BaseResponse.RequestMessage -and $resp.BaseResponse.RequestMessage.RequestUri) {
                        $finalUrl = [string]$resp.BaseResponse.RequestMessage.RequestUri.AbsoluteUri
                    }
                }
                if (!$finalUrl -and $resp -and $resp.Headers -and $resp.Headers['Location']) {
                    $finalUrl = [string]$resp.Headers['Location']
                }
                if ($finalUrl -and $finalUrl -match '/releases/tag/([^/?#]+)') {
                    $Tag = $Matches[1]
                }
            } catch {
                $Tag = $null
            }
        }
        if (!$Tag) { throw 'Cannot resolve latest release tag from GitHub.' }
    } else {
        $Tag = $Tag.Trim()
    }
    if ($Tag -cnotmatch '^v') { $Tag = "v$Tag" }
    if ($Tag -cnotmatch '^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(-[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*)?(\+[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*)?\z') { throw 'Invalid release tag.' }

    $TmpDir = Join-Path ([IO.Path]::GetTempPath()) ('pi-rs-install-' + [Guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $TmpDir | Out-Null

    $Archive = "pi-rs-$Tag-$Target.zip"
    $BaseUrl = "https://github.com/$Repo/releases/download/$Tag"
    $Sums = Join-Path $TmpDir 'SHA256SUMS.txt'
    Write-Host "Downloading pi-rs $Tag ($Target)..."
    try {
        Invoke-WebRequest -Uri "$BaseUrl/SHA256SUMS.txt" -OutFile $Sums -Headers $Headers -UseBasicParsing
    } catch {
        throw "Missing release manifest for $Tag."
    }

    if ($VerifyProvenance) {
        $attRes = Invoke-Gh $gh @('attestation', 'verify', $Sums, '--repo', $Repo, '--signer-workflow', "$Repo/.github/workflows/release.yml", '--source-ref', "refs/tags/$Tag")
        if ($attRes.Code -ne 0) { Throw-GhError 'Release provenance verification failed; nothing installed.' $attRes.Output }
    }

    $Expected = $null
    foreach ($line in Get-Content -LiteralPath $Sums) {
        if ($line -cmatch '^([0-9a-fA-F]{64})\s+\*?(\S+)$' -and $Matches[2] -ceq $Archive) {
            if ($Expected) { throw 'Duplicate checksum entry.' }
            $Expected = $Matches[1].ToLowerInvariant()
        }
    }
    if (!$Expected) { throw 'No valid checksum for the requested target.' }

    $Zip = Join-Path $TmpDir $Archive
    try {
        Invoke-WebRequest -Uri "$BaseUrl/$Archive" -OutFile $Zip -Headers $Headers -UseBasicParsing
    } catch {
        throw "Archive download failed for $Archive."
    }

    $Actual = (Get-FileHash -LiteralPath $Zip -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($Actual -cne $Expected) { throw 'Archive checksum mismatch.' }

    Expand-Archive -LiteralPath $Zip -DestinationPath (Join-Path $TmpDir 'extract')
    $Source = Join-Path $TmpDir "extract\pi-rs-$Tag-$Target\pi-rs.exe"
    $Version = (& $Source --version).Trim()
    if ($LASTEXITCODE -ne 0 -or $Version -cne $Tag.Substring(1)) { throw 'Candidate version or platform mismatch.' }

    [IO.Directory]::CreateDirectory($InstallDir) | Out-Null
    $Dest = Join-Path $InstallDir 'pi-rs.exe'
    $HasDest = Test-Path -LiteralPath $Dest
    if ($HasDest) {
        $Item = Get-Item -LiteralPath $Dest -Force
        if ($Item.PSIsContainer -or ($Item.Attributes -band [IO.FileAttributes]::ReparsePoint)) { throw 'Refusing to replace a link or directory.' }
        $Old = (& $Dest --version).Trim()
        if ($LASTEXITCODE -ne 0) { throw 'Cannot verify installed version.' }
        $OldCore = [version]($Old -split '[-+]')[0]
        $NewCore = [version]($Version -split '[-+]')[0]
        if ($OldCore -gt $NewCore -or ($OldCore -eq $NewCore -and ($Version -split '\+')[0].Contains('-') -and ($Old -split '\+')[0] -cne ($Version -split '\+')[0])) {
            Write-Warning "Possible downgrade: $Old -> $Version"
            if ($env:PI_RS_ALLOW_DOWNGRADE -ne '1') { throw 'Set PI_RS_ALLOW_DOWNGRADE=1 to confirm.' }
        }
    }

    $Stage = Join-Path $InstallDir ('.pi-rs-' + [Guid]::NewGuid().ToString('N') + '.exe')
    $BusyMsg = "Failed to install $Dest because the file is currently in use (for example by a running pi-rs process or antivirus scanner). Close running pi-rs instances and retry."
    Invoke-FileOpWithRetry -BusyMessage $BusyMsg -Action { [IO.File]::Copy($Source, $Stage, $true) }
    if ($HasDest) {
        Invoke-FileOpWithRetry -BusyMessage $BusyMsg -Action { [IO.File]::Replace($Stage, $Dest, [System.Management.Automation.Language.NullString]::Value) }
    } else {
        Invoke-FileOpWithRetry -BusyMessage $BusyMsg -Action { [IO.File]::Move($Stage, $Dest) }
    }
    $Stage = $null
    Write-Host "Installed $Version at $Dest"

    if ($env:PI_RS_NO_PATH -ne '1') {
        try {
            $userPath = [string][Environment]::GetEnvironmentVariable('Path', 'User')
            $dirs = @($userPath -split ';' | Where-Object { $_ -and $_.TrimEnd('\') -ne $InstallDir.TrimEnd('\') })
            [Environment]::SetEnvironmentVariable('Path', (@($InstallDir) + $dirs -join ';'), 'User')
            $sessionDirs = @([string]$env:PATH -split ';' | Where-Object { $_ -and $_.TrimEnd('\') -ne $InstallDir.TrimEnd('\') })
            $env:PATH = (@($InstallDir) + $sessionDirs) -join ';'
        } catch {
            $quoted = $InstallDir.Replace("'", "''")
            # Keep the download ASCII-only for Windows PowerShell 5.1.
            $notice = [regex]::Unescape('\u7a0b\u5e8f\u5df2\u5b89\u88c5\u81f3 {0}\uff0c\u4ec5 PATH \u66f4\u65b0\u5931\u8d25\u3002\u8bf7\u5728 PowerShell \u4e2d\u624b\u52a8\u6267\u884c\uff1a')
            Write-Warning ($notice -f $Dest)
            Write-Warning "[Environment]::SetEnvironmentVariable('Path', '$quoted;' + [Environment]::GetEnvironmentVariable('Path', 'User'), 'User')"
        }
    }
    $Resolved = Get-Command pi-rs -ErrorAction SilentlyContinue | Select-Object -First 1
    if (!$Resolved -or $Resolved.Source -ne $Dest) { Write-Warning "Current shell resolves pi-rs to '$($Resolved.Source)'. Check Get-Command pi-rs in a new terminal." }
} finally {
    $env:GH_HOST = $oldHost
    $env:GH_PROMPT_DISABLED = $oldPrompt
    if ($Stage) { Remove-Item -LiteralPath $Stage -Force -ErrorAction SilentlyContinue }
    if ($TmpDir) { Remove-Item -LiteralPath $TmpDir -Recurse -Force -ErrorAction SilentlyContinue }
}
