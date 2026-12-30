# PowerShell 5.1+. Verify this script's provenance before execution (see README).
$ErrorActionPreference = 'Stop'
$Repo = 'lijianqiao/pi-agent-rust'
$Target = 'x86_64-pc-windows-msvc'
$InstallDir = if ($env:PI_RS_INSTALL_DIR) { $env:PI_RS_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA 'Programs\pi-rs' }
if ($InstallDir -notmatch '^[A-Za-z]:[\\/]' -or $InstallDir -match '[;\x00-\x1f]') { throw 'Invalid absolute installation directory' }
$InstallDir = [IO.Path]::GetFullPath($InstallDir)
$arch = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
if ($arch -ne 'AMD64') { throw 'Prebuilt Windows binaries require AMD64.' }
$gh = (Get-Command gh.exe -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
$oldHost = $env:GH_HOST
$oldPrompt = $env:GH_PROMPT_DISABLED
$TmpDir = Join-Path ([IO.Path]::GetTempPath()) ('pi-rs-install-' + [Guid]::NewGuid().ToString('N'))
$Stage = $null
New-Item -ItemType Directory -Path $TmpDir | Out-Null
try {
    $env:GH_HOST = 'github.com'
    $env:GH_PROMPT_DISABLED = '1'
    $Tag = $env:PI_RS_VERSION
    if (!$Tag) {
        $Tag = & $gh release view --repo $Repo --json tagName --jq .tagName
        if ($LASTEXITCODE -ne 0) { throw 'Cannot resolve release tag.' }
    }
    if ($Tag -cnotmatch '^v') { $Tag = "v$Tag" }
    if ($Tag -cnotmatch '^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(-[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*)?(\+[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*)?\z') { throw 'Invalid release tag.' }
    $Archive = "pi-rs-$Tag-$Target.zip"
    $Sums = Join-Path $TmpDir 'SHA256SUMS.txt'
    & $gh release download $Tag --repo $Repo --pattern SHA256SUMS.txt --dir $TmpDir
    if ($LASTEXITCODE -ne 0) { throw 'Missing release manifest.' }
    & $gh attestation verify $Sums --repo $Repo --signer-workflow "$Repo/.github/workflows/release.yml" --source-ref "refs/tags/$Tag"
    if ($LASTEXITCODE -ne 0) { throw 'Release provenance verification failed; nothing installed.' }
    $Expected = $null
    foreach ($line in Get-Content -LiteralPath $Sums) {
        if ($line -cmatch '^([0-9a-fA-F]{64})\s+\*?(\S+)$' -and $Matches[2] -ceq $Archive) {
            if ($Expected) { throw 'Duplicate checksum entry.' }
            $Expected = $Matches[1]
        }
    }
    if (!$Expected) { throw 'No valid checksum for the requested target.' }
    & $gh release download $Tag --repo $Repo --pattern $Archive --dir $TmpDir
    if ($LASTEXITCODE -ne 0) { throw 'Archive download failed.' }
    $Zip = Join-Path $TmpDir $Archive
    if ((Get-FileHash -LiteralPath $Zip -Algorithm SHA256).Hash -ne $Expected) { throw 'Archive checksum mismatch.' }
    Expand-Archive -LiteralPath $Zip -DestinationPath (Join-Path $TmpDir 'extract')
    $Source = Join-Path $TmpDir "extract\pi-rs-$Tag-$Target\pi-rs.exe"
    [IO.Directory]::CreateDirectory($InstallDir) | Out-Null
    $Dest = Join-Path $InstallDir 'pi-rs.exe'
    $Stage = Join-Path $InstallDir ('.pi-rs-' + [Guid]::NewGuid().ToString('N') + '.exe')
    [IO.File]::Copy($Source, $Stage, $false)
    $Version = & $Stage --version
    if ($LASTEXITCODE -ne 0 -or $Version -cne $Tag.Substring(1)) { throw 'Candidate version or platform mismatch.' }
    if (Test-Path -LiteralPath $Dest) {
        $Item = Get-Item -LiteralPath $Dest -Force
        if ($Item.PSIsContainer -or ($Item.Attributes -band [IO.FileAttributes]::ReparsePoint)) { throw 'Refusing to replace a link or directory.' }
        $Old = & $Dest --version
        if ($LASTEXITCODE -ne 0) { throw 'Cannot verify installed version.' }
        $OldCore = [version]($Old -split '[-+]')[0]
        $NewCore = [version]($Version -split '[-+]')[0]
        if ($OldCore -gt $NewCore -or ($OldCore -eq $NewCore -and ($Version -split '\+')[0].Contains('-') -and ($Old -split '\+')[0] -cne ($Version -split '\+')[0])) {
            Write-Warning "Possible downgrade: $Old -> $Version"
            if ($env:PI_RS_ALLOW_DOWNGRADE -ne '1') { throw 'Set PI_RS_ALLOW_DOWNGRADE=1 to confirm.' }
        }
        [IO.File]::Replace($Stage, $Dest, [System.Management.Automation.Language.NullString]::Value)
    } else {
        [IO.File]::Move($Stage, $Dest)
    }
    $Stage = $null
    Write-Host "Installed $Version at $Dest"
    if ($env:PI_RS_NO_PATH -ne '1') {
        try {
            $userPath = [string][Environment]::GetEnvironmentVariable('Path', 'User')
            $dirs = @($userPath -split ';' | Where-Object { $_ -and $_.TrimEnd('\') -ne $InstallDir.TrimEnd('\') })
            [Environment]::SetEnvironmentVariable('Path', (@($InstallDir) + $dirs -join ';'), 'User')
        } catch {
            $quoted = $InstallDir.Replace("'", "''")
            # Keep the download ASCII-only for Windows PowerShell 5.1 (irm | iex).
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
    Remove-Item -LiteralPath $TmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
