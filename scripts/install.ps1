# pi-rs Windows 一键安装脚本
# 实现流程：
# 1. 强制开启 TLS 1.2 并校验当前系统为 x86_64（AMD64）。
# 2. 解析目标版本号（优先读取 PI_RS_VERSION，否则查询 GitHub 最新 Release）。
# 3. 下载对应平台压缩包与 SHA256SUMS.txt，校验 SHA-256 后解压到用户目录。
# 4. 安全幂等地将安装目录写入用户级 Path（同时更新当前会话 PATH），最后清理临时目录。

$ErrorActionPreference = 'Stop'

[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$Repo = 'lijianqiao/pi-agent-rust'
$Target = 'x86_64-pc-windows-msvc'
$InstallDir = if ($env:PI_RS_INSTALL_DIR) { $env:PI_RS_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA 'Programs\pi-rs' }

$arch = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
if ($arch -ne 'AMD64') {
    throw "Unsupported Windows architecture '$arch'. Prebuilt binaries currently support x86_64 (AMD64); build from source with Cargo instead."
}

$headers = @{ 'User-Agent' = 'pi-rs-installer' }
if ($env:PI_RS_VERSION) {
    $Tag = $env:PI_RS_VERSION.Trim()
    if ($Tag -notmatch '^v') { $Tag = "v$Tag" }
} else {
    $release = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo/releases/latest" -Headers $headers
    $Tag = [string]$release.tag_name
}

if ($Tag -notmatch '^v[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$') {
    throw "Invalid release tag: '$Tag'"
}

$ArchiveName = "pi-rs-$Tag-$Target.zip"
$BaseUrl = "https://github.com/$Repo/releases/download/$Tag"
$TmpDir = Join-Path ([IO.Path]::GetTempPath()) ("pi-rs-install-" + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null

try {
    $ArchivePath = Join-Path $TmpDir $ArchiveName
    $SumsPath = Join-Path $TmpDir 'SHA256SUMS.txt'

    Write-Host "Downloading pi-rs $Tag ($Target)..."
    Invoke-WebRequest -Uri "$BaseUrl/$ArchiveName" -OutFile $ArchivePath -Headers $headers -UseBasicParsing
    Invoke-WebRequest -Uri "$BaseUrl/SHA256SUMS.txt" -OutFile $SumsPath -Headers $headers -UseBasicParsing

    $expected = $null
    foreach ($line in Get-Content -LiteralPath $SumsPath) {
        if ($line -match '^\s*([0-9a-fA-F]{64})\s+\*?(.+?)\s*$') {
            if ($Matches[2] -eq $ArchiveName) {
                $expected = $Matches[1].ToLowerInvariant()
                break
            }
        }
    }
    if (-not $expected) {
        throw "Checksum entry for $ArchiveName not found in SHA256SUMS.txt"
    }

    $actual = (Get-FileHash -LiteralPath $ArchivePath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $expected) {
        throw "SHA-256 verification failed for $ArchiveName (expected $expected, got $actual)"
    }

    $ExtractDir = Join-Path $TmpDir 'extract'
    Expand-Archive -LiteralPath $ArchivePath -DestinationPath $ExtractDir -Force

    $BinSource = Join-Path $ExtractDir "pi-rs-$Tag-$Target\pi-rs.exe"
    if (-not (Test-Path -LiteralPath $BinSource)) {
        throw "Extracted archive does not contain pi-rs.exe"
    }

    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    $BinDest = Join-Path $InstallDir 'pi-rs.exe'
    Copy-Item -LiteralPath $BinSource -Destination $BinDest -Force

    # 幂等写入用户级 Path，避免使用会截断 1024 字符的 setx
    $normalizedDir = $InstallDir.TrimEnd('\')
    $userPath = [string][Environment]::GetEnvironmentVariable('Path', 'User')
    $entries = @($userPath -split ';' | Where-Object { $_ -ne '' })
    $exists = $entries | Where-Object { $_.TrimEnd('\').Equals($normalizedDir, [StringComparison]::OrdinalIgnoreCase) }
    if (-not $exists) {
        $newUserPath = (@($entries + $InstallDir)) -join ';'
        [Environment]::SetEnvironmentVariable('Path', $newUserPath, 'User')
        Write-Host "Added $InstallDir to your User PATH."
    }

    # 同步刷新当前终端会话 PATH，使当前窗口立即可用
    $sessionEntries = @([string]$env:PATH -split ';' | Where-Object { $_ -ne '' })
    $inSession = $sessionEntries | Where-Object { $_.TrimEnd('\').Equals($normalizedDir, [StringComparison]::OrdinalIgnoreCase) }
    if (-not $inSession) {
        $env:PATH = "$InstallDir;$env:PATH"
    }

    $installedVer = (& $BinDest --version).Trim()
    Write-Host "Installed pi-rs $installedVer to $BinDest"
    Write-Host "Run 'pi-rs --help' to get started (open a new terminal if another shell does not see it yet)."
} finally {
    Remove-Item -LiteralPath $TmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
