# pi-rs Windows installer (pure ASCII, no BOM for PowerShell 5.1 `irm | iex` compatibility).
# Flow:
# 1. Enable TLS 1.2 and verify x86_64 (AMD64) architecture.
# 2. Resolve target release tag (PI_RS_VERSION or GitHub latest release).
# 3. Download the zip archive and SHA256SUMS.txt, verify SHA-256, and extract pi-rs.exe.
# 4. Idempotently add the install directory to User PATH (avoiding setx 1024-char truncation)
#    and update the current session PATH, then clean up temporary files.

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

    # Idempotently update User PATH via .NET API (setx truncates PATH at 1024 chars).
    $normalizedDir = $InstallDir.TrimEnd('\')
    $userPath = [string][Environment]::GetEnvironmentVariable('Path', 'User')
    $entries = @($userPath -split ';' | Where-Object { $_ -ne '' })
    $exists = $entries | Where-Object { $_.TrimEnd('\').Equals($normalizedDir, [StringComparison]::OrdinalIgnoreCase) }
    if (-not $exists) {
        $newUserPath = (@($entries + $InstallDir)) -join ';'
        [Environment]::SetEnvironmentVariable('Path', $newUserPath, 'User')
        Write-Host "Added $InstallDir to your User PATH."
    }

    # Update current terminal PATH so pi-rs is usable immediately in this window.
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
