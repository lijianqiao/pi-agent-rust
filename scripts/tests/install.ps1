# Offline installer fixture. Run in a separate PowerShell process.
$ErrorActionPreference = 'Stop'
$dir = Join-Path ([IO.Path]::GetTempPath()) ([Guid]::NewGuid().ToString('N'))
$env:PI_RS_NO_PATH = '1'
$env:PI_RS_INSTALL_DIR = Join-Path $dir 'install dir'
$env:FIXTURE = $dir
$installer = Join-Path $PSScriptRoot '..\install.ps1'
if ([IO.File]::ReadAllBytes($installer).Where({ $_ -gt 127 }, 'First').Count) { throw 'Windows PowerShell 5.1 download requires ASCII without BOM' }
New-Item -ItemType Directory -Path $dir | Out-Null
$origPath = $env:PATH
$origVerify = $env:PI_RS_VERIFY_PROVENANCE
$origVersion = $env:PI_RS_VERSION
$origDowngrade = $env:PI_RS_ALLOW_DOWNGRADE

# Intercept production GitHub HTTPS URLs locally without any test hooks in install.ps1.
function Invoke-RestMethod {
    param($Uri, $Headers)
    if ($Uri -cne 'https://api.github.com/repos/lijianqiao/pi-agent-rust/releases/latest') {
        throw "Unexpected API URI: $Uri"
    }
    if ($env:MOCK_API_RATE_LIMIT -eq 'yes') {
        throw 'HTTP 403 rate limit exceeded'
    }
    return [pscustomobject]@{ tag_name = 'v0.3.1' }
}

function Invoke-WebRequest {
    param($Uri, $OutFile, $Method, $Headers, [switch]$UseBasicParsing)
    if ($Method -eq 'Head') {
        if ($Uri -cne 'https://github.com/lijianqiao/pi-agent-rust/releases/latest') {
            throw "Unexpected HEAD URI: $Uri"
        }
        return [pscustomobject]@{
            BaseResponse = [pscustomobject]@{
                ResponseUri = [uri]'https://github.com/lijianqiao/pi-agent-rust/releases/tag/v0.3.1'
            }
        }
    }
    $prefix = 'https://github.com/lijianqiao/pi-agent-rust/releases/download/v0.3.1/'
    if (!$Uri.StartsWith($prefix, [StringComparison]::Ordinal)) {
        throw "Unexpected download URI: $Uri"
    }
    if ($env:OLD_GH) {
        [IO.File]::WriteAllText((Join-Path $env:FIXTURE 'download-ran.marker'), 'bad')
        throw 'Download should not run when old gh fails pre-check'
    }
    $name = $Uri.Substring($prefix.Length)
    $src = Join-Path $env:FIXTURE $name
    if (!(Test-Path -LiteralPath $src)) { throw "Mock asset not found: $name" }
    Copy-Item -LiteralPath $src -Destination $OutFile -Force
}

try {
    $dest = Join-Path $env:PI_RS_INSTALL_DIR 'pi-rs.exe'
    $base = 'pi-rs-v0.3.1-x86_64-pc-windows-msvc'
    $root = Join-Path $dir $base
    New-Item -ItemType Directory -Path $root | Out-Null
    Add-Type -OutputAssembly (Join-Path $root 'pi-rs.exe') -OutputType ConsoleApplication -TypeDefinition 'public class Candidate { public static void Main() { System.Console.WriteLine("0.3.1"); } }'
    $zip = "$root.zip"
    Compress-Archive -Path $root -DestinationPath $zip
    $hash = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLowerInvariant()
    "$hash  $base.zip" | Set-Content -Encoding ASCII (Join-Path $dir 'SHA256SUMS.txt')

    # Build mock gh.exe before clearing PATH for no-gh tests.
    Add-Type -OutputAssembly (Join-Path $dir 'gh.exe') -OutputType ConsoleApplication -TypeDefinition @'
using System;
public class Fixture {
    public static int Main(string[] a) {
        if (a.Length >= 3 && a[0] == "attestation" && a[1] == "verify" && a[2] == "--help") {
            if (Environment.GetEnvironmentVariable("OLD_GH") == "yes") {
                Console.Error.WriteLine("unknown command \"attestation\" for \"gh\"");
                return 1;
            }
            if (Environment.GetEnvironmentVariable("OLD_GH") == "no-flags") {
                Console.WriteLine("Usage: gh attestation verify [file] --repo");
                return 0;
            }
            Console.WriteLine("Flags: --repo --signer-workflow --source-ref");
            return 0;
        }
        if (a.Length >= 2 && a[0] == "attestation" && a[1] == "verify") {
            if (Environment.GetEnvironmentVariable("AUTH_ERR") == "yes") {
                Console.Error.WriteLine("HTTP 401: not logged into any GitHub hosts");
                return 1;
            }
            if (Environment.GetEnvironmentVariable("NET_ERR") == "yes") {
                Console.Error.WriteLine("dial tcp: i/o timeout");
                return 1;
            }
            return a.Length >= 9 && a[8] == "refs/tags/v0.3.1" && Environment.GetEnvironmentVariable("REJECT") != "yes" ? 0 : 1;
        }
        return 2;
    }
}
'@

    # 1) Default zero-gh path: completely empty PATH (no gh.exe) resolves latest via API and via redirect fallback.
    $emptyDir = Join-Path $dir 'empty-path'
    New-Item -ItemType Directory -Path $emptyDir | Out-Null
    $env:PATH = $emptyDir
    $env:PI_RS_VERIFY_PROVENANCE = ''
    $env:PI_RS_VERSION = ''
    $env:MOCK_API_RATE_LIMIT = ''
    & $installer
    if ((& $dest --version) -ne '0.3.1') { throw 'Wrong version from API latest' }

    # API rate-limit fallback resolves latest via redirect URL, still with zero gh.
    $env:MOCK_API_RATE_LIMIT = 'yes'
    & $installer
    if ((& $dest --version) -ne '0.3.1') { throw 'Wrong version from redirect fallback' }
    $env:MOCK_API_RATE_LIMIT = ''

    # 2) Downgrade protection without gh: block by default, allow with PI_RS_ALLOW_DOWNGRADE=1.
    $env:PATH = $origPath
    $oldBin = Join-Path $dir 'old-0.4.0.exe'
    Add-Type -OutputAssembly $oldBin -OutputType ConsoleApplication -TypeDefinition 'public class OldBin { public static void Main() { System.Console.WriteLine("0.4.0"); } }'
    Copy-Item -LiteralPath $oldBin -Destination $dest -Force
    $env:PATH = $emptyDir
    $env:PI_RS_VERSION = '0.3.1'
    $env:PI_RS_ALLOW_DOWNGRADE = ''
    try { & $installer; throw 'Expected downgrade block' } catch {
        if ($_ -notmatch 'PI_RS_ALLOW_DOWNGRADE=1') { throw "Unexpected downgrade error: $_" }
    }
    if ((& $dest --version) -ne '0.4.0') { throw 'Downgrade block did not preserve installed binary' }
    $env:PI_RS_ALLOW_DOWNGRADE = '1'
    & $installer
    $env:PI_RS_ALLOW_DOWNGRADE = ''
    if ((& $dest --version) -ne '0.3.1') { throw 'Allowed downgrade did not install 0.3.1' }

    # 3) Opt-in PI_RS_VERIFY_PROVENANCE=1: missing gh, old gh, auth/net/reject errors, and valid gh pass.
    Remove-Item -LiteralPath $dest -Force
    $env:PI_RS_VERIFY_PROVENANCE = '1'
    try { & $installer; throw 'Expected missing gh error when provenance enabled' } catch {
        if ($_ -notmatch 'PI_RS_VERIFY_PROVENANCE=1 requires GitHub CLI' -or $_ -notmatch 'winget install') { throw "Unexpected missing gh error: $_" }
    }
    if (Test-Path -LiteralPath $dest) { throw 'Installed without gh under PI_RS_VERIFY_PROVENANCE=1' }

    $env:PATH = "$dir;$origPath"
    if ((Get-Command gh.exe).Source -ne (Join-Path $dir 'gh.exe')) { throw 'Mock gh not selected' }
    foreach ($mode in @('yes', 'no-flags')) {
        $env:OLD_GH = $mode
        try { & $installer; throw "Expected old gh error ($mode)" } catch {
            if ($_ -notmatch 'too old' -or $_ -notmatch '--signer-workflow') { throw "Unexpected old gh error ($mode): $_" }
        }
        if (Test-Path -LiteralPath (Join-Path $dir 'download-ran.marker')) { throw "Old gh still attempted download ($mode)" }
    }
    $env:OLD_GH = ''

    $env:AUTH_ERR = 'yes'
    try { & $installer; throw 'Expected auth error' } catch {
        if ($_ -notmatch 'authentication or rate-limit error') { throw "Unexpected auth error: $_" }
    }
    $env:AUTH_ERR = ''

    $env:NET_ERR = 'yes'
    try { & $installer; throw 'Expected network error' } catch {
        if ($_ -notmatch 'Network error contacting GitHub') { throw "Unexpected net error: $_" }
    }
    $env:NET_ERR = ''

    $env:REJECT = 'yes'
    try { & $installer; throw 'Expected attestation error' } catch {
        if ($_ -notmatch 'Release provenance verification failed') { throw "Unexpected reject error: $_" }
    }
    if (Test-Path -LiteralPath $dest) { throw 'Installed when provenance rejected' }

    $env:REJECT = 'no'
    & $installer
    if ((& $dest --version) -ne '0.3.1') { throw 'Provenance-verified install failed' }
    $env:PI_RS_VERIFY_PROVENANCE = ''

    # 4) Inject PATH failure into a private copy; never call the real user PATH setter.
    $copy = Join-Path $dir 'path-failure.ps1'
    $source = [IO.File]::ReadAllText($installer)
    $mock = $source -replace '(?m)^\s*\[Environment\]::SetEnvironmentVariable\(.*$', "            throw 'mock path failure'"
    if ($mock -eq $source -or $mock -match '(?m)^\s*\[Environment\]::SetEnvironmentVariable\(') { throw 'PATH mock not installed' }
    [IO.File]::WriteAllText($copy, $mock, [Text.Encoding]::UTF8)
    $env:PI_RS_NO_PATH = '0'
    try { $warnings = (& $copy 3>&1 | Out-String) } finally { $env:PI_RS_NO_PATH = '1' }
    if (!$warnings.Contains("程序已安装至 $dest，仅 PATH 更新失败") -or !$warnings.Contains('SetEnvironmentVariable') -or !$warnings.Contains('Current shell resolves')) { throw "Missing partial success: $warnings" }
    if ((& $dest --version) -ne '0.3.1') { throw 'PATH failure lost installed binary' }

    # 5) Windows transient file lock on target is retried and succeeds; persistent lock fails cleanly without leaving staging files.
    Add-Type -TypeDefinition @'
using System;
using System.IO;
using System.Threading;
public static class InstallerLockHelper {
    public static FileStream Hold(string path, int releaseAfterMs) {
        var fs = File.Open(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        if (releaseAfterMs > 0) {
            var t = new Thread(() => { Thread.Sleep(releaseAfterMs); try { fs.Dispose(); } catch {} });
            t.IsBackground = true;
            t.Start();
        }
        return fs;
    }
}
'@
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $transientLock = [InstallerLockHelper]::Hold($dest, 1200)
    try {
        & $installer
    } finally {
        $transientLock.Dispose()
    }
    $sw.Stop()
    if ($sw.ElapsedMilliseconds -lt 1100) { throw "Transient lock did not overlap Replace (elapsed=$($sw.ElapsedMilliseconds)ms)" }
    if ((& $dest --version) -ne '0.3.1') { throw 'Transient lock retry did not install 0.3.1' }
    if (@(Get-ChildItem -LiteralPath $env:PI_RS_INSTALL_DIR -Force -Filter '.pi-rs-*.exe').Count -ne 0) { throw 'Leftover staging file after transient lock retry' }

    $persistentLock = [InstallerLockHelper]::Hold($dest, 0)
    try {
        try { & $installer; throw 'Expected busy-file error' } catch {
            if ($_ -notmatch 'currently in use') { throw "Unexpected busy-file error: $_" }
        }
    } finally {
        $persistentLock.Dispose()
    }
    if ((& $dest --version) -ne '0.3.1') { throw 'Persistent lock failure did not preserve installed binary' }
    if (@(Get-ChildItem -LiteralPath $env:PI_RS_INSTALL_DIR -Force -Filter '.pi-rs-*.exe').Count -ne 0) { throw 'Leftover staging file after persistent lock failure' }

    # 6) Tampered archive rejected while preserving previous install.
    [IO.File]::AppendAllText($zip, 'tampered')
    try { & $installer; throw 'Expected digest error' } catch { if ($_ -notmatch 'Archive checksum mismatch') { throw } }
    if ((& $dest --version) -ne '0.3.1') { throw 'Previous install not preserved' }
} finally {
    $env:PATH = $origPath
    $env:PI_RS_VERIFY_PROVENANCE = $origVerify
    $env:PI_RS_VERSION = $origVersion
    $env:PI_RS_ALLOW_DOWNGRADE = $origDowngrade
    Remove-Item -LiteralPath $dir -Force -Recurse
}
