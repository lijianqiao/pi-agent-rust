# Offline installer fixture. Run in a separate PowerShell process.
$ErrorActionPreference = 'Stop'
$dir = Join-Path ([IO.Path]::GetTempPath()) ([Guid]::NewGuid().ToString('N'))
$env:PI_RS_NO_PATH = '1'
$env:PI_RS_VERSION = '0.3.1'
$env:PI_RS_INSTALL_DIR = Join-Path $dir 'install dir'
$env:FIXTURE = $dir
$installer = Join-Path $PSScriptRoot '..\install.ps1'
if ([IO.File]::ReadAllBytes($installer).Where({ $_ -gt 127 }, 'First').Count) { throw 'Windows PowerShell 5.1 download requires ASCII without BOM' }
New-Item -ItemType Directory -Path $dir | Out-Null
$origPath = $env:PATH
try {
    $dest = Join-Path $env:PI_RS_INSTALL_DIR 'pi-rs.exe'

    # 1) Missing gh must fail before any download with clear guidance.
    $emptyDir = Join-Path $dir 'empty-path'
    New-Item -ItemType Directory -Path $emptyDir | Out-Null
    $env:PATH = $emptyDir
    try { & $installer; throw 'Expected missing gh error' } catch {
        if ($_ -notmatch 'GitHub CLI \(gh\) is not installed' -or $_ -notmatch 'winget install') { throw "Unexpected missing gh error: $_" }
    }
    if (Test-Path $dest) { throw 'Installed when gh missing' }

    # 2) Build mock gh.exe covering help capability, auth error, provenance failure, and normal install.
    $env:PATH = $origPath
    Add-Type -OutputAssembly (Join-Path $dir 'gh.exe') -OutputType ConsoleApplication -TypeDefinition @'
using System;
using System.IO;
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
        if (Environment.GetEnvironmentVariable("OLD_GH") != null && Environment.GetEnvironmentVariable("OLD_GH") != "") {
            File.WriteAllText(Path.Combine(Environment.GetEnvironmentVariable("FIXTURE"), "download-ran.marker"), "bad");
            return 3;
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
        if (a.Length < 9 || a[0] != "release" || a[1] != "download") return 2;
        File.Copy(Path.Combine(Environment.GetEnvironmentVariable("FIXTURE"), a[6]), Path.Combine(a[8], a[6]));
        return 0;
    }
}
'@
    $env:PATH = "$dir;$origPath"
    if ((Get-Command gh.exe).Source -ne (Join-Path $dir 'gh.exe')) { throw 'Mock not selected' }
    $base = 'pi-rs-v0.3.1-x86_64-pc-windows-msvc'
    $root = Join-Path $dir $base
    New-Item -ItemType Directory -Path $root | Out-Null
    Add-Type -OutputAssembly (Join-Path $root 'pi-rs.exe') -OutputType ConsoleApplication -TypeDefinition 'public class Candidate { public static void Main() { System.Console.WriteLine("0.3.1"); } }'
    $zip = "$root.zip"
    Compress-Archive -Path $root -DestinationPath $zip
    $hash = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
    "$hash  $base.zip" | Set-Content -Encoding ASCII (Join-Path $dir 'SHA256SUMS.txt')

    # 3) Outdated gh (no attestation subcommand or missing flags) fails before any network call.
    foreach ($mode in @('yes', 'no-flags')) {
        $env:OLD_GH = $mode
        try { & $installer; throw "Expected old gh error ($mode)" } catch {
            if ($_ -notmatch 'too old' -or $_ -notmatch '--signer-workflow') { throw "Unexpected old gh error ($mode): $_" }
        }
        if (Test-Path (Join-Path $dir 'download-ran.marker')) { throw "Old gh still attempted download ($mode)" }
    }
    $env:OLD_GH = ''

    # 4) Auth error, network error, and provenance failure are cleanly distinguished; nothing installed.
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
    try { & $installer; throw 'Expected attestation error' } catch { if ($_ -notmatch 'Release provenance verification failed') { throw } }
    if (Test-Path $dest) { throw 'Installed without proof' }

    # 5) Normal install + idempotent reinstall.
    $env:REJECT = 'no'
    & $installer
    & $installer
    if ((& $dest --version) -ne '0.3.1') { throw 'Wrong version' }

    # 6) Inject PATH failure into a private copy; never call the real user PATH setter.
    $copy = Join-Path $dir 'path-failure.ps1'
    $source = [IO.File]::ReadAllText($installer)
    $mock = $source -replace '(?m)^\s*\[Environment\]::SetEnvironmentVariable\(.*$', "            throw 'mock path failure'"
    if ($mock -eq $source -or $mock -match '(?m)^\s*\[Environment\]::SetEnvironmentVariable\(') { throw 'PATH mock not installed' }
    [IO.File]::WriteAllText($copy, $mock, [Text.Encoding]::UTF8)
    $env:PI_RS_NO_PATH = '0'
    try { $warnings = (& $copy 3>&1 | Out-String) } finally { $env:PI_RS_NO_PATH = '1' }
    if (!$warnings.Contains("程序已安装至 $dest，仅 PATH 更新失败") -or !$warnings.Contains('SetEnvironmentVariable') -or !$warnings.Contains('Current shell resolves')) { throw "Missing partial success: $warnings" }
    if ((& $dest --version) -ne '0.3.1') { throw 'PATH failure lost installed binary' }

    # 7) Tampered archive rejected while preserving previous install.
    [IO.File]::AppendAllText($zip, 'tampered')
    try { & $installer; throw 'Expected digest error' } catch { if ($_ -notmatch 'Archive checksum mismatch') { throw } }
    if ((& $dest --version) -ne '0.3.1') { throw 'Previous install not preserved' }
} finally {
    $env:PATH = $origPath
    Remove-Item -LiteralPath $dir -Force -Recurse
}
