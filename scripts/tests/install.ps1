# Offline installer fixture. Run in a separate PowerShell process.
$ErrorActionPreference = 'Stop'
$dir = Join-Path ([IO.Path]::GetTempPath()) ([Guid]::NewGuid().ToString('N'))
$env:PI_RS_NO_PATH = '1'
$env:PI_RS_VERSION = '0.1.7'
$env:PI_RS_INSTALL_DIR = Join-Path $dir 'install dir'
$env:FIXTURE = $dir
$installer = Join-Path $PSScriptRoot '..\install.ps1'
New-Item -ItemType Directory -Path $dir | Out-Null
try {
    Add-Type -OutputAssembly (Join-Path $dir 'gh.exe') -OutputType ConsoleApplication -TypeDefinition @'
using System;
using System.IO;
public class Fixture {
    public static int Main(string[] a) {
        if(a[0]=="attestation") return a[8]=="refs/tags/v0.1.7" && Environment.GetEnvironmentVariable("REJECT")!="yes" ? 0 : 1;
        if(a[0]!="release" || a[1]!="download") return 2;
        File.Copy(Path.Combine(Environment.GetEnvironmentVariable("FIXTURE"),a[6]), Path.Combine(a[8],a[6]));
        return 0;
    }
}
'@
    $env:PATH = "$dir;$env:PATH"
    if ((Get-Command gh.exe).Source -ne (Join-Path $dir 'gh.exe')) { throw 'Mock not selected' }
    $base = 'pi-rs-v0.1.7-x86_64-pc-windows-msvc'
    $root = Join-Path $dir $base
    New-Item -ItemType Directory -Path $root | Out-Null
    Add-Type -OutputAssembly (Join-Path $root 'pi-rs.exe') -OutputType ConsoleApplication -TypeDefinition 'public class Candidate { public static void Main() { System.Console.WriteLine("0.1.7"); } }'
    $zip = "$root.zip"
    Compress-Archive -Path $root -DestinationPath $zip
    $hash = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
    "$hash  $base.zip" | Set-Content -Encoding ASCII (Join-Path $dir 'SHA256SUMS.txt')
    $dest = Join-Path $env:PI_RS_INSTALL_DIR 'pi-rs.exe'
    $env:REJECT='yes'
    try { & $installer; throw 'Expected attestation error' } catch { if ($_ -notmatch 'Release provenance verification failed') { throw } }
    if (Test-Path $dest) { throw 'Installed without proof' }
    $env:REJECT='no'
    & $installer
    & $installer
    if ((& $dest --version) -ne '0.1.7') { throw 'Wrong version' }
    [IO.File]::AppendAllText($zip,'tampered')
    try { & $installer; throw 'Expected digest error' } catch { if ($_ -notmatch 'Archive checksum mismatch') { throw } }
    if ((& $dest --version) -ne '0.1.7') { throw 'Previous install not preserved' }
} finally {
    Remove-Item -LiteralPath $dir -Force -Recurse
}
