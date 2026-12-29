#requires -Version 5.1
# SPDX-License-Identifier: Apache-2.0
[CmdletBinding()]
param(
    [string]$LocalDir,
    [string]$Prefix = (Join-Path $HOME '.local'),
    [string]$Release = '0.5.0'
)
$ErrorActionPreference = 'Stop'
if ($Release -cnotmatch '^[0-9]+\.[0-9]+\.[0-9]+$' -or [version]$Release -le [version]'0.5.0') {
    throw 'No native Windows build for v0.5.0. Use Linux x64 in WSL2. Inside WSL2 run cargo build --locked --release --manifest-path augur-monolith/Cargo.toml from the source checkout. See INSTALL.md.'
}
if ($env:OS -eq 'Windows_NT' -and ("$env:PROCESSOR_ARCHITEW6432 $env:PROCESSOR_ARCHITECTURE") -notmatch 'AMD64') {
    throw 'An x64 PC is required.'
}
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
Add-Type -AssemblyName System.IO.Compression.FileSystem
$asset = "augur-$Release-windows-x86_64.zip"
$bin = Join-Path $Prefix 'bin'
$stage = Join-Path $bin ('.stage-' + [guid]::NewGuid().ToString('N'))
$names = @('augur.exe','augur-gemma4-infer.exe','augur-gemma4-moe-infer.exe','augur-gpt-oss-moe.exe','augur-liquid-core.exe')
function Copy-ReleaseItem([string]$Name) {
    $out = Join-Path $stage $Name
    if ($LocalDir) {
        $item = Get-Item -LiteralPath (Join-Path $LocalDir $Name)
        if ($item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) { throw 'Expected a regular file' }
        Copy-Item -LiteralPath $item.FullName -Destination $out
    } else {
        Invoke-WebRequest -UseBasicParsing -Uri "https://github.com/augmentation-ai/Augur/releases/download/v$Release/$Name" -OutFile $out
    }
}
[IO.Directory]::CreateDirectory($bin) | Out-Null
if ((Get-Item -LiteralPath $bin).Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Linked bin directory' }
[IO.Directory]::CreateDirectory($stage) | Out-Null
try {
    Copy-ReleaseItem 'SHA256SUMS'
    $lines = @(Get-Content -LiteralPath (Join-Path $stage 'SHA256SUMS') | Where-Object { $_ -cmatch ('^[a-f0-9]{64} [ *]' + [regex]::Escape($asset) + '$') })
    if ($lines.Count -ne 1) { throw 'Expected one checksum' }
    Copy-ReleaseItem $asset
    $path = Join-Path $stage $asset
    if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $lines[0].Substring(0,64)) { throw 'SHA256 mismatch' }
    $zip = [IO.Compression.ZipFile]::OpenRead($path)
    try {
        $seen = @{}
        $total = 0L
        foreach ($entry in $zip.Entries) {
            $name = $entry.FullName
            $total += $entry.Length
            $kind = ($entry.ExternalAttributes -shr 16) -band 61440
            if ($names -cnotcontains $name -or $seen.ContainsKey($name) -or
                $null -eq $entry.ExternalAttributes -or $kind -notin @(0,32768) -or
                ($entry.ExternalAttributes -band 1040) -or $entry.Length -lt 1 -or $total -gt 268435456) {
                throw 'Unsafe ZIP entry'
            }
            $seen[$name] = $true
            $dest = Join-Path $bin $name
            if (Test-Path -LiteralPath $dest) {
                $prior = Get-Item -LiteralPath $dest
                if ($prior.PSIsContainer -or ($prior.Attributes -band [IO.FileAttributes]::ReparsePoint)) { throw 'Unsafe destination' }
            }
            [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, (Join-Path $stage $name))
        }
        if ($seen.Count -ne $names.Count) { throw 'Incomplete release' }
    } finally { $zip.Dispose() }
    foreach ($name in $names) {
        Move-Item -LiteralPath (Join-Path $stage $name) -Destination (Join-Path $bin $name) -Force
    }
    Write-Output "Installed in $bin. Add this directory to PATH."
} finally { Remove-Item -LiteralPath $stage -Recurse -Force }
