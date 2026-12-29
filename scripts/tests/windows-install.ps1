# SPDX-License-Identifier: Apache-2.0
$ErrorActionPreference = 'Stop'
$root = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
$source = Join-Path $root 'input'
[IO.Directory]::CreateDirectory($source) | Out-Null
$installer = Join-Path $PSScriptRoot '../install.ps1'
try {
    foreach ($name in 'augur','augur-gemma4-infer','augur-gemma4-moe-infer','augur-gpt-oss-moe','augur-liquid-core') {
        Set-Content -LiteralPath (Join-Path $source "$name.exe") -Value 'fixture'
    }
    $asset = 'augur-0.5.1-windows-x86_64.zip'
    $file = Join-Path $root $asset
    Compress-Archive -Path "$source/*" -DestinationPath $file
    $sum = (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash.ToLowerInvariant()
    Set-Content -Encoding ASCII -LiteralPath (Join-Path $root 'SHA256SUMS') -Value "$sum  $asset"
    & $installer -LocalDir $root -Prefix $root -Release 0.5.1
    if ((Get-ChildItem "$root/bin/*.exe").Count -ne 5) { throw 'incomplete install' }
    Add-Content -LiteralPath $file -Value 'damage'
    try {
        & $installer -LocalDir $root -Prefix $root -Release 0.5.1
        throw 'bad checksum accepted'
    } catch { if ($_.Exception.Message -ne 'SHA256 mismatch') { throw } }
} finally { Remove-Item -LiteralPath $root -Recurse -Force }
