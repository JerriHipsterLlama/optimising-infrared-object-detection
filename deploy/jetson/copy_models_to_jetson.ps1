param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[A-Za-z_][A-Za-z0-9_.-]*$')]
    [string]$User,

    [string]$RemoteDir = 'Projects/optimising-infrared-object-detection/models/final/clean_split_20261117_selective_int8',
    [string]$SourceDir
)

$ErrorActionPreference = 'Stop'
if (-not $SourceDir) {
    $SourceDir = Join-Path (Join-Path $PSScriptRoot '../..') 'models/final/clean_split_20261117_selective_int8'
}
$RemoteDir = $RemoteDir.TrimEnd('/')
if (-not $RemoteDir -or $RemoteDir -notmatch '^[A-Za-z0-9_./-]+$' -or
    ($RemoteDir -split '/' | Where-Object { $_ -eq '.' -or $_ -eq '..' })) {
    throw 'RemoteDir must be a non-root Linux path without spaces, . or .. segments.'
}
if (-not (Test-Path -LiteralPath $SourceDir -PathType Container)) {
    throw "Model directory not found: $SourceDir"
}
$items = @(Get-ChildItem -LiteralPath $SourceDir -Force | ForEach-Object { $_.FullName })
if ($items.Count -eq 0) {
    throw "Model directory is empty: $SourceDir"
}
foreach ($command in @('ssh', 'scp')) {
    if (-not (Get-Command $command -ErrorAction SilentlyContinue)) {
        throw "Required command not found: $command"
    }
}

$target = "$User@192.168.0.183"
$remoteCommand = "mkdir -p -- '$RemoteDir' || exit `$?; entries=`$(ls -A -- '$RemoteDir') || exit `$?; case `$entries in '') ;; *) echo 'Destination is not empty; choose another RemoteDir' >&2; exit 3 ;; esac"
Write-Host "Preparing $target`:$RemoteDir"
& ssh $target $remoteCommand
if ($LASTEXITCODE -ne 0) {
    throw "SSH destination check failed (exit $LASTEXITCODE); no files were copied."
}

Write-Host "Copying $SourceDir to $target`:$RemoteDir/"
& scp -r @items "$target`:$RemoteDir/"
if ($LASTEXITCODE -ne 0) {
    throw "SCP failed (exit $LASTEXITCODE). The destination may contain a partial transfer."
}
Write-Host 'Transfer complete.'
