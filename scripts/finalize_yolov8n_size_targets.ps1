$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$python = (Resolve-Path -LiteralPath (Join-Path $repo '.venv/Scripts/python.exe')).Path
Set-Location -LiteralPath $repo

$trainingLog = 'logs/fgd_yolov8n_aligned_coco_20261205.run.log'
$deadline = (Get-Date).AddHours(12)
Write-Output "WAIT FGD $(Get-Date -Format o)"
while ($true) {
    if (Test-Path -LiteralPath $trainingLog) {
        $tail = Get-Content -LiteralPath $trainingLog -Tail 30
        if ($tail | Where-Object { $_ -match '^COMPLETE FGD 70 ' }) { break }
        if ($tail | Where-Object { $_ -match 'FGD (80|70) training failed|training completed without an exported best checkpoint' }) {
            throw 'FGD training failed; inspect the training log.'
        }
    }
    if ((Get-Date) -gt $deadline) { throw 'Timed out waiting for both FGD runs.' }
    Start-Sleep -Seconds 30
}

foreach ($target in @('80', '70')) {
    $variant = "pruned_fgd_$target"
    Write-Output "START LPQ $variant $(Get-Date -Format o)"
    & $python apps/export_lpq_onnx.py --config "configs/experiments/lpq_yolov8n_aligned_coco_20261205_$variant.yaml"
    if ($LASTEXITCODE -ne 0) { throw "LPQ $variant failed with exit code $LASTEXITCODE" }
    Write-Output "COMPLETE LPQ $variant $(Get-Date -Format o)"
}

& (Join-Path $PSScriptRoot 'package_yolov8n_size_targets.ps1')
if (-not (Test-Path -LiteralPath 'models/final/aligned_coco_20261205/yolov8n/manifest.json')) {
    throw 'Final model manifest was not created.'
}
Write-Output "COMPLETE YOLO final exports $(Get-Date -Format o)"
