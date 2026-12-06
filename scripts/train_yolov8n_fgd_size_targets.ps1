$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$python = (Resolve-Path -LiteralPath (Join-Path $repo '.venv/Scripts/python.exe')).Path
Set-Location -LiteralPath $repo

foreach ($target in @('80', '70')) {
    $config = "configs/experiments/fgd_yolov8n_aligned_coco_20261205_$target.yaml"
    $result = "runs/experiments/fgd_yolov8n_aligned_coco_20261205_$target/distilled/weights/best.onnx"
    $last = "runs/experiments/fgd_yolov8n_aligned_coco_20261205_$target/distilled/weights/last.pt"
    if (Test-Path -LiteralPath $result) {
        Write-Output "SKIP FGD ${target}: best checkpoint already exists $(Get-Date -Format o)"
        continue
    }
    Write-Output "START FGD $target $(Get-Date -Format o)"
    if (Test-Path -LiteralPath $last) {
        Write-Output "RESUME FGD $target from $last"
        & $python apps/train.py yolov8 --config $config --name distilled --resume
    } else {
        & $python apps/train.py yolov8 --config $config --name distilled
    }
    if ($LASTEXITCODE -ne 0) {
        throw "FGD $target training failed with exit code $LASTEXITCODE"
    }
    if (-not (Test-Path -LiteralPath $result)) {
        throw "FGD $target training completed without an exported best checkpoint"
    }
    Write-Output "COMPLETE FGD $target $(Get-Date -Format o)"
}
