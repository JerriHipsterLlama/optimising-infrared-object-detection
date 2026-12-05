param(
    [string]$RunName = 'aligned_coco_20261205'
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$python = (Resolve-Path -LiteralPath (Join-Path $repo '.venv/Scripts/python.exe')).Path
Set-Location -LiteralPath $repo

$runs = @(
    @{ Family = 'faster-rcnn'; Config = 'configs/models/faster_rcnn_resnet34.yaml'; Model = 'ResNet34' },
    @{ Family = 'faster-rcnn'; Config = 'configs/models/faster_rcnn.yaml'; Model = 'ResNet50' },
    @{ Family = 'yolov8'; Config = 'configs/models/yolov8.yaml'; Model = 'YOLOv8m' }
)

foreach ($run in $runs) {
    Write-Output "START $($run.Model) $RunName $(Get-Date -Format o)"
    & $python apps/train.py $run.Family --config $run.Config --name $RunName
    if ($LASTEXITCODE -ne 0) {
        throw "$($run.Model) training failed with exit code $LASTEXITCODE; later runs were not started."
    }
    Write-Output "COMPLETE $($run.Model) $RunName $(Get-Date -Format o)"
}
