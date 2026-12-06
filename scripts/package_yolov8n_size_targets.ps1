param(
    [ValidateSet('baseline', 'pruned_80', 'pruned_70', 'pruned_fgd_80', 'pruned_fgd_70')]
    [string[]]$SelectedVariants = @('baseline', 'pruned_80', 'pruned_70', 'pruned_fgd_80', 'pruned_fgd_70'),
    [string]$OutputDir = 'models/final/aligned_coco_20261205/yolov8n'
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $repo

$lpq = Join-Path $repo 'runs/experiments/lpq_yolov8n_aligned_coco_20261205'
$final = Join-Path $repo $OutputDir
$teacher = 'models/checkpoints/yolov8m/aligned_coco_20261205/weights/best.pt'
$denseOnnx = 'models/checkpoints/yolov8n/clean_split_20261117/weights/best.onnx'
$denseBytes = (Get-Item -LiteralPath $denseOnnx).Length
$allVariants = @(
    @{ Id = 'baseline'; Target = 1.0; Ratio = 0.0; Checkpoint = 'models/checkpoints/yolov8n/clean_split_20261117/weights/best.pt' },
    @{ Id = 'pruned_80'; Target = 0.8; Ratio = 0.38; Checkpoint = 'runs/experiments/cluster_pruning_yolov8n_80_size_refine/cluster-8-ratio-0.38/pruned_cluster8_ratio0.38.pt' },
    @{ Id = 'pruned_70'; Target = 0.7; Ratio = 0.57; Checkpoint = 'runs/experiments/cluster_pruning_yolov8n_clean_split_candidates_final/cluster-8-ratio-0.57/pruned_cluster8_ratio0.57.pt' },
    @{ Id = 'pruned_fgd_80'; Target = 0.8; Ratio = 0.38; Checkpoint = 'runs/experiments/fgd_yolov8n_aligned_coco_20261205_80/distilled/weights/best.pt' },
    @{ Id = 'pruned_fgd_70'; Target = 0.7; Ratio = 0.57; Checkpoint = 'runs/experiments/fgd_yolov8n_aligned_coco_20261205_70/distilled/weights/best.pt' }
)
$variants = @($allVariants | Where-Object { $_.Id -in $SelectedVariants })
if ($variants.Count -ne $SelectedVariants.Count) {
    throw 'SelectedVariants contains duplicates or an unknown variant.'
}

# Check the whole matrix before writing any final artifact.
$variantRows = @{}
foreach ($variant in $variants) {
    if (-not (Test-Path -LiteralPath $variant.Checkpoint)) {
        throw "Missing checkpoint for $($variant.Id): $($variant.Checkpoint)"
    }
    $variantManifest = Join-Path (Join-Path $lpq $variant.Id) 'manifest.json'
    if (-not (Test-Path -LiteralPath $variantManifest)) {
        throw "LPQ manifest is missing: $variantManifest"
    }
    $rows = (Get-Content -LiteralPath $variantManifest -Raw | ConvertFrom-Json).rows
    $variantRows[$variant.Id] = $rows
    foreach ($precision in @('fp32', 'fp16', 'int8')) {
        $row = @($rows | Where-Object { $_.candidate_id -eq $variant.Id -and $_.precision -eq $precision })
        if ($row.Count -ne 1 -or $row[0].status -ne 'completed' -or -not (Test-Path -LiteralPath $row[0].onnx_path)) {
            throw "LPQ $($variant.Id) $precision is not complete"
        }
    }
}

New-Item -ItemType Directory -Path $final -Force | Out-Null
$summary = @()
foreach ($variant in $variants) {
    $directory = Join-Path $final $variant.Id
    New-Item -ItemType Directory -Path $directory -Force | Out-Null
    Copy-Item -LiteralPath (Join-Path (Join-Path $lpq $variant.Id) 'manifest.json') -Destination (Join-Path $directory 'lpq_manifest.json') -Force
    $checkpointTarget = Join-Path $directory 'model.pt'
    Copy-Item -LiteralPath $variant.Checkpoint -Destination $checkpointTarget -Force
    $files = @{}
    foreach ($precision in @('fp32', 'fp16', 'int8')) {
        $row = @($variantRows[$variant.Id] | Where-Object { $_.candidate_id -eq $variant.Id -and $_.precision -eq $precision })[0]
        $target = Join-Path $directory "model_$precision.onnx"
        Copy-Item -LiteralPath $row.onnx_path -Destination $target -Force
        $files[$precision] = @{
            path = $target
            bytes = (Get-Item -LiteralPath $target).Length
            sha256 = (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash.ToLowerInvariant()
        }
    }
    $summary += @{
        variant = $variant.Id
        target_size_fraction = $variant.Target
        uniform_pruning_ratio = $variant.Ratio
        achieved_fp32_size_fraction = [Math]::Round($files['fp32'].bytes / $denseBytes, 6)
        checkpoint_source = $variant.Checkpoint
        checkpoint_sha256 = (Get-FileHash -LiteralPath $checkpointTarget -Algorithm SHA256).Hash.ToLowerInvariant()
        precision_files = $files
    }
}
$payload = @{
    baseline_fp32_bytes = $denseBytes
    cluster_size = 8
    fgd_teacher_checkpoint = $teacher
    fgd_teacher_sha256 = (Get-FileHash -LiteralPath $teacher -Algorithm SHA256).Hash.ToLowerInvariant()
    variants = $summary
}
$payload | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $final 'manifest.json')
Write-Output "Packaged $($variants.Count) YOLOv8n variants at $final"
