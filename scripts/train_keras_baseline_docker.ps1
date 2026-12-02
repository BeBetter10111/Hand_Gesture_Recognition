param(
    [ValidateSet('scratch', 'transfer')]
    [string] $Experiment = 'scratch',
    [string] $IslrRoot,
    [string] $IslrCheckpoint
)

$ErrorActionPreference = 'Stop'
if ($IslrCheckpoint -and ($Experiment -ne 'transfer' -or $IslrRoot)) {
    throw '-IslrCheckpoint requires -Experiment transfer and is exclusive with -IslrRoot.'
}
$project = Split-Path $PSScriptRoot -Parent
$features = Join-Path $project 'data\processed\features'
if (-not (Test-Path -LiteralPath (Join-Path $features 'aslc_50.csv') -PathType Leaf)) {
    throw 'The ASL Citizen feature manifest is missing. Run the Session 3 extractor first.'
}

$output = Join-Path $project 'models\keras_baseline'
New-Item -ItemType Directory -Force -Path $output | Out-Null
$dockerArgs = @(
    'run', '--rm', '--cpus=4', '--memory=2g',
    '--env', 'PYTHONUNBUFFERED=1', '--env', 'PYTHONDONTWRITEBYTECODE=1',
    '--env', 'MPLCONFIGDIR=/tmp/matplotlib',
    '--mount', "type=bind,source=$project\src,target=/workspace/src,readonly",
    '--mount', "type=bind,source=$project\scripts,target=/workspace/scripts,readonly",
    '--mount', "type=bind,source=$project\configs,target=/workspace/configs,readonly",
    '--mount', "type=bind,source=$features,target=/workspace/data/processed/features,readonly",
    '--mount', "type=bind,source=$output,target=/workspace/models/keras_baseline"
)

$train = 'python scripts/train_keras_baseline.py --experiment scratch'
if ($IslrCheckpoint) {
    $checkpoint = (Resolve-Path -LiteralPath $IslrCheckpoint).Path
    $metadata = Join-Path (Split-Path $checkpoint -Parent) 'metrics.json'
    if ([IO.Path]::GetExtension($checkpoint) -cne '.keras' -or
        -not (Test-Path -LiteralPath $checkpoint -PathType Leaf) -or
        -not (Test-Path -LiteralPath $metadata -PathType Leaf)) {
        throw 'Supply a pretrained .keras file beside the metrics.json from the same ISLR run.'
    }
    $dockerArgs += @(
        '--mount', "type=bind,source=$checkpoint,target=/pretrained/best.keras,readonly",
        '--mount', "type=bind,source=$metadata,target=/pretrained/metrics.json,readonly"
    )
    $train = 'python scripts/train_keras_baseline.py --experiment transfer --islr-checkpoint /pretrained/best.keras'
} elseif ($Experiment -eq 'transfer') {
    if (-not $IslrRoot) { $IslrRoot = Join-Path $project 'data\raw\islr' }
    if (-not (Test-Path -LiteralPath (Join-Path $IslrRoot 'train.csv') -PathType Leaf) -or
        -not (Test-Path -LiteralPath (Join-Path $IslrRoot 'train_landmark_files') -PathType Container)) {
        throw 'Supply -IslrRoot with the extracted Kaggle folder containing train.csv and train_landmark_files.'
    }
    $IslrRoot = (Resolve-Path -LiteralPath $IslrRoot).Path
    $dockerArgs += @('--mount', "type=bind,source=$IslrRoot,target=/islr,readonly")
    $train = 'python scripts/train_keras_baseline.py --experiment transfer --islr-root /islr'
}

$install = 'python -m pip install --disable-pip-version-check --no-cache-dir tensorflow-cpu==2.18.1 keras==3.8.0 numpy==1.26.4 pandas==2.2.3 pyarrow==18.1.0 pyyaml==6.0.2 scikit-learn==1.6.1'
$dockerArgs += @('--workdir', '/workspace', 'python:3.12-slim', 'sh', '-ec', "$install && $train")
& docker @dockerArgs
exit $LASTEXITCODE
