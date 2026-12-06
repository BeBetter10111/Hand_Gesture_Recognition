param(
    [ValidateRange(1024, 65535)]
    [int] $Port = 8765,
    [switch] $Detach
)

$ErrorActionPreference = 'Stop'
$project = Split-Path $PSScriptRoot -Parent
$container = "hand-gesture-live-$Port"
$image = 'hand-gesture-session7:cpu'

foreach ($asset in @('graph_transformer.onnx', 'graph_transformer.json')) {
    if (-not (Test-Path -LiteralPath (Join-Path $project "models\session7\$asset") -PathType Leaf)) {
        throw 'The live classifier export is missing. Run the ONNX export in the Session 7 instructions.'
    }
}

$running = docker ps --filter "name=^/${container}$" --format '{{.Names}}'
if ($LASTEXITCODE -ne 0) { throw 'Start Docker Desktop and wait for its Linux engine to become ready.' }
if ($running -eq $container) {
    Write-Output "Demo already running at http://127.0.0.1:$Port"
    exit 0
}

$dockerArgs = @(
    'run', '--rm', '--init', '--pull', 'never', '--name', $container, '--cpus=4', '--memory=2700m',
    '--publish', "127.0.0.1:${Port}:8765", '--env', 'CUDA_VISIBLE_DEVICES=-1',
    '--env', 'PYTHONUNBUFFERED=1', '--env', 'PYTHONDONTWRITEBYTECODE=1',
    '--env', 'OPENBLAS_NUM_THREADS=1', '--env', 'TF_CPP_MIN_LOG_LEVEL=2'
)
foreach ($relative in @('src', 'scripts', 'configs', 'web', 'models/session7', 'models/hand_yolov8n.onnx', 'models/mobilenet_v3_small-047dcff4.onnx')) {
    $source = Join-Path $project $relative
    $dockerArgs += @('--mount', "type=bind,source=$source,target=/workspace/$relative,readonly")
}
if ($Detach) { $dockerArgs += '--detach' }
$dockerArgs += @('--workdir', '/workspace', $image, 'python', 'scripts/live_demo.py', '--host', '0.0.0.0')
Write-Output "Open http://127.0.0.1:$Port after the container starts."
& docker @dockerArgs
exit $LASTEXITCODE
