# Starts the laptop GPU runner for a given number of jobs. Run it explicitly; nothing starts it at boot.
# Each job gets a fresh ephemeral container. Before every job the laptop is checked again.
#
#   .\ci\gpu-runner\start.ps1 -Jobs 2
#
# Needs: Docker Desktop running, the image built (see Dockerfile), and `gh` logged in with admin on the repository.
param(
    [int]$Jobs = 1,
    [int]$MaxMinutesPerJob = 45,
    [string]$WorkDir = (Join-Path (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path 'runner-gpu-laptop')
)
$ErrorActionPreference = 'Stop'

$Repository = 'neemle/leleka'
$Image = 'leleka-gpu-runner:2.339.0'
$RunnerName = 'leleka-laptop-3080'
$Container = 'leleka-gpu-runner'
$StopFlag = Join-Path $WorkDir 'stop-requested'
$SupervisorStart = Get-Date

function Test-Laptop {
    Add-Type -AssemblyName System.Windows.Forms
    if ([System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus -ne 'Online') { throw 'laptop is not on AC power' }
    $freeGiB = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB
    if ($freeGiB -lt 12) { throw ('only {0:N1} GiB of RAM is free, 12 GiB needed' -f $freeGiB) }
    $diskGiB = (Get-PSDrive C).Free / 1GB
    if ($diskGiB -lt 31) { throw ('only {0:N1} GiB free on C:, 31 GiB needed' -f $diskGiB) }
    $line = nvidia-smi --query-gpu=enforced.power.limit,temperature.gpu --format=csv,noheader,nounits
    if ($LASTEXITCODE -ne 0) { throw 'nvidia-smi failed' }
    $values = $line -split ','
    $culture = [System.Globalization.CultureInfo]::InvariantCulture
    $powerLimit = [double]::Parse($values[0].Trim(), $culture)
    $temperature = [double]::Parse($values[1].Trim(), $culture)
    if ($powerLimit -lt 100) { throw "GPU power limit is $powerLimit W (capped); reboot the laptop" }
    if ($temperature -gt 65) { throw "GPU is at $temperature C; wait until it is 65 C or less" }
    Write-Host "laptop ok: AC, $([int]$freeGiB) GiB RAM free, $([int]$diskGiB) GiB disk free, GPU $powerLimit W, $temperature C"
}

function Remove-RunnerRegistration {
    # Filtered here, not with --jq: Windows PowerShell 5.1 drops the quotes of a jq string passed to gh.
    $registered = (gh api "repos/$Repository/actions/runners" | ConvertFrom-Json).runners
    foreach ($runner in $registered | Where-Object { $_.name -eq $RunnerName }) {
        gh api -X DELETE "repos/$Repository/actions/runners/$($runner.id)"
        Write-Host "deregistered runner $RunnerName (id $($runner.id))"
    }
}

New-Item -ItemType Directory -Force $WorkDir | Out-Null
try {
    for ($job = 1; $job -le $Jobs; $job++) {
        if ((Test-Path $StopFlag) -and (Get-Item $StopFlag).LastWriteTime -gt $SupervisorStart) { break }
        Test-Laptop
        Write-Host "job $job of $Jobs"
        $token = gh api -X POST "repos/$Repository/actions/runners/registration-token" --jq .token
        if ($LASTEXITCODE -ne 0 -or -not $token) { throw 'could not get a registration token' }
        $token | docker run --rm --interactive --init --name $Container `
            --gpus all --cap-drop ALL --security-opt no-new-privileges --pids-limit 4096 --memory 20g --cpus 12 `
            --volume "${WorkDir}:/work" `
            --env "RUNNER_REPO_URL=https://github.com/$Repository" `
            --env "RUNNER_NAME=$RunnerName" `
            --env 'RUNNER_LABELS=gpu-laptop' `
            --env "RUNNER_MAX_SECONDS=$($MaxMinutesPerJob * 60)" `
            $Image
        $exit = $LASTEXITCODE
        $token = $null
        if ($exit -ne 0) { throw "runner container ended with exit code $exit" }
    }
}
finally {
    Remove-RunnerRegistration
}
