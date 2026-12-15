# Stops the laptop GPU runner and removes its registration. A running job is cancelled.
param(
    [string]$WorkDir = (Join-Path (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path 'runner-gpu-laptop')
)
$ErrorActionPreference = 'Stop'

$Repository = 'neemle/leleka'
$RunnerName = 'leleka-laptop-3080'
$Container = 'leleka-gpu-runner'

# Tells a running start.ps1 not to start another job.
New-Item -ItemType Directory -Force $WorkDir | Out-Null
Set-Content -Path (Join-Path $WorkDir 'stop-requested') -Value (Get-Date -Format o)

if (docker ps --quiet --filter "name=^$Container$") { docker stop $Container }

# A container that was just stopped may have left the runner registered. Filtered here, not with --jq: Windows
# PowerShell 5.1 drops the quotes of a jq string passed to gh.
$registered = (gh api "repos/$Repository/actions/runners" | ConvertFrom-Json).runners
foreach ($runner in $registered | Where-Object { $_.name -eq $RunnerName }) {
    gh api -X DELETE "repos/$Repository/actions/runners/$($runner.id)"
    Write-Host "deregistered runner $RunnerName (id $($runner.id))"
}
Write-Host "runners registered: $((gh api "repos/$Repository/actions/runners" | ConvertFrom-Json).total_count)"
