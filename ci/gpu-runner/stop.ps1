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

$ids = gh api "repos/$Repository/actions/runners" --jq ".runners[] | select(.name == `"$RunnerName`") | .id"
foreach ($id in $ids) {
    gh api -X DELETE "repos/$Repository/actions/runners/$id"
    Write-Host "deregistered runner $RunnerName (id $id)"
}
gh api "repos/$Repository/actions/runners" --jq '"runners registered: " + (.total_count | tostring)'
