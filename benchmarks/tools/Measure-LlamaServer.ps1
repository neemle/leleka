<#
.SYNOPSIS
  Measures decode and prefill speed of a llama.cpp-style server (Bionic / LM Studio engines) on the reference laptop.

.DESCRIPTION
  Baseline harness for STRA-209. It starts one engine (or several, in rotating rounds), waits for readiness,
  runs fixed greedy chat requests, reads the server's own timings, and writes one JSON record with the machine
  state before and after (Capture-MachineState.ps1). It measures an ENGINE; it says nothing about quality.

  Protocol (charter 4.3/4.4, Gate D):
  * same model file, prompts, greedy sampling, token caps and prompt-cache OFF for every engine;
  * engines are alternated in rotating order each round, so slow drift of the machine hits all engines alike;
  * the machine must be quiet (browsers, Docker/WSL closed) unless -AllowNoisyMachine is given, which is
    recorded in the result as an override;
  * one untimed warm-up request per server start; load time is recorded separately from request timings;
  * only processes started by this script are ever stopped.

.PARAMETER Engines
  Backend folders, for example %USERPROFILE%\.lmstudio\extensions\backends\llama.cpp-win-x86_64-avx2-2.55.0.
.PARAMETER Model
  Path of the GGUF file.
.PARAMETER ExtraArgsByEngine
  Hashtable folder-name -> extra command line text, e.g. @{ 'llama.cpp-win-x86_64-avx2-2.55.0' = '-ngl 0' }.
.PARAMETER ExistingUrl
  Measure an already running server instead of starting one (no engine, no start/stop).
.EXAMPLE
  .\Measure-LlamaServer.ps1 -Engines $cpu,$vulkan -Model D:\m\gpt-oss-20b-mxfp4.gguf -Threads 6 -Rounds 3 -Runs 5 -HashModel
#>
[CmdletBinding()]
param(
    [string[]] $Engines = @(),
    [string]   $Model,
    [string]   $ExistingUrl,
    [hashtable] $ExtraArgsByEngine = @{},
    [int]      $Threads = 0,
    [int]      $Context = 8192,
    [int]      $Port = 18089,
    [int]      $Rounds = 3,
    [int]      $Runs = 5,
    [int]      $DecodeTokens = 200,
    [int]      $LongPromptFunctions = 120,
    [int]      $ReadyTimeoutSeconds = 1200,
    [string]   $OutDir = (Join-Path $env:LOCALAPPDATA ('Temp\leleka-bench\' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ'))),
    [switch]   $HashModel,
    [switch]   $AllowNoisyMachine,
    [switch]   $SkipRamCheck
)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'Capture-MachineState.ps1')

function New-LongPrompt([int] $functions) {
    # Deterministic synthetic code context, then a question whose answer needs retrieval from the middle.
    $sb = New-Object System.Text.StringBuilder
    [void]$sb.AppendLine('Below is a module. Read it and answer the question at the end.')
    for ($i = 1; $i -le $functions; $i++) {
        $k = ($i * 7919) % 1000
        [void]$sb.AppendLine("int helper_$i(int value) { /* adds offset $k and clamps */ int r = value + $k; if (r > 100000) { r = 100000; } return r; }")
    }
    $target = [int]($functions / 2)
    [void]$sb.AppendLine("Question: what constant offset does helper_$target add? Reply with the number only.")
    return $sb.ToString()
}

$cases = @(
    [ordered]@{ id = 'short-decode'; max_tokens = $DecodeTokens
                content = 'Explain in plain words how a hash table handles collisions, then give a short C example.' },
    [ordered]@{ id = 'long-prefill'; max_tokens = 32
                content = (New-LongPrompt $LongPromptFunctions) }
)

function Invoke-Chat([string] $base, $case) {
    $body = [ordered]@{
        model = 'bench'; stream = $false; temperature = 0; seed = 1; cache_prompt = $false
        max_tokens = $case.max_tokens
        messages = @(@{ role = 'user'; content = $case.content })
    } | ConvertTo-Json -Depth 6
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $r = Invoke-RestMethod -Method Post -Uri "$base/v1/chat/completions" -ContentType 'application/json' -Body $body -TimeoutSec 900
    $sw.Stop()
    $t = $r.timings
    $text = [string]$r.choices[0].message.content + '|' + [string]$r.choices[0].message.reasoning_content
    $sha = [BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash([Text.Encoding]::UTF8.GetBytes($text))).Replace('-', '').ToLower()
    return [ordered]@{
        case = $case.id; wall_ms = [int]$sw.ElapsedMilliseconds
        prompt_n = [int]$t.prompt_n; prompt_ms = [double]$t.prompt_ms; prompt_per_second = [double]$t.prompt_per_second
        predicted_n = [int]$t.predicted_n; predicted_ms = [double]$t.predicted_ms; predicted_per_second = [double]$t.predicted_per_second
        finish_reason = [string]$r.choices[0].finish_reason; output_sha256 = $sha
    }
}

function Wait-Ready([string] $base, [int] $timeoutSeconds, $proc) {
    $deadline = [DateTime]::UtcNow.AddSeconds($timeoutSeconds)
    while ([DateTime]::UtcNow -lt $deadline) {
        if ($proc -and $proc.HasExited) { throw "server exited with code $($proc.ExitCode) before becoming ready" }
        try {
            $h = Invoke-WebRequest -UseBasicParsing -Uri "$base/health" -TimeoutSec 5
            if ($h.StatusCode -eq 200) { return }
        } catch { }
        Start-Sleep -Seconds 2
    }
    throw "server not ready after $timeoutSeconds s"
}

function Measure-OneServer([string] $label, [string] $base, [int] $round) {
    [void](Invoke-Chat $base ([ordered]@{ id = 'warmup'; max_tokens = 16; content = 'Say hello.' }))   # untimed warm-up
    $rows = @()
    foreach ($case in $cases) {
        for ($i = 1; $i -le $Runs; $i++) {
            $row = Invoke-Chat $base $case
            $row.engine = $label; $row.round = $round; $row.run = $i
            $rows += $row
            Write-Host ("  [{0}] round {1} {2} run {3}: decode {4:N1} t/s, prefill {5:N1} t/s ({6} prompt, {7} generated)" -f $label, $round, $case.id, $i, $row.predicted_per_second, $row.prompt_per_second, $row.prompt_n, $row.predicted_n)
        }
    }
    return $rows
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$result = [ordered]@{ schema = 1; tool = 'Measure-LlamaServer.ps1'; started_utc = (Get-UtcNow); parameters = [ordered]@{ threads = $Threads; context = $Context; rounds = $Rounds; runs = $Runs; decode_tokens = $DecodeTokens; long_prompt_functions = $LongPromptFunctions } }
$result.cases = $cases | ForEach-Object { [ordered]@{ id = $_.id; max_tokens = $_.max_tokens; prompt_chars = $_.content.Length } }

if (-not $ExistingUrl) {
    if (-not $Model -or -not (Test-Path $Model)) { throw "model file not found: $Model" }
    if ($Engines.Count -eq 0) { throw 'give -Engines or -ExistingUrl' }
    $fi = Get-Item $Model
    $result.model = [ordered]@{ path = $fi.FullName; bytes = $fi.Length; last_write_utc = $fi.LastWriteTimeUtc.ToString('yyyy-MM-ddTHH:mm:ssZ') }
    if ($HashModel) { Write-Host 'hashing model...'; $result.model.sha256 = (Get-FileHash -Algorithm SHA256 $Model).Hash.ToLower() }
}

$quiet = @(Test-QuietMachine)
$result.quiet_gate = [ordered]@{ reasons = $quiet; overridden = [bool]($quiet.Count -gt 0 -and $AllowNoisyMachine) }
if ($quiet.Count -gt 0) {
    $quiet | ForEach-Object { Write-Warning "machine not quiet: $_" }
    if (-not $AllowNoisyMachine) { throw 'machine is not quiet; close the listed applications or pass -AllowNoisyMachine (recorded as an override)' }
}
if (-not $ExistingUrl -and -not $SkipRamCheck) {
    $free = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory * 1KB
    if ($free -lt $fi.Length * 1.1) { throw ("free RAM {0:N1} GB is below 1.1 x the model size {1:N1} GB; a swapping run is not a baseline (use -SkipRamCheck to override)" -f ($free/1GB), ($fi.Length/1GB)) }
}

$result.machine_before = Get-MachineState
$all = @()
$result.engines = @()

if ($ExistingUrl) {
    $all += Measure-OneServer 'existing' $ExistingUrl 1
} else {
    foreach ($e in $Engines) {
        $exe = Join-Path $e 'llama-server.exe'
        if (-not (Test-Path $exe)) { throw "no llama-server.exe in $e" }
        $ver = (& $exe --version 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -match 'version' } | Select-Object -First 1)
        $result.engines += [ordered]@{ label = (Split-Path $e -Leaf); dir = $e; version = $ver }
    }
    $load = @{}
    for ($round = 1; $round -le $Rounds; $round++) {
        $order = @(); for ($k = 0; $k -lt $Engines.Count; $k++) { $order += $Engines[($k + $round - 1) % $Engines.Count] }   # rotate
        foreach ($e in $order) {
            $label = Split-Path $e -Leaf
            $args = @('-m', "`"$Model`"", '-c', $Context, '--port', $Port, '--host', '127.0.0.1', '--no-webui')
            if ($Threads -gt 0) { $args += @('-t', $Threads, '-tb', $Threads) }
            if ($ExtraArgsByEngine.ContainsKey($label)) { $args += ($ExtraArgsByEngine[$label] -split '\s+') }
            Write-Host "round ${round}: starting $label"
            $proc = Start-Process -FilePath (Join-Path $e 'llama-server.exe') -ArgumentList $args -WorkingDirectory $e -PassThru -WindowStyle Hidden `
                -RedirectStandardOutput (Join-Path $OutDir "$label-r$round.out.log") -RedirectStandardError (Join-Path $OutDir "$label-r$round.err.log")
            try {
                $sw = [Diagnostics.Stopwatch]::StartNew()
                Wait-Ready "http://127.0.0.1:$Port" $ReadyTimeoutSeconds $proc
                $load["$label#$round"] = [int]$sw.Elapsed.TotalSeconds
                $all += Measure-OneServer $label "http://127.0.0.1:$Port" $round
            } finally {
                if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force }
                $proc.WaitForExit(30000) | Out-Null
            }
        }
    }
    $result.load_seconds = $load
}

$result.machine_after = Get-MachineState
$result.rows = $all
$summary = @()
foreach ($g in ($all | Group-Object { $_.engine + '|' + $_.case })) {
    $dec = @($g.Group | ForEach-Object { $_.predicted_per_second } | Sort-Object)
    $pre = @($g.Group | ForEach-Object { $_.prompt_per_second } | Sort-Object)
    $summary += [ordered]@{
        engine = $g.Group[0].engine; case = $g.Group[0].case; n = $g.Count
        decode_tps_median = $dec[[int](($dec.Count - 1) / 2)]; decode_tps_min = $dec[0]; decode_tps_max = $dec[-1]
        prefill_tps_median = $pre[[int](($pre.Count - 1) / 2)]; prefill_tps_min = $pre[0]; prefill_tps_max = $pre[-1]
        distinct_outputs = @($g.Group | ForEach-Object { $_.output_sha256 } | Sort-Object -Unique).Count
    }
}
$result.summary = $summary
$result.finished_utc = Get-UtcNow
$path = Join-Path $OutDir 'result.json'
$result | ConvertTo-Json -Depth 8 | Set-Content -Path $path -Encoding UTF8
Write-Host ''
$table = $summary | ForEach-Object { [pscustomobject]$_ } | Format-Table engine, case, n, decode_tps_median, decode_tps_min, decode_tps_max, prefill_tps_median, distinct_outputs -AutoSize | Out-String
Write-Host $table
Write-Host "result: $path"
