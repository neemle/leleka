# Windows front of scripts/release/package-5090.sh (docs/release/5090-v0.1-checklist.md). ASCII only, PowerShell 5.1 compatible.
#
#   .\scripts\release\package-5090.ps1 check                       gates, run by the shell script inside WSL2 (or Git Bash with -Shell git)
#   .\scripts\release\package-5090.ps1 package [-Out DIR] [...]    build + package inside WSL2 Ubuntu (the Linux toolchain is the pinned one)
#   .\scripts\release\package-5090.ps1 verify  TARBALL             digest check of a tarball on Windows (Get-FileHash), then the shell `verify` in WSL2
#   .\scripts\release\package-5090.ps1 ptx-eol                     the Windows-only question: are all .ptx files of THIS checkout LF? (git ls-files --eol)
#
# Extra arguments after the command are passed to the shell script unchanged (--allow-dirty, --bin-dir, --target-dir, ...).
# The packager never installs anything, never deletes anything and writes only under the output directory (default dist/release-5090, git-ignored).
# CARGO_TARGET_DIR stays inside the worktree (AGENTS.md: WSL builds inside the repository folder): the default is <worktree>/target.
param(
    [Parameter(Mandatory = $true, Position = 0)][ValidateSet('check', 'build', 'package', 'verify', 'ptx-eol')][string]$Command,
    [Parameter(Position = 1, ValueFromRemainingArguments = $true)][string[]]$Rest,
    [string]$Distro = 'Ubuntu',
    [ValidateSet('wsl', 'git')][string]$Shell = 'wsl'
)
$ErrorActionPreference = 'Stop'
$repo = (& git rev-parse --show-toplevel).Trim()
if (-not $repo) { throw 'run this inside the git checkout' }
Set-Location $repo

function ConvertTo-WslPath([string]$windowsPath) {
    $full = (Resolve-Path -LiteralPath $windowsPath).Path
    $drive = $full.Substring(0, 1).ToLower()
    return '/mnt/' + $drive + ($full.Substring(2) -replace '\\', '/')
}

if ($Command -eq 'ptx-eol') {
    $lines = & git ls-files --eol -- '*.ptx'
    $bad = @($lines | Where-Object { $_ -match 'i/(crlf|mixed)|w/(crlf|mixed)' })
    $total = @($lines).Count
    if ($bad.Count -eq 0) { Write-Host "PASS  all $total .ptx files are LF in the index and the working tree"; exit 0 }
    Write-Host "FAIL  $($bad.Count) of $total .ptx files are CRLF or mixed; re-checkout them after the .gitattributes line '*.ptx -text' is in the index:"
    Write-Host "      (Git Bash) git ls-files -z -- '*.ptx' | xargs -0 rm -f ; git ls-files -z -- '*.ptx' | xargs -0 git checkout --   (regenerated from the index)"
    $bad | Select-Object -First 5 | ForEach-Object { Write-Host "      $_" }
    exit 1
}

if ($Command -eq 'verify' -and $Rest.Count -ge 1) {
    $tarball = $Rest[0]
    $sidecar = "$tarball.sha256"
    if (Test-Path -LiteralPath $sidecar) {
        $want = ((Get-Content -LiteralPath $sidecar -TotalCount 1) -split '\s+')[0].ToLower()
        $have = (Get-FileHash -Algorithm SHA256 -LiteralPath $tarball).Hash.ToLower()
        if ($want -ne $have) { Write-Host "FAIL  tarball digest differs from $sidecar"; exit 1 }
        Write-Host "PASS  tarball digest matches $sidecar"
    } else {
        Write-Host "note  no $sidecar next to the tarball"
    }
    $Rest[0] = ConvertTo-WslPath $tarball
}

if ($Shell -eq 'git') {
    $bash = 'C:\Program Files\Git\bin\bash.exe'
    & $bash -c ("cd '" + ($repo -replace '\\', '/') + "' && sh scripts/release/package-5090.sh $Command " + ($Rest -join ' '))
    exit $LASTEXITCODE
}

$wslRepo = ConvertTo-WslPath $repo
$shellArgs = ($Rest | ForEach-Object { "'" + ($_ -replace "'", "'\''") + "'" }) -join ' '
# A login shell so that ~/.cargo/env is read; the target directory defaults to <worktree>/target (inside the folder).
$inner = ". ~/.cargo/env 2>/dev/null; cd '$wslRepo' && sh scripts/release/package-5090.sh $Command $shellArgs"
& wsl.exe -d $Distro -- bash -lc $inner
exit $LASTEXITCODE
