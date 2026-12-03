# Shared helpers for the build scripts: reads nuke_versions.json and resolves
# one Nuke version profile (paths with wildcards, venv, toolset).
# Kept ASCII-only (Windows PowerShell 5.1 reads scripts in the ANSI code page).

$script:RepoRoot = Split-Path -Parent $PSScriptRoot

function Get-RepoRoot { return $script:RepoRoot }

function Get-NukeVersionTable {
    $path = Join-Path $script:RepoRoot "nuke_versions.json"
    return (Get-Content $path -Raw -Encoding UTF8 | ConvertFrom-Json).versions
}

function Get-SupportedNukeVersions {
    $table = Get-NukeVersionTable
    return @($table.PSObject.Properties.Name | Sort-Object { [version]$_ })
}

# Newest existing match of a path that may contain '*' (e.g. Nuke14.0v*), or $null.
function Resolve-NewestPath([string]$pattern) {
    if (-not $pattern) { return $null }
    if ($pattern -notmatch '\*') {
        if (Test-Path -LiteralPath $pattern) { return $pattern } else { return $null }
    }
    $matches_ = @(Get-Item -Path $pattern -ErrorAction SilentlyContinue)
    if ($matches_.Count -eq 0) { return $null }
    # Sort Nuke14.0v8 / Nuke14.0v10 by the trailing release number.
    $best = $matches_ | Sort-Object {
        $m = [regex]::Match($_.FullName, 'v(\d+)(?=[\\/]|$)')
        if ($m.Success) { [int]$m.Groups[1].Value } else { 0 }
    } | Select-Object -Last 1
    return $best.FullName
}

function Get-NukeProfile([string]$Version) {
    $table = Get-NukeVersionTable
    $entry = $table.$Version
    if (-not $entry) {
        throw "Nuke $Version is not in nuke_versions.json. Supported: $((Get-SupportedNukeVersions) -join ', ')"
    }
    $nukeRoot = if ($env:NUKE_ROOT) { $env:NUKE_ROOT } else { Resolve-NewestPath $entry.nukeRoot }
    $venv = Join-Path $script:RepoRoot $entry.venv
    $site = Join-Path $venv "Lib\site-packages"
    return [pscustomobject]@{
        Version        = $Version
        NukeRoot       = $nukeRoot
        Torch          = $entry.torch
        Cuda           = $entry.cuda
        MsvcToolset    = $entry.msvcToolset
        CudartDll      = $entry.cudartDll
        MinDriverCuda  = $entry.minDriverCuda
        Venv           = $venv
        VenvPython     = Join-Path $venv "Scripts\python.exe"
        TorchDir       = Join-Path $site "torch"
        CudaInclude    = Join-Path $site "nvidia\cuda_runtime\include"
        CudaCrtInclude = Join-Path $site "nvidia\cuda_nvcc\include"
        Python         = $entry.python
        Pip            = @($entry.pip)
        InstallerAppId = $entry.installerAppId
        Release        = $entry.release
        ModelsDir      = Join-Path $script:RepoRoot ("models\torch-" + $entry.torch)
        BuildDir       = Join-Path $script:RepoRoot ("build\nuke" + $Version)
    }
}

Export-ModuleMember -Function Get-RepoRoot, Get-NukeVersionTable, Get-SupportedNukeVersions,
    Resolve-NewestPath, Get-NukeProfile
