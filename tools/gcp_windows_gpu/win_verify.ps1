<#
.SYNOPSIS
    Nomos Engine v2.0 — Windows Server 2022 + NVIDIA RTX / Vulkan 1.4 Hardware RT
    Idempotent Provisioning & End-to-End Verification Script.

.DESCRIPTION
    Idempotently installs & verifies inside a Windows NVIDIA GPU host (such as a GCP
    g2-standard-4 NVIDIA L4 or g4-standard-6 NVIDIA RTX PRO 6000 Blackwell VM):
      1. NVIDIA vWS / GRID / Data Center Gaming Graphics Driver + Vulkan ICD registry
      2. LunarG Vulkan Runtime / SDK (vulkaninfo --summary)
      3. Git + Visual Studio Build Tools (VCTools C++ linker) + Rustup
         (x86_64-pc-windows-msvc + wasm32-unknown-unknown + clippy)
      4. Official NVIDIA Streamline SDK from GitHub (NVIDIAGameWorks/Streamline ->
         NVIDIA-RTX/Streamline) into C:\nomos_sdk\streamline with NOMOS_STREAMLINE_DIR

    Clones/updates https://github.com/tripplemay/nomos.git, executes the full Windows
    native + WASM32 + NVIDIA Vulkan 1.4 Hardware Ray Tracing verification pipeline, and
    writes a structured UTF-8 JSON report to C:\nomos_out\windows_nvidia_report.json.

    Compatible with both Windows PowerShell 5.1 (default on Windows Server 2022) and
    PowerShell 7+.
#>

[CmdletBinding()]
param(
    [string]$RepoUrl = 'https://github.com/tripplemay/nomos.git',
    [string]$Branch = 'main',
    [string]$WorkDir = 'C:\nomos_work',
    [string]$OutDir = 'C:\nomos_out',
    [string]$StreamlineDir = 'C:\nomos_sdk\streamline',
    [switch]$SkipDriverInstall,
    [switch]$SkipToolchainInstall
)

$ErrorActionPreference = 'Continue'
$ProgressPreference = 'SilentlyContinue'

# Ensure modern TLS for GitHub, Rustup, LunarG, and GCS downloads on Windows Server 2022
try {
    [Net.ServicePointManager]::SecurityProtocol = `
        [Net.SecurityProtocolType]::Tls12 -bor [Net.SecurityProtocolType]::Tls13
} catch {
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
}

# -----------------------------------------------------------------------------
# Directory & Logging Setup
# -----------------------------------------------------------------------------
$LogsDir       = Join-Path $OutDir 'logs'
$RtProbeOutDir = Join-Path $OutDir 'vulkan_rt'
$SmokeOutDir   = Join-Path $OutDir 'window_smoke'
$DownloadsDir  = Join-Path $WorkDir '_downloads'
$RepoDir       = Join-Path $WorkDir 'nomos'
$ReportPath    = Join-Path $OutDir 'windows_nvidia_report.json'

foreach ($d in @($WorkDir, $OutDir, $LogsDir, $RtProbeOutDir, $SmokeOutDir, $DownloadsDir, $StreamlineDir)) {
    New-Item -ItemType Directory -Force -Path $d | Out-Null
}

function Write-Section {
    param([string]$Title)
    $ts = (Get-Date).ToUniversalTime().ToString('HH:mm:ssZ')
    Write-Host ""
    Write-Host "========================================================================"
    Write-Host "[$ts] $Title"
    Write-Host "========================================================================"
}

function Write-Info {
    param([string]$Message)
    $ts = (Get-Date).ToUniversalTime().ToString('HH:mm:ssZ')
    Write-Host "[$ts] $Message"
}

function Write-WarnLine {
    param([string]$Message)
    $ts = (Get-Date).ToUniversalTime().ToString('HH:mm:ssZ')
    Write-Host "[$ts][WARN] $Message"
}

function Add-ToPathIfExists {
    param([string]$Dir)
    if ($Dir -and (Test-Path $Dir)) {
        $parts = $env:PATH -split ';'
        if ($parts -notcontains $Dir) {
            $env:PATH = "$Dir;$env:PATH"
        }
    }
}

function Refresh-SessionPath {
    $machinePath = [Environment]::GetEnvironmentVariable('Path', 'Machine')
    $userPath    = [Environment]::GetEnvironmentVariable('Path', 'User')
    $combined = @($userPath, $machinePath) | Where-Object { $_ } | ForEach-Object { $_ }
    if ($combined.Count -gt 0) {
        $env:PATH = ($combined -join ';')
    }
    Add-ToPathIfExists (Join-Path $env:USERPROFILE '.cargo\bin')
    Add-ToPathIfExists 'C:\Program Files\Git\cmd'
    Add-ToPathIfExists 'C:\Program Files\Git\bin'
    Add-ToPathIfExists 'C:\Program Files\NVIDIA Corporation\NVSMI'
    Add-ToPathIfExists $StreamlineDir
    if (Test-Path 'C:\VulkanSDK') {
        $latestVk = Get-ChildItem -Path 'C:\VulkanSDK' -Directory -ErrorAction SilentlyContinue |
            Sort-Object Name -Descending | Select-Object -First 1
        if ($latestVk) {
            $vkBin = Join-Path $latestVk.FullName 'Bin'
            Add-ToPathIfExists $vkBin
            $env:VULKAN_SDK = $latestVk.FullName
        }
    }
}

function Find-Executable {
    param([string[]]$Candidates)
    foreach ($c in $Candidates) {
        if (-not $c) { continue }
        if (Test-Path $c) { return $c }
        $cmd = Get-Command $c -ErrorAction SilentlyContinue
        if ($cmd) { return $cmd.Source }
    }
    return $null
}

function Invoke-LoggedStep {
    param(
        [string]$Name,
        [string]$Exe,
        [string[]]$Arguments,
        [string]$WorkingDir = $RepoDir,
        [string]$LogFileName = '',
        [switch]$Optional
    )

    if (-not $LogFileName) {
        $safeName = ($Name -replace '[^a-zA-Z0-9_-]', '_')
        $LogFileName = "$safeName.log"
    }
    $logPath = Join-Path $LogsDir $LogFileName
    $cmdDisplay = "$Exe $($Arguments -join ' ')"
    Write-Info "Running [$Name]: $cmdDisplay"

    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $exitCode = -1
    $outputLines = @()
    $pushed = $false
    try {
        if ($WorkingDir -and (Test-Path $WorkingDir)) {
            Push-Location $WorkingDir
            $pushed = $true
        }
        # Array splatting passes '--' literally in both Windows PowerShell 5.1 and PowerShell 7+.
        $outputLines = & $Exe @Arguments 2>&1 | ForEach-Object {
            $lineStr = $_.ToString()
            Write-Host $lineStr
            $lineStr
        }
        $exitCode = $LASTEXITCODE
        if ($null -eq $exitCode) { $exitCode = 0 }
    } catch {
        $errLine = "EXCEPTION: $($_.Exception.Message)"
        Write-Host $errLine
        $outputLines = @($outputLines) + @($errLine)
        $exitCode = 1
    } finally {
        if ($pushed) { Pop-Location }
        $sw.Stop()
    }

    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($logPath, ($outputLines -join "`n"), $utf8NoBom)

    $status = if ($exitCode -eq 0) { 'pass' } elseif ($Optional) { 'warn' } else { 'fail' }
    Write-Info ("Finished [{0}] -> status={1} exit_code={2} duration={3:N1}s" -f $Name, $status, $exitCode, $sw.Elapsed.TotalSeconds)

    return [PSCustomObject]@{
        name         = $Name
        command      = $cmdDisplay
        status       = $status
        exit_code    = [int]$exitCode
        duration_sec = [math]::Round($sw.Elapsed.TotalSeconds, 2)
        log_file     = $logPath
        output_text  = ($outputLines -join "`n")
        note         = ''
    }
}

# -----------------------------------------------------------------------------
# Stage 1: NVIDIA GRID / vWS Graphics Driver & Vulkan ICD Verification
# -----------------------------------------------------------------------------
Write-Section 'Stage 1/5: NVIDIA GRID/vWS Driver & Vulkan ICD Registry Check'
Refresh-SessionPath

function Get-VulkanIcdEntries {
    $entries = @()
    $regPath = 'HKLM:\SOFTWARE\Khronos\Vulkan\Drivers'
    if (Test-Path $regPath) {
        $props = Get-ItemProperty -Path $regPath -ErrorAction SilentlyContinue
        if ($props) {
            foreach ($p in $props.PSObject.Properties) {
                if ($p.Name -notmatch '^PS(Path|ParentPath|ChildName|Drive|Provider)$') {
                    $entries += [PSCustomObject]@{
                        path     = $p.Name
                        disabled = [int]$p.Value
                    }
                }
            }
        }
    }
    return $entries
}

$nvidiaSmi = Find-Executable @(
    'nvidia-smi',
    'C:\Windows\System32\nvidia-smi.exe',
    'C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe'
)

$nvidiaSmiOk = $false
if ($nvidiaSmi) {
    & $nvidiaSmi --query-gpu=name,driver_version,memory.total --format=csv,noheader | Out-Null
    if ($LASTEXITCODE -eq 0) { $nvidiaSmiOk = $true }
}

if (-not $nvidiaSmiOk -and -not $SkipDriverInstall) {
    Write-WarnLine 'nvidia-smi not yet active; attempting idempotent NVIDIA GRID/vWS driver install...'
    $installed = $false

    # Primary: Google Cloud official install_gpu_driver.ps1 helper (GRID/vWS driver from compute-gpu-installation-*)
    try {
        $gcpScript = Join-Path $DownloadsDir 'install_gpu_driver.ps1'
        Write-Info 'Downloading & running GCP official install_gpu_driver.ps1 (NVIDIA GRID/vWS driver)...'
        Invoke-WebRequest -UseBasicParsing `
            -Uri 'https://raw.githubusercontent.com/GoogleCloudPlatform/compute-gpu-installation/main/windows/install_gpu_driver.ps1' `
            -OutFile $gcpScript -TimeoutSec 60
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $gcpScript
        Refresh-SessionPath
        $smiPost = Find-Executable @(
            'nvidia-smi',
            'C:\Windows\System32\nvidia-smi.exe',
            'C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe'
        )
        if ($smiPost) {
            & $smiPost --query-gpu=name,driver_version,memory.total --format=csv,noheader | Out-Null
            if ($LASTEXITCODE -eq 0) { $installed = $true }
        }
    } catch {
        Write-WarnLine "GCP official install_gpu_driver.ps1 failed: $($_.Exception.Message)"
    }

    # Secondary: Verified Google Cloud public GRID DCH installer (SHA256 pinned)
    if (-not $installed) {
        try {
            $driverUrl = 'https://storage.googleapis.com/compute-gpu-installation-us/windows/596.86_grid_win10_win11_server2022_server_2025_dch_64bit_international.exe'
            $expectedHash = '4b926d9e8f6ba1f391da436a1724e1d104081d6ea6a9604c77738caa201a9627'
            $driverExe = Join-Path $DownloadsDir 'nvidia_grid_vws_driver.exe'
            Write-Info "Falling back to verified GCP GRID DCH installer: $driverUrl"
            Invoke-WebRequest -UseBasicParsing -Uri $driverUrl -OutFile $driverExe -TimeoutSec 600
            $actualHash = (Get-FileHash -Path $driverExe -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($actualHash -ne $expectedHash) {
                Remove-Item -Path $driverExe -Force -ErrorAction SilentlyContinue
                throw "GRID driver SHA256 mismatch: expected=$expectedHash actual=$actualHash"
            }
            $proc = Start-Process -FilePath $driverExe -ArgumentList '/s', '/n' -Wait -PassThru
            Write-Info "GRID DCH installer exited with code $($proc.ExitCode)"
            if ($proc.ExitCode -eq 0 -or $proc.ExitCode -eq 3010) { $installed = $true }
            Remove-Item -Path $driverExe -Force -ErrorAction SilentlyContinue
        } catch {
            Write-WarnLine "Verified GCP GRID DCH driver fallback failed: $($_.Exception.Message)"
        }
    }

    Refresh-SessionPath
    $nvidiaSmi = Find-Executable @(
        'nvidia-smi',
        'C:\Windows\System32\nvidia-smi.exe',
        'C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe'
    )
}

$vkIcdEntries = Get-VulkanIcdEntries
$nvVkIcdRegistered = ($vkIcdEntries | Where-Object { $_.path -match 'nv-vk64\.json' -and $_.disabled -eq 0 }).Count -gt 0
Write-Info ("NVIDIA Vulkan ICD registered in HKLM:\SOFTWARE\Khronos\Vulkan\Drivers: {0} (total entries={1})" -f $nvVkIcdRegistered, $vkIcdEntries.Count)
if (-not $nvVkIcdRegistered) {
    $nvJson = 'C:\Windows\System32\nv-vk64.json'
    if (Test-Path $nvJson) {
        Write-Info "Found $nvJson on disk; registering Vulkan ICD entry..."
        New-Item -Path 'HKLM:\SOFTWARE\Khronos\Vulkan\Drivers' -Force | Out-Null
        New-ItemProperty -Path 'HKLM:\SOFTWARE\Khronos\Vulkan\Drivers' -Name $nvJson -Value 0 -PropertyType DWord -Force | Out-Null
        $vkIcdEntries = Get-VulkanIcdEntries
        $nvVkIcdRegistered = $true
    }
}

# -----------------------------------------------------------------------------
# Stage 2: LunarG Vulkan Runtime / SDK (`vulkaninfo --summary`)
# -----------------------------------------------------------------------------
Write-Section 'Stage 2/5: LunarG Vulkan Runtime / SDK Check'
Refresh-SessionPath
$vulkanInfoExe = Find-Executable @('vulkaninfo', 'vulkaninfoSDK')

if (-not $vulkanInfoExe -and -not $SkipToolchainInstall) {
    try {
        $vkVer = '1.4.309.0'
        try {
            $fetchedVer = (Invoke-WebRequest -UseBasicParsing -Uri 'https://vulkan.lunarg.com/sdk/latest/windows.txt' -TimeoutSec 30).Content.Trim()
            if ($fetchedVer -match '^\d+\.\d+\.\d+\.\d+$') { $vkVer = $fetchedVer }
        } catch {
            Write-WarnLine "Using pinned LunarG Vulkan SDK version $vkVer (latest lookup failed)."
        }
        $vkInstaller = Join-Path $DownloadsDir "VulkanSDK-$vkVer-Installer.exe"
        $vkUrl = "https://sdk.lunarg.com/sdk/download/$vkVer/windows/VulkanSDK-$vkVer-Installer.exe"
        Write-Info "Downloading LunarG Vulkan SDK $vkVer from $vkUrl..."
        Invoke-WebRequest -UseBasicParsing -Uri $vkUrl -OutFile $vkInstaller -TimeoutSec 600
        Write-Info 'Installing LunarG Vulkan SDK silently...'
        $proc = Start-Process -FilePath $vkInstaller `
            -ArgumentList '--accept-licenses', '--default-answer', '--confirm-command', 'install' `
            -Wait -PassThru
        Write-Info "Vulkan SDK installer exit code: $($proc.ExitCode)"
    } catch {
        Write-WarnLine "LunarG Vulkan SDK install error: $($_.Exception.Message)"
    }
    Refresh-SessionPath
    $vulkanInfoExe = Find-Executable @('vulkaninfo', 'vulkaninfoSDK')
}
Write-Info "vulkaninfo path: $(if ($vulkanInfoExe) { $vulkanInfoExe } else { '<not found>' })"

# -----------------------------------------------------------------------------
# Stage 3: Git + Visual Studio Build Tools (VCTools) + Rustup (MSVC + WASM32)
# -----------------------------------------------------------------------------
Write-Section 'Stage 3/5: Git, Visual Studio Build Tools (VCTools) & Rustup Toolchain'
Refresh-SessionPath

# 3a. Git for Windows
$gitExe = Find-Executable @('git', 'C:\Program Files\Git\cmd\git.exe')
if (-not $gitExe -and -not $SkipToolchainInstall) {
    Write-Info 'Installing Git for Windows...'
    try {
        $gitRel = Invoke-RestMethod -UseBasicParsing `
            -Uri 'https://api.github.com/repos/git-for-windows/git/releases/latest' `
            -Headers @{ 'User-Agent' = 'nomos-win-verify' } -TimeoutSec 60
        $gitAsset = $gitRel.assets |
            Where-Object { $_.name -match '^Git-.*-64-bit\.exe$' } |
            Select-Object -First 1
        if ($gitAsset) {
            $gitInstaller = Join-Path $DownloadsDir $gitAsset.name
            Invoke-WebRequest -UseBasicParsing -Uri $gitAsset.browser_download_url -OutFile $gitInstaller -TimeoutSec 300
            $proc = Start-Process -FilePath $gitInstaller `
                -ArgumentList '/VERYSILENT', '/NORESTART', '/NOCANCEL', '/SP-' -Wait -PassThru
            Write-Info "Git installer exit code: $($proc.ExitCode)"
        }
    } catch {
        Write-WarnLine "Git install error: $($_.Exception.Message)"
    }
    Refresh-SessionPath
    $gitExe = Find-Executable @('git', 'C:\Program Files\Git\cmd\git.exe')
}
if (-not $gitExe) {
    throw 'Git executable not found after installation attempt.'
}
Write-Info "Git: $(& $gitExe --version)"

# 3b. Visual Studio Build Tools (VCTools C++ linker for x86_64-pc-windows-msvc)
function Test-VcToolsInstalled {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path $vswhere) {
        $found = & $vswhere -latest -products * `
            -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
            -property installationPath 2>$null
        if ($found) { return $true }
    }
    return $false
}

if (-not (Test-VcToolsInstalled) -and -not $SkipToolchainInstall) {
    Write-Info 'Installing Visual Studio 2022 Build Tools (VCTools C++ linker)...'
    $vsExe = Join-Path $DownloadsDir 'vs_buildtools.exe'
    Invoke-WebRequest -UseBasicParsing -Uri 'https://aka.ms/vs/17/release/vs_buildtools.exe' -OutFile $vsExe -TimeoutSec 300
    $proc = Start-Process -FilePath $vsExe `
        -ArgumentList '--quiet', '--wait', '--norestart', '--nocache',
            '--add', 'Microsoft.VisualStudio.Workload.VCTools', '--includeRecommended' `
        -Wait -PassThru
    Write-Info "vs_buildtools.exe exit code: $($proc.ExitCode) (0 or 3010 = OK)"
    Refresh-SessionPath
} else {
    Write-Info 'Visual Studio VCTools C++ linker already installed.'
}

# 3c. Rustup (x86_64-pc-windows-msvc + wasm32-unknown-unknown + clippy)
$cargoExe  = Find-Executable @((Join-Path $env:USERPROFILE '.cargo\bin\cargo.exe'), 'cargo')
$rustupExe = Find-Executable @((Join-Path $env:USERPROFILE '.cargo\bin\rustup.exe'), 'rustup')

if ((-not $cargoExe -or -not $rustupExe) -and -not $SkipToolchainInstall) {
    Write-Info 'Installing Rustup (stable x86_64-pc-windows-msvc)...'
    $rustupInit = Join-Path $DownloadsDir 'rustup-init.exe'
    Invoke-WebRequest -UseBasicParsing -Uri 'https://win.rustup.rs/x86_64' -OutFile $rustupInit -TimeoutSec 300
    $proc = Start-Process -FilePath $rustupInit `
        -ArgumentList '-y', '--default-toolchain', 'stable', '--default-host', 'x86_64-pc-windows-msvc', '--profile', 'default' `
        -Wait -PassThru
    Write-Info "rustup-init.exe exit code: $($proc.ExitCode)"
    Refresh-SessionPath
    $cargoExe  = Find-Executable @((Join-Path $env:USERPROFILE '.cargo\bin\cargo.exe'), 'cargo')
    $rustupExe = Find-Executable @((Join-Path $env:USERPROFILE '.cargo\bin\rustup.exe'), 'rustup')
}
if (-not $cargoExe -or -not $rustupExe) {
    throw 'Rustup/Cargo not found after installation attempt.'
}

& $rustupExe target add wasm32-unknown-unknown | Out-Null
& $rustupExe component add clippy | Out-Null
Write-Info "Rustc : $(& (Join-Path (Split-Path $cargoExe) 'rustc.exe') --version)"
Write-Info "Cargo : $(& $cargoExe --version)"

# -----------------------------------------------------------------------------
# Stage 4: Official NVIDIA Streamline SDK (`NOMOS_STREAMLINE_DIR`)
# -----------------------------------------------------------------------------
Write-Section "Stage 4/5: Official NVIDIA Streamline SDK -> $StreamlineDir"
$interposerPath = Join-Path $StreamlineDir 'sl.interposer.dll'

if (-not (Test-Path $interposerPath)) {
    $releaseJson = $null
    $apiCandidates = @(
        'https://api.github.com/repos/NVIDIA-RTX/Streamline/releases/latest',
        'https://api.github.com/repos/NVIDIAGameWorks/Streamline/releases/latest'
    )
    foreach ($apiUrl in $apiCandidates) {
        try {
            Write-Info "Querying GitHub Streamline release API: $apiUrl"
            $releaseJson = Invoke-RestMethod -UseBasicParsing -Uri $apiUrl `
                -Headers @{ 'User-Agent' = 'nomos-win-verify' } -TimeoutSec 60
            if ($releaseJson -and $releaseJson.assets) { break }
        } catch {
            Write-WarnLine "Streamline API query failed ($apiUrl): $($_.Exception.Message)"
        }
    }

    if ($releaseJson -and $releaseJson.assets) {
        # Exclude ARM64/AArch64 bundles (GitHub lists streamline-sdk-*-aarch64.zip before x64 streamline-sdk-v*.zip).
        $zipAsset = $releaseJson.assets |
            Where-Object { $_.name -match 'streamline.*sdk.*\.zip$' -and $_.name -notmatch 'aarch64|arm64' } |
            Select-Object -First 1
        if (-not $zipAsset) {
            $zipAsset = $releaseJson.assets |
                Where-Object { $_.name -match '\.zip$' -and $_.name -notmatch 'aarch64|arm64' } |
                Select-Object -First 1
        }
        if ($zipAsset) {
            $slZip = Join-Path $DownloadsDir $zipAsset.name
            $slExtract = Join-Path $DownloadsDir 'streamline_extracted'
            Write-Info "Downloading NVIDIA Streamline SDK ($($releaseJson.tag_name)): $($zipAsset.browser_download_url)"
            Invoke-WebRequest -UseBasicParsing -Uri $zipAsset.browser_download_url -OutFile $slZip -TimeoutSec 600
            if (Test-Path $slExtract) { Remove-Item -Recurse -Force $slExtract }
            Expand-Archive -Path $slZip -DestinationPath $slExtract -Force

            # Locate x64 production binaries containing sl.interposer.dll
            $foundInterposer = Get-ChildItem -Path $slExtract -Recurse -Filter 'sl.interposer.dll' -ErrorAction SilentlyContinue |
                Where-Object { $_.FullName -match 'bin\\x64' -and $_.FullName -notmatch 'development' } |
                Select-Object -First 1
            if (-not $foundInterposer) {
                $foundInterposer = Get-ChildItem -Path $slExtract -Recurse -Filter 'sl.interposer.dll' -ErrorAction SilentlyContinue |
                    Select-Object -First 1
            }
            if ($foundInterposer) {
                $srcBinDir = $foundInterposer.DirectoryName
                Write-Info "Copying Streamline x64 DLLs from $srcBinDir -> $StreamlineDir..."
                Copy-Item -Path (Join-Path $srcBinDir '*.dll') -Destination $StreamlineDir -Force
            } else {
                Write-WarnLine 'Extracted Streamline zip did not contain sl.interposer.dll.'
            }
        }
    } else {
        Write-WarnLine 'Could not fetch Streamline SDK release metadata; BuiltinVulkanTemporalCompute fallback remains active.'
    }
} else {
    Write-Info "NVIDIA Streamline SDK already staged at $StreamlineDir."
}

$env:NOMOS_STREAMLINE_DIR = $StreamlineDir
try {
    [Environment]::SetEnvironmentVariable('NOMOS_STREAMLINE_DIR', $StreamlineDir, 'Machine')
} catch {
    Write-WarnLine "Could not persist machine-level NOMOS_STREAMLINE_DIR: $($_.Exception.Message)"
}
Add-ToPathIfExists $StreamlineDir

$expectedSlDlls = @('sl.interposer.dll', 'sl.dlss_d.dll', 'sl.dlss.dll', 'sl.dlss_g.dll')
$slDllStatus = [ordered]@{}
foreach ($dll in $expectedSlDlls) {
    $exists = Test-Path (Join-Path $StreamlineDir $dll)
    $slDllStatus[$dll] = $exists
    Write-Info ("  Streamline DLL {0,-20} : {1}" -f $dll, $(if ($exists) { 'PRESENT' } else { 'absent' }))
}
$allSlDlls = @(Get-ChildItem -Path $StreamlineDir -Filter '*.dll' -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Name)

# -----------------------------------------------------------------------------
# Stage 5: Clone/Update Nomos Repo, Probe GPU/Vulkan & Run Full Verification
# -----------------------------------------------------------------------------
Write-Section "Stage 5/5: Clone/Update Nomos & Execute Windows NVIDIA Verification Suite"

if (Test-Path (Join-Path $RepoDir '.git')) {
    Write-Info "Updating existing repository at $RepoDir (branch=$Branch)..."
    & $gitExe -C $RepoDir fetch --all --prune
    & $gitExe -C $RepoDir checkout $Branch
    & $gitExe -C $RepoDir reset --hard "origin/$Branch"
} else {
    if (Test-Path $RepoDir) { Remove-Item -Recurse -Force $RepoDir }
    Write-Info "Cloning $RepoUrl (branch=$Branch) -> $RepoDir..."
    & $gitExe clone --branch $Branch --single-branch $RepoUrl $RepoDir
}
$gitCommit = (& $gitExe -C $RepoDir rev-parse HEAD).Trim()
Write-Info "Checked out commit: $gitCommit"

# 5a. Hardware GPU & Vulkan 1.4 Extension Telemetry
$gpuName      = ''
$gpuDriver    = ''
$gpuMemTotal  = ''
$smiAvailable = $false

if ($nvidiaSmi) {
    $smiRaw = (& $nvidiaSmi 2>&1 | Out-String)
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText((Join-Path $OutDir 'nvidia_smi.txt'), $smiRaw, $utf8NoBom)
    Write-Host $smiRaw

    $csvLine = (& $nvidiaSmi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>$null | Select-Object -First 1)
    if ($csvLine) {
        $smiAvailable = $true
        $cols = $csvLine -split ','
        if ($cols.Count -ge 1) { $gpuName     = $cols[0].Trim() }
        if ($cols.Count -ge 2) { $gpuDriver   = $cols[1].Trim() }
        if ($cols.Count -ge 3) { $gpuMemTotal = $cols[2].Trim() }
    }
}

$vkSummaryText = ''
$vkFullText    = ''
$vkApiVersion  = ''
$vkSupports14  = $false
$vkExtMap      = [ordered]@{
    VK_KHR_ray_query                     = $false
    VK_KHR_acceleration_structure        = $false
    VK_NV_cluster_acceleration_structure = $false
    VK_EXT_mesh_shader                   = $false
    VK_NV_ray_tracing_invocation_reorder = $false
    VK_EXT_opacity_micromap              = $false
    VK_NV_ray_tracing_motion_blur        = $false
    VK_NV_ray_tracing_linear_swept_spheres = $false
    VK_KHR_cooperative_matrix            = $false
    VK_NV_cooperative_matrix2            = $false
    VK_NV_cooperative_vector             = $false
    VK_KHR_synchronization2              = $false
    VK_EXT_descriptor_indexing           = $false
}

if ($vulkanInfoExe) {
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    $vkSummaryText = (& $vulkanInfoExe --summary 2>&1 | Out-String)
    [System.IO.File]::WriteAllText((Join-Path $OutDir 'vulkaninfo_summary.txt'), $vkSummaryText, $utf8NoBom)
    Write-Host $vkSummaryText

    $vkFullText = (& $vulkanInfoExe 2>&1 | Out-String)
    [System.IO.File]::WriteAllText((Join-Path $OutDir 'vulkaninfo_full.txt'), $vkFullText, $utf8NoBom)

    if ($vkSummaryText -match 'apiVersion\s*=\s*([0-9]+\.[0-9]+\.[0-9]+)') {
        $vkApiVersion = $Matches[1]
        $verParts = $vkApiVersion -split '\.'
        if ($verParts.Count -ge 2) {
            $maj = [int]$verParts[0]
            $min = [int]$verParts[1]
            $vkSupports14 = ($maj -gt 1) -or ($maj -eq 1 -and $min -ge 4)
        }
    }
    foreach ($extName in @($vkExtMap.Keys)) {
        if ($vkFullText -match [regex]::Escape($extName)) {
            $vkExtMap[$extName] = $true
        }
    }
    Write-Info ("Vulkan apiVersion={0} (1.4+={1}) | ray_query={2} | nv_clas={3} | mesh_shader={4} | coop_matrix={5}" -f `
        $vkApiVersion, $vkSupports14, `
        $vkExtMap['VK_KHR_ray_query'], `
        $vkExtMap['VK_NV_cluster_acceleration_structure'], `
        $vkExtMap['VK_EXT_mesh_shader'], `
        $vkExtMap['VK_KHR_cooperative_matrix'])
} else {
    Write-WarnLine 'vulkaninfo not available; Vulkan extension probing skipped.'
}

# 5b. Run Full Nomos Cargo + NVIDIA GPU Verification Commands
$steps = New-Object System.Collections.ArrayList

$stepTest = Invoke-LoggedStep -Name 'cargo_test_workspace' -Exe $cargoExe `
    -Arguments @('test', '--workspace') -LogFileName '01_cargo_test_workspace.log'
[void]$steps.Add($stepTest)

# Also run dedicated vulkan_hw_rt test with --nocapture if present so GPU RT telemetry is logged verbatim
if (Test-Path (Join-Path $RepoDir 'crates\nomos_rhi\tests\vulkan_hw_rt.rs')) {
    $stepVkRtTest = Invoke-LoggedStep -Name 'cargo_test_vulkan_hw_rt' -Exe $cargoExe `
        -Arguments @('test', '-p', 'nomos_rhi', '--test', 'vulkan_hw_rt', '--', '--nocapture') `
        -LogFileName '01b_vulkan_hw_rt_gpu_test.log'
    [void]$steps.Add($stepVkRtTest)
}

$stepClippy = Invoke-LoggedStep -Name 'cargo_clippy_workspace' -Exe $cargoExe `
    -Arguments @('clippy', '--workspace', '--all-targets', '--', '-D', 'warnings') `
    -LogFileName '02_cargo_clippy.log'
[void]$steps.Add($stepClippy)

$stepWasmGuest = Invoke-LoggedStep -Name 'build_wasm_parity_guest' -Exe $cargoExe `
    -Arguments @('build', '-p', 'wasm_parity_guest', '--target', 'wasm32-unknown-unknown') `
    -LogFileName '03_build_wasm_parity_guest.log'
[void]$steps.Add($stepWasmGuest)

$stepParity = Invoke-LoggedStep -Name 'nomos_cli_parity' -Exe $cargoExe `
    -Arguments @('run', '-p', 'nomos_cli', '--', 'parity') `
    -LogFileName '04_nomos_parity.log'
$parityHash = ''
if ($stepParity.output_text -match 'combined_trajectory_blake3[\s\S]*?native\s*:\s*([0-9a-f]{64})') {
    $parityHash = $Matches[1]
}
$parityGoldenMatch = $parityHash.StartsWith('46a045403b2a0132')
if ($stepParity.status -eq 'pass' -and -not $parityGoldenMatch) {
    $stepParity.note = "Parity command succeeded, but combined_trajectory_blake3='$parityHash' did not match macOS ARM64 golden prefix 46a045403b2a0132."
}
[void]$steps.Add($stepParity)

$stepDoctor = Invoke-LoggedStep -Name 'nomos_cli_doctor' -Exe $cargoExe `
    -Arguments @('run', '-p', 'nomos_cli', '--', 'doctor') `
    -LogFileName '05_nomos_doctor.log'
[void]$steps.Add($stepDoctor)

$stepRtProbe = Invoke-LoggedStep -Name 'nomos_cli_rt_probe' -Exe $cargoExe `
    -Arguments @('run', '-p', 'nomos_cli', '--', 'rt-probe', '--out', $RtProbeOutDir) `
    -LogFileName '06_nomos_rt_probe.log'
[void]$steps.Add($stepRtProbe)

$RtCompareOutDir = Join-Path $OutDir 'vulkan_rt_compare'
New-Item -ItemType Directory -Force -Path $RtCompareOutDir | Out-Null
$stepRtCompareHeavy = Invoke-LoggedStep -Name 'nomos_cli_rt_probe_compare_heavy' -Exe $cargoExe `
    -Arguments @('run', '-p', 'nomos_cli', '--', 'rt-probe', '--pipeline', 'compare-heavy', '--out', $RtCompareOutDir) `
    -LogFileName '06b_nomos_rt_probe_compare_heavy.log'
[void]$steps.Add($stepRtCompareHeavy)

# Offscreen Vulkan 1.4 HW RT + HUD smoke capture (--headless-rt works cleanly in headless SSH sessions)
$stepPlayerSmoke = Invoke-LoggedStep -Name 'nomos_player_smoke_rt' -Exe $cargoExe `
    -Arguments @('run', '-p', 'nomos_player', '--', '--smoke-rt', '--headless-rt', '--capture-dir', $SmokeOutDir) `
    -LogFileName '07_nomos_player_smoke_rt.log'

if ($stepPlayerSmoke.exit_code -ne 0) {
    $stepPlayerSmoke.note = 'nomos_player --smoke-rt --headless-rt returned non-zero (see 07_nomos_player_smoke_rt.log).'
}
[void]$steps.Add($stepPlayerSmoke)

$stepNetProbe = Invoke-LoggedStep -Name 'nomos_cli_net_probe' -Exe $cargoExe `
    -Arguments @('run', '-p', 'nomos_cli', '--', 'net-probe') `
    -LogFileName '08_nomos_net_probe.log'
[void]$steps.Add($stepNetProbe)

$stepCook = Invoke-LoggedStep -Name 'nomos_cli_cook' -Exe $cargoExe `
    -Arguments @('run', '-p', 'nomos_cli', '--', 'cook') `
    -LogFileName '09_nomos_cook.log'
[void]$steps.Add($stepCook)

# -----------------------------------------------------------------------------
# Inventory Rendered PNG Artifacts & Emit Structured JSON Report
# -----------------------------------------------------------------------------
Write-Section "Writing Structured Report -> $ReportPath"

$expectedPngNames = @(
    'rt_noisy_1spp.png',
    'rt_denoised.png',
    'rt_cutaway_zero_leak.png',
    '05_qinghe_vulkan_hw_rt.png',
    '06_qinghe_vulkan_hw_rt_cutaway.png'
)

$allFoundPngs = @(Get-ChildItem -Path $OutDir -Recurse -Filter '*.png' -ErrorAction SilentlyContinue)
$expectedPngReport = [ordered]@{}
foreach ($pngName in $expectedPngNames) {
    $match = $allFoundPngs | Where-Object { $_.Name -eq $pngName } | Select-Object -First 1
    if ($match) {
        $expectedPngReport[$pngName] = [ordered]@{
            exists = $true
            path   = $match.FullName
            bytes  = [int64]$match.Length
        }
    } else {
        $expectedPngReport[$pngName] = [ordered]@{
            exists = $false
            path   = ''
            bytes  = 0
        }
    }
}

$allPngList = @()
foreach ($f in $allFoundPngs) {
    $allPngList += [ordered]@{
        name  = $f.Name
        path  = $f.FullName
        bytes = [int64]$f.Length
    }
}

$requiredStepNames = @(
    'cargo_test_workspace',
    'cargo_test_vulkan_hw_rt',
    'cargo_clippy_workspace',
    'build_wasm_parity_guest',
    'nomos_cli_parity',
    'nomos_cli_doctor',
    'nomos_cli_rt_probe',
    'nomos_cli_rt_probe_compare_heavy',
    'nomos_player_smoke_rt',
    'nomos_cli_net_probe',
    'nomos_cli_cook'
)

$overallPassed = $true
$serializedSteps = @()
foreach ($s in $steps) {
    if (($requiredStepNames -contains $s.name) -and ($s.status -ne 'pass')) {
        $overallPassed = $false
    }
    $serializedSteps += [ordered]@{
        name         = $s.name
        command      = $s.command
        status       = $s.status
        exit_code    = $s.exit_code
        duration_sec = $s.duration_sec
        log_file     = $s.log_file
        note         = $s.note
    }
}

$slLoadedLine = ''
$slQueryLine  = ''
$slDiagLine   = ''
$activePipelineLine = ''
if ($stepRtProbe.output_text -match '(?m)Streamline DLL Loaded / slInit\s*:\s*(.+)$') { $slLoadedLine = $Matches[1].Trim() }
if ($stepRtProbe.output_text -match '(?m)Streamline Feature Query\s*:\s*(.+)$') { $slQueryLine = $Matches[1].Trim() }
if ($stepRtProbe.output_text -match '(?m)Streamline Diagnostic\s*:\s*(.+)$') { $slDiagLine = $Matches[1].Trim() }
if ($stepRtProbe.output_text -match '(?m)Active VulkanRtPipelineMode\s*:\s*(.+)$') { $activePipelineLine = $Matches[1].Trim() }

$osInfo = Get-CimInstance Win32_OperatingSystem -ErrorAction SilentlyContinue
$report = [ordered]@{
    schema_version = '1.1'
    timestamp_utc  = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    host           = [ordered]@{
        hostname   = $env:COMPUTERNAME
        os_caption = if ($osInfo) { $osInfo.Caption } else { 'Windows' }
        os_version = if ($osInfo) { $osInfo.Version } else { '' }
        arch       = $env:PROCESSOR_ARCHITECTURE
    }
    git            = [ordered]@{
        repo   = $RepoUrl
        branch = $Branch
        commit = $gitCommit
    }
    nvidia_gpu     = [ordered]@{
        smi_available         = $smiAvailable
        name                  = $gpuName
        driver_version        = $gpuDriver
        memory_total          = $gpuMemTotal
        vulkan_icd_registered = $nvVkIcdRegistered
        vulkan_icd_entries    = $vkIcdEntries
    }
    vulkan         = [ordered]@{
        vulkaninfo_available = [bool]$vulkanInfoExe
        api_version          = $vkApiVersion
        supports_vulkan_1_4  = $vkSupports14
        extensions           = $vkExtMap
    }
    streamline_sdk = [ordered]@{
        env_nomos_streamline_dir = $env:NOMOS_STREAMLINE_DIR
        directory_exists         = (Test-Path $StreamlineDir)
        dlls                     = $slDllStatus
        all_dlls_found           = $allSlDlls
        runtime_probe            = [ordered]@{
            dll_loaded_and_sl_init = $slLoadedLine
            feature_query          = $slQueryLine
            diagnostic             = $slDiagLine
            active_pipeline_mode   = $activePipelineLine
        }
    }
    parity         = [ordered]@{
        passed                     = ($stepParity.status -eq 'pass')
        combined_trajectory_blake3 = $parityHash
        matches_macos_arm64_golden = $parityGoldenMatch
    }
    steps          = $serializedSteps
    artifacts      = [ordered]@{
        expected_pngs = $expectedPngReport
        all_pngs      = $allPngList
    }
    overall_passed = $overallPassed
}

$jsonText = $report | ConvertTo-Json -Depth 8
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText($ReportPath, $jsonText, $utf8NoBom)

Write-Info "Wrote report: $ReportPath"
$bundleZip = Join-Path $env:USERPROFILE 'nomos_out.zip'
try {
    if (Test-Path $bundleZip) { Remove-Item -Force $bundleZip }
    Compress-Archive -Path (Join-Path $OutDir '*') -DestinationPath $bundleZip -Force
    Write-Info "Packaged verification artifacts into $bundleZip"
} catch {
    Write-WarnLine "Compress-Archive failed: $($_.Exception.Message)"
}
Write-Info "Overall required verification passed: $overallPassed"

if ($overallPassed) {
    exit 0
} else {
    exit 1
}
