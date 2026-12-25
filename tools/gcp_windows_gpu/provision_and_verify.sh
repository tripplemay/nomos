#!/usr/bin/env bash
# =============================================================================
# Nomos Engine v2.0 — GCP Windows Server 2022 + NVIDIA GPU Automated Provision,
# Hardware Ray Tracing Verification & Unconditional Auto-Teardown Suite
# =============================================================================
#
# Safety guarantee:
#   By default, the created GPU VM and temporary SSH firewall rule are
#   UNCONDITIONALLY deleted via `trap cleanup EXIT INT TERM` when this script
#   finishes, fails, or is interrupted (Ctrl-C). Pass `--keep-vm` ONLY if you
#   explicitly intend to inspect the VM interactively afterwards.
#
# Bash 3.2+ compatible (works out-of-the-box on macOS /bin/bash and Linux).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WIN_VERIFY_PS1="${SCRIPT_DIR}/win_verify.ps1"

# -----------------------------------------------------------------------------
# Defaults
# -----------------------------------------------------------------------------
PROJECT="gen-lang-client-0229748590"
MACHINE="g2-standard-4"
PRIMARY_ZONE="us-central1-a"
FALLBACK_ZONES_CSV="us-east1-b,us-west1-b,asia-east1-a"
ACCELERATOR=""
REPO_URL="https://github.com/tripplemay/nomos.git"
BRANCH="main"
OUT_DIR="target/nomos_preview/gcp_windows_nvidia"
BOOT_DISK_SIZE="120GB"
BOOT_DISK_TYPE=""
SSH_TIMEOUT_SEC=1200
KEEP_VM=0
DRY_RUN=0
VM_NAME=""

# Runtime teardown state (tracked tightly for zero leaked billable resources)
RUN_ID="$(date -u +%Y%m%d-%H%M%S)-$$"
ACTIVE_ZONE=""
FW_RULE_NAME=""
FW_TAG=""
VM_CREATED=0
FW_RULE_CREATED=0
STARTUP_SCRIPT_TMP=""

# Expected proof PNG artifacts produced by win_verify.ps1
EXPECTED_PNGS=(
  "rt_noisy_1spp.png"
  "rt_denoised.png"
  "rt_cutaway_zero_leak.png"
  "05_qinghe_vulkan_hw_rt.png"
  "06_qinghe_vulkan_hw_rt_cutaway.png"
)

# -----------------------------------------------------------------------------
# Logging & Usage
# -----------------------------------------------------------------------------
log()  { printf '[gcp-win-gpu %s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
warn() { printf '[gcp-win-gpu %s][WARN] %s\n' "$(date -u +%H:%M:%S)" "$*" >&2; }
err()  { printf '[gcp-win-gpu %s][ERROR] %s\n' "$(date -u +%H:%M:%S)" "$*" >&2; }

usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Provisions a temporary Windows Server 2022 NVIDIA GPU VM on GCP, installs
NVIDIA GRID/vWS + Vulkan + Rust + Streamline SDK, runs the full Nomos Engine
Windows Vulkan 1.4 HW RT verification suite, downloads all rendered PNGs +
JSON report + logs, and UNCONDITIONALLY deletes the VM & firewall rule on exit.

Options:
  --project <id>           GCP project ID (default: ${PROJECT})
  --machine <type>         Machine type (default: ${MACHINE})
                             - g2-standard-4  : Built-in NVIDIA L4 Ada 24GB (~\$0.71/hr)
                             - g4-standard-6  : Built-in NVIDIA RTX PRO 6000 Blackwell 1/8 GPU (~\$0.65/hr)
                             - n1-standard-4  : Requires --accelerator (defaults to nvidia-tesla-t4-vws)
  --zone <zone>            Primary GCP zone (default: ${PRIMARY_ZONE})
  --fallback-zones <csv>   Comma-separated fallback zones (default: ${FALLBACK_ZONES_CSV})
  --accelerator <spec>     Explicit --accelerator (e.g. type=nvidia-tesla-t4-vws,count=1).
                           Auto-omitted for g2-standard-* / g4-standard-* (built-in GPUs);
                           auto-set to type=nvidia-tesla-t4-vws,count=1 for n1-*.
  --repo <url>             Git repository URL (default: ${REPO_URL})
  --branch <name>          Git branch/tag/SHA to verify (default: ${BRANCH})
  --out <dir>              Local artifact output directory (default: ${OUT_DIR})
  --vm-name <name>         Custom VM name (default: nomos-win-gpu-<timestamp>)
  --boot-disk-size <size>  Boot disk size (default: ${BOOT_DISK_SIZE})
  --boot-disk-type <type>  Boot disk type (default: pd-ssd; hyperdisk-balanced for g4-*)
  --ssh-timeout <sec>      Seconds to wait for Windows OpenSSH & driver init (default: ${SSH_TIMEOUT_SEC})
  --keep-vm                Keep VM & firewall rule after exit (OFF by default — CAUTION: ongoing GPU billing!)
  --dry-run                Validate inputs & print planned gcloud commands without creating resources
  -h, --help               Show this help message
EOF
}

# -----------------------------------------------------------------------------
# Argument Parsing
# -----------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
  case "$1" in
    --project)
      [[ $# -ge 2 ]] || { err "Missing value for --project"; exit 2; }
      PROJECT="$2"; shift 2 ;;
    --machine)
      [[ $# -ge 2 ]] || { err "Missing value for --machine"; exit 2; }
      MACHINE="$2"; shift 2 ;;
    --zone)
      [[ $# -ge 2 ]] || { err "Missing value for --zone"; exit 2; }
      PRIMARY_ZONE="$2"; shift 2 ;;
    --fallback-zones)
      [[ $# -ge 2 ]] || { err "Missing value for --fallback-zones"; exit 2; }
      FALLBACK_ZONES_CSV="$2"; shift 2 ;;
    --accelerator)
      [[ $# -ge 2 ]] || { err "Missing value for --accelerator"; exit 2; }
      ACCELERATOR="$2"; shift 2 ;;
    --repo)
      [[ $# -ge 2 ]] || { err "Missing value for --repo"; exit 2; }
      REPO_URL="$2"; shift 2 ;;
    --branch)
      [[ $# -ge 2 ]] || { err "Missing value for --branch"; exit 2; }
      BRANCH="$2"; shift 2 ;;
    --out)
      [[ $# -ge 2 ]] || { err "Missing value for --out"; exit 2; }
      OUT_DIR="$2"; shift 2 ;;
    --vm-name)
      [[ $# -ge 2 ]] || { err "Missing value for --vm-name"; exit 2; }
      VM_NAME="$2"; shift 2 ;;
    --boot-disk-size)
      [[ $# -ge 2 ]] || { err "Missing value for --boot-disk-size"; exit 2; }
      BOOT_DISK_SIZE="$2"; shift 2 ;;
    --boot-disk-type)
      [[ $# -ge 2 ]] || { err "Missing value for --boot-disk-type"; exit 2; }
      BOOT_DISK_TYPE="$2"; shift 2 ;;
    --ssh-timeout)
      [[ $# -ge 2 ]] || { err "Missing value for --ssh-timeout"; exit 2; }
      SSH_TIMEOUT_SEC="$2"; shift 2 ;;
    --keep-vm)
      KEEP_VM=1; shift ;;
    --dry-run)
      DRY_RUN=1; shift ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      err "Unknown argument: $1"
      usage
      exit 2 ;;
  esac
done

if [[ -z "${VM_NAME}" ]]; then
  # GCE instance names: lowercase letters, digits, hyphens, <= 63 chars.
  VM_NAME="nomos-win-gpu-${RUN_ID}"
fi
FW_TAG="nomos-win-ssh-${RUN_ID}"
FW_RULE_NAME="nomos-allow-ssh-${RUN_ID}"

# Default boot disk type: G4 requires Hyperdisk; G2 / N1 use pd-ssd.
if [[ -z "${BOOT_DISK_TYPE}" ]]; then
  case "${MACHINE}" in
    g4-*) BOOT_DISK_TYPE="hyperdisk-balanced" ;;
    *)    BOOT_DISK_TYPE="pd-ssd" ;;
  esac
fi

# Default accelerator attachment rules:
#   - g2-standard-* / g4-standard-*: built-in NVIDIA GPU (omit --accelerator unless user passed one)
#   - n1-*: explicit --accelerator required (default NVIDIA T4 vWS)
if [[ -z "${ACCELERATOR}" ]]; then
  case "${MACHINE}" in
    n1-*) ACCELERATOR="type=nvidia-tesla-t4-vws,count=1" ;;
    *)    ACCELERATOR="" ;;
  esac
fi

# -----------------------------------------------------------------------------
# Unconditional Cleanup Trap (VM + Temporary Firewall Rule + Temp Files)
# -----------------------------------------------------------------------------
# shellcheck disable=SC2329
cleanup() {
  local exit_code=$?
  trap - EXIT INT TERM

  echo ""
  log "Exit trap invoked (exit_code=${exit_code})."

  if [[ -n "${STARTUP_SCRIPT_TMP}" && -f "${STARTUP_SCRIPT_TMP}" ]]; then
    rm -f "${STARTUP_SCRIPT_TMP}" || true
  fi

  if [[ "${DRY_RUN}" -eq 1 ]]; then
    exit "${exit_code}"
  fi

  if [[ "${KEEP_VM}" -eq 1 ]]; then
    if [[ "${VM_CREATED}" -eq 1 || "${FW_RULE_CREATED}" -eq 1 ]]; then
      warn "--keep-vm is enabled: skipping automatic teardown (GPU billing continues!)."
      echo "  Run these commands when finished to stop charges:"
      if [[ "${VM_CREATED}" -eq 1 && -n "${ACTIVE_ZONE}" ]]; then
        echo "    gcloud compute instances delete \"${VM_NAME}\" --project=\"${PROJECT}\" --zone=\"${ACTIVE_ZONE}\" --quiet"
      fi
      if [[ "${FW_RULE_CREATED}" -eq 1 ]]; then
        echo "    gcloud compute firewall-rules delete \"${FW_RULE_NAME}\" --project=\"${PROJECT}\" --quiet"
      fi
    fi
  else
    if [[ "${VM_CREATED}" -eq 1 && -n "${ACTIVE_ZONE}" ]]; then
      log "Auto-teardown: deleting GPU VM '${VM_NAME}' in zone '${ACTIVE_ZONE}' (project=${PROJECT})..."
      if gcloud compute instances delete "${VM_NAME}" \
          --project="${PROJECT}" \
          --zone="${ACTIVE_ZONE}" \
          --quiet >/dev/null 2>&1; then
        log "Auto-teardown: VM '${VM_NAME}' deleted cleanly."
      else
        warn "VM delete returned non-zero (it may already be deleted). Double-check with:"
        warn "  gcloud compute instances list --project=\"${PROJECT}\" --filter=\"name=${VM_NAME}\""
      fi
    fi

    if [[ "${FW_RULE_CREATED}" -eq 1 ]]; then
      log "Auto-teardown: deleting temporary firewall rule '${FW_RULE_NAME}'..."
      if gcloud compute firewall-rules delete "${FW_RULE_NAME}" \
          --project="${PROJECT}" \
          --quiet >/dev/null 2>&1; then
        log "Auto-teardown: firewall rule '${FW_RULE_NAME}' deleted cleanly."
      else
        warn "Firewall delete returned non-zero. Verify with:"
        warn "  gcloud compute firewall-rules list --project=\"${PROJECT}\" --filter=\"name=${FW_RULE_NAME}\""
      fi
    fi
  fi

  exit "${exit_code}"
}

trap cleanup EXIT INT TERM

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
quota_metric_for_machine() {
  case "$1" in
    g2-*) echo "NVIDIA_L4_GPUS" ;;
    g4-*) echo "NVIDIA_RTX_PRO_6000" ;;
    n1-*)
      case "${ACCELERATOR}" in
        *t4*)   echo "NVIDIA_T4_GPUS" ;;
        *v100*) echo "NVIDIA_V100_GPUS" ;;
        *p4*)   echo "NVIDIA_P4_GPUS" ;;
        *p100*) echo "NVIDIA_P100_GPUS" ;;
        *l4*)   echo "NVIDIA_L4_GPUS" ;;
        *)      echo "NVIDIA_T4_GPUS" ;;
      esac
      ;;
    *) echo "GPUS_ALL_REGIONS" ;;
  esac
}

# Parses "<limit> <usage>" from gcloud value output and prints available headroom.
# Exits 0 if available >= 1, 1 if < 1, 2 if metric missing/unparseable.
check_quota_headroom() {
  local raw="$1"
  if [[ -z "${raw}" ]]; then
    return 2
  fi
  awk '
    NR == 1 {
      limit = $1 + 0.0
      usage = ($2 == "" ? 0.0 : $2 + 0.0)
      avail = limit - usage
      printf "%.1f (limit=%.1f, usage=%.1f)\n", avail, limit, usage
      if (avail >= 1.0) exit 0
      else exit 1
    }
    END { if (NR == 0) exit 2 }
  ' <<< "${raw}"
}

print_quota_remediation() {
  local metric="$1"
  local console_url="https://console.cloud.google.com/iam-admin/quotas?project=${PROJECT}"
  cat >&2 <<EOF

================================================================================
 GPU QUOTA BLOCKED FOR PROJECT: ${PROJECT}
================================================================================
 Required metrics for machine '${MACHINE}':
   1. Global   : GPUS_ALL_REGIONS >= 1
   2. Regional : ${metric} >= 1 (in at least one candidate region)

 Actionable Steps:
   1. Open GCP Console Quotas for project '${PROJECT}':
      ${console_url}
   2. Filter by "GPUS_ALL_REGIONS" and "${metric}" (or "NVIDIA").
   3. Select the target region(s) (e.g. us-central1, us-east1, us-west1, asia-east1),
      click "Edit Quotas", request limit >= 1, and submit.
   4. Alternatively, inspect live quotas from CLI:
      gcloud compute project-info describe --project="${PROJECT}" \\
        --flatten="quotas[]" --filter="quotas.metric=GPUS_ALL_REGIONS" \\
        --format="table(quotas.metric,quotas.limit,quotas.usage)"
      gcloud compute regions describe "${PRIMARY_ZONE%-*}" --project="${PROJECT}" \\
        --flatten="quotas[]" --filter="quotas.metric~NVIDIA" \\
        --format="table(quotas.metric,quotas.limit,quotas.usage)"
================================================================================
EOF
}

build_candidate_zones() {
  CANDIDATE_ZONES=("${PRIMARY_ZONE}")
  local old_ifs="${IFS}"
  IFS=','
  local z
  for z in ${FALLBACK_ZONES_CSV}; do
    z="$(printf '%s' "${z}" | tr -d '[:space:]')"
    [[ -n "${z}" ]] || continue
    local seen=0
    local existing
    for existing in "${CANDIDATE_ZONES[@]}"; do
      if [[ "${existing}" == "${z}" ]]; then
        seen=1
        break
      fi
    done
    if [[ "${seen}" -eq 0 ]]; then
      CANDIDATE_ZONES+=("${z}")
    fi
  done
  IFS="${old_ifs}"
}

write_windows_startup_script() {
  STARTUP_SCRIPT_TMP="$(mktemp "${TMPDIR:-/tmp}/nomos_win_startup.XXXXXX.ps1")"
  cat > "${STARTUP_SCRIPT_TMP}" <<'PS1_EOF'
# Nomos GCP Windows Server 2022 First-Boot Bootstrap Script
# Idempotently enables OpenSSH Server (gcloud compute ssh) + installs NVIDIA GRID/vWS driver.
$ErrorActionPreference = 'Continue'
$ProgressPreference = 'SilentlyContinue'

try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
} catch {}

$BootstrapDir = 'C:\nomos_bootstrap'
New-Item -ItemType Directory -Force -Path $BootstrapDir | Out-Null
$LogPath = Join-Path $BootstrapDir 'startup.log'

function Write-BootLog {
    param([string]$Message)
    $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ssZ'), $Message
    Add-Content -Path $LogPath -Value $line -ErrorAction SilentlyContinue
}

Write-BootLog "=== Nomos Windows GPU startup script starting ==="

# 1. Ensure GCP Windows SSH package + OpenSSH Server service + Firewall rule
try {
    $googet = Get-Command googet -ErrorAction SilentlyContinue
    if ($googet) {
        Write-BootLog "Ensuring google-compute-engine-ssh via googet..."
        & googet -noconfirm=true install google-compute-engine-ssh 2>&1 | Out-File -Append -FilePath $LogPath
    }
    $sshd = Get-Service -Name sshd -ErrorAction SilentlyContinue
    if (-not $sshd) {
        Write-BootLog "Installing OpenSSH.Server Windows Capability..."
        Add-WindowsCapability -Online -Name OpenSSH.Server~~~~0.0.1.0 2>&1 | Out-File -Append -FilePath $LogPath
    }
    Set-Service -Name sshd -StartupType Automatic -ErrorAction SilentlyContinue
    Start-Service -Name sshd -ErrorAction SilentlyContinue

    if (-not (Get-NetFirewallRule -Name 'OpenSSH-Server-In-TCP' -ErrorAction SilentlyContinue)) {
        New-NetFirewallRule -Name 'OpenSSH-Server-In-TCP' `
            -DisplayName 'OpenSSH Server (sshd)' `
            -Enabled True -Direction Inbound -Protocol TCP -Action Allow -LocalPort 22 | Out-Null
    }
    Write-BootLog ("sshd status: {0}" -f ((Get-Service -Name sshd -ErrorAction SilentlyContinue).Status))
} catch {
    Write-BootLog "OpenSSH setup error: $($_.Exception.Message)"
}

# 2. Ensure NVIDIA GRID / vWS Graphics Driver is installed (single-reboot guard)
$DriverFlag = Join-Path $BootstrapDir 'nvidia_driver_attempted.flag'
$RebootFlag = Join-Path $BootstrapDir 'rebooted_once.flag'
$ReadyFlag  = Join-Path $BootstrapDir 'ready.flag'

function Test-NvidiaSmi {
    $candidates = @(
        'C:\Windows\System32\nvidia-smi.exe',
        'C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe'
    )
    foreach ($p in $candidates) {
        if (Test-Path $p) {
            & $p --query-gpu=name,driver_version --format=csv,noheader 2>&1 | Out-File -Append -FilePath $LogPath
            if ($LASTEXITCODE -eq 0) { return $true }
        }
    }
    return $false
}

if ((Test-NvidiaSmi) -and (Test-Path 'C:\Windows\System32\nv-vk64.json')) {
    Write-BootLog "NVIDIA driver and Vulkan ICD already active."
} elseif (-not (Test-Path $DriverFlag)) {
    Set-Content -Path $DriverFlag -Value (Get-Date -Format 'o')
    Write-BootLog "Installing NVIDIA GRID/vWS driver for Windows Server 2022..."

    $installed = $false
    # Primary: Google Cloud official automated NVIDIA GRID/vWS Windows driver installer
    try {
        $gcpInstaller = Join-Path $BootstrapDir 'install_gpu_driver.ps1'
        Invoke-WebRequest -UseBasicParsing `
            -Uri 'https://raw.githubusercontent.com/GoogleCloudPlatform/compute-gpu-installation/main/windows/install_gpu_driver.ps1' `
            -OutFile $gcpInstaller -TimeoutSec 60
        Write-BootLog "Running GCP official install_gpu_driver.ps1..."
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $gcpInstaller 2>&1 | Out-File -Append -FilePath $LogPath
        if (Test-NvidiaSmi) {
            $installed = $true
        } else {
            Write-BootLog "GCP install_gpu_driver.ps1 completed without active nvidia-smi (exit=$LASTEXITCODE); checking fallback."
        }
    } catch {
        Write-BootLog "GCP install_gpu_driver.ps1 fallback notice: $($_.Exception.Message)"
    }

    # Secondary: Verified Google Cloud public GRID DCH installer (SHA256 pinned)
    if (-not $installed -and -not (Test-NvidiaSmi)) {
        try {
            $dlUrl = 'https://storage.googleapis.com/compute-gpu-installation-us/windows/596.86_grid_win10_win11_server2022_server_2025_dch_64bit_international.exe'
            $expectedHash = '4b926d9e8f6ba1f391da436a1724e1d104081d6ea6a9604c77738caa201a9627'
            $exePath = Join-Path $BootstrapDir 'nvidia_grid_driver.exe'
            Write-BootLog "Downloading verified GCP GRID DCH driver: $dlUrl"
            Invoke-WebRequest -UseBasicParsing -Uri $dlUrl -OutFile $exePath -TimeoutSec 600
            $actualHash = (Get-FileHash -Path $exePath -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($actualHash -ne $expectedHash) {
                Remove-Item -Path $exePath -Force -ErrorAction SilentlyContinue
                throw "GRID driver SHA256 mismatch: expected=$expectedHash actual=$actualHash"
            }
            Write-BootLog "SHA256 verified ($actualHash). Executing silent NVIDIA GRID DCH installer (/s /n)..."
            $proc = Start-Process -FilePath $exePath -ArgumentList '/s', '/n' -Wait -PassThru
            Write-BootLog "NVIDIA GRID DCH installer exit code: $($proc.ExitCode)"
            $installed = ($proc.ExitCode -eq 0 -or $proc.ExitCode -eq 3010)
            Remove-Item -Path $exePath -Force -ErrorAction SilentlyContinue
        } catch {
            Write-BootLog "GCP public GRID DCH driver download/install error: $($_.Exception.Message)"
        }
    }

    if ((-not (Test-NvidiaSmi) -or -not (Test-Path 'C:\Windows\System32\nv-vk64.json')) -and -not (Test-Path $RebootFlag)) {
        Set-Content -Path $RebootFlag -Value (Get-Date -Format 'o')
        Write-BootLog "Triggering one-time reboot to activate newly installed NVIDIA WDDM/Vulkan ICD driver..."
        Restart-Computer -Force
        exit 0
    }
}

Set-Content -Path $ReadyFlag -Value (Get-Date -Format 'o')
Write-BootLog "=== Nomos Windows GPU startup script complete (ready.flag written) ==="
PS1_EOF
}

# -----------------------------------------------------------------------------
# Preflight Checks
# -----------------------------------------------------------------------------
if [[ ! -f "${WIN_VERIFY_PS1}" ]]; then
  err "Missing verification script: ${WIN_VERIFY_PS1}"
  exit 1
fi

build_candidate_zones
QUOTA_METRIC="$(quota_metric_for_machine "${MACHINE}")"

log "Nomos GCP Windows NVIDIA GPU Verification Suite"
log "  Project         : ${PROJECT}"
log "  Machine         : ${MACHINE} (quota metric: ${QUOTA_METRIC})"
log "  Accelerator     : ${ACCELERATOR:-<built-in GPU>}"
log "  Boot Disk       : ${BOOT_DISK_SIZE} (${BOOT_DISK_TYPE})"
log "  Candidate Zones : ${CANDIDATE_ZONES[*]}"
log "  Repo / Branch   : ${REPO_URL} @ ${BRANCH}"
log "  Output Dir      : ${OUT_DIR}"
log "  VM Name         : ${VM_NAME}"
log "  Auto-Teardown   : $([[ "${KEEP_VM}" -eq 1 ]] && echo 'DISABLED (--keep-vm)' || echo 'ENABLED (trap cleanup EXIT)')"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  log "[dry-run] Skipping live gcloud calls. Planned VM create command:"
  echo "  gcloud compute instances create \"${VM_NAME}\" \\"
  echo "    --project=\"${PROJECT}\" \\"
  echo "    --zone=\"${PRIMARY_ZONE}\" \\"
  echo "    --machine-type=\"${MACHINE}\" \\"
  if [[ -n "${ACCELERATOR}" ]]; then
    echo "    --accelerator=\"${ACCELERATOR}\" \\"
  fi
  echo "    --image-project=windows-cloud \\"
  echo "    --image-family=windows-2022 \\"
  echo "    --maintenance-policy=TERMINATE \\"
  echo "    --enable-display-device \\"
  echo "    --boot-disk-size=\"${BOOT_DISK_SIZE}\" \\"
  echo "    --boot-disk-type=\"${BOOT_DISK_TYPE}\" \\"
  echo "    --tags=\"${FW_TAG}\" \\"
  echo "    --metadata=enable-windows-ssh=TRUE,sysprep-specialize-script-cmd=\"googet -noconfirm=true install google-compute-engine-ssh\" \\"
  echo "    --metadata-from-file=windows-startup-script-ps1=<generated.ps1>"
  exit 0
fi

# Preflight 1: Verify gcloud CLI installed & authenticated
log "Preflight 1/2: Checking gcloud CLI installation & authentication..."
if ! command -v gcloud >/dev/null 2>&1; then
  err "Google Cloud CLI ('gcloud') is not installed or not in PATH."
  err "Install from: https://cloud.google.com/sdk/docs/install"
  exit 1
fi

ACTIVE_ACCOUNT="$(gcloud auth list --filter="status:ACTIVE" --format="value(account)" 2>/dev/null | head -n 1 || true)"
if [[ -z "${ACTIVE_ACCOUNT}" ]]; then
  err "No active authenticated gcloud account found."
  err "Run: gcloud auth login && gcloud config set project ${PROJECT}"
  exit 1
fi
log "  Authenticated as: ${ACTIVE_ACCOUNT}"

# Preflight 2: Verify project access + Global & Regional GPU Quotas
log "Preflight 2/2: Checking global & regional GPU quotas in project '${PROJECT}'..."
GLOBAL_GPU_RAW="$(gcloud compute project-info describe \
  --project="${PROJECT}" \
  --format=json 2>/dev/null | python3 -c "
import sys, json
try:
    d = json.load(sys.stdin)
    for q in d.get('quotas', []):
        if q.get('metric') == 'GPUS_ALL_REGIONS':
            print(q.get('limit', 0), q.get('usage', 0))
            break
except Exception:
    pass
" || true)"

if [[ -n "${GLOBAL_GPU_RAW}" ]]; then
  if GLOBAL_HEADROOM="$(check_quota_headroom "${GLOBAL_GPU_RAW}")"; then
    log "  Global GPUS_ALL_REGIONS headroom: ${GLOBAL_HEADROOM}"
  else
    GLOBAL_STATUS=$?
    if [[ "${GLOBAL_STATUS}" -eq 1 ]]; then
      err "Global GPU quota GPUS_ALL_REGIONS has insufficient headroom: ${GLOBAL_HEADROOM}"
      print_quota_remediation "${QUOTA_METRIC}"
      exit 1
    fi
  fi
else
  warn "Could not read GPUS_ALL_REGIONS from project-info (verify Compute Engine API is enabled on ${PROJECT})."
fi

ELIGIBLE_ZONES=()
for zone in "${CANDIDATE_ZONES[@]}"; do
  region="${zone%-*}"
  REGIONAL_RAW="$(gcloud compute regions describe "${region}" \
    --project="${PROJECT}" \
    --format=json 2>/dev/null | python3 -c "
import sys, json
metric = sys.argv[1]
try:
    d = json.load(sys.stdin)
    for q in d.get('quotas', []):
        if q.get('metric') == metric:
            print(q.get('limit', 0), q.get('usage', 0))
            break
except Exception:
    pass
" "${QUOTA_METRIC}" || true)"

  if [[ -z "${REGIONAL_RAW}" ]]; then
    warn "  Zone ${zone} (region ${region}): quota metric '${QUOTA_METRIC}' not listed; keeping as fallback candidate."
    ELIGIBLE_ZONES+=("${zone}")
  else
    if HEADROOM="$(check_quota_headroom "${REGIONAL_RAW}")"; then
      log "  Zone ${zone} (region ${region}): ${QUOTA_METRIC} headroom = ${HEADROOM} [OK]"
      ELIGIBLE_ZONES+=("${zone}")
    else
      warn "  Zone ${zone} (region ${region}): ${QUOTA_METRIC} headroom = ${HEADROOM:-0.0} [INSUFFICIENT — skipping]"
    fi
  fi
done

if [[ "${#ELIGIBLE_ZONES[@]}" -eq 0 ]]; then
  err "Zero candidate zones have available '${QUOTA_METRIC}' quota in project '${PROJECT}'."
  print_quota_remediation "${QUOTA_METRIC}"
  exit 1
fi

# -----------------------------------------------------------------------------
# Create Temporary Firewall Rule & Windows Server 2022 NVIDIA GPU VM
# -----------------------------------------------------------------------------
mkdir -p "${OUT_DIR}"
write_windows_startup_script

log "Creating temporary SSH firewall rule '${FW_RULE_NAME}' (tag=${FW_TAG}, TCP:22)..."
FW_RULE_CREATED=1
gcloud compute firewall-rules create "${FW_RULE_NAME}" \
  --project="${PROJECT}" \
  --direction=INGRESS \
  --priority=1000 \
  --network=default \
  --action=ALLOW \
  --rules=tcp:22 \
  --source-ranges=0.0.0.0/0 \
  --target-tags="${FW_TAG}" \
  --description="Temporary Nomos Windows GPU verification SSH rule (${RUN_ID})" \
  --quiet >/dev/null

PROVISIONED=0
for zone in "${ELIGIBLE_ZONES[@]}"; do
  log "Attempting to create Windows Server 2022 GPU VM '${VM_NAME}' in zone '${zone}'..."
  ACTIVE_ZONE="${zone}"
  VM_CREATED=1

  CREATE_ARGS=(
    compute instances create "${VM_NAME}"
    "--project=${PROJECT}"
    "--zone=${zone}"
    "--machine-type=${MACHINE}"
    "--image-project=windows-cloud"
    "--image-family=windows-2022"
    "--maintenance-policy=TERMINATE"
    "--enable-display-device"
    "--boot-disk-size=${BOOT_DISK_SIZE}"
    "--boot-disk-type=${BOOT_DISK_TYPE}"
    "--tags=${FW_TAG}"
    "--scopes=https://www.googleapis.com/auth/devstorage.read_only,https://www.googleapis.com/auth/logging.write,https://www.googleapis.com/auth/monitoring.write"
    "--metadata=enable-windows-ssh=TRUE,sysprep-specialize-script-cmd=googet -noconfirm=true install google-compute-engine-ssh"
    "--metadata-from-file=windows-startup-script-ps1=${STARTUP_SCRIPT_TMP}"
    "--quiet"
  )
  if [[ -n "${ACCELERATOR}" ]]; then
    CREATE_ARGS+=("--accelerator=${ACCELERATOR}")
  fi

  CREATE_ERR_LOG="${OUT_DIR}/vm_create_${zone}.log"
  if gcloud "${CREATE_ARGS[@]}" > "${CREATE_ERR_LOG}" 2>&1; then
    log "VM '${VM_NAME}' created successfully in zone '${zone}'!"
    PROVISIONED=1
    break
  else
    VM_CREATED=0
    warn "Failed creating VM in zone '${zone}':"
    sed 's/^/    /' "${CREATE_ERR_LOG}" >&2 || true
    if grep -qiE "QUOTA_EXCEEDED|quota" "${CREATE_ERR_LOG}"; then
      warn "Quota error in '${zone}'; trying next fallback zone (if any)..."
    else
      warn "Zone stockout or error in '${zone}'; trying next fallback zone (if any)..."
    fi
  fi
done

if [[ "${PROVISIONED}" -ne 1 ]]; then
  err "Could not provision '${MACHINE}' in any candidate zone (${ELIGIBLE_ZONES[*]})."
  print_quota_remediation "${QUOTA_METRIC}"
  exit 1
fi

# -----------------------------------------------------------------------------
# Wait for Windows Server 2022 OpenSSH & Startup Script Readiness
# -----------------------------------------------------------------------------
log "Waiting for Windows OpenSSH & NVIDIA driver bootstrap (timeout=${SSH_TIMEOUT_SEC}s)..."
START_EPOCH="$(date +%s)"
SSH_READY=0
SSH_ATTEMPT=0
SSH_ERR_FILE="${OUT_DIR}/ssh_probe_last.err"

while true; do
  NOW_EPOCH="$(date +%s)"
  ELAPSED=$((NOW_EPOCH - START_EPOCH))
  if [[ "${ELAPSED}" -ge "${SSH_TIMEOUT_SEC}" ]]; then
    err "Timed out after ${SSH_TIMEOUT_SEC}s waiting for Windows OpenSSH / bootstrap readiness."
    if [[ -s "${SSH_ERR_FILE}" ]]; then
      err "Last SSH probe error: $(tail -n 3 "${SSH_ERR_FILE}" | tr '\n' ' ')"
    fi
    gcloud compute instances get-serial-port-output "${VM_NAME}" \
      --project="${PROJECT}" --zone="${ACTIVE_ZONE}" \
      > "${OUT_DIR}/vm_serial_console.log" 2>&1 || true
    exit 1
  fi

  SSH_ATTEMPT=$((SSH_ATTEMPT + 1))
  READY_OUT="$(gcloud compute ssh "${VM_NAME}" \
    --project="${PROJECT}" \
    --zone="${ACTIVE_ZONE}" \
    --quiet \
    --ssh-flag="-oConnectTimeout=10" \
    --ssh-flag="-oServerAliveInterval=10" \
    --ssh-flag="-oServerAliveCountMax=3" \
    --ssh-flag="-oBatchMode=yes" \
    --ssh-flag="-oStrictHostKeyChecking=no" \
    --ssh-flag="-oUserKnownHostsFile=/dev/null" \
    --command="powershell.exe -NoProfile -Command \"if (Test-Path 'C:\nomos_bootstrap\ready.flag') { 'NOMOS_BOOT_READY' } else { 'NOMOS_BOOT_PENDING' }\"" \
    2>"${SSH_ERR_FILE}" || true)"

  if [[ "${READY_OUT}" == *"NOMOS_BOOT_READY"* ]]; then
    log "Windows OpenSSH & NVIDIA bootstrap READY (${ELAPSED}s)."
    SSH_READY=1
    break
  elif [[ "${READY_OUT}" == *"NOMOS_BOOT_PENDING"* ]]; then
    log "  SSH reachable (${ELAPSED}s); waiting for startup script (NVIDIA GRID/vWS driver & single reboot)..."
  else
    log "  Waiting for Windows Sysprep + OpenSSH (${ELAPSED}s/${SSH_TIMEOUT_SEC}s)..."
    if (( SSH_ATTEMPT % 4 == 0 )) && [[ -s "${SSH_ERR_FILE}" ]]; then
      log "    Last SSH probe stderr: $(tail -n 1 "${SSH_ERR_FILE}")"
    fi
  fi
  sleep 15
done

if [[ "${SSH_READY}" -ne 1 ]]; then
  err "Windows VM failed to reach SSH ready state."
  exit 1
fi

# Give sshd a brief moment after reboot readiness probe before transferring scripts
sleep 5
log "Inspecting remote bootstrap log (tail)..."
gcloud compute ssh "${VM_NAME}" \
  --project="${PROJECT}" \
  --zone="${ACTIVE_ZONE}" \
  --quiet \
  --ssh-flag="-oConnectTimeout=15" \
  --ssh-flag="-oServerAliveInterval=15" \
  --ssh-flag="-oServerAliveCountMax=3" \
  --ssh-flag="-oStrictHostKeyChecking=no" \
  --ssh-flag="-oUserKnownHostsFile=/dev/null" \
  --command="powershell.exe -NoProfile -Command \"if (Test-Path 'C:\nomos_bootstrap\startup.log') { Get-Content 'C:\nomos_bootstrap\startup.log' -Tail 25 }; if (Test-Path 'C:\Windows\System32\nv-vk64.json') { 'NV_VK64_JSON=PRESENT' } else { 'NV_VK64_JSON=MISSING' }\"" \
  2>&1 | sed 's/^/  [boot] /' || true

# -----------------------------------------------------------------------------
# Upload win_verify.ps1 & Execute Full Windows NVIDIA Verification Suite
# -----------------------------------------------------------------------------
LOCAL_PS1_BYTES="$(wc -c < "${WIN_VERIFY_PS1}" | tr -d ' ')"
log "Uploading tools/gcp_windows_gpu/win_verify.ps1 (${LOCAL_PS1_BYTES} bytes) to remote user home..."
UPLOADED=0
for attempt in 1 2 3; do
  if gcloud compute scp "${WIN_VERIFY_PS1}" "${VM_NAME}:win_verify.ps1" \
      --project="${PROJECT}" \
      --zone="${ACTIVE_ZONE}" \
      --quiet \
      --scp-flag="-O" \
      --scp-flag="-oConnectTimeout=15" \
      --scp-flag="-oStrictHostKeyChecking=no" \
      --scp-flag="-oUserKnownHostsFile=/dev/null" 2>&1; then
    log "Uploaded win_verify.ps1 via legacy SCP (-O) on attempt ${attempt}."
    UPLOADED=1
    break
  fi
  warn "scp -O upload attempt ${attempt}/3 failed; retrying in 5s..."
  sleep 5
done

if [[ "${UPLOADED}" -ne 1 ]]; then
  log "Falling back to base64 upload over gcloud compute ssh..."
  REMOTE_UPLOAD_OUT="$(base64 < "${WIN_VERIFY_PS1}" | tr -d '\r\n' | gcloud compute ssh "${VM_NAME}" \
    --project="${PROJECT}" \
    --zone="${ACTIVE_ZONE}" \
    --quiet \
    --ssh-flag="-oConnectTimeout=15" \
    --ssh-flag="-oServerAliveInterval=15" \
    --ssh-flag="-oServerAliveCountMax=4" \
    --ssh-flag="-oStrictHostKeyChecking=no" \
    --ssh-flag="-oUserKnownHostsFile=/dev/null" \
    --command="powershell.exe -NoProfile -Command \"\$b=[Console]::In.ReadToEnd().Trim(); \$bytes=[Convert]::FromBase64String(\$b); \$dst=Join-Path \$env:USERPROFILE 'win_verify.ps1'; [IO.File]::WriteAllBytes(\$dst, \$bytes); Write-Output ('UPLOAD_BYTES=' + \$bytes.Length)\"" 2>&1)"
  echo "${REMOTE_UPLOAD_OUT}"
  if [[ "${REMOTE_UPLOAD_OUT}" == *"UPLOAD_BYTES=${LOCAL_PS1_BYTES}"* ]]; then
    log "Uploaded win_verify.ps1 cleanly via SSH base64 stream (${LOCAL_PS1_BYTES} bytes)."
    UPLOADED=1
  else
    err "Failed to upload win_verify.ps1 via both SCP (-O) and SSH base64 fallback."
    exit 1
  fi
fi

CONSOLE_LOG="${OUT_DIR}/win_verify_console.log"
log "Executing Windows NVIDIA GPU verification suite remotely (streaming to ${CONSOLE_LOG})..."

REMOTE_CMD="powershell.exe -NoProfile -ExecutionPolicy Bypass -Command \"& (Join-Path \$env:USERPROFILE 'win_verify.ps1') -RepoUrl '${REPO_URL}' -Branch '${BRANCH}' -OutDir 'C:\nomos_out'\""

VERIFY_EXIT=0
set +e
gcloud compute ssh "${VM_NAME}" \
  --project="${PROJECT}" \
  --zone="${ACTIVE_ZONE}" \
  --quiet \
  --ssh-flag="-oServerAliveInterval=30" \
  --ssh-flag="-oServerAliveCountMax=120" \
  --ssh-flag="-oStrictHostKeyChecking=no" \
  --ssh-flag="-oUserKnownHostsFile=/dev/null" \
  --command="${REMOTE_CMD}" 2>&1 | tee "${CONSOLE_LOG}"
VERIFY_EXIT=${PIPESTATUS[0]}
set -e

log "Remote win_verify.ps1 finished with exit code: ${VERIFY_EXIT}"

# -----------------------------------------------------------------------------
# Download All Artifacts (PNGs, JSON Report, Driver/Vulkan Logs, Serial Log)
# -----------------------------------------------------------------------------
log "Downloading verification artifacts (nomos_out.zip) into ${OUT_DIR}..."
REMOTE_BUNDLE_DIR="${OUT_DIR}/remote_out"
REMOTE_ZIP_LOCAL="${OUT_DIR}/nomos_out.zip"
rm -rf "${REMOTE_BUNDLE_DIR}"
mkdir -p "${REMOTE_BUNDLE_DIR}"
DOWNLOADED=0

for attempt in 1 2 3; do
  if gcloud compute scp "${VM_NAME}:nomos_out.zip" "${REMOTE_ZIP_LOCAL}" \
      --project="${PROJECT}" \
      --zone="${ACTIVE_ZONE}" \
      --quiet \
      --scp-flag="-O" \
      --scp-flag="-oConnectTimeout=20" \
      --scp-flag="-oStrictHostKeyChecking=no" \
      --scp-flag="-oUserKnownHostsFile=/dev/null" 2>&1; then
    DOWNLOADED=1
    break
  fi
  warn "scp -O download attempt ${attempt}/3 failed; retrying in 5s..."
  sleep 5
done

if [[ "${DOWNLOADED}" -ne 1 ]]; then
  for attempt in 1 2; do
    if gcloud compute scp "${VM_NAME}:nomos_out.zip" "${REMOTE_ZIP_LOCAL}" \
        --project="${PROJECT}" \
        --zone="${ACTIVE_ZONE}" \
        --quiet \
        --scp-flag="-oConnectTimeout=20" \
        --scp-flag="-oStrictHostKeyChecking=no" \
        --scp-flag="-oUserKnownHostsFile=/dev/null" 2>&1; then
      DOWNLOADED=1
      break
    fi
    warn "scp (SFTP) download attempt ${attempt}/2 failed; retrying in 5s..."
    sleep 5
  done
fi

if [[ "${DOWNLOADED}" -ne 1 ]]; then
  log "Falling back to base64 download of nomos_out.zip over gcloud compute ssh..."
  REMOTE_B64_TMP="${OUT_DIR}/nomos_out.zip.b64"
  if gcloud compute ssh "${VM_NAME}" \
      --project="${PROJECT}" \
      --zone="${ACTIVE_ZONE}" \
      --quiet \
      --ssh-flag="-oServerAliveInterval=30" \
      --ssh-flag="-oServerAliveCountMax=20" \
      --ssh-flag="-oStrictHostKeyChecking=no" \
      --ssh-flag="-oUserKnownHostsFile=/dev/null" \
      --command="powershell.exe -NoProfile -Command \"\$z=Join-Path \$env:USERPROFILE 'nomos_out.zip'; if (Test-Path \$z) { Write-Output 'NOMOS_B64_BEGIN'; [Convert]::ToBase64String([IO.File]::ReadAllBytes(\$z)); Write-Output 'NOMOS_B64_END' } else { Write-Error 'MISSING_ZIP'; exit 1 }\"" \
      > "${REMOTE_B64_TMP}" 2>"${OUT_DIR}/ssh_dl.err"; then
    if python3 -c "
import base64, sys
txt = open(sys.argv[1], 'r', errors='ignore').read()
s = txt.find('NOMOS_B64_BEGIN')
e = txt.find('NOMOS_B64_END')
if s < 0 or e <= s:
    raise SystemExit('markers missing')
payload = ''.join(txt[s+len('NOMOS_B64_BEGIN'):e].split())
data = base64.b64decode(payload)
open(sys.argv[2], 'wb').write(data)
print('Decoded bytes:', len(data))
" "${REMOTE_B64_TMP}" "${REMOTE_ZIP_LOCAL}"; then
      DOWNLOADED=1
    fi
  else
    warn "SSH base64 download failed: $(tail -n 3 "${OUT_DIR}/ssh_dl.err" 2>/dev/null | tr '\n' ' ')"
  fi
  rm -f "${REMOTE_B64_TMP}"
fi

if [[ "${DOWNLOADED}" -eq 1 && -s "${REMOTE_ZIP_LOCAL}" ]]; then
  log "Downloaded nomos_out.zip ($(wc -c < "${REMOTE_ZIP_LOCAL}" | tr -d ' ') bytes). Extracting..."
  python3 -c "
import os, sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as zf:
    for info in zf.infolist():
        rel = info.filename.replace(chr(92), '/')
        if not rel or rel.endswith('/') or os.path.isabs(rel) or '..' in rel.split('/'):
            continue
        dst = os.path.join(sys.argv[2], rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with zf.open(info) as src, open(dst, 'wb') as out:
            out.write(src.read())
" "${REMOTE_ZIP_LOCAL}" "${REMOTE_BUNDLE_DIR}"
elif gcloud compute scp --recurse "${VM_NAME}:C:/nomos_out/*" "${REMOTE_BUNDLE_DIR}/" \
    --project="${PROJECT}" \
    --zone="${ACTIVE_ZONE}" \
    --quiet \
    --scp-flag="-O" \
    --scp-flag="-oStrictHostKeyChecking=no" \
    --scp-flag="-oUserKnownHostsFile=/dev/null" 2>&1; then
  log "Downloaded C:/nomos_out/* via fallback recursive scp -O."
else
  warn "All artifact download attempts failed; inspect vm_serial_console.log and win_verify_console.log."
fi

# Capture VM serial console output for post-mortem transparency
gcloud compute instances get-serial-port-output "${VM_NAME}" \
  --project="${PROJECT}" --zone="${ACTIVE_ZONE}" \
  > "${OUT_DIR}/vm_serial_console.log" 2>&1 || true

# Copy key top-level artifacts directly into ${OUT_DIR} for effortless inspection
if [[ -f "${REMOTE_BUNDLE_DIR}/windows_nvidia_report.json" ]]; then
  cp -f "${REMOTE_BUNDLE_DIR}/windows_nvidia_report.json" "${OUT_DIR}/windows_nvidia_report.json"
fi

# Preserve vulkan_rt_compare/ subdirectory separately without clobbering core 5 PNGs
if [[ -d "${REMOTE_BUNDLE_DIR}/vulkan_rt_compare" ]]; then
  rm -rf "${OUT_DIR}/vulkan_rt_compare"
  cp -R "${REMOTE_BUNDLE_DIR}/vulkan_rt_compare" "${OUT_DIR}/vulkan_rt_compare"
fi

# Surface the 5 core expected proof PNGs into ${OUT_DIR}/ (prefer vulkan_rt/ and window_smoke/)
for png in "${EXPECTED_PNGS[@]}"; do
  found_png="$(find "${REMOTE_BUNDLE_DIR}" -path "*/vulkan_rt_compare/*" -prune -o -type f -name "${png}" -print 2>/dev/null | head -n 1 || true)"
  if [[ -n "${found_png}" && -f "${found_png}" ]]; then
    cp -f "${found_png}" "${OUT_DIR}/${png}"
  fi
done

# -----------------------------------------------------------------------------
# Summary Report
# -----------------------------------------------------------------------------
echo ""
log "======================================================================"
log " Downloaded Artifacts Summary (${OUT_DIR})"
log "======================================================================"
if [[ -f "${OUT_DIR}/windows_nvidia_report.json" ]]; then
  log "  [OK] windows_nvidia_report.json ($(wc -c < "${OUT_DIR}/windows_nvidia_report.json" | tr -d ' ') bytes)"
else
  warn "  [MISSING] windows_nvidia_report.json"
fi
log "  [OK] win_verify_console.log ($(wc -c < "${CONSOLE_LOG}" | tr -d ' ') bytes)"

for png in "${EXPECTED_PNGS[@]}"; do
  if [[ -f "${OUT_DIR}/${png}" ]]; then
    log "  [OK] ${png} ($(wc -c < "${OUT_DIR}/${png}" | tr -d ' ') bytes)"
  else
    warn "  [MISSING] ${png}"
  fi
done
log "======================================================================"

exit "${VERIFY_EXIT}"
