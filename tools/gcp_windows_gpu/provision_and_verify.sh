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
SSH_TIMEOUT_SEC=900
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

if (Test-NvidiaSmi) {
    Write-BootLog "NVIDIA driver already active via nvidia-smi."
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
        $installed = $true
    } catch {
        Write-BootLog "GCP install_gpu_driver.ps1 fallback notice: $($_.Exception.Message)"
    }

    # Secondary: Direct GCS public GRID bucket discovery (gs://nvidia-drivers-us-public/GRID/)
    if (-not $installed -and -not (Test-NvidiaSmi)) {
        try {
            Write-BootLog "Querying gs://nvidia-drivers-us-public/GRID/ via GCS JSON API..."
            $resp = Invoke-RestMethod -UseBasicParsing `
                -Uri 'https://storage.googleapis.com/storage/v1/b/nvidia-drivers-us-public/o?prefix=GRID/' `
                -TimeoutSec 60
            $pkg = $resp.items |
                Where-Object { $_.name -match 'win10.*win11.*server2022.*64bit.*\.exe$|server2022.*64bit.*\.exe$|grid.*win.*\.exe$' } |
                Sort-Object -Property updated -Descending |
                Select-Object -First 1
            if ($pkg) {
                $dlUrl = "https://storage.googleapis.com/nvidia-drivers-us-public/$($pkg.name)"
                $exePath = Join-Path $BootstrapDir 'nvidia_grid_driver.exe'
                Write-BootLog "Downloading GRID driver: $dlUrl"
                Invoke-WebRequest -UseBasicParsing -Uri $dlUrl -OutFile $exePath -TimeoutSec 600
                Write-BootLog "Executing silent NVIDIA GRID installer..."
                $proc = Start-Process -FilePath $exePath -ArgumentList '/s', '/noreboot' -Wait -PassThru
                Write-BootLog "NVIDIA GRID installer exit code: $($proc.ExitCode)"
                $installed = ($proc.ExitCode -eq 0 -or $proc.ExitCode -eq 3010)
            }
        } catch {
            Write-BootLog "GCS GRID bucket download error: $($_.Exception.Message)"
        }
    }

    if (-not (Test-NvidiaSmi) -and -not (Test-Path $RebootFlag)) {
        Set-Content -Path $RebootFlag -Value (Get-Date -Format 'o')
        Write-BootLog "Triggering one-time reboot to activate newly installed NVIDIA WDDM/Vulkan driver..."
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
  --flatten="quotas[]" \
  --filter="quotas.metric=GPUS_ALL_REGIONS" \
  --format="value(quotas.limit,quotas.usage)" 2>/dev/null || true)"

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
    --flatten="quotas[]" \
    --filter="quotas.metric=${QUOTA_METRIC}" \
    --format="value(quotas.limit,quotas.usage)" 2>/dev/null || true)"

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

while true; do
  NOW_EPOCH="$(date +%s)"
  ELAPSED=$((NOW_EPOCH - START_EPOCH))
  if [[ "${ELAPSED}" -ge "${SSH_TIMEOUT_SEC}" ]]; then
    err "Timed out after ${SSH_TIMEOUT_SEC}s waiting for Windows OpenSSH / bootstrap readiness."
    gcloud compute instances get-serial-port-output "${VM_NAME}" \
      --project="${PROJECT}" --zone="${ACTIVE_ZONE}" \
      > "${OUT_DIR}/vm_serial_console.log" 2>&1 || true
    exit 1
  fi

  READY_OUT="$(gcloud compute ssh "${VM_NAME}" \
    --project="${PROJECT}" \
    --zone="${ACTIVE_ZONE}" \
    --quiet \
    --ssh-flag="-o ConnectTimeout=10" \
    --ssh-flag="-o StrictHostKeyChecking=no" \
    --ssh-flag="-o UserKnownHostsFile=/dev/null" \
    --command="powershell.exe -NoProfile -Command \"if (Test-Path 'C:\nomos_bootstrap\ready.flag') { 'NOMOS_BOOT_READY' } else { 'NOMOS_BOOT_PENDING' }\"" \
    2>/dev/null || true)"

  if [[ "${READY_OUT}" == *"NOMOS_BOOT_READY"* ]]; then
    log "Windows OpenSSH & NVIDIA bootstrap READY (${ELAPSED}s)."
    SSH_READY=1
    break
  elif [[ "${READY_OUT}" == *"NOMOS_BOOT_PENDING"* ]]; then
    log "  SSH reachable (${ELAPSED}s); waiting for startup script (NVIDIA GRID/vWS driver & single reboot)..."
  else
    log "  Waiting for Windows Sysprep + OpenSSH (${ELAPSED}s/${SSH_TIMEOUT_SEC}s)..."
  fi
  sleep 15
done

if [[ "${SSH_READY}" -ne 1 ]]; then
  err "Windows VM failed to reach SSH ready state."
  exit 1
fi

# -----------------------------------------------------------------------------
# Upload win_verify.ps1 & Execute Full Windows NVIDIA Verification Suite
# -----------------------------------------------------------------------------
log "Uploading tools/gcp_windows_gpu/win_verify.ps1 to C:/nomos_bootstrap/win_verify.ps1..."
gcloud compute scp "${WIN_VERIFY_PS1}" "${VM_NAME}:C:/nomos_bootstrap/win_verify.ps1" \
  --project="${PROJECT}" \
  --zone="${ACTIVE_ZONE}" \
  --quiet \
  --scp-flag="-o StrictHostKeyChecking=no" \
  --scp-flag="-o UserKnownHostsFile=/dev/null"

CONSOLE_LOG="${OUT_DIR}/win_verify_console.log"
log "Executing Windows NVIDIA GPU verification suite remotely (streaming to ${CONSOLE_LOG})..."

REMOTE_CMD="powershell.exe -NoProfile -ExecutionPolicy Bypass -File \"C:\\nomos_bootstrap\\win_verify.ps1\" -RepoUrl \"${REPO_URL}\" -Branch \"${BRANCH}\" -OutDir \"C:\\nomos_out\""

VERIFY_EXIT=0
set +e
gcloud compute ssh "${VM_NAME}" \
  --project="${PROJECT}" \
  --zone="${ACTIVE_ZONE}" \
  --quiet \
  --ssh-flag="-o ServerAliveInterval=30" \
  --ssh-flag="-o ServerAliveCountMax=120" \
  --ssh-flag="-o StrictHostKeyChecking=no" \
  --ssh-flag="-o UserKnownHostsFile=/dev/null" \
  --command="${REMOTE_CMD}" 2>&1 | tee "${CONSOLE_LOG}"
VERIFY_EXIT=${PIPESTATUS[0]}
set -e

log "Remote win_verify.ps1 finished with exit code: ${VERIFY_EXIT}"

# -----------------------------------------------------------------------------
# Download All Artifacts (PNGs, JSON Report, Driver/Vulkan Logs, Serial Log)
# -----------------------------------------------------------------------------
log "Downloading verification artifacts from C:/nomos_out into ${OUT_DIR}..."
REMOTE_BUNDLE_DIR="${OUT_DIR}/remote_out"
mkdir -p "${REMOTE_BUNDLE_DIR}"

if gcloud compute scp --recurse "${VM_NAME}:C:/nomos_out/*" "${REMOTE_BUNDLE_DIR}/" \
    --project="${PROJECT}" \
    --zone="${ACTIVE_ZONE}" \
    --quiet \
    --scp-flag="-o StrictHostKeyChecking=no" \
    --scp-flag="-o UserKnownHostsFile=/dev/null" >/dev/null 2>&1; then
  log "Downloaded C:/nomos_out/* cleanly."
else
  warn "Recursive scp reported warnings; attempting individual file pulls..."
  gcloud compute scp "${VM_NAME}:C:/nomos_out/windows_nvidia_report.json" "${OUT_DIR}/windows_nvidia_report.json" \
    --project="${PROJECT}" --zone="${ACTIVE_ZONE}" --quiet \
    --scp-flag="-o StrictHostKeyChecking=no" --scp-flag="-o UserKnownHostsFile=/dev/null" || true
fi

# Capture VM serial console output for post-mortem transparency
gcloud compute instances get-serial-port-output "${VM_NAME}" \
  --project="${PROJECT}" --zone="${ACTIVE_ZONE}" \
  > "${OUT_DIR}/vm_serial_console.log" 2>&1 || true

# Copy key top-level artifacts directly into ${OUT_DIR} for effortless inspection
if [[ -f "${REMOTE_BUNDLE_DIR}/windows_nvidia_report.json" ]]; then
  cp -f "${REMOTE_BUNDLE_DIR}/windows_nvidia_report.json" "${OUT_DIR}/windows_nvidia_report.json"
fi

# Surface all discovered PNGs (including the 5 expected proof PNGs) into ${OUT_DIR}
while IFS= read -r -d '' png_file; do
  base_name="$(basename "${png_file}")"
  cp -f "${png_file}" "${OUT_DIR}/${base_name}"
done < <(find "${REMOTE_BUNDLE_DIR}" -type f -name "*.png" -print0 2>/dev/null)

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
