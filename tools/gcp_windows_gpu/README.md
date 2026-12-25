# GCP Windows NVIDIA GPU End-to-End Verification Suite

Automated, zero-leak provisioning and hardware verification harness for **Nomos Engine v2.0** on **Windows Server 2022 + real NVIDIA RTX GPUs** (Vulkan 1.4 Hardware Ray Tracing `VK_KHR_acceleration_structure` + `VK_KHR_ray_query`, NVIDIA Streamline DLSS 4 SDK dynamic interposer, and 1,000-tick `Windows x86_64 == WASM32 == macOS ARM64` BLAKE3 determinism parity).

---

## 1-Click Free Google Colab NVIDIA T4 / L4 Hardware Vulkan 1.4 RT Verification

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tripplemay/nomos/blob/main/tools/gcp_windows_gpu/colab_nvidia_vulkan_rt.ipynb)

**Direct Open-in-Colab URL**: <https://colab.research.google.com/github/tripplemay/nomos/blob/main/tools/gcp_windows_gpu/colab_nvidia_vulkan_rt.ipynb>

Want to test **Nomos Engine v2.0** on real physical NVIDIA RT Cores with **zero GCP GPU quota and $0 cost**? Launch [`colab_nvidia_vulkan_rt.ipynb`](./colab_nvidia_vulkan_rt.ipynb) directly in Google Colab:

1. Select **`Runtime -> Change runtime type -> T4 GPU (Free)`** (Turing RT Cores) or **`L4 GPU (Colab Pro)`** (Ada Lovelace 3rd-gen RT Cores).
   - **Important**: Do **NOT** select `A100` or `H100` — datacenter AI compute GPUs physically omit hardware RT Cores (`VK_KHR_ray_query` / `VK_KHR_acceleration_structure`).
2. Click **`Runtime -> Run all`**.
3. The notebook automatically bootstraps the NVIDIA Vulkan ICD (persisting `VK_ICD_FILENAMES` & `~/.cargo/bin` across cells via `os.environ`), installs Rust stable + `wasm32-unknown-unknown`, clones `tripplemay/nomos`, executes the live hardware RT suite (`vulkan_hw_rt`, `nomos doctor` 13/13, `nomos parity` `46a045403b2a0132...`, `nomos rt-probe`, and `nomos_player --smoke-rt --headless-rt`), and renders all 5 hardware-raytraced PNGs inline inside Colab.

---

## Architecture & Files

| File | Purpose |
| :--- | :--- |
| [`colab_nvidia_vulkan_rt.ipynb`](./colab_nvidia_vulkan_rt.ipynb) | **1-Click Free Google Colab NVIDIA T4 / L4 Hardware Vulkan 1.4 RT Notebook**: zero-quota, zero-cost Linux Vulkan hardware ray-tracing verification with Colab NVIDIA ICD auto-fix, live RT tests (`vulkan_hw_rt`, `doctor` 13/13, `parity`, `rt-probe`, `nomos_player --smoke-rt --headless-rt`), and inline 5-PNG visual gallery. |
| [`provision_and_verify.sh`](./provision_and_verify.sh) | Host-side Bash orchestrator (macOS Bash 3.2+ & Linux): validates `gcloud` auth + GPU quotas, creates a temporary SSH firewall rule and Windows Server 2022 NVIDIA GPU VM, runs `win_verify.ps1` over OpenSSH, downloads all PNGs + JSON report + logs, and **unconditionally deletes the VM and firewall rule on exit** (`trap cleanup EXIT INT TERM`). |
| [`win_verify.ps1`](./win_verify.ps1) | Guest-side PowerShell script (Windows PowerShell 5.1 & 7+): idempotently installs NVIDIA GRID/vWS driver, LunarG Vulkan SDK, Git + Visual Studio `VCTools` + Rustup (`x86_64-pc-windows-msvc` + `wasm32-unknown-unknown`), and official NVIDIA Streamline SDK (`NOMOS_STREAMLINE_DIR=C:\nomos_sdk\streamline`), runs the full Nomos test/clippy/parity/doctor/`rt-probe`/`nomos_player --smoke-rt` suite, and writes `windows_nvidia_report.json`. |

---

## Quick Start

```bash
# 1. Authenticate gcloud against project gen-lang-client-0229748590
gcloud auth login
gcloud config set project gen-lang-client-0229748590

# 2. Preview planned gcloud command with zero billable resources (--dry-run)
./tools/gcp_windows_gpu/provision_and_verify.sh --dry-run

# 3. Run full end-to-end verification on NVIDIA L4 Ada Lovelace 24GB (auto-teardown ON)
./tools/gcp_windows_gpu/provision_and_verify.sh

# Optional: Run on NVIDIA RTX PRO 6000 Blackwell (1/8 fractional GPU, g4-standard-6)
./tools/gcp_windows_gpu/provision_and_verify.sh --machine g4-standard-6
```

### Common CLI Flags (`provision_and_verify.sh`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--project` | `gen-lang-client-0229748590` | GCP Project ID |
| `--machine` | `g2-standard-4` | `g2-standard-4` (NVIDIA L4 24GB), `g4-standard-6` (RTX PRO 6000 Blackwell 1/8 GPU), or `n1-standard-4` (with `--accelerator`) |
| `--zone` | `us-central1-a` | Primary GCP zone |
| `--fallback-zones` | `us-east1-b,us-west1-b,asia-east1-a` | Automatically tried if primary zone has zero quota or stockout |
| `--repo` | `https://github.com/tripplemay/nomos.git` | Git repository to clone on the Windows VM |
| `--branch` | `main` | Git branch to verify |
| `--out` | `target/nomos_preview/gcp_windows_nvidia` | Local output directory for PNGs, JSON report, and logs |
| `--keep-vm` | **OFF** | Preserve VM after exit for interactive RDP/SSH debugging (**CAUTION**: incurs ongoing hourly GPU charges!) |
| `--dry-run` | **OFF** | Print planned `gcloud` command without provisioning |

---

## Cost Estimates (On-Demand, US Regions)

A complete cold-boot verification run (Windows Server 2022 Sysprep + NVIDIA GRID driver + `VCTools`/Rustup + full `cargo test` + `rt-probe` + artifact download) typically completes in **~25–35 minutes**, costing roughly **$0.35–$0.65 per run**:

| Configuration | GPU | Compute + GPU (est.) | Windows Server + vWS Notes | Est. Single Run (30 min) |
| :--- | :--- | :--- | :--- | :--- |
| **`g2-standard-4`** (default) | 1× NVIDIA L4 Ada Lovelace (24 GB VRAM) | `~$0.71/hr` | `+~$0.18/hr` Windows Server 2022 license (4 vCPU); optional vWS surcharge if `-vws` accelerator attached | `~$0.45–$0.55` |
| **`g4-standard-6`** | 1/8 NVIDIA RTX PRO 6000 Blackwell | `~$0.65/hr` | `+~$0.28/hr` Windows Server 2022 license (6 vCPU) + `hyperdisk-balanced` boot disk (`120 GB`) | `~$0.47–$0.60` |
| **`n1-standard-4` + T4 vWS** | 1× NVIDIA Tesla T4 (16 GB VRAM) | `~$0.54/hr` | `+~$0.18/hr` Windows Server license + NVIDIA vWS license | `~$0.45–$0.65` |

> Pricing varies slightly by region (`us-central1` / `us-east1` are typically lowest; `asia-east1` is slightly higher). Boot disk (`120 GB pd-ssd` or `hyperdisk-balanced`) adds `< $0.03/hr` while running and is deleted automatically with the VM.

---

## Quota Checklist for `gen-lang-client-0229748590`

`provision_and_verify.sh` automatically inspects quotas before creating any VM or firewall rule. Ensure the following quotas are **>= 1** in project **`gen-lang-client-0229748590`**:

- [ ] **Compute Engine API enabled**: `gcloud services enable compute.googleapis.com --project=gen-lang-client-0229748590`
- [ ] **Global GPU Quota (`GPUS_ALL_REGIONS`) >= 1**:
  ```bash
  gcloud compute project-info describe --project=gen-lang-client-0229748590 \
    --flatten="quotas[]" --filter="quotas.metric=GPUS_ALL_REGIONS" \
    --format="table(quotas.metric,quotas.limit,quotas.usage)"
  ```
- [ ] **Regional GPU Quota >= 1** in at least one target region (`us-central1`, `us-east1`, `us-west1`, or `asia-east1`):
  - For `g2-standard-4`: `NVIDIA_L4_GPUS >= 1`
  - For `g4-standard-6`: `NVIDIA_RTX_PRO_6000 >= 1`
  - For `n1-standard-4` + T4: `NVIDIA_T4_GPUS >= 1`
  ```bash
  gcloud compute regions describe us-central1 --project=gen-lang-client-0229748590 \
    --flatten="quotas[]" --filter="quotas.metric~NVIDIA" \
    --format="table(quotas.metric,quotas.limit,quotas.usage)"
  ```
- [ ] **Disk & CPU Quota**: `SSD_TOTAL_GB >= 120` (for `g2-*`) or Hyperdisk capacity (for `g4-*`), and `CPUS >= 6` in the chosen region.
- [ ] **Need a quota increase?** Open the GCP Console Quotas page directly:
  <https://console.cloud.google.com/iam-admin/quotas?project=gen-lang-client-0229748590>

---

## Auto-Teardown Safety Guarantees

1. **Unconditional `EXIT` / `INT` / `TERM` Trap**:
   - `provision_and_verify.sh` installs `trap cleanup EXIT INT TERM` before creating any cloud resource.
   - Whether `win_verify.ps1` passes, fails, times out, or you press `Ctrl-C` mid-boot, `cleanup()` unconditionally deletes BOTH the GPU VM (`gcloud compute instances delete --quiet`) and the temporary per-run SSH firewall rule (`nomos-allow-ssh-<run_id>`).
2. **Pre-Creation Tracking**:
   - `VM_CREATED=1` and `FW_RULE_CREATED=1` are armed immediately before their respective `gcloud ... create` calls so even an interruption while GCP is provisioning cannot leave an orphaned VM.
3. **Opt-In Persistence Only (`--keep-vm`)**:
   - `--keep-vm` is strictly **OFF** by default. If enabled, the script prints the exact copy-paste `gcloud compute instances delete` and `gcloud compute firewall-rules delete` commands on exit.
4. **Emergency Audit Command**:
   Verify zero lingering Nomos GPU VMs or temporary firewall rules at any time:
   ```bash
   gcloud compute instances list --project=gen-lang-client-0229748590 --filter="name~^nomos-win-gpu-"
   gcloud compute firewall-rules list --project=gen-lang-client-0229748590 --filter="name~^nomos-allow-ssh-"
   ```

---

## Verified Windows Server 2022 + NVIDIA L4 Run (`2026-12-25`, commit `57af558`)

Live GCP `g2-standard-4` (`us-central1-a`, auto-deleted cleanly on exit) passed **11/11 required checks** (`overall_passed: true`) in **~30 min** end-to-end (boot `283s`, `nomos_out.zip` `3.29 MB`, zero lingering VMs/firewalls):

- **OS & GPU**: `Microsoft Windows Server 2022 Datacenter (10.0.20348, AMD64)` · `NVIDIA L4` (`0x10DE / 0x27B8`, `23034 MiB`, Driver `596.86` GRID DCH, Vulkan `1.4.329`).
- **Vulkan 1.4 Frontier Extensions (12/13)**: `VK_KHR_ray_query`, `VK_KHR_acceleration_structure`, `VK_NV_cluster_acceleration_structure (256v/256t)`, `VK_EXT_mesh_shader (256v/256p)`, `VK_NV_ray_tracing_invocation_reorder (hint=1)`, `VK_EXT_opacity_micromap`, `VK_NV_ray_tracing_motion_blur`, `VK_KHR_cooperative_matrix`, `VK_NV_cooperative_matrix2`, `VK_NV_cooperative_vector`, `VK_KHR_synchronization2`, `VK_EXT_descriptor_indexing` (`VK_NV_ray_tracing_linear_swept_spheres=false`, expected on Ada Lovelace).
- **NVIDIA Streamline SDK (`v2.14.16`, `C:\nomos_sdk\streamline`)**: 16 DLLs staged (`sl.interposer.dll`, `sl.dlss_d.dll`, `sl.dlss.dll`, `sl.dlss_g.dll`, `nvngx_dlss*.dll`, etc.); runtime probe verified **`slInit=true, core7=true, rr=true, sr=true, fg=true`** in both `nomos rt-probe` and `nomos_player --smoke-rt --headless-rt`. (`BuiltinVulkanTemporalCompute` remains active for deterministic headless RT readback.)
- **Cross-Platform Determinism & Engine Gates**:
  - `cargo test --workspace` PASS (`426.2s`), `vulkan_hw_rt` `10/10` PASS (`cut=0.00%`, `-87.1%` var), `cargo clippy -- -D warnings` 0 warnings.
  - `nomos parity`: **`46a045403b2a01321a963cdd8059826a5298e790245510e7d40b8f83cdc6c708`** (bit-exact match with macOS ARM64 / Linux x86_64 / WASM32).
  - `nomos doctor`: **`13/13 SELF-CHECKS PASSED`** (`mode=mesh-clas`, `sl_dll=true`, `-81.7%` var).
  - `nomos net-probe` (Winsock loopback UDP `NMN2 v2`): PASS (`tx=622 rx=622`, `223574 B`, `wire=0 ram=0`, `sim_blake3=28ab2ff1f0d48930`).
  - `nomos cook`: PASS (`2.538 MiB / 25 MiB = 10.15%`).
  - `nomos rt-probe --pipeline compare-heavy`: **6/6 frontier modes PASS** across Suite A (`640×360`, `-94.1%`, `MAD <= 0.05/255`), Suite B (`512t + 64 pillars`, `-84.3–84.5%`, `MAD <= 0.16/255`), and Suite C (`2560×1440`, `32,768t` Hilbert CLAS + `256` pillars): `rayquery` `12.719/22.125ms (45fps)`, `clas` `15.013/24.436ms (41fps)`, `ser` `15.811/25.275ms (40fps)`, `ser-clas` `17.931/27.405ms (36fps)`, `mesh-clas` `20.026/29.775ms (34fps)`, `mesh-hybrid` `20.043/29.785ms (34fps)`.
  - `nomos_player --smoke-rt --headless-rt`: PASS (`05_qinghe_vulkan_hw_rt.png`, `06_qinghe_vulkan_hw_rt_cutaway.png`, `-92.0%/-92.6%` var, `MAD(05,06)=4.94/255`).

> **Hardening Notes Applied to Harness**: Replaced deprecated `gcloud ... describe --filter` with `--format=json` + `python3`, replaced retired `nvidia-drivers-us-public/GRID/` (HTTP 401) with Google's SHA256-pinned `compute-gpu-installation-us/windows/596.86_grid_...exe` fallback, added SSH keepalives (`ServerAliveInterval=10`) to survive driver reboot cleanly, and added `scp -O` retries + SSH `base64` fallback to avoid macOS OpenSSH 10.x SFTP incompatibilities with Windows `sshd`. (Note: modern Windows DCH drivers register Vulkan ICDs via the PnP Driver Store rather than legacy `HKLM:\SOFTWARE\Khronos\Vulkan\Drivers`, so `nvidia_gpu.vulkan_icd_registered` can read `false` even when `vulkaninfo` and `ash` detect Vulkan `1.4.329` normally.)

---

## Downloaded Verification Artifacts

After completion, inspect `target/nomos_preview/gcp_windows_nvidia/` (or your `--out` directory):

- `windows_nvidia_report.json` — Structured telemetry: GPU model/driver, Vulkan 1.4 version & hardware RT extensions (`VK_KHR_ray_query`, `VK_NV_cluster_acceleration_structure`, `VK_EXT_mesh_shader`, `VK_KHR_cooperative_matrix`), Streamline SDK DLL inventory (`sl.interposer.dll`, `sl.dlss_d.dll`, `sl.dlss.dll`, `sl.dlss_g.dll`), `combined_trajectory_blake3` parity hash, per-step pass/fail/duration, and PNG byte inventory.
- `win_verify_console.log` — Complete streamed stdout/stderr transcript of the remote run.
- `vm_serial_console.log` — GCE serial port output captured prior to teardown.
- `rt_noisy_1spp.png`, `rt_denoised.png`, `rt_cutaway_zero_leak.png` — Real NVIDIA RTX hardware RT + denoiser + zero light-leak cutaway proof renders from `nomos rt-probe`.
- `05_qinghe_vulkan_hw_rt.png`, `06_qinghe_vulkan_hw_rt_cutaway.png` — Real Windows Vulkan swapchain + NVIDIA RT captures from `nomos_player --smoke-rt` (when interactive display surface is present; gracefully skipped with logged warning on pure headless sessions).

---

## Running `win_verify.ps1` Standalone (Any Local Windows NVIDIA PC)

You can also run `win_verify.ps1` directly on any local Windows 10/11 or Windows Server 2022 workstation with an NVIDIA RTX GPU (PowerShell as Administrator):

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\gcp_windows_gpu\win_verify.ps1 `
  -Branch main `
  -OutDir C:\nomos_out `
  -SkipDriverInstall
```
