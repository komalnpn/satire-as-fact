# HPC_RULES.md — NYUAD Jubail rules we follow (read 3 Dec 2026)

Sources: CRC docs at crc-docs.abudhabi.nyu.edu, pages `hpc/hpc.html`, `hpc/system/index.html`,
`hpc/system/access_jubail.html`, `hpc/system/gpu_nodes.html`, `hpc/system/passwordless_auth.html`,
`hpc/jobs/quick_start.html`, `hpc/jobs/gpu_jobs.html`, `hpc/jobs/performance.html`, `hpc/jobs/interactive.html`,
`hpc/jobs/job_array.html`, `hpc/storage/index.html`, `hpc/software/hpc_miniconda.html`,
`hpc/software/conda_migrate.html`, `hpc/software/hpc_pytorch.html`. Limits "may change"; re-read before each new kind of action.

## Hard rules (violations can mean account suspension)
- [ ] **No jobs or compute-heavy work on login nodes.** Login nodes: editing, git, `sbatch`, `myquota`, light file ops, downloads.
- [ ] **Jobs run from `/scratch/kn2200`, never `$HOME`.** `slurm/pilot.sbatch` refuses to start outside `/scratch`.
- [ ] **No tunnels or bypasses:** no `ssh -R`, no remote port forwarding, no ngrok/Tailscale/Cloudflare tunnels, no services exposed from login nodes, no bypassing VPN/firewall. Access only via VPN + `ssh kn2200@jubail.abudhabi.nyu.edu` (or the documented bastion).
- [ ] **Passwords and 2FA are typed by Komal only.** CRC documents SSH keys (`ssh-keygen`, `ssh-copy-id`) on private machines; remove keys from Jubail if the laptop changes.
- [ ] **Papers acknowledge:** "This research was carried out on the High Performance Computing resources at New York University Abu Dhabi."

## GPU discipline (automated enforcement)
- [ ] GPU monitor: average utilization **<20% for 2 h → email; <5% for 2 consecutive hours → job killed**; <10% may be terminated.
- [ ] Request **one GPU per job** (`-p nvidia --gres=gpu:1`); a 1B model never needs more. Types: `gpu:a100:1` or `gpu:v100:1` (V100 has no bf16; our code falls back to fp32/fp16).
- [ ] **No idle allocations:** no interactive GPU sessions left open; `salloc` only for short debugging, then `exit`. The generator model loads only if an article is actually missing, so a fit job never holds the GPU while loading an unused 7B model.
- [ ] Check a running job once with `gutil <jobid>`; don't babysit it.

## Scheduler etiquette
- [ ] **Accurate walltime** (too long delays backfill, too short kills the job). Default 5 h if unset; nvidia max is 4 days (gpu_nodes page says 96 h).
- [ ] **Right-size CPUs/memory:** `-c 4`, `--mem=40G` (7B generator loads through CPU RAM). Default is 3.75 GB per CPU.
- [ ] Per-user nvidia caps: 12 concurrent jobs / 12 GPUs (quick_start) or 8 GPUs / 8 jobs (gpu_nodes). **We stay at ≤2 concurrent GPU jobs.**
- [ ] **No job spam:** a few chained jobs with `--dependency=afterok`, or one array throttled with `%2`. Never resubmit in a loop; a failed job is read before anything is resubmitted.
- [ ] **No tight polling:** at most one `squeue -u kn2200` / `sacct -j` check per 30 min; prefer `--mail-type=END,FAIL` passed on the command line.
- [ ] `preempt` partition is for short tests only (jobs can be killed with a 30-min grace period).
- [ ] Keep <1000 files per directory (Slurm logs go to `slurm/`).

## Storage
- [ ] `$HOME` 50 GB / 500K files: conda env lives here (CRC asks envs to be in `$HOME/.conda/envs`). Run `conda clean -a` and `pip cache purge` after installs.
- [ ] `/scratch/kn2200` 5 TB / 500K files: repo, model snapshots, HF cache (`HF_HOME=$PWD/.hf_cache`), outputs.
- [ ] **Scratch purge: files not accessed for 90 days are deleted. No backups.** Push code to GitHub and copy `results/` back to the Mac after every milestone.
- [ ] Transfers: `rsync`/`git`; use `screen` for long downloads on the login node (documented for large transfers). Internet on compute nodes is **unverified**, so models are staged before jobs and jobs run with `HF_HUB_OFFLINE=1`.

## Submission plan for this project
| Step | Where | Resources | Walltime |
|---|---|---|---|
| Env build (`conda env create`, pip) + `python -m src.stage` downloads | login node, in `screen` (network-bound, no compute) | — | — |
| 1. `generate`: 320 straight articles + corpus build | `sbatch --time=04:00:00 slurm/pilot.sbatch generate` | 1 GPU, 4 CPU, 40G | 4 h (re-estimate from logged attempts) |
| 2. `binding`: smoke + pilot fit + eval (+ one retry if the gate misses) | `sbatch --dependency=afterok:<1> --time=04:00:00 slurm/pilot.sbatch binding` | 1 GPU | set from step-1 logs |
| 3. `packet`: 20 satire/quirky pairs | after gate passes | 1 GPU | ~1 h |
| Main Stage A: 6 runs | one array `--array=0-5%2` | 1 GPU each | 1.5× measured pilot fit+eval |
| Stage B analyses | one job per analysis family, chained | 1 GPU | from pilot timings |
