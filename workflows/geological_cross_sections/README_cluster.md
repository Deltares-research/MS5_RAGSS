# Cluster Cheat Sheet — HAL8 / SLURM

**Login node:** `v-slurmsub001`  
**GPU node:** `p-lcfgpu001` (4× H100 81GB PCIe)  
**Conda env:** `ms5` at `/u/camposmo/.conda/envs/ms5`  
**Project files:** `~/MS5_RAGSS/` (mirrored via `N:\My Documents\unix\MS5_RAGSS\`)  
**P-drive:** `/p/11212711-ragsms5/` (mirrored via `P:\11212711-ragsms5\`)

---

## SSH

```bash
# Connect to login node
ssh camposmo@h7

# You cannot SSH directly to the GPU node — use srun instead (see below)
```

---

## Job submission

```bash
# Submit a job
sbatch ~/MS5_RAGSS/run_extract_figure_context.sh

# Submit a job that only starts after another job finishes successfully
sbatch --dependency=afterok:218703 ~/MS5_RAGSS/run_reannotate_figures.sh

# Submit a job that starts after another job finishes (regardless of success/failure)
sbatch --dependency=afterany:218703 ~/MS5_RAGSS/run_reannotate_figures.sh
```

---

## Monitoring jobs

```bash
# List your running and pending jobs
squeue -u camposmo

# List all jobs with more detail
squeue -u camposmo -l

# Check job status after it finishes (exit code, reason)
sacct -j 218703 --format=JobID,State,ExitCode,Elapsed

# Cancel a running or pending job
scancel 218703

# Cancel all your jobs
scancel -u camposmo
```

---

## Log files

Log and error files are written to `/u/camposmo/` (your home dir).  
They are accessible from Windows at `N:\` (no sub-folder).

```bash
# Watch a log file live (like tail -f)
tail -f ~/reannotate_vlm_218708.log

# From Windows PowerShell (equivalent of tail -f)
Get-Content -Wait "N:\reannotate_vlm_218708.log"

# View last 50 lines of error log
tail -50 ~/reannotate_vlm_218708.err
```

---

## Running commands on the GPU node

Direct SSH to `p-lcfgpu001` is blocked. Use `srun --overlap` to piggyback on a running job:

```bash
# Run a single command on the GPU node via an existing job
srun --jobid=218703 --overlap <command>

# Examples:
srun --jobid=218703 --overlap nvidia-smi
srun --jobid=218703 --overlap curl -s http://localhost:11434/api/tags
srun --jobid=218703 --overlap watch -n2 nvidia-smi   # live GPU monitor (Ctrl+C to stop)
```

---

## GPU monitoring

```bash
# Snapshot of GPU status
srun --jobid=218703 --overlap nvidia-smi

# Live GPU monitor (refreshes every 2 seconds)
srun --jobid=218703 --overlap watch -n2 nvidia-smi
```

Key fields to watch in `nvidia-smi`:
- **Memory-Usage** — e.g. `33307MiB / 81559MiB` — how much VRAM is in use
- **GPU-Util** — percentage of time the GPU is actively computing
- **Temp** — GPU temperature (normal: 60–80°C under load)
- **Pwr:Usage/Cap** — power draw (H100 max is 350W)

---

## Ollama on the GPU node

Ollama runs on `localhost:11434` **on the GPU node only**, not on the login node.

```bash
# List loaded models (run via srun on an active job)
srun --jobid=218703 --overlap curl -s http://localhost:11434/api/tags

# Prettier model list
srun --jobid=218703 --overlap bash -c \
  'curl -s http://localhost:11434/api/tags | python3 -c "import sys,json; [print(m[\"name\"], m[\"size\"]//1024//1024//1024, \"GB\") for m in json.load(sys.stdin)[\"models\"]]"'

# Pull a model (if not already available)
srun --jobid=218703 --overlap ollama pull qwen2.5vl:72b
```

Models available on cluster:

| Model | Size | Use |
|---|---|---|
| `qwen2.5vl:72b` | 48 GB | VLM figure re-annotation |
| `qwen3.6:latest` | 24 GB | Context extraction LLM |
| `qwen3.5:latest` | 7 GB | Lighter extraction LLM |
| `llama3.3:latest` | 43 GB | General LLM |
| `nomic-embed-text` | 274 MB | Embeddings |

**VRAM budget:** H100 has 81 GB. `qwen2.5vl:72b` (48 GB) + `qwen3.6` (24 GB) = 72 GB — fits, but only barely. Do not run both simultaneously to avoid 500 errors.

---

## Conda environment

```bash
# Activate the ms5 environment (already done in SBATCH scripts)
source /opt/miniforge3/etc/profile.d/conda.sh
conda activate ms5

# Check installed packages
conda list | grep <package>

# Install a package into ms5
conda activate ms5 && pip install <package>
```

---

## SBATCH scripts (our jobs)

| Script | Purpose |
|---|---|
| `~/MS5_RAGSS/run_extract_figure_context.sh` | Run context extraction (LLM calls per figure) |
| `~/MS5_RAGSS/run_reannotate_figures.sh` | Run VLM re-annotation of all figures |

Both scripts:
- Write logs to `/u/camposmo/<jobname>_<jobid>.log`
- Use `python3 -u` (unbuffered) so output appears in the log immediately
- Use the `gpu-shared` partition on `p-lcfgpu001`

---

## Typical workflow

```bash
# 1. Check nothing is running
squeue -u camposmo

# 2. Submit extraction job
sbatch ~/MS5_RAGSS/run_extract_figure_context.sh
# → note the job ID, e.g. 218703

# 3. Submit reannotation to start automatically after extraction finishes
sbatch --dependency=afterok:218703 ~/MS5_RAGSS/run_reannotate_figures.sh
# → note this job ID too, e.g. 218709

# 4. Monitor from Windows
Get-Content -Wait "N:\extract_fig_ctx_218703.log"   # PowerShell live log
Get-Content -Wait "N:\reannotate_vlm_218709.log"

# 5. Check GPU while jobs run
srun --jobid=218703 --overlap nvidia-smi
```
