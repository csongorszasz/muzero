"""Run a list of harness jobs in parallel (CPU, pinned cores).

usage: python diagnostics/launch.py <jobfile> [--workers 4]
jobfile lines:  <env> <config> <seed> <tag> [patch ...]
"""
import os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = os.path.expanduser("~/miniconda3/envs/muzero-csongor/bin/python")

def run(job, slot, cores_per):
    env_, cfg, seed, tag, *patches = job.split()
    cores = f"{slot*cores_per}-{slot*cores_per+cores_per-1}"
    pin = ["taskset", "-c", cores] if "--pin" in sys.argv else []
    cmd = pin + [PY, "-m", "diagnostics.run", "--env", env_, "--config", cfg,
           "--seed", seed, "--tag", tag] + (["--patch", *patches] if patches else [])
    t = time.time()
    p = subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, JAX_PLATFORMS="cpu"), capture_output=True, text=True)
    last = (p.stdout.strip().splitlines() or ["?"])[-1]
    print(f"[{time.time()-t:7.1f}s] rc={p.returncode} {tag}: {last}" + ("" if p.returncode == 0 else "\n" + p.stderr[-2000:]), flush=True)

if __name__ == "__main__":
    jobs = [l.strip() for l in open(sys.argv[1]) if l.strip() and not l.startswith("#")]
    W = int(sys.argv[sys.argv.index("--workers")+1]) if "--workers" in sys.argv else 4
    cores_per = max(1, (os.cpu_count() or 4) // W)
    free = list(range(W))
    import threading; lock = threading.Lock()
    def worker(job):
        with lock: slot = free.pop()
        try: run(job, slot, cores_per)
        finally:
            with lock: free.append(slot)
    with ThreadPoolExecutor(W) as ex:
        list(ex.map(worker, jobs))
