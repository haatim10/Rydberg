"""Run the arm queue with a fixed number of worker processes (resumable).

Order: L3 x3 seeds, then ablations, then L3-p4. Each job resumes from its
latest.pt. Wall times are written to results/.../queue_log.json.
"""
import json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from .protocol import ARM_ORDER, ROOT

SEEDS = [9101, 9102, 9103]
LOG = Path(ROOT) / "queue_log.json"


def job(arm, seed):
    t0 = time.time()
    out = Path(ROOT) / "logs" / f"{arm}_seed{seed}.log"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a") as fh:
        rc = subprocess.call([sys.executable, "-m", "tcom_controller_fix_20261213.train",
                              "--arm", arm, "--seed", str(seed)], stdout=fh, stderr=subprocess.STDOUT)
    return dict(arm=arm, seed=seed, rc=rc, seconds=time.time() - t0, finished=time.time())


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    jobs = [(a, s) for a in ARM_ORDER for s in SEEDS]
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(lambda j: job(*j), jobs))
    LOG.write_text(json.dumps(dict(workers=workers, total_seconds=time.time() - t0, jobs=res), indent=2))
    print("done", time.time() - t0)
