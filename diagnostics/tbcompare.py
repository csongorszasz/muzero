"""Compare the TensorBoard scalars the repo itself writes for two runs (exact equality check)."""
import sys, glob
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

def scalars(run_root):
    ev = glob.glob(f"{run_root}/training_history/*/events.out.tfevents.*")[0]
    ea = EventAccumulator(ev); ea.Reload()
    return {t: [(e.step, e.value) for e in ea.Scalars(t)] for t in ea.Tags()["scalars"]}

a, b = scalars(sys.argv[1]), scalars(sys.argv[2])
same = all(a[t] == b.get(t) for t in a) and a.keys() == b.keys()
print(f"{len(a)} scalar series, {sum(len(v) for v in a.values())} points; identical: {same}")
for t in sorted(a):
    if a[t] != b.get(t): print("  differs:", t, a[t][:3], b.get(t, [])[:3])
