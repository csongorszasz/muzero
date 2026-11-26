"""Compare two probe files step by step (non-interference / jit-equivalence checks)."""
import pickle, sys, glob
import numpy as np

def load(p):
    if not p.endswith(".pkl"):
        p = glob.glob(p.rstrip("/") + "/probe.pkl")[0]
    return pickle.load(open(p, "rb"))

def compare(a, b, keys=("action", "visits", "q_root", "r_root", "root_prior", "root_value")):
    A, B = load(a), load(b)
    n = min(len(A["steps"]), len(B["steps"]))
    first_div, maxdiff = None, {k: 0.0 for k in keys}
    for i in range(n):
        for k in keys:
            x, y = np.asarray(A["steps"][i][k], float), np.asarray(B["steps"][i][k], float)
            d = float(np.max(np.abs(x - y)))
            maxdiff[k] = max(maxdiff[k], d)
            if k in ("action", "visits") and d > 0 and first_div is None:
                first_div = (i, k)
    lA = [r["metrics"]["loss/total"] for r in A["rounds"]]
    lB = [r["metrics"]["loss/total"] for r in B["rounds"]]
    return dict(steps=(len(A["steps"]), len(B["steps"])), first_discrete_divergence=first_div,
                max_abs_diff=maxdiff, loss_a=lA, loss_b=lB)

if __name__ == "__main__":
    import json; print(json.dumps(compare(sys.argv[1], sys.argv[2]), indent=1, default=str))
