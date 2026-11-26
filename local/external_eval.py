# COVERAGE + Columbia (external, reference condition, no fine-tuning) for given run dirs.
# Masks are built by thesis_eval.build_coverage / build_columbia (same rules as the Kaggle final_eval).
# Metrics: casia1_eval.metrics (boost_cell definitions). Columbia additionally reports the
# orientation-invariant per-image F1 = max(F1 vs primary, F1 vs alt) like thesis_eval.
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from thesis_lib import *
import thesis_eval as TE
from casia1_eval import load_dir, metrics

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dirs", nargs="+", required=True)
    ap.add_argument("--only", default="")          # comma list of substrings to keep
    ap.add_argument("--out", required=True)
    ap.add_argument("--dsf", action="store_true")   # casia1_eval imports dsfnet when --dsf is in argv
    a = ap.parse_args()
    dev = torch.device("cuda"); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    runs = {}
    for d in a.run_dirs:
        for k, v in load_dir(d, dev).items():
            if a.only and not any(s in k for s in a.only.split(",")):
                continue
            if "ep60" in k:
                continue
            runs[k] = v
    print(f"{now()} runs: {sorted(runs)}", flush=True)
    cov, skip = TE.build_coverage(out); col = TE.build_columbia(out)
    cov.to_csv(out / "coverage_manifest.csv", index=False); skip.to_csv(out / "coverage_skipped.csv", index=False)
    col.to_csv(out / "columbia_manifest.csv", index=False)
    print(f"COVERAGE {int(cov.label.sum())} forged + {int((cov.label == 0).sum())} orig (skipped {len(skip)}); "
          f"Columbia {int(col.label.sum())} spliced + {int((col.label == 0).sum())} auth", flush=True)
    res = []
    s, pi = metrics(runs, cov, dev); s.insert(0, "dataset", "COVERAGE"); res.append(s)
    pi.to_csv(out / "coverage_per_image.csv.gz", index=False)
    s, pi = metrics(runs, col, dev); s.insert(0, "dataset", "Columbia");
    alt = col.copy(); alt["mask"] = alt["alt_mask"]
    _, pa = metrics(runs, alt, dev)
    m = pi.merge(pa, on=["run", "idx"], suffixes=("", "_alt"))
    m["f1_inv"] = np.maximum(m.f1, m.f1_alt); m.to_csv(out / "columbia_per_image.csv.gz", index=False)
    s = s.merge(m.groupby("run").f1_inv.mean().rename("f1_orientation_invariant").reset_index(), on="run")
    res.append(s)
    R = pd.concat(res, ignore_index=True); R.to_csv(out / "external_summary_per_run.csv", index=False)
    print("FINISHED", flush=True)
