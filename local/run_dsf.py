"""Train and evaluate DSF-Net ablations (R0-R4).

Usage (from the folder that contains thesis_lib.py, thesis_eval.py, dsfnet.py):
    python dsfnet.py                                   # smoke test first
    python run_dsf.py --runs R0:42,R1:42,R2:42,R3:42,R4:42
    python run_dsf.py --runs R4:7,R4:2026 --eval-only  # evaluate finished runs only

Training uses the same strict split, augmentation, schedule (25 epochs, patience 6),
selection rule (validation only) and checkpointing as every earlier run.
Results: <RUNS_DIR>/dsf/<run>/ and <RUNS_DIR>/dsf/dsf_results.csv
"""
import argparse, json, sys, time
from pathlib import Path
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thesis_lib as TL
import dsfnet                      # registers R0-R4 and patches build_model / seg_loss
import thesis_eval as TE           # imported AFTER dsfnet so it sees the patched functions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="comma list cfg:seed, e.g. R0:42,R4:42")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--hours", type=float, default=8.0, help="training time guard")
    a = ap.parse_args()

    dev = torch.device("cuda")
    ROOT = TL.RUNS_DIR / "dsf"; ROOT.mkdir(parents=True, exist_ok=True)
    EV = ROOT / "eval"; EV.mkdir(exist_ok=True)
    LOG = ROOT / "log_dsf.txt"
    def log(m):
        line = f"{TL.now()} | {m}"; print(line, flush=True)
        with open(LOG, "a", encoding="utf-8") as f: f.write(line + "\n")

    train_df, val_df, test_df, _ = TL.load_split(log=log)
    stats_p = TL.RUNS_DIR / "dct_stats.pt"
    if stats_p.exists():
        dct_stats = torch.load(stats_p)
    else:
        dct_stats = TL.fit_dct_stats(train_df, device="cuda"); torch.save(dct_stats, stats_p)
    deadline = time.time() + a.hours * 3600

    items = [(c, int(s)) for c, s in (x.split(":") for x in a.runs.split(","))]
    if not a.eval_only:
        for cfg, seed in items:
            log(f"train {cfg}:{seed} | {TL.CONFIGS[cfg]['desc']}")
            res = TL.train_run(cfg, seed, train_df, val_df, dct_stats, dev, deadline=deadline,
                               run_root=ROOT, log=log)
            if res is None:
                log("time guard reached; rerun the same command to resume"); break
            b = res["best_row"]
            log(f"DONE {res['run']}: best epoch {res['best_epoch']}/{res['epochs_run']} | val F1 {b['val_f1']:.4f} "
                f"| deg-F1 {b['val_deg_f1']:.4f} | train-clean F1 {b['train_clean_f1']:.4f}")

    # ---------------- evaluation (test split and external sets, used once) ----------------
    runs = {}
    for cfg, seed in items:
        d = ROOT / f"{cfg}_s{seed}"
        if not (d / "complete.json").exists():
            continue
        m = TL.build_model(cfg, pretrained=False)
        m.load_state_dict(torch.load(d / "best.pt", map_location="cpu", weights_only=False)["model"])
        runs[f"{cfg}_s{seed}"] = dict(model=m.to(dev).eval(), cfg=cfg, seed=seed)
    if not runs:
        sys.exit("no completed runs to evaluate")

    cov, _ = TE.build_coverage(EV); col = TE.build_columbia(EV)
    conds = ["reference", "jpeg60", "jpeg30", "blur1.0", "resample0.50>jpeg45"]
    rows = []
    for dname, frame, cl in [("CASIA-test-strict", test_df, conds), ("COVERAGE", cov, ["reference"]),
                             ("Columbia", col, ["reference"])]:
        for cond in cl:
            t0 = time.time()
            meters = TE.eval_frame(runs, frame, TL.EVAL_CONDITIONS[cond], dev)
            for k, mt in meters.items():
                s = mt.summary()
                rows.append(dict(dataset=dname, condition=cond, run=k, cfg=runs[k]["cfg"], seed=runs[k]["seed"],
                                 **{c: s.get(c) for c in ["f1", "iou", "pooled_pixel_f1", "pixel_ap",
                                                          "mcc_pooled", "auth_fp_pct"]}))
            log(f"{dname} | {cond} | {time.time() - t0:.0f}s")
    R = pd.DataFrame(rows); out = ROOT / "dsf_results.csv"
    if out.exists():
        old = pd.read_csv(out); R = pd.concat([old[~old.run.isin(R.run.unique())], R], ignore_index=True)
    R.to_csv(out, index=False)
    pd.set_option("display.width", 220)
    print(R.pivot_table(index=["dataset", "condition"], columns="run", values="f1").round(4).to_string())
    print(R[R.condition == "reference"].pivot_table(index="dataset", columns="run",
          values=["pooled_pixel_f1", "iou"]).round(4).to_string())
    log("DSF evaluation written to " + str(out))


if __name__ == "__main__":      # required on Windows (DataLoader workers use spawn)
    main()
