# =====================================================================
# EXTRA SESSION (proposal completion). Runs only when SESSION == "extra".
#   1. trains A:42, B:42 (no post-processing augmentation; h-flip kept)
#      and F, G, H with seeds 7 and 2026  -> 8 new runs, two GPUs
#   2. re-runs the full final evaluation on ALL runs (12 old + 8 new),
#      adding contrasts C-A, B-A, D-B
#   3. prints the per-area / per-type / gate-alpha / extra-metric tables
#   4. writes backups: backup_extra.zip, final_eval_v2_results.zip
# thesis_lib.py and thesis_eval.py are NOT modified (hashes unchanged).
# =====================================================================
if SESSION == "extra":
    import subprocess, selectors, json, time
    from pathlib import Path

    EXTRA_CFG = {"A": dict(fusion="none",   width=48, desc="spatial only, NO post-processing augmentation"),
                 "B": dict(fusion="concat", width=48, desc="spatial + DCT concat, NO post-processing augmentation")}
    CONFIGS.update(EXTRA_CFG)

    # ---- 0. preconditions ------------------------------------------------
    old = sorted(p.parent.name for p in RUNS_DIR.glob("*/complete.json"))
    log(f"Completed runs before extra session ({len(old)}): {', '.join(old)}")
    assert len(old) >= 12, "Earlier 12 runs not imported: attach the notebook output (Version 2 or 4) as input."

    # ---- 1. worker for the extra runs (A/B switch augmentation off) ------
    Path("/kaggle/working/worker_extra.py").write_text(r'''
import sys, json, argparse
sys.path.insert(0, "/kaggle/working")
from thesis_lib import *
ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True); ap.add_argument("--deadline", type=float, required=True)
ap.add_argument("--workers", type=int, default=2); ap.add_argument("--name", default="w")
a = ap.parse_args()
HP["num_workers"] = a.workers
CONFIGS["A"] = dict(fusion="none",   width=48, desc="spatial only, NO post-processing augmentation")
CONFIGS["B"] = dict(fusion="concat", width=48, desc="spatial + DCT concat, NO post-processing augmentation")
AUG = {k: HP[k] for k in ("p_clean", "p_jpeg", "p_resample")}
DEVICE = torch.device("cuda")
LOG = RUNS_DIR / f"log_{a.name}.txt"
def log(msg):
    line = f"{now()} | {a.name} | {msg}"; print(line, flush=True)
    with open(LOG, "a") as f: f.write(line + "\n")
train_df, val_df, _, _ = load_split(log=lambda m: None)
DCT_STATS = torch.load(RUNS_DIR / "dct_stats.pt")
for item in a.runs.split(","):
    cfg, seed = item.split(":")
    HP.update(AUG)
    if cfg in ("A", "B"):
        HP.update(p_clean=1.0, p_jpeg=0.0, p_resample=0.0)
    log(f"start {cfg}:{seed} | augmentation p_clean={HP['p_clean']} p_jpeg={HP['p_jpeg']} p_resample={HP['p_resample']}")
    try:
        res = train_run(cfg, int(seed), train_df, val_df, DCT_STATS, DEVICE, deadline=a.deadline, log=log)
    except Exception as e:
        import traceback
        log(f"FAILED {cfg}:{seed}: {type(e).__name__}: {e}\n{traceback.format_exc()}"); raise
    if res is None:
        log("time guard reached; stopping this worker cleanly"); break
    log(f"DONE {res['run']}: best epoch {res['best_epoch']}/{res['epochs_run']} | "
        f"val F1 {res['best_row']['val_f1']:.4f} | deg-F1 {res['best_row']['val_deg_f1']:.4f}")
log("worker finished")
''')

    TRAIN_DEADLINE = T0 + 9.3 * 3600        # leave ~1.7 h for evaluation + backup
    plan = [("xgpu0", "A:42,F:7,G:7,H:7"), ("xgpu1", "B:42,F:2026,G:2026,H:2026")]
    procs = []
    for g, (name, runs) in enumerate(plan):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g % NGPU))
        cmd = [sys.executable, "/kaggle/working/worker_extra.py", "--runs", runs, "--name", name,
               "--deadline", str(TRAIN_DEADLINE), "--workers", str(max(1, os.cpu_count() // len(plan)))]
        procs.append(subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1))
        log(f"launched {name} on GPU {g % NGPU}: {runs}")
    sel = selectors.DefaultSelector()
    for p in procs: sel.register(p.stdout, selectors.EVENT_READ)
    n_open = len(procs)
    while n_open:
        for key, _ in sel.select(timeout=60):
            line = key.fileobj.readline()
            if line:
                if any(k in line for k in ("] ep ", "start ", "DONE", "FAILED", "Error", "error", "early stop",
                                           "guard", "finished", "Traceback", "resumed")):
                    print(line.rstrip(), flush=True)
            else:
                sel.unregister(key.fileobj); n_open -= 1
    codes = [p.wait() for p in procs]
    log(f"worker exit codes {codes}")

    # ---- validation summary of every run ---------------------------------
    rows = []
    for d in sorted(RUNS_DIR.glob("*/complete.json")):
        j = json.loads(d.read_text()); b = j["best_row"]
        rows.append(dict(run=j["run"], best_epoch=j["best_epoch"], epochs_run=j["epochs_run"],
                         val_f1=round(b["val_f1"], 4), val_deg_f1=round(b["val_deg_f1"], 4),
                         train_clean_f1=round(b["train_clean_f1"], 4),
                         gap=round(b["train_clean_f1"] - b["val_f1"], 3), auth_fp=round(b["val_auth_fp_pct"], 2)))
    vs = pd.DataFrame(rows); vs.to_csv(RUNS_DIR / "validation_summary_all.csv", index=False)
    print(vs.to_string(index=False), flush=True)
    z, mb = zip_dir(RUNS_DIR, WORK / "backup_extra.zip"); log(f"Backup backup_extra.zip: {mb:.1f} MiB, integrity PASSED")
    new_done = [r for r in ["A_s42", "B_s42", "F_s7", "F_s2026", "G_s7", "G_s2026", "H_s7", "H_s2026"]
                if (RUNS_DIR / r / "complete.json").exists()]
    log(f"New runs complete: {len(new_done)}/8 {new_done}")

    # ---- 2. full evaluation on all completed runs ------------------------
    if time.time() < T0 + 10.6 * 3600:
        import importlib, thesis_eval; importlib.reload(thesis_eval)
        thesis_eval.CONTRASTS += [("C", "A", "post-processing augmentation (spatial)"),
                                  ("B", "A", "frequency branch without augmentation"),
                                  ("D", "B", "post-processing augmentation (spatial + DCT)")]
        log(f"thesis_eval sha256 {sha256('/kaggle/working/thesis_eval.py')}")
        res = thesis_eval.run_final_eval(log=log, force=True)
        E = thesis_eval.EVAL_DIR
        pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
        S = res["summary"]
        for ds in S.dataset.unique():
            print(f"\n=== {ds}: mean foreground F1 (seed mean) ===")
            print(S[S.dataset == ds].pivot(index="condition", columns="cfg", values="f1_mean")
                  .reindex(list(EVAL_CONDITIONS)).round(4).to_string())
        ref = S[S.condition == "reference"]
        cols = [c for c in ["iou_mean", "pixel_ap_mean", "mcc_pooled_mean", "auth_fp_pct_mean",
                            "auth_any_pred_pct_mean", "f1_orientation_invariant_mean"] if c in ref]
        print("\n=== Reference condition: extra metrics (seed mean) ===")
        print(ref[["dataset", "cfg"] + cols].round(4).to_string(index=False))
        print("\n=== Paired bootstrap contrasts ===")
        print(res["boot"].drop(columns=["meaning"]).round(4).to_string(index=False))
        print("\n=== Efficiency ===\n" + res["eff"].round(3).to_string(index=False))
        print("\n=== Gate interventions (E, seed mean) ===")
        print(res["gate"].groupby(["condition", "intervention"]).f1.mean().unstack().round(4).to_string())
        for f in ["gate_alpha8_paired_change.csv", "failure_by_area.csv", "failure_by_type.csv"]:
            t = pd.read_csv(E / f, index_col=0 if f.startswith("gate") else None)
            if f.startswith("failure"):
                key = "area_bin" if "area" in f else "type"
                t = t[t.condition.isin(["reference", "jpeg60", "jpeg30", "blur1.5", "resample0.50>jpeg45"])]
                t = t.pivot_table(index=["condition", key], columns="cfg", values="mean").round(4)
                cnt = pd.read_csv(E / f); cnt = cnt[(cnt.condition == "reference") & (cnt.cfg == "E")][[key, "count"]]
                print(f"\n=== {f} (counts at reference: {dict(zip(cnt[key], cnt['count']))}) ===")
            else:
                print(f"\n=== {f} (alpha at 1/8: degraded minus reference, per image) ===")
            print(t.round(4).to_string())
        z, mb = zip_dir(E, WORK / "final_eval_v2_results.zip"); log(f"Backup final_eval_v2_results.zip: {mb:.1f} MiB, integrity PASSED")
    else:
        log("Not enough session time left for evaluation; runs are backed up. Re-run with SESSION='extra' to resume.")
    log("EXTRA SESSION FINISHED")
