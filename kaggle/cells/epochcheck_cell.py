# =====================================================================
# EPOCH CHECK (supervisor's question: are 25 epochs / patience 6 too few?)
# Runs only when SESSION == "epochcheck".
#   D:42 and E:42 retrained with epochs=60, patience=15, min_epochs=20
#   (cosine schedule stretched to 60 epochs). Everything else identical.
#   Validation only: the test split is NOT used for this decision.
# Decision rule (fixed in advance): if val F1 or val deg-F1 improves by
#   > 0.01 over the 25-epoch run of the same config/seed, re-plan all runs.
# =====================================================================
if SESSION == "epochcheck":
    import subprocess, selectors, json
    from pathlib import Path
    old = sorted(p.parent.name for p in RUNS_DIR.glob("*/complete.json"))
    assert {"D_s42", "E_s42"} <= set(old), "Earlier runs not imported: attach the notebook output (Version 2 or 4) as input."

    Path("/kaggle/working/worker_ep.py").write_text(r'''
import sys, argparse
sys.path.insert(0, "/kaggle/working")
from thesis_lib import *
ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True); ap.add_argument("--deadline", type=float, required=True)
ap.add_argument("--workers", type=int, default=2); ap.add_argument("--name", default="w")
a = ap.parse_args()
HP.update(num_workers=a.workers, epochs=60, patience=15, min_epochs=20)
DEVICE = torch.device("cuda")
LOG = RUNS_DIR / f"log_{a.name}.txt"
def log(msg):
    line = f"{now()} | {a.name} | {msg}"; print(line, flush=True)
    with open(LOG, "a") as f: f.write(line + "\n")
train_df, val_df, _, _ = load_split(log=lambda m: None)
DCT_STATS = torch.load(RUNS_DIR / "dct_stats.pt")
for item in a.runs.split(","):
    cfg, seed = item.split(":")
    log(f"start {cfg}:{seed} | epochs {HP['epochs']} patience {HP['patience']} min_epochs {HP['min_epochs']}")
    res = train_run(cfg, int(seed), train_df, val_df, DCT_STATS, DEVICE, deadline=a.deadline,
                    epochs=60, log=log, tag="_ep60")
    if res is None:
        log("time guard reached; resumable"); break
    log(f"DONE {res['run']}: best epoch {res['best_epoch']}/{res['epochs_run']} | "
        f"val F1 {res['best_row']['val_f1']:.4f} | deg-F1 {res['best_row']['val_deg_f1']:.4f}")
log("worker finished")
''')
    procs = []
    for g, (name, runs) in enumerate([("ep_gpu0", "D:42"), ("ep_gpu1", "E:42")]):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g % NGPU))
        cmd = [sys.executable, "/kaggle/working/worker_ep.py", "--runs", runs, "--name", name,
               "--deadline", str(T0 + 11.0 * 3600), "--workers", str(max(1, os.cpu_count() // 2))]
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
                                           "guard", "finished", "Traceback")):
                    print(line.rstrip(), flush=True)
            else:
                sel.unregister(key.fileobj); n_open -= 1
    log(f"worker exit codes {[p.wait() for p in procs]}")

    # ---- comparison: 25-epoch vs 60-epoch, validation only ----------------
    rows = []
    for base in ["D_s42", "E_s42"]:
        for name in [base, base + "_ep60"]:
            cj = RUNS_DIR / name / "complete.json"
            if not cj.exists():
                continue
            j = json.loads(cj.read_text()); b = j["best_row"]
            rows.append(dict(run=name, best_epoch=j["best_epoch"], epochs_run=j["epochs_run"],
                             val_f1=round(b["val_f1"], 4), val_deg_f1=round(b["val_deg_f1"], 4),
                             train_clean_f1=round(b["train_clean_f1"], 4),
                             gap=round(b["train_clean_f1"] - b["val_f1"], 3), auth_fp=round(b["val_auth_fp_pct"], 2)))
    cmp_ = pd.DataFrame(rows); cmp_.to_csv(RUNS_DIR / "epochcheck_comparison.csv", index=False)
    print("\n=== 25 epochs (patience 6) vs 60 epochs (patience 15), selected checkpoints, VALIDATION ===")
    print(cmp_.to_string(index=False))
    for base in ["D_s42", "E_s42"]:
        h = RUNS_DIR / (base + "_ep60") / "history.csv"
        if h.exists():
            H = pd.read_csv(h)[["epoch", "lr_end", "train_clean_f1", "val_f1", "val_deg_f1", "score"]].round(4)
            print(f"\n=== {base}_ep60 full history ===\n" + H.to_string(index=False))
    z, mb = zip_dir(RUNS_DIR, WORK / "backup_epochcheck.zip"); log(f"Backup backup_epochcheck.zip: {mb:.1f} MiB, integrity PASSED")
    log("EPOCH CHECK FINISHED")
