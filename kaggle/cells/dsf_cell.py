# =====================================================================
# DSF SESSION (team model DSF-Net). Runs only when SESSION == "dsf".
#   1. writes dsfnet.py + run_dsf.py (same files as the local server-PC run)
#   2. trains, two GPUs in parallel, same split / schedule / selection rule:
#        gpu0: M2:42, M0:7        gpu1: M4:42, M0:2026  (M0:42 already done on RTX 3080)
#   3. evaluates every completed DSF run once (CASIA strict test + 4 degradations,
#      COVERAGE, Columbia) with run_dsf.py --eval-only
#   4. writes backup_dsf.zip (all DSF runs + results)
# thesis_lib.py and thesis_eval.py are NOT modified.
# =====================================================================
if SESSION == "dsf":
    import subprocess, selectors, json, time
    from pathlib import Path
    for _n in ("dsfnet.py", "run_dsf.py"):
        Path("/kaggle/working/" + _n).write_text(DSF_SRC[_n])
        log(f"{_n} sha256 {sha256('/kaggle/working/' + _n)}")

    DSF_ROOT = RUNS_DIR / "dsf"; DSF_ROOT.mkdir(parents=True, exist_ok=True)
    for src in Path("/kaggle/input").rglob("runs/dsf/*/config.json"):      # resume support
        dst = DSF_ROOT / src.parent.name
        if not (dst / "complete.json").exists() and ((src.parent / "complete.json").exists() or (src.parent / "last.pt").exists()):
            if dst.exists(): shutil.rmtree(dst)
            shutil.copytree(src.parent, dst); log(f"imported DSF run {dst.name}")

    Path("/kaggle/working/worker_dsf.py").write_text(r'''
import sys, argparse, torch
sys.path.insert(0, "/kaggle/working")
import thesis_lib as TL
import dsfnet
ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True); ap.add_argument("--deadline", type=float, required=True)
ap.add_argument("--workers", type=int, default=2); ap.add_argument("--name", default="w")
a = ap.parse_args()
TL.HP["num_workers"] = a.workers
ROOT = TL.RUNS_DIR / "dsf"
def log(msg):
    line = f"{TL.now()} | {a.name} | {msg}"; print(line, flush=True)
    with open(ROOT / f"log_{a.name}.txt", "a") as f: f.write(line + "\n")
train_df, val_df, _, _ = TL.load_split(log=lambda m: None)
DCT_STATS = torch.load(TL.RUNS_DIR / "dct_stats.pt")
dev = torch.device("cuda")
for item in a.runs.split(","):
    cfg, seed = item.split(":")
    log(f"start {cfg}:{seed} | {TL.CONFIGS[cfg]['desc']}")
    try:
        res = TL.train_run(cfg, int(seed), train_df, val_df, DCT_STATS, dev, deadline=a.deadline, run_root=ROOT, log=log)
    except Exception as e:
        import traceback
        log(f"FAILED {cfg}:{seed}: {type(e).__name__}: {e}\n{traceback.format_exc()}"); raise
    if res is None:
        log("time guard reached; stopping this worker cleanly"); break
    b = res["best_row"]
    log(f"DONE {res['run']}: best epoch {res['best_epoch']}/{res['epochs_run']} | val F1 {b['val_f1']:.4f} | "
        f"deg-F1 {b['val_deg_f1']:.4f} | train-clean F1 {b['train_clean_f1']:.4f}")
log("worker finished")
''')
    r = subprocess.run([sys.executable, "/kaggle/working/dsfnet.py"], capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-1500:], flush=True)
    assert "PASSED" in r.stdout, "DSF-Net smoke test failed"

    TRAIN_DEADLINE = T0 + 9.0 * 3600          # leave time for evaluation + backup
    plan = [("dsf_gpu0", "M2:42,M0:7"), ("dsf_gpu1", "M4:42,M0:2026")]
    procs = []
    for g, (name, runs) in enumerate(plan):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g % NGPU))
        cmd = [sys.executable, "/kaggle/working/worker_dsf.py", "--runs", runs, "--name", name,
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
                                           "guard", "finished", "Traceback", "resumed", "params")):
                    print(line.rstrip(), flush=True)
            else:
                sel.unregister(key.fileobj); n_open -= 1
    codes = [p.wait() for p in procs]
    log(f"worker exit codes {codes}")

    rows = []
    for d in sorted(DSF_ROOT.glob("*/complete.json")):
        j = json.loads(d.read_text()); b = j["best_row"]
        rows.append(dict(run=j["run"], params=j.get("params_total"), best_epoch=j["best_epoch"], epochs_run=j["epochs_run"],
                         val_f1=round(b["val_f1"], 4), val_deg_f1=round(b["val_deg_f1"], 4),
                         score=round(0.5 * (b["val_f1"] + b["val_deg_f1"]), 4),
                         train_clean_f1=round(b["train_clean_f1"], 4), gap=round(b["train_clean_f1"] - b["val_f1"], 3),
                         val_auth_fp=round(b["val_auth_fp_pct"], 2)))
    vs = pd.DataFrame(rows); vs.to_csv(DSF_ROOT / "dsf_validation_summary.csv", index=False)
    print("\n=== DSF validation summary (selection uses validation only) ===\n" + vs.to_string(index=False), flush=True)
    z, mb = zip_dir(DSF_ROOT, WORK / "backup_dsf_train.zip"); log(f"Backup backup_dsf_train.zip: {mb:.1f} MiB, integrity PASSED")

    done = ",".join(f"{n.split('_s')[0]}:{n.split('_s')[1]}" for n in vs.run)
    if done and time.time() < T0 + 10.8 * 3600:
        log(f"evaluating {done}")
        r = subprocess.run([sys.executable, "/kaggle/working/run_dsf.py", "--runs", done, "--eval-only"],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print(r.stdout[-12000:], flush=True)
        z, mb = zip_dir(DSF_ROOT, WORK / "backup_dsf.zip"); log(f"Backup backup_dsf.zip: {mb:.1f} MiB, integrity PASSED")
    else:
        log("No time for evaluation; runs are backed up. Re-run with SESSION='dsf' to resume/evaluate.")
    log("DSF SESSION FINISHED")
