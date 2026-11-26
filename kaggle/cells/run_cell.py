# =====================================================================
# Runner. Change ONLY the SESSION line.
#   'smoke'  : 2 epochs on tiny subsets, all six configs, both GPUs
#   'sanity' : DCT grid test + tiny-overfit check for C and E
#   'phase1' : C, D, E, F, G, H  seed 42           (two GPUs in parallel)
#   'phase2' : C, D, E           seeds 7 and 2026  (two GPUs in parallel)
# =====================================================================
SESSION = "phase1"     # sessions used: phase1, phase2, final_eval, epochcheck, boost, extra, dsf, dsfboost, examples

import sys, subprocess, time, json, os
sys.path.insert(0, "/kaggle/working")
import importlib, thesis_lib; importlib.reload(thesis_lib)
from thesis_lib import *
# Added for the dsfboost session, when a CASIA v1 dataset that also contains a CASIA2 folder was attached:
thesis_lib.find_casia_root = lambda base=Path("/kaggle/input"): next(p for p in base.rglob("CASIA2") if "divg07" in str(p) and (p / "Au").is_dir() and (p / "Tp").is_dir())

T0 = time.time()
DEADLINE = T0 + 11.0 * 3600            # Kaggle hard limit is 12 h; leave time for backup
assert torch.cuda.is_available()
NGPU = torch.cuda.device_count()
RUNS_DIR.mkdir(parents=True, exist_ok=True)
def log(msg):
    line = f"{now()} | main | {msg}"; print(line, flush=True)
    with open(RUNS_DIR / f"log_{SESSION}.txt", "a") as f: f.write(line + "\n")

log(f"SESSION {SESSION} | {NGPU} x {torch.cuda.get_device_name(0)} | CPUs {os.cpu_count()} | torch {torch.__version__}")
log(f"thesis_lib sha256 {sha256('/kaggle/working/thesis_lib.py')}")
import_previous_runs(log)
train_df, val_df, test_df, split_info = load_split(log)
del test_df                                     # test split is NOT touched in training sessions
save_json(split_info, RUNS_DIR / "split_info.json")
check_dct_alignment("cpu"); log("DCT grid alignment + orthonormality: PASSED")
if not (RUNS_DIR / "dct_stats.pt").exists():
    torch.save(fit_dct_stats(train_df, n=300, device=torch.device("cuda")), RUNS_DIR / "dct_stats.pt")
DCT_STATS = torch.load(RUNS_DIR / "dct_stats.pt")
log(f"DCT stats from 300 clean TRAIN images: mean|mu| {DCT_STATS[0].abs().mean():.3f}, mean sd {DCT_STATS[1].mean():.3f}")
wH, pH, pE = matched_width_for_H()
log(f"H width {wH} -> {pH:,} params; E has {pE:,}")
for c in CONFIGS:
    log(f"  {c}: {n_params(build_model(c, pretrained=False))[0]:,} params | {CONFIGS[c]['desc']}")

def launch(groups, extra=()):
    procs = []
    for g, (name, runs) in enumerate(groups):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g % NGPU))
        cmd = [sys.executable, "/kaggle/working/worker.py", "--runs", runs, "--name", name,
               "--deadline", str(DEADLINE), "--workers", str(max(1, os.cpu_count() // len(groups)))] + list(extra)
        procs.append(subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1))
        log(f"launched {name} on GPU {g % NGPU}: {runs}")
    import selectors
    sel = selectors.DefaultSelector()
    for p in procs: sel.register(p.stdout, selectors.EVENT_READ)
    open_streams = len(procs)
    while open_streams:
        for key, _ in sel.select(timeout=60):
            line = key.fileobj.readline()
            if line:
                if any(k in line for k in ("| ep ", "DONE", "FAILED", "Error", "error", "early stop", "guard", "finished", "Traceback")):
                    print(line.rstrip(), flush=True)
            else:
                sel.unregister(key.fileobj); open_streams -= 1
    codes = [p.wait() for p in procs]
    assert all(c == 0 for c in codes), f"worker exit codes {codes} — see runs/log_*.txt"

if SESSION == "smoke":
    launch([("smoke_gpu0", "C:42,E:42,G:42"), ("smoke_gpu1", "D:42,F:42,H:42")], extra=("--smoke", "--epochs", "2"))
    for d in sorted((WORK / "smoke").glob("*/complete.json")):
        j = json.loads(d.read_text()); print(j["run"], "epochs", j["epochs_run"], "val F1", round(j["best_row"]["val_f1"], 4))
    assert len(list((WORK / "smoke").glob("*/complete.json"))) == 6
    log("SMOKE TEST PASSED: six configs train, validate, checkpoint, plot; two-GPU launch works.")

elif SESSION == "sanity":
    for c in ("C", "E"):
        f1 = tiny_overfit_check(c, train_df, DCT_STATS, torch.device("cuda"), log=log)
        assert f1 > 0.6, f"{c} cannot memorise 16 images (F1 {f1:.3f}): pipeline problem"
    log("SANITY PASSED: model + loss fit aligned masks.")

elif SESSION in ("phase1", "phase2"):
    plan = {"phase1": [("gpu0", "E:42,C:42,G:42,E:7,C:7,D:2026"), ("gpu1", "D:42,F:42,H:42,D:7,E:2026,C:2026")],
            "phase2": [("gpu0", "E:7,C:7,D:2026"), ("gpu1", "D:7,E:2026,C:2026")]}[SESSION]
    launch(plan)
    rows = []
    for d in sorted(RUNS_DIR.glob("*/complete.json")):
        j = json.loads(d.read_text()); b = j["best_row"]
        rows.append(dict(run=j["run"], best_epoch=j["best_epoch"], epochs_run=j["epochs_run"], params=j["params_total"],
                         val_f1=b["val_f1"], val_deg_f1=b["val_deg_f1"], train_clean_f1=b["train_clean_f1"],
                         gap_train_minus_val=b["train_clean_f1"] - b["val_f1"], val_auth_fp_pct=b["val_auth_fp_pct"]))
    summary = pd.DataFrame(rows); summary.to_csv(RUNS_DIR / "validation_summary.csv", index=False)
    print(summary.to_string(index=False))
    z, mb = zip_dir(RUNS_DIR, WORK / f"backup_{SESSION}.zip")
    log(f"Backup {z.name}: {mb:.1f} MiB, zip integrity PASSED. Test split untouched.")
