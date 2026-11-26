# =====================================================================
# BOOST SESSION — "standard protocol" + extra metrics. Runs when SESSION == "boost".
#   Part A: random image-level split of CASIA v2 (what most papers use; sources
#           may be shared between train and test). Trains C:42, D:42, E:42 on it.
#   Part B: extra metrics for ALL models (strict + random):
#           F1@0.5 (per image), best-threshold F1 (oracle, labelled as such),
#           pooled-pixel F1@0.5, image-level AUC / accuracy / balanced accuracy.
#   Strict (source-disjoint) results stay the primary results of the thesis.
# Change only these three lines if the epoch check says so:
EPOCHS, PATIENCE, MIN_EPOCHS = 25, 6, 8
# =====================================================================
if SESSION == "boost":
    import subprocess, selectors, json, time
    from pathlib import Path
    from sklearn.metrics import roc_auc_score
    import importlib, thesis_eval; importlib.reload(thesis_eval)
    RAND_DIR = WORK / "runs_random"; RAND_DIR.mkdir(parents=True, exist_ok=True)
    OUT = WORK / "boost_eval"; OUT.mkdir(parents=True, exist_ok=True)
    assert len(list(RUNS_DIR.glob("*/complete.json"))) >= 12, "Attach the notebook output (Version 2 or 4) as input."

    # ---- A1. random split, same sizes as the strict split, stratified by label ----
    tr_s, va_s, te_s, _ = load_split(log=lambda m: None)
    allf = pd.concat([tr_s, va_s, te_s], ignore_index=True)
    if not (RAND_DIR / "random_train.csv").exists():
        parts = {"train": [], "val": [], "test": []}
        for lab, d in allf.groupby("label"):
            d = d.sample(frac=1.0, random_state=0)
            n_te = round(len(d) * len(te_s) / len(allf)); n_va = round(len(d) * len(va_s) / len(allf))
            parts["test"].append(d.iloc[:n_te]); parts["val"].append(d.iloc[n_te:n_te + n_va]); parts["train"].append(d.iloc[n_te + n_va:])
        for k, v in parts.items():
            pd.concat(v).reset_index(drop=True).to_csv(RAND_DIR / f"random_{k}.csv", index=False)
    r_tr, r_va, r_te = (pd.read_csv(RAND_DIR / f"random_{k}.csv").fillna({"mask": ""}) for k in ("train", "val", "test"))
    man = r_te[r_te.label == 1]
    leak = dict(train=len(r_tr), val=len(r_va), test=len(r_te),
                test_manipulated=len(man),
                test_manip_sharing_source_with_train_pct=round(100 * man.group.isin(set(r_tr.group)).mean(), 1),
                test_all_sharing_source_with_train_pct=round(100 * r_te.group.isin(set(r_tr.group)).mean(), 1))
    save_json(leak, RAND_DIR / "random_split_leakage.json")
    log(f"Random split: {leak}")
    if not (RAND_DIR / "dct_stats.pt").exists():
        torch.save(fit_dct_stats(r_tr, n=300, device=torch.device("cuda")), RAND_DIR / "dct_stats.pt")

    # ---- A2. train C, D, E (seed 42) on the random split -------------------------
    Path("/kaggle/working/worker_rand.py").write_text(r'''
import sys, argparse
sys.path.insert(0, "/kaggle/working")
from thesis_lib import *
ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True); ap.add_argument("--deadline", type=float, required=True)
ap.add_argument("--workers", type=int, default=2); ap.add_argument("--name", default="w")
ap.add_argument("--epochs", type=int); ap.add_argument("--patience", type=int); ap.add_argument("--min_epochs", type=int)
a = ap.parse_args()
HP.update(num_workers=a.workers, epochs=a.epochs, patience=a.patience, min_epochs=a.min_epochs)
RAND_DIR = WORK / "runs_random"
LOG = RAND_DIR / f"log_{a.name}.txt"
def log(msg):
    line = f"{now()} | {a.name} | {msg}"; print(line, flush=True)
    with open(LOG, "a") as f: f.write(line + "\n")
tr = pd.read_csv(RAND_DIR / "random_train.csv").fillna({"mask": ""})
va = pd.read_csv(RAND_DIR / "random_val.csv").fillna({"mask": ""})
DCT_STATS = torch.load(RAND_DIR / "dct_stats.pt")
for item in a.runs.split(","):
    cfg, seed = item.split(":")
    log(f"start {cfg}:{seed} random split | epochs {a.epochs} patience {a.patience}")
    res = train_run(cfg, int(seed), tr, va, DCT_STATS, torch.device("cuda"), deadline=a.deadline,
                    run_root=RAND_DIR, epochs=a.epochs, log=log, tag="_random")
    if res is None:
        log("time guard reached; resumable"); break
    log(f"DONE {res['run']}: best epoch {res['best_epoch']}/{res['epochs_run']} | val F1 {res['best_row']['val_f1']:.4f}")
log("worker finished")
''')
    procs = []
    for g, (name, runs) in enumerate([("rnd_gpu0", "D:42,C:42"), ("rnd_gpu1", "E:42")]):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g % NGPU))
        cmd = [sys.executable, "/kaggle/working/worker_rand.py", "--runs", runs, "--name", name,
               "--deadline", str(T0 + 10.0 * 3600), "--workers", str(max(1, os.cpu_count() // 2)),
               "--epochs", str(EPOCHS), "--patience", str(PATIENCE), "--min_epochs", str(MIN_EPOCHS)]
        procs.append(subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1))
        log(f"launched {name}: {runs}")
    sel = selectors.DefaultSelector()
    for p in procs: sel.register(p.stdout, selectors.EVENT_READ)
    n_open = len(procs)
    while n_open:
        for key, _ in sel.select(timeout=60):
            line = key.fileobj.readline()
            if line:
                if any(k in line for k in ("] ep ", "start ", "DONE", "FAILED", "Error", "error", "early stop", "guard", "finished", "Traceback")):
                    print(line.rstrip(), flush=True)
            else:
                sel.unregister(key.fileobj); n_open -= 1
    log(f"worker exit codes {[p.wait() for p in procs]}")

    # ---- B. extra metrics ----------------------------------------------------------
    dev = torch.device("cuda")
    def load_dir(d):
        runs = {}
        for cj in sorted(Path(d).glob("*/complete.json")):
            j = json.loads(cj.read_text())
            if "_ep60" in j["run"]:
                continue                                                      # epoch-check runs kept separate
            m = build_model(j["config"], pretrained=False)
            m.load_state_dict(torch.load(cj.parent / "best.pt", map_location="cpu", weights_only=False)["model"])
            runs[j["run"]] = dict(model=m.to(dev).eval(), cfg=j["config"], seed=j["seed"])
        return runs
    strict, rand = load_dir(RUNS_DIR), load_dir(RAND_DIR)
    TH = torch.linspace(0.05, 0.95, 19, device=dev)

    @torch.no_grad()
    def metrics(runs, frame):
        loader = make_loader(ForgeryData(frame, "eval", chain=[]), 8, False, workers=4)
        acc = {k: dict(f1=[], score=[], lab=[], ptp=torch.zeros(19, device=dev, dtype=torch.float64),
                       pfp=torch.zeros(19, device=dev, dtype=torch.float64), pfn=torch.zeros(19, device=dev, dtype=torch.float64)) for k in runs}
        kk = int(SIZE * SIZE * 0.01)
        for x, y, lab, idx in loader:
            x = x.to(dev); t = (y.to(dev) > 0.5).flatten(1)[None]          # 1,B,P
            lab = torch.as_tensor(lab, device=dev)
            for k, r in runs.items():
                with torch.autocast("cuda", dtype=torch.float16):
                    p = torch.sigmoid(r["model"](x).float()).flatten(1)      # B,P
                pred = p[None] >= TH[:, None, None]                          # 19,B,P
                tp = (pred & t).sum(2).double(); fp = (pred & ~t).sum(2).double(); fn = (~pred & t).sum(2).double()
                f1 = torch.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn).clamp_min(1), torch.zeros_like(tp))
                a = acc[k]; man = lab == 1
                a["f1"].append(f1[:, man].T.cpu()); a["score"].append(p.topk(kk, dim=1).values.mean(1).cpu()); a["lab"].append(lab.cpu())
                a["ptp"] += tp[:, man].sum(1); a["pfp"] += fp[:, man].sum(1); a["pfn"] += fn[:, man].sum(1)
        rows = []
        for k, a in acc.items():
            F = torch.cat(a["f1"]).numpy().mean(0); s = torch.cat(a["score"]).numpy(); l = torch.cat(a["lab"]).numpy()
            pooled = (2 * a["ptp"] / (2 * a["ptp"] + a["pfp"] + a["pfn"]).clamp_min(1)).cpu().numpy()
            i5 = 9                                                            # threshold 0.50
            pr = s >= 0.5
            row = dict(run=k, cfg=runs[k]["cfg"], seed=runs[k]["seed"],
                       f1_at_0_5=F[i5], f1_best_threshold=F.max(), best_threshold=float(TH[F.argmax()]),
                       pooled_f1_at_0_5=pooled[i5])
            if 0 < l.sum() < len(l):
                row.update(img_auc=roc_auc_score(l, s), img_acc=(pr == l).mean(),
                           img_bal_acc=0.5 * (pr[l == 1].mean() + (~pr[l == 0]).mean()))
            rows.append(row)
        return pd.DataFrame(rows)

    cov, _ = thesis_eval.build_coverage(OUT); col = thesis_eval.build_columbia(OUT)
    jobs = [("CASIA strict test (source-disjoint)", strict, te_s),
            ("CASIA random test (standard protocol)", rand, r_te),
            ("COVERAGE", {**strict, **rand}, cov), ("Columbia", {**strict, **rand}, col)]
    res = []
    for name, runs, frame in jobs:
        if not runs:
            continue
        t0 = time.time(); d = metrics(runs, frame); d.insert(0, "dataset", name); res.append(d)
        log(f"{name}: {time.time() - t0:.0f}s")
    R = pd.concat(res, ignore_index=True); R.to_csv(OUT / "boost_metrics_per_run.csv", index=False)
    R["protocol"] = np.where(R.run.str.endswith("_random"), "random-split model", "strict model")
    cols = [c for c in ["f1_at_0_5", "f1_best_threshold", "pooled_f1_at_0_5", "img_auc", "img_acc", "img_bal_acc"] if c in R]
    S = R.groupby(["dataset", "protocol", "cfg"])[cols].mean().round(4)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    print("\n=== BOOST: seed-mean metrics (reference condition) ===\n" + S.to_string())
    S.to_csv(OUT / "boost_metrics_seedmean.csv")
    print("\nRandom-split leakage:", json.dumps(leak))
    z, mb = zip_dir(OUT, WORK / "boost_results.zip"); log(f"Backup boost_results.zip: {mb:.1f} MiB, integrity PASSED")
    z, mb = zip_dir(RAND_DIR, WORK / "runs_random_backup.zip"); log(f"Backup runs_random_backup.zip: {mb:.1f} MiB, integrity PASSED")
    log("BOOST SESSION FINISHED")
