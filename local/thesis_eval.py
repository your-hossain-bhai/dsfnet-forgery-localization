import os as _os
KAGGLE_INPUT = _os.environ.get("KAGGLE_INPUT", "/kaggle/input")
KAGGLE_WORKING = _os.environ.get("KAGGLE_WORKING", "/kaggle/working")
# =====================================================================
# Final evaluation — run ONCE, after every training run is complete.
# Reads best.pt of each run (selected on validation only), then:
#   1. CASIA test split under 14 processing conditions
#   2. COVERAGE and Columbia (external, never used for any choice)
#   3. seed mean/sd, paired group-bootstrap CIs for the planned contrasts
#   4. efficiency: params, FLOPs, latency (GPU/CPU), peak memory
#   5. gate analysis: paired reference/degraded alpha, interventions
#   6. failure analysis by edited-area bin and manipulation type
# =====================================================================
import sys, json, time, re
sys.path.insert(0, KAGGLE_WORKING)
from thesis_lib import *

EVAL_DIR = WORK / "final_eval"
CONTRASTS = [("D", "C", "frequency branch (concat) vs spatial"),
             ("E", "D", "local gate vs concatenation"),
             ("E", "C", "proposed vs spatial"),
             ("E", "F", "local vs input-independent gate"),
             ("E", "G", "local gate vs SE attention"),
             ("E", "H", "complementary evidence vs extra capacity")]


def load_runs(device):
    runs = {}
    for cj in sorted(RUNS_DIR.glob("*/complete.json")):
        j = json.loads(cj.read_text())
        ck = torch.load(cj.parent / "best.pt", map_location="cpu", weights_only=False)
        m = build_model(j["config"], pretrained=False)
        m.load_state_dict(ck["model"], strict=True)
        runs[j["run"]] = dict(model=m.to(device).eval(), cfg=j["config"], seed=j["seed"],
                              best_epoch=ck["epoch"], params=n_params(m)[0])
    return runs


@torch.no_grad()
def eval_frame(runs, frame, chain, device, batch=16, workers=4):
    """Run every model on identical, deterministically processed pixels."""
    ds = ForgeryData(frame, "eval", chain=chain)
    loader = make_loader(ds, batch, False, workers=workers)
    meters = {k: Meter() for k in runs}
    for x, y, lab, idx in loader:
        x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
        lab_t = torch.as_tensor(lab, device=device)
        for k, r in runs.items():
            with torch.autocast("cuda", dtype=torch.float16, enabled=True):
                logits = r["model"](x)
            meters[k].add(logits, y, lab_t, idx)
    return meters


def group_bootstrap(diff, groups, reps=2000, seed=0):
    """Paired bootstrap over source groups: diff is a per-image score difference."""
    rng = np.random.default_rng(seed)
    d = pd.DataFrame(dict(diff=diff, g=groups)).dropna()
    gsum = d.groupby("g")["diff"].agg(["sum", "count"])
    s, c = gsum["sum"].to_numpy(), gsum["count"].to_numpy()
    n = len(s)
    est = s.sum() / c.sum()
    boots = np.empty(reps)
    for b in range(reps):
        k = rng.integers(0, n, n)
        boots[b] = s[k].sum() / c[k].sum()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(est), float(lo), float(hi), int(n)


def seed_mean_per_image(per_image, cfg, cond, seeds=None):
    sub = per_image[(per_image.cfg == cfg) & (per_image.condition == cond)]
    if seeds is not None:
        sub = sub[sub.seed.isin(seeds)]
    return sub.groupby("idx").f1.mean(), sorted(sub.seed.unique())


@torch.no_grad()
def efficiency(cfg, device, n_gpu=100, n_cpu=20, frame=None):
    from torch.utils.flop_counter import FlopCounterMode
    m = build_model(cfg, pretrained=False).eval()
    x = torch.randn(1, 3, SIZE, SIZE)
    with FlopCounterMode(display=False) as fc:
        m(x)
    flops = fc.get_total_flops()                 # torch counts 2 FLOPs per multiply-add
    out = dict(config=cfg, params=n_params(m)[0], gflops=flops / 1e9, gmacs=flops / 2e9)
    mg = m.to(device); xg = x.to(device)
    for _ in range(20):
        torch.sigmoid(mg(xg))
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t = []
    for _ in range(n_gpu):
        s = time.perf_counter(); torch.sigmoid(mg(xg)); torch.cuda.synchronize(); t.append(time.perf_counter() - s)
    out.update(gpu_ms_median=1e3 * np.median(t), gpu_ms_p95=1e3 * np.percentile(t, 95),
               gpu_peak_mem_mb=torch.cuda.max_memory_allocated() / 2**20)
    # CPU: decoded RGB image -> resized canvas -> normalised tensor -> model (incl. DCT) -> mask
    torch.set_num_threads(4); mc = m.cpu()
    imgs = []
    if frame is not None:
        for p in frame.image.head(n_cpu):
            with Image.open(p) as im:
                imgs.append(im.convert("RGB"))
    else:
        imgs = [Image.new("RGB", (640, 480))] * n_cpu
    mc(to_tensor(imgs[0].resize((SIZE, SIZE)))[None])
    t = []
    for im in imgs:
        s = time.perf_counter()
        xx = to_tensor(im.resize((SIZE, SIZE), Image.Resampling.BILINEAR))[None]
        (torch.sigmoid(mc(xx)) >= THRESHOLD)
        t.append(time.perf_counter() - s)
    out.update(cpu_threads=4, cpu_ms_median=1e3 * np.median(t), cpu_ms_p95=1e3 * np.percentile(t, 95))
    return out


def manip_type(path):
    n = Path(path).name.upper()
    return "copy-move (Tp_S)" if n.startswith("TP_S") else "splicing (Tp_D)" if n.startswith("TP_D") else "authentic"


def area_bin(a):
    return "<=1%" if a <= 0.01 else "1-5%" if a <= 0.05 else "5-20%" if a <= 0.20 else ">20%"


# ---------------------------------------------------------------------
# External datasets (never used for training, selection or thresholds)
# ---------------------------------------------------------------------
def _close(mask_u8, k=5):
    m = Image.fromarray(mask_u8)
    return np.array(m.filter(ImageFilter.MaxFilter(k)).filter(ImageFilter.MinFilter(k)))


def build_coverage(out_dir):
    """This Kaggle copy (ma7moud3tef/coverage) has 100 originals N.tif and 100 forgeries Nt.tif
    but NO mask files. The pasted (target) region is therefore DERIVED as the pixels where Nt
    differs from N (lossless TIFF), followed by a 5x5 morphological closing. This derived
    'pasted-target' convention is documented and audited with saved overlays."""
    root = next(p for p in Path(KAGGLE_INPUT).rglob("coverage") if p.is_dir() and any(p.glob("*t.tif")))
    mdir = out_dir / "coverage_derived_masks"; mdir.mkdir(parents=True, exist_ok=True)
    rows, skipped = [], []
    for t in sorted(root.glob("*t.tif"), key=lambda p: int(p.stem[:-1])):
        o = root / (t.stem[:-1] + ".tif")
        a = np.array(Image.open(o).convert("RGB")).astype(np.int16)
        b = np.array(Image.open(t).convert("RGB")).astype(np.int16)
        if a.shape != b.shape:
            skipped.append(dict(image=t.name, reason=f"size {a.shape} vs {b.shape}")); continue
        m = (np.abs(a - b).max(-1) > 0).astype(np.uint8) * 255
        m = _close(m)
        if m.sum() == 0:
            skipped.append(dict(image=t.name, reason="identical to original")); continue
        mp = mdir / (t.stem + "_mask.png"); Image.fromarray(m).save(mp)
        rows.append(dict(image=str(t), mask=str(mp), label=1, group="cov" + t.stem[:-1],
                         area=float((m > 0).mean())))
        rows.append(dict(image=str(o), mask="", label=0, group="cov" + t.stem[:-1], area=0.0))
    return pd.DataFrame(rows), pd.DataFrame(skipped)


def build_columbia(out_dir):
    """Columbia uncompressed: *_edgemask.jpg colours (README): red = region from camera 1,
    green = region from camera 2 (bright = near boundary, regular = far). Which side is 'spliced'
    is not defined by the dataset, so the rule is fixed here BEFORE evaluation:
      primary   : the SMALLER of the two camera regions is the manipulated region
      secondary : orientation-invariant F1 = max(F1 vs red, F1 vs green), reported separately."""
    base = next(p for p in Path(KAGGLE_INPUT).rglob("4cam_splc") if p.is_dir() and (p / "4cam_splc").is_dir())
    root = base.parent
    mdir = out_dir / "columbia_masks"; mdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for t in sorted((base / "4cam_splc").glob("*.tif")):
        e = base / "edgemask" / (t.stem + "_edgemask.jpg")
        if not e.exists():
            continue
        a = np.array(Image.open(e).convert("RGB")).astype(np.int16)
        red = (a[..., 0] > 100) & (a[..., 1] < 80)
        green = (a[..., 1] > 100) & (a[..., 0] < 80)
        prim, alt = (red, green) if red.sum() <= green.sum() else (green, red)
        pp = mdir / (t.stem + "_primary.png"); ap = mdir / (t.stem + "_alt.png")
        Image.fromarray(prim.astype(np.uint8) * 255).save(pp); Image.fromarray(alt.astype(np.uint8) * 255).save(ap)
        rows.append(dict(image=str(t), mask=str(pp), alt_mask=str(ap), label=1, group=t.stem,
                         area=float(prim.mean()), unlabeled_frac=float(1 - (red | green).mean())))
    for t in sorted((root / "4cam_auth" / "4cam_auth").glob("*.tif")):
        rows.append(dict(image=str(t), mask="", alt_mask="", label=0, group=t.stem, area=0.0, unlabeled_frac=0.0))
    return pd.DataFrame(rows)


def overlay_sheet(frame, path, n=12, title=""):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    sub = frame[frame.label == 1].head(n)
    fig, ax = plt.subplots(len(sub), 2, figsize=(7, 2.6 * len(sub)), squeeze=False)
    for r, (_, row) in zip(ax, sub.iterrows()):
        im = np.array(Image.open(row.image).convert("RGB")); m = np.array(Image.open(row["mask"])) > 0
        r[0].imshow(im); r[0].set_title(Path(row.image).name, fontsize=7)
        ov = np.zeros((*m.shape, 4)); ov[..., 0] = 1; ov[..., 3] = m * .5
        r[1].imshow(im); r[1].imshow(ov); r[1].set_title("red = evaluated manipulated region", fontsize=7)
        for a in r: a.axis("off")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


class AltMaskData(ForgeryData):
    """Returns the alternative (orientation-swapped) Columbia mask in place of the primary one."""
    def __init__(self, frame, chain):
        f = frame.copy(); f["mask"] = f["alt_mask"]
        super().__init__(f, "eval", chain=chain)


# ---------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------
def run_final_eval(log=print, force=False, boot_reps=2000):
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    lock = EVAL_DIR / "TEST_EVALUATED.json"
    assert force or not lock.exists(), "Test already evaluated once; read saved results instead."
    device = torch.device("cuda")
    _, val_df, test_df, info = load_split(log=lambda m: None)
    runs = load_runs(device)
    log(f"Loaded {len(runs)} runs: {', '.join(runs)}")
    expected = {f"{c}_s42" for c in "CDEFGH"} | {f"{c}_s{s}" for c in "CDE" for s in (7, 2026)}
    missing = expected - set(runs)
    if missing:
        log(f"WARNING: missing runs {sorted(missing)} — results will say so")
    save_json(dict(started=now(), runs=sorted(runs), missing=sorted(missing), split=info,
                   threshold=THRESHOLD, conditions=EVAL_CONDITIONS), lock)

    # ---- 1. CASIA test, all conditions --------------------------------------
    per_image, summary = [], []
    for cond, chain in EVAL_CONDITIONS.items():
        t0 = time.time()
        meters = eval_frame(runs, test_df, chain, device)
        for k, m in meters.items():
            s = m.summary(); r = runs[k]
            summary.append(dict(dataset="CASIA-test", condition=cond, group=CONDITION_GROUP[cond],
                                run=k, cfg=r["cfg"], seed=r["seed"], **s))
            f = m.frame(); f["run"] = k; f["cfg"] = r["cfg"]; f["seed"] = r["seed"]; f["condition"] = cond
            per_image.append(f)
        log(f"CASIA test | {cond:22s} | {time.time() - t0:5.1f}s | " +
            " ".join(f"{k}:{meters[k].summary()['f1']:.3f}" for k in sorted(meters)))
    per_image = pd.concat(per_image, ignore_index=True)
    per_image["group"] = test_df.group.to_numpy()[per_image.idx.to_numpy()]
    per_image["image"] = test_df.image.to_numpy()[per_image.idx.to_numpy()]
    per_image.to_csv(EVAL_DIR / "casia_test_per_image.csv.gz", index=False)
    summ = pd.DataFrame(summary); summ.to_csv(EVAL_DIR / "casia_test_summary_per_run.csv", index=False)

    # ---- 2. External datasets ---------------------------------------------------
    ext_summary = []
    cov, cov_skip = build_coverage(EVAL_DIR); cov_skip.to_csv(EVAL_DIR / "coverage_skipped.csv", index=False)
    col = build_columbia(EVAL_DIR)
    cov.to_csv(EVAL_DIR / "coverage_manifest.csv", index=False); col.to_csv(EVAL_DIR / "columbia_manifest.csv", index=False)
    overlay_sheet(cov, EVAL_DIR / "audit_coverage_masks.png", title="COVERAGE: derived pasted-target masks")
    overlay_sheet(col, EVAL_DIR / "audit_columbia_masks.png", title="Columbia: primary (smaller-region) masks")
    log(f"COVERAGE: {int(cov.label.sum())} forged + {int((cov.label == 0).sum())} originals, skipped {len(cov_skip)}; "
        f"Columbia: {int(col.label.sum())} spliced + {int((col.label == 0).sum())} authentic")
    ext_per_image = []
    for name, frame in (("COVERAGE", cov), ("Columbia", col)):
        for cond, chain in EVAL_CONDITIONS.items():
            meters = eval_frame(runs, frame, chain, device)
            alt = None
            if name == "Columbia":
                ds = AltMaskData(frame, chain)
                loader = make_loader(ds, 16, False, workers=4)
                alt = {k: Meter() for k in runs}
                with torch.no_grad():
                    for x, y, lab, idx in loader:
                        x = x.to(device); y = y.to(device); lab_t = torch.as_tensor(lab, device=device)
                        for k, r in runs.items():
                            with torch.autocast("cuda", dtype=torch.float16):
                                alt[k].add(r["model"](x), y, lab_t, idx)
            for k, m in meters.items():
                s = m.summary(); r = runs[k]
                row = dict(dataset=name, condition=cond, group=CONDITION_GROUP[cond], run=k, cfg=r["cfg"], seed=r["seed"], **s)
                f = m.frame()
                if alt is not None:
                    fa = alt[k].frame()
                    inv = np.maximum(f.f1.to_numpy(), fa.f1.to_numpy())
                    man = (f.label == 1).to_numpy()
                    row["f1_orientation_invariant"] = float(inv[man].mean())
                    f["f1_alt"] = fa.f1.to_numpy(); f["f1_invariant"] = inv
                ext_summary.append(row)
                f["run"] = k; f["cfg"] = r["cfg"]; f["seed"] = r["seed"]; f["condition"] = cond; f["dataset"] = name
                f["group"] = frame.group.to_numpy()[f.idx.to_numpy()]
                ext_per_image.append(f)
        log(f"{name} done")
    ext = pd.DataFrame(ext_summary); ext.to_csv(EVAL_DIR / "external_summary_per_run.csv", index=False)
    ext_pi = pd.concat(ext_per_image, ignore_index=True); ext_pi.to_csv(EVAL_DIR / "external_per_image.csv.gz", index=False)

    # ---- 3. Seed aggregation ------------------------------------------------------
    allsum = pd.concat([summ, ext], ignore_index=True)
    metrics = ["f1", "iou", "pixel_ap", "mcc_pooled", "auth_fp_pct", "auth_any_pred_pct"]
    if "f1_orientation_invariant" in allsum:
        metrics.append("f1_orientation_invariant")
    agg = allsum.groupby(["dataset", "condition", "group", "cfg"])[metrics].agg(["mean", "std", "count"])
    agg.columns = ["_".join(c) for c in agg.columns]; agg = agg.reset_index()
    agg.to_csv(EVAL_DIR / "summary_by_config_seedmean.csv", index=False)
    grp = allsum.groupby(["dataset", "group", "cfg", "seed"])["f1"].mean().reset_index()
    grp = grp.groupby(["dataset", "group", "cfg"])["f1"].agg(["mean", "std", "count"]).reset_index()
    grp.to_csv(EVAL_DIR / "summary_by_condition_group.csv", index=False)
    worst = allsum[allsum.condition != "reference"].groupby(["dataset", "run", "cfg", "seed"])["f1"].min().reset_index()
    worst.to_csv(EVAL_DIR / "worst_condition_f1_per_run.csv", index=False)
    ref = allsum[allsum.condition == "reference"][["dataset", "run", "f1"]].rename(columns={"f1": "f1_ref"})
    drop = allsum.merge(ref, on=["dataset", "run"]); drop["f1_change_from_reference"] = drop.f1 - drop.f1_ref
    drop.to_csv(EVAL_DIR / "paired_change_from_reference.csv", index=False)

    # ---- 4. Paired group bootstrap for planned contrasts ------------------------
    rows = []
    pi_all = pd.concat([per_image.assign(dataset="CASIA-test"), ext_pi], ignore_index=True)
    pi_all = pi_all[pi_all.label == 1]
    for dataset in pi_all.dataset.unique():
        P = pi_all[pi_all.dataset == dataset]
        for gname in ["reference", "seen", "heldout_severity", "heldout_operation", "heldout_composition"]:
            conds = [c for c, g in CONDITION_GROUP.items() if g == gname]
            Q = P[P.condition.isin(conds)]
            for a, b, desc in CONTRASTS:
                seeds_a = sorted(Q[Q.cfg == a].seed.unique()); seeds_b = sorted(Q[Q.cfg == b].seed.unique())
                common = sorted(set(seeds_a) & set(seeds_b))
                use = common if len(common) >= 2 else [42]   # single-seed configs compared on seed 42 only
                A = Q[(Q.cfg == a) & Q.seed.isin(use)].groupby(["condition", "idx"]).agg(f1=("f1", "mean"), g=("group", "first"))
                B = Q[(Q.cfg == b) & Q.seed.isin(use)].groupby(["condition", "idx"]).f1.mean()
                if A.empty or B.empty:
                    continue
                J = A.join(B.rename("f1_b"), how="inner")
                est, lo, hi, ng = group_bootstrap((J.f1 - J.f1_b).to_numpy(), J.g.to_numpy(), reps=boot_reps)
                rows.append(dict(dataset=dataset, condition_group=gname, contrast=f"{a} - {b}", meaning=desc,
                                 seeds=",".join(map(str, use)), mean_diff_f1=est, ci95_low=lo, ci95_high=hi,
                                 ci_excludes_zero=bool(lo > 0 or hi < 0), resampled_groups=ng,
                                 images=int(len(J))))
    boot = pd.DataFrame(rows); boot.to_csv(EVAL_DIR / "paired_bootstrap_contrasts.csv", index=False)
    log("Bootstrap contrasts written")

    # ---- 5. Efficiency ------------------------------------------------------------
    eff = pd.DataFrame([efficiency(c, device, frame=test_df) for c in "CDEFGH"])
    eff.to_csv(EVAL_DIR / "efficiency.csv", index=False); log("\n" + eff.to_string(index=False))

    # ---- 6. Gate analysis (E runs) --------------------------------------------------
    gate_rows, alpha_rows = [], []
    for k, r in runs.items():
        if r["cfg"] != "E":
            continue
        m = r["model"]
        for cond in ["reference", "jpeg60", "jpeg30", "resample0.50", "blur1.0"]:
            for ov in [None, "mean", "shuffle", 0.5, 1.0]:
                m.fuse8.override = ov; m.fuse16.override = ov
                meter = eval_frame({k: r}, test_df, EVAL_CONDITIONS[cond], device)[k]
                gate_rows.append(dict(run=k, seed=r["seed"], condition=cond,
                                      intervention="learned" if ov is None else str(ov), f1=meter.summary()["f1"]))
            m.fuse8.override = None; m.fuse16.override = None
            # mean alpha per image under this condition
            ds = ForgeryData(test_df, "eval", chain=EVAL_CONDITIONS[cond])
            loader = make_loader(ds, 16, False, workers=4)
            with torch.no_grad():
                for x, y, lab, idx in loader:
                    with torch.autocast("cuda", dtype=torch.float16):
                        m(x.to(device))
                    a8 = m.fuse8.last_alpha.float().flatten(1).mean(1).cpu().numpy()
                    a16 = m.fuse16.last_alpha.float().flatten(1).mean(1).cpu().numpy()
                    for j in range(len(lab)):
                        alpha_rows.append(dict(run=k, seed=r["seed"], condition=cond, idx=int(idx[j]),
                                               label=int(lab[j]), alpha8=float(a8[j]), alpha16=float(a16[j])))
    gate = pd.DataFrame(gate_rows); gate.to_csv(EVAL_DIR / "gate_interventions.csv", index=False)
    alpha = pd.DataFrame(alpha_rows); alpha.to_csv(EVAL_DIR / "gate_alpha_per_image.csv.gz", index=False)
    if len(alpha):
        paired = alpha.pivot_table(index=["run", "idx"], columns="condition", values="alpha8")
        pa = pd.DataFrame({c: (paired[c] - paired["reference"]).describe() for c in paired.columns if c != "reference"})
        pa.to_csv(EVAL_DIR / "gate_alpha8_paired_change.csv")

    # ---- 7. Failure analysis --------------------------------------------------------
    fa = per_image[per_image.label == 1].copy()
    fa["area_bin"] = fa.gt_area.map(area_bin); fa["type"] = fa.image.map(manip_type)
    fa.groupby(["cfg", "condition", "area_bin"]).f1.agg(["mean", "count"]).reset_index().to_csv(
        EVAL_DIR / "failure_by_area.csv", index=False)
    fa.groupby(["cfg", "condition", "type"]).f1.agg(["mean", "count"]).reset_index().to_csv(
        EVAL_DIR / "failure_by_type.csv", index=False)
    # where frequency fusion makes predictions worse (E vs C, seed-mean, reference)
    ec = fa[fa.condition == "reference"].pivot_table(index="idx", columns="cfg", values="f1", aggfunc="mean")
    if {"E", "C"} <= set(ec.columns):
        ec["E_minus_C"] = ec.E - ec.C
        ec.sort_values("E_minus_C").head(30).to_csv(EVAL_DIR / "largest_losses_E_vs_C.csv")

    # ---- 8. Figures -------------------------------------------------------------------
    plot_degradation(agg, EVAL_DIR / "fig_degradation_curves.png")
    plot_contrasts(boot, EVAL_DIR / "fig_bootstrap_contrasts.png")
    lock_info = json.loads(lock.read_text()); lock_info["finished"] = now(); save_json(lock_info, lock)
    return dict(summary=agg, boot=boot, eff=eff, gate=gate)


def plot_degradation(agg, path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    conds = list(EVAL_CONDITIONS)
    ds = agg.dataset.unique()
    fig, axes = plt.subplots(len(ds), 1, figsize=(13, 3.6 * len(ds)), squeeze=False)
    for ax, d in zip(axes[:, 0], ds):
        for cfg in "CDEFGH":
            s = agg[(agg.dataset == d) & (agg.cfg == cfg)].set_index("condition").reindex(conds)
            if s.f1_mean.isna().all():
                continue
            ax.errorbar(range(len(conds)), s.f1_mean, yerr=s.f1_std.fillna(0), marker="o", ms=3, capsize=2, label=cfg)
        ax.set_xticks(range(len(conds))); ax.set_xticklabels(conds, rotation=35, ha="right", fontsize=8)
        ax.set_ylabel("mean foreground F1"); ax.set_title(d); ax.grid(alpha=.25); ax.legend(ncol=6, fontsize=8)
        for x in (0.5, 5.5, 8.5, 11.5):
            ax.axvline(x, color="k", lw=.5, ls=":")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_contrasts(boot, path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    if boot.empty:
        return
    ds = boot.dataset.unique()
    fig, axes = plt.subplots(1, len(ds), figsize=(6 * len(ds), 6), squeeze=False)
    for ax, d in zip(axes[0], ds):
        b = boot[boot.dataset == d].reset_index(drop=True)
        y = np.arange(len(b))
        ax.errorbar(b.mean_diff_f1, y, xerr=[b.mean_diff_f1 - b.ci95_low, b.ci95_high - b.mean_diff_f1], fmt="o", capsize=2)
        ax.axvline(0, color="k", lw=1)
        ax.set_yticks(y); ax.set_yticklabels(b.contrast + " | " + b.condition_group, fontsize=7)
        ax.set_title(f"{d}: paired F1 difference, 95% group-bootstrap CI"); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
