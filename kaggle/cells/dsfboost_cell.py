# =====================================================================
# DSF BOOST (evaluation only, NO training). Runs only when SESSION == "dsfboost".
# Uses the finished DSF-Net runs (attached output of Version 10). For every model:
#   single       : one checkpoint, threshold 0.5 (same as before)
#   +TTA         : average with the horizontally flipped prediction
#   ensembles    : mean probability of several checkpoints (M0 seeds; all DSF runs)
#   val-threshold: pixel threshold chosen on the VALIDATION split only (never on test)
# Datasets: CASIA v2 strict test (reference + 4 degradations), COVERAGE, Columbia, CASIA v1.0
# (CASIA v1 shares source photos with CASIA v2 -> always labelled as such).
# thesis_lib.py / thesis_eval.py are NOT modified.
# =====================================================================
if SESSION == "dsfboost":
    import json, time, subprocess, itertools
    from pathlib import Path
    from sklearn.metrics import roc_auc_score
    for _n in ("dsfnet.py", "run_dsf.py"):
        Path("/kaggle/working/" + _n).write_text(DSF_SRC[_n])
    import dsfnet
    import thesis_lib as TL, thesis_eval as TE
    dev = torch.device("cuda")
    OUT = WORK / "dsf_boost"; OUT.mkdir(parents=True, exist_ok=True)
    def blog(m):
        line = f"{now()} | boost | {m}"; print(line, flush=True)
        with open(OUT / "log_boost.txt", "a") as f: f.write(line + "\n")

    # ---- 1. load every finished DSF run (validation-selected best.pt) -----------------
    base = {}
    for cj in sorted(Path("/kaggle/input").rglob("runs/dsf/*/complete.json")):
        j = json.loads(cj.read_text())
        if j["run"] in base: continue
        m = TL.build_model(j["config"], pretrained=False)
        m.load_state_dict(torch.load(cj.parent / "best.pt", map_location="cpu", weights_only=False)["model"], strict=True)
        base[j["run"]] = m.to(dev).eval()
        blog(f"loaded {j['run']} (best epoch {j['best_epoch']}, val F1 {j['best_row']['val_f1']:.4f})")
    assert len(base) >= 2, "attach the Version 10 output (runs/dsf) as notebook input"
    names = sorted(base)
    m0 = [k for k in names if k.startswith("M0_")]
    GROUPS = {k: [k] for k in names}
    if len(m0) >= 2: GROUPS["ENS_M0x%d" % len(m0)] = m0
    GROUPS["ENS_DSFx%d" % len(names)] = names
    VARIANTS = [(g, tta) for g in GROUPS for tta in (False, True)]
    vname = lambda g, tta: g + ("+TTA" if tta else "")
    blog("variants: " + ", ".join(vname(*v) for v in VARIANTS))

    TH = torch.linspace(0.05, 0.95, 19, device=dev); I05 = 9
    KK = int(SIZE * SIZE * 0.01)

    @torch.no_grad()
    def run_frame(frame, chain, workers=4, batch=8):
        loader = make_loader(ForgeryData(frame, "eval", chain=chain), batch, False, workers=workers)
        z = lambda: torch.zeros(19, device=dev, dtype=torch.float64)
        acc = {v: dict(f1=[], iou=[], score=[], lab=[], idx=[], ptp=z(), pfp=z(), pfn=z(), afp=z(), apx=0) for v in VARIANTS}
        for x, y, lab, idx in loader:
            x = x.to(dev); t = (y.to(dev) > 0.5).flatten(1)[None]
            lab = torch.as_tensor(lab, device=dev); man = lab == 1; au = lab == 0
            P, PF = {}, {}
            with torch.autocast("cuda", dtype=torch.float16):
                for k, m in base.items():
                    P[k] = torch.sigmoid(m(x).float())
                    PF[k] = torch.sigmoid(m(torch.flip(x, dims=[3])).float()).flip(dims=[3])
            for (g, tta) in VARIANTS:
                ks = GROUPS[g]
                p = torch.stack([(P[k] + PF[k]) / 2 if tta else P[k] for k in ks]).mean(0).flatten(1)
                pred = p[None] >= TH[:, None, None]
                tp = (pred & t).sum(2).double(); fp = (pred & ~t).sum(2).double(); fn = (~pred & t).sum(2).double()
                f1 = torch.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn).clamp_min(1), torch.zeros_like(tp))
                iou = torch.where(tp + fp + fn > 0, tp / (tp + fp + fn).clamp_min(1), torch.zeros_like(tp))
                a = acc[(g, tta)]
                a["f1"].append(f1[:, man].T.cpu()); a["iou"].append(iou[:, man].T.cpu())
                a["score"].append(p.topk(KK, dim=1).values.mean(1).cpu()); a["lab"].append(lab.cpu()); a["idx"].append(torch.as_tensor(idx))
                a["ptp"] += tp[:, man].sum(1); a["pfp"] += fp[:, man].sum(1); a["pfn"] += fn[:, man].sum(1)
                a["afp"] += fp[:, au].sum(1); a["apx"] += int(au.sum()) * SIZE * SIZE
        res = {}
        for v, a in acc.items():
            F = torch.cat(a["f1"]).numpy(); I = torch.cat(a["iou"]).numpy()
            s = torch.cat(a["score"]).numpy(); l = torch.cat(a["lab"]).numpy()
            res[v] = dict(F=F.mean(0), I=I.mean(0), Fper=F, ids=torch.cat(a["idx"]).numpy()[l == 1],
                          pf1=(2 * a["ptp"] / (2 * a["ptp"] + a["pfp"] + a["pfn"]).clamp_min(1)).cpu().numpy(),
                          piou=(a["ptp"] / (a["ptp"] + a["pfp"] + a["pfn"]).clamp_min(1)).cpu().numpy(),
                          afp=(100 * a["afp"] / max(a["apx"], 1)).cpu().numpy() if a["apx"] else np.full(19, np.nan),
                          auc=roc_auc_score(l, s) if len(set(l)) > 1 else float("nan"),
                          acc=((s >= 0.5) == l).mean() if len(set(l)) > 1 else float("nan"))
        return res

    # ---- 2. threshold chosen on VALIDATION only ------------------------------------
    train_df, val_df, test_df, _ = load_split(log=lambda m: None)
    t0 = time.time(); rv = run_frame(val_df, [])
    rvd = run_frame(val_df, EVAL_CONDITIONS["jpeg60"])
    best_i = {}
    for v in VARIANTS:
        sc = 0.5 * (rv[v]["F"] + rvd[v]["F"])            # same rule as checkpoint selection: clean + degraded
        best_i[v] = int(sc.argmax())
        blog(f"val {vname(*v):24s} | F1@0.5 {rv[v]['F'][I05]:.4f} | best th {float(TH[best_i[v]]):.2f} "
             f"-> val F1 {rv[v]['F'][best_i[v]]:.4f}, deg-F1 {rvd[v]['F'][best_i[v]]:.4f}")
    blog(f"validation pass {time.time() - t0:.0f}s")

    # ---- 3. test sets (used once, after all choices are fixed) ----------------------
    EV = WORK / "runs" / "dsf" / "eval"; EV.mkdir(parents=True, exist_ok=True)
    cov, _ = TE.build_coverage(EV); col = TE.build_columbia(EV)
    sets = [("CASIA v2 strict test", test_df, c) for c in ["reference", "jpeg60", "jpeg30", "blur1.0", "resample0.50>jpeg45"]]
    sets += [("COVERAGE", cov, "reference"), ("Columbia", col, "reference")]

    # CASIA v1.0: images from the Kaggle CASIA dataset, masks from github.com/namtpham/casia1groundtruth,
    # pairing = the manifest built and audited on the server PC (2 bad pairs excluded there).
    try:
        c1root = next(p for p in Path("/kaggle/input").rglob("CASIA1") if p.is_dir() and "__MACOSX" not in str(p) and (p / "Sp").is_dir() and (p / "Au").is_dir())
        gt = Path("/kaggle/working/casia1gt")
        if not gt.exists():
            subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/namtpham/casia1groundtruth", str(gt)], check=True)
            for z in gt.rglob("*.zip"):
                subprocess.run(["unzip", "-q", "-o", str(z), "-d", str(gt / "unz")], check=True)
        gtfiles = {p.name: p for p in gt.rglob("*_gt.png")}
        M = pd.read_csv(io.StringIO(C1_MANIFEST))
        rows = []
        for r in M.itertuples():
            img = c1root / ("Au" if r.label == 0 else "Sp") / r.image
            msk = "" if r.label == 0 else str(gtfiles.get(r.mask, ""))
            if img.exists() and (r.label == 0 or msk):
                rows.append(dict(image=str(img), mask=msk, label=int(r.label), kind=r.kind))
        c1 = pd.DataFrame(rows)
        blog(f"CASIA v1: {len(c1)} / {len(M)} pairs found ({(c1.label == 1).sum()} tampered, {(c1.label == 0).sum()} authentic)")
        if len(c1) > 0.95 * len(M):
            sets.append(("CASIA v1 (shares sources with v2)", c1, "reference"))
    except Exception as e:
        blog(f"CASIA v1 skipped: {type(e).__name__}: {e}")

    rows, kind_rows = [], []
    for dname, frame, cond in sets:
        t0 = time.time(); r = run_frame(frame, EVAL_CONDITIONS[cond])
        for v in VARIANTS:
            for rule, i in (("th0.5", I05), ("val-th", best_i[v])):
                q = r[v]
                rows.append(dict(dataset=dname, condition=cond, variant=vname(*v), threshold_rule=rule, threshold=round(float(TH[i]), 2),
                                 f1=q["F"][i], iou=q["I"][i], pooled_f1=q["pf1"][i], pooled_iou=q["piou"][i],
                                 auth_fp_pct=q["afp"][i], img_auc=q["auc"], img_acc=q["acc"]))
                if dname.startswith("CASIA v1"):
                    kinds = frame.kind.to_numpy()[q["ids"]]
                    for kd in ("splice", "copymove"):
                        kind_rows.append(dict(variant=vname(*v), threshold_rule=rule, kind=kd, n=int((kinds == kd).sum()),
                                              f1=q["Fper"][kinds == kd, i].mean()))
        blog(f"{dname} | {cond} | {time.time() - t0:.0f}s")
    R = pd.DataFrame(rows); R.to_csv(OUT / "dsf_boost_results.csv", index=False)
    if kind_rows: pd.DataFrame(kind_rows).to_csv(OUT / "dsf_boost_casia1_by_kind.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 40)
    for rule in ("th0.5", "val-th"):
        print(f"\n=== per-image F1 ({rule}) ===")
        print(R[R.threshold_rule == rule].pivot_table(index="variant", columns=["dataset", "condition"], values="f1").round(4).to_string())
    ref = R[R.condition == "reference"]
    for met in ("pooled_f1", "iou", "img_auc", "img_acc", "auth_fp_pct"):
        print(f"\n=== {met} (reference) ===")
        print(ref.pivot_table(index=["variant", "threshold_rule"], columns="dataset", values=met).round(4).to_string())
    if kind_rows:
        print("\n=== CASIA v1 per-image F1 by type ===")
        print(pd.DataFrame(kind_rows).pivot_table(index=["variant", "threshold_rule"], columns="kind", values="f1").round(4).to_string())
    z, mb = zip_dir(OUT, WORK / "dsf_boost_results.zip"); blog(f"Backup dsf_boost_results.zip: {mb:.1f} MiB, integrity PASSED")
    blog("DSF BOOST FINISHED")
