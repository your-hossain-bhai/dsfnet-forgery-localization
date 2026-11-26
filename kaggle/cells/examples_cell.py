# =====================================================================
# DEMO EXAMPLES (evaluation only, no training). Runs only when SESSION == "examples".
# Picks example images for the Hugging Face demo from the CASIA v2 strict TEST split and
# from Columbia, scored with the demo model (DSF-Net M0 seed 42) (threshold 0.5): good, medium and failure
# cases plus authentic images, so the demo shows the model honestly.
# Output: /kaggle/working/demo_examples.zip (images as lossless PNG, ground-truth masks, meta.csv)
# =====================================================================
if SESSION == "examples":
    import json, zipfile
    from pathlib import Path
    for _n in ("dsfnet.py", "run_dsf.py"):
        Path("/kaggle/working/" + _n).write_text(DSF_SRC[_n])
    import dsfnet
    import thesis_lib as TL, thesis_eval as TE
    dev = torch.device("cuda")
    import urllib.request
    ck = WORK / "dsfnet_m0_seed42.pt"     # the exact checkpoint served by the Hugging Face demo
    urllib.request.urlretrieve("https://huggingface.co/spaces/Hossainbhatkhay/dsfnet-forgery-localization/resolve/main/checkpoints/dsfnet_m0_seed42.pt", ck)
    log(f"demo checkpoint sha256 {sha256(ck)}")
    model = TL.build_model("M0", pretrained=False)
    model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model"], strict=True)
    model = model.to(dev).eval()
    log("loaded demo model M0 seed 42")

    @torch.no_grad()
    def score_frame(frame):
        loader = make_loader(ForgeryData(frame, "eval", chain=[]), 8, False, workers=4)
        rows = []
        for x, y, lab, idx in loader:
            p = torch.sigmoid(model(x.to(dev)).float()).flatten(1)
            t = (y.to(dev) > 0.5).flatten(1); pr = p >= 0.5
            tp = (pr & t).sum(1).float(); fp = (pr & ~t).sum(1).float(); fn = (~pr & t).sum(1).float()
            f1 = torch.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn).clamp_min(1), torch.zeros_like(tp))
            sc = p.topk(int(SIZE * SIZE * 0.01), dim=1).values.mean(1)
            for i in range(len(idx)):
                rows.append(dict(idx=int(idx[i]), f1=float(f1[i]), score=float(sc[i]), gt_area=float(t[i].float().mean()),
                                 pred_area=float(pr[i].float().mean())))
        r = pd.DataFrame(rows).sort_values("idx").reset_index(drop=True)
        f = frame.reset_index(drop=True)
        return pd.concat([f[["image", "mask", "label"]], r[["f1", "score", "gt_area", "pred_area"]]], axis=1)

    _, _, test_df, _ = load_split(log=lambda m: None)
    T = score_frame(test_df)
    T["type"] = np.where(T.label == 0, "authentic", np.where(T.image.str.contains("Tp_S"), "copy-move", "splicing"))
    EV = WORK / "runs" / "dsf" / "eval"; EV.mkdir(parents=True, exist_ok=True)
    C = score_frame(TE.build_columbia(EV)); C["type"] = np.where(C.label == 0, "authentic", "splicing")
    log(f"CASIA test mean F1 (tampered) {T[T.label == 1].f1.mean():.4f}; Columbia {C[C.label == 1].f1.mean():.4f}")

    mid = lambda d: d[(d.gt_area > 0.03) & (d.gt_area < 0.4)]
    picks = []
    def take(d, n, how, note, ds):
        d = d.sort_values("f1", ascending=(how == "worst"))
        if how == "median":
            d = d.iloc[[len(d) // 2]]
        for r in d.head(n).itertuples():
            picks.append((ds, note, r))
    tt = T[T.label == 1]
    take(mid(tt[tt.type == "splicing"]), 3, "best", "good case (splicing)", "CASIA v2 test")
    take(mid(tt[tt.type == "copy-move"]), 2, "best", "good case (copy-move)", "CASIA v2 test")
    take(mid(tt[tt.type == "copy-move"]), 1, "median", "typical case (copy-move)", "CASIA v2 test")
    take(mid(tt), 2, "worst", "failure case", "CASIA v2 test")
    au = T[T.label == 0].sort_values("score")
    for r in au.head(1).itertuples(): picks.append(("CASIA v2 test", "authentic, correctly clean", r))
    for r in au.tail(1).itertuples(): picks.append(("CASIA v2 test", "authentic, false alarm", r))
    take(mid(C[C.label == 1]), 2, "best", "good case (splicing, other camera dataset)", "Columbia")
    take(mid(C[C.label == 1]), 1, "worst", "failure case (other camera dataset)", "Columbia")

    out = WORK / "demo_examples"; (out / "examples").mkdir(parents=True, exist_ok=True)
    meta = []
    for k, (ds, note, r) in enumerate(picks, 1):
        name = f"{k:02d}"
        with Image.open(r.image) as im:
            im.convert("RGB").save(out / "examples" / f"{name}.png")
            W, H = im.size
        if r.label == 1 and isinstance(r.mask, str) and r.mask:
            with Image.open(r.mask) as m:
                a = np.array(m)
            a = a[..., 0] if a.ndim == 3 else a
            g = Image.fromarray(((a > 0) * 255).astype(np.uint8)).resize((W, H), Image.Resampling.NEAREST)
        else:
            g = Image.fromarray(np.zeros((H, W), np.uint8))
        g.save(out / "examples" / f"{name}_gt.png")
        meta.append(dict(file=f"{name}.png", gt=f"{name}_gt.png", dataset=ds, note=note, type=r.type,
                         source=Path(r.image).name, edited_area_pct=round(100 * r.gt_area, 1),
                         f1_demo_model=round(r.f1, 3), image_score_demo_model=round(r.score, 3)))
    M = pd.DataFrame(meta); M.to_csv(out / "examples" / "meta.csv", index=False)
    print(M.to_string(index=False), flush=True)
    with zipfile.ZipFile(WORK / "demo_examples.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted((out / "examples").iterdir()):
            z.write(p, f"examples/{p.name}")
    log(f"demo_examples.zip written ({(WORK / 'demo_examples.zip').stat().st_size / 2**20:.1f} MiB)")
    log("EXAMPLES SESSION FINISHED")
