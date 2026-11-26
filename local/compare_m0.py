# Table: M0 (seed 42) vs D+MobileNetV3-Small (3 seeds) vs D+ResNet-34 (3 seeds), boost_cell metrics, threshold 0.5.
import pandas as pd, numpy as np, ntpath
W = r"E:\Thesis\local\kaggle\working"
cols = ["f1_per_image", "f1_pooled", "iou_per_image", "img_auc"]
rows = []
def add(ds, label, df, cm=None):
    m = df[cols].mean(); s = df[cols].std()
    r = dict(dataset=ds, model=label, n_seeds=len(df))
    for c in cols:
        r[c] = f"{m[c]:.3f}" + (f" ± {s[c]:.3f}" if len(df) > 1 else "")
    r["copymove_f1"] = cm if cm is not None else "–"
    rows.append(r)

def cm_f1(path, runs):
    k = pd.read_csv(path); k = k[k.run.isin(runs) & (k.kind == "copymove")]
    return f"{k.f1.mean():.3f}" if len(k) else "–"

old = lambda d: d[(d.cfg == "D") & ~d.run.str.contains("ep60") & ~d.run.str.contains("resnet34")]
r34 = lambda d: d[d.run.str.contains("resnet34")]
m0 = lambda d: d[d.run.str.startswith("M0_")]

# CASIA v2 strict test
o = pd.read_csv(W + r"\casia1_eval\casia2_strict_test_summary_per_run.csv")
r = pd.read_csv(W + r"\eval_D_resnet34_3seeds\casia2_strict_test_summary_per_run.csv")
n = pd.read_csv(W + r"\eval_dsf_M0\casia2_strict_test_summary_per_run.csv")
add("CASIA v2 strict test", "D + MNv3-S (1.16 M)", old(o)); add("CASIA v2 strict test", "D + ResNet-34 (21.5 M)", r34(r)); add("CASIA v2 strict test", "M0 MNv3-L + DCT (3.23 M)", m0(n))
# CASIA v1
o = pd.read_csv(W + r"\casia1_eval\casia1_summary_per_run.csv"); r = pd.read_csv(W + r"\eval_D_resnet34_3seeds\casia1_summary_per_run.csv"); n = pd.read_csv(W + r"\eval_dsf_M0\casia1_summary_per_run.csv")
add("CASIA v1 (shares sources with v2)", "D + MNv3-S (1.16 M)", old(o), cm_f1(W + r"\casia1_eval\casia1_by_kind.csv", old(o).run.tolist()))
add("CASIA v1 (shares sources with v2)", "D + ResNet-34 (21.5 M)", r34(r), cm_f1(W + r"\eval_D_resnet34_3seeds\casia1_by_kind.csv", r34(r).run.tolist()))
add("CASIA v1 (shares sources with v2)", "M0 MNv3-L + DCT (3.23 M)", m0(n), cm_f1(W + r"\eval_dsf_M0\casia1_by_kind.csv", m0(n).run.tolist()))
# COVERAGE / Columbia
o = pd.read_csv(W + r"\external_eval\external_summary_per_run.csv"); n = pd.read_csv(W + r"\eval_dsf_M0\external\external_summary_per_run.csv")
for ds in ("COVERAGE", "Columbia"):
    oo = o[o.dataset == ds]; nn = n[n.dataset == ds]
    add(ds, "D + MNv3-S (1.16 M)", old(oo)); add(ds, "D + ResNet-34 (21.5 M)", r34(oo)); add(ds, "M0 MNv3-L + DCT (3.23 M)", m0(nn))
T = pd.DataFrame(rows); T.to_csv(W + r"\eval_dsf_M0\comparison_M0_vs_D.csv", index=False)
pd.set_option("display.width", 250); print(T.to_string(index=False))
# train-vs-val gap at best epoch
def gap(p):
    h = pd.read_csv(p); b = h.loc[h.score.idxmax()]; return int(b.epoch), b.train_clean_f1, b.val_f1
print("\nbest-epoch gap (train clean F1 - val F1):")
for lab, ps in [("D + MNv3-S", [rf"E:\Thesis\local\kaggle\input\backup-extra\runs\D_s{s}\history.csv" for s in (42, 7, 2026)]),
                ("D + ResNet-34", [W + rf"\runs\D_resnet34_s{s}\history.csv" for s in (42, 7, 2026)]),
                ("M0", [W + r"\runs\dsf\M0_s42\history.csv"])]:
    g = [gap(p) for p in ps]
    print(f"  {lab:14s}", " | ".join(f"ep{e}: {t:.3f}-{v:.3f}={t - v:.3f}" for e, t, v in g))
