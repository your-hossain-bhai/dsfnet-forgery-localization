# CASIA v1.0 cross-dataset test (no fine-tuning) for every trained run.
# Metric definitions copied from boost_cell.py part B so numbers are comparable:
#   per-image F1/IoU @0.5 over manipulated images, pooled pixel F1/IoU @0.5 over manipulated
#   images, image score = mean of top-1% pixel probabilities, image AUC / acc / balanced acc @0.5.
#   "best-threshold" F1 is an ORACLE chosen on the test set itself -> reported only as an upper bound.
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from thesis_lib import *
from sklearn.metrics import roc_auc_score
import thesis_lib as TL
if "--dsf" in sys.argv:
    import dsfnet                     # registers R0-R4/M0-M4 and patches TL.build_model

ARCH = {"A": "C", "B": "D"}          # A/B = C/D architectures trained without degradation augmentation


def load_dir(d, dev):
    runs = {}
    for cj in sorted(Path(d).glob("*/complete.json")):
        j = json.loads(cj.read_text())
        cfg = j["config"]
        enc = json.loads((cj.parent / "config.json").read_text()).get("encoder", "mnv3s")
        m = TL.build_model(ARCH.get(cfg, cfg), pretrained=False, encoder=enc,
                        width=json.loads((cj.parent / "config.json").read_text()).get("width"))
        m.load_state_dict(torch.load(cj.parent / "best.pt", map_location="cpu", weights_only=False)["model"], strict=True)
        runs[j["run"]] = dict(model=m.to(dev).eval(), cfg=cfg, seed=j["seed"], encoder=enc)
    return runs


@torch.no_grad()
def metrics(runs, frame, dev, workers=4, batch=8):
    TH = torch.linspace(0.05, 0.95, 19, device=dev)
    loader = make_loader(ForgeryData(frame, "eval", chain=[]), batch, False, workers=workers)
    z = lambda: torch.zeros(19, device=dev, dtype=torch.float64)
    acc = {k: dict(f1=[], iou=[], score=[], lab=[], idx=[], ptp=z(), pfp=z(), pfn=z()) for k in runs}
    kk = int(SIZE * SIZE * 0.01)
    for x, y, lab, idx in loader:
        x = x.to(dev); t = (y.to(dev) > 0.5).flatten(1)[None]
        lab = torch.as_tensor(lab, device=dev); man = lab == 1
        for k, r in runs.items():
            with torch.autocast("cuda", dtype=torch.float16):
                p = torch.sigmoid(r["model"](x).float()).flatten(1)
            pred = p[None] >= TH[:, None, None]
            tp = (pred & t).sum(2).double(); fp = (pred & ~t).sum(2).double(); fn = (~pred & t).sum(2).double()
            f1 = torch.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn).clamp_min(1), torch.zeros_like(tp))
            iou = torch.where(tp + fp + fn > 0, tp / (tp + fp + fn).clamp_min(1), torch.zeros_like(tp))
            a = acc[k]
            a["f1"].append(f1[:, man].T.cpu()); a["iou"].append(iou[:, man].T.cpu())
            a["score"].append(p.topk(kk, dim=1).values.mean(1).cpu()); a["lab"].append(lab.cpu()); a["idx"].append(torch.as_tensor(idx))
            a["ptp"] += tp[:, man].sum(1); a["pfp"] += fp[:, man].sum(1); a["pfn"] += fn[:, man].sum(1)
    rows, per_img = [], []
    for k, a in acc.items():
        F = torch.cat(a["f1"]).numpy(); I = torch.cat(a["iou"]).numpy()
        s = torch.cat(a["score"]).numpy(); l = torch.cat(a["lab"]).numpy(); ids = torch.cat(a["idx"]).numpy()
        pf1 = (2 * a["ptp"] / (2 * a["ptp"] + a["pfp"] + a["pfn"]).clamp_min(1)).cpu().numpy()
        piou = (a["ptp"] / (a["ptp"] + a["pfp"] + a["pfn"]).clamp_min(1)).cpu().numpy()
        i5 = 9; Fm = F.mean(0); pr = s >= 0.5
        rows.append(dict(run=k, cfg=runs[k]["cfg"], seed=runs[k]["seed"], encoder=runs[k]["encoder"],
                         n_manip=int((l == 1).sum()), n_auth=int((l == 0).sum()),
                         f1_per_image=Fm[i5], iou_per_image=I.mean(0)[i5],
                         f1_pooled=pf1[i5], iou_pooled=piou[i5],
                         oracle_best_th=float(TH[Fm.argmax()]), oracle_f1_per_image=Fm.max(),
                         img_auc=roc_auc_score(l, s) if len(set(l)) > 1 else float("nan"),
                         img_acc=(pr == l).mean(),
                         img_bal_acc=0.5 * (pr[l == 1].mean() + (~pr[l == 0]).mean())))
        man_ids = ids[l == 1]
        per_img.append(pd.DataFrame(dict(run=k, idx=man_ids, f1=F[:, i5], iou=I[:, i5])))
    return pd.DataFrame(rows), pd.concat(per_img, ignore_index=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dirs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--also_casia2_test", action="store_true")
    ap.add_argument("--skip", default="")
    ap.add_argument("--dsf", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cuda"); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    runs = {}
    for d in a.run_dirs:
        for k, v in load_dir(d, dev).items():
            if a.skip and any(s in k for s in a.skip.split(",")):
                continue
            runs[k] = v
    print(f"{now()} loaded {len(runs)} runs: {sorted(runs)}", flush=True)
    c1 = pd.read_csv(Path(KAGGLE_INPUT) / "casia1" / "casia1_manifest_eval.csv").fillna({"mask": ""})
    t0 = time.time()
    summ, pi = metrics(runs, c1, dev)
    summ.insert(0, "dataset", "CASIA v1.0 (cross-dataset, no fine-tuning; shares sources with CASIA v2)")
    summ.to_csv(out / "casia1_summary_per_run.csv", index=False)
    pi["kind"] = c1.kind.to_numpy()[pi.idx.to_numpy()]; pi["image"] = c1.image.to_numpy()[pi.idx.to_numpy()]
    pi.to_csv(out / "casia1_per_image.csv.gz", index=False)
    # by manipulation type (splice vs copy-move), per-image F1 @0.5
    pi.groupby(["run", "kind"])[["f1", "iou"]].mean().reset_index().to_csv(out / "casia1_by_kind.csv", index=False)
    print(f"{now()} CASIA v1 done in {(time.time()-t0)/60:.1f} min", flush=True)
    if a.also_casia2_test:
        _, _, te, _ = load_split(log=lambda m: None)
        s2, _ = metrics(runs, te, dev)
        s2.insert(0, "dataset", "CASIA v2 strict test (reproduction check)")
        s2.to_csv(out / "casia2_strict_test_summary_per_run.csv", index=False)
        print(f"{now()} CASIA v2 strict test done", flush=True)
    print("FINISHED", flush=True)
