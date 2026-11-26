import os as _os
KAGGLE_INPUT = _os.environ.get("KAGGLE_INPUT", "/kaggle/input")
KAGGLE_WORKING = _os.environ.get("KAGGLE_WORKING", "/kaggle/working")
# One training worker per GPU. Launched by the runner cell.
import sys, json, time, argparse
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from thesis_lib import *

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)          # e.g. "C:42,E:42"
    ap.add_argument("--deadline", type=float, required=True)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--name", default="w")
    ap.add_argument("--encoder", default=None)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--split", default="strict", choices=["strict", "random"])
    ap.add_argument("--patience", type=int, default=None)
    a = ap.parse_args()
    if a.encoder: os.environ["THESIS_ENCODER"] = a.encoder
    if a.width: os.environ["THESIS_WIDTH"] = str(a.width)
    HP["num_workers"] = a.workers
    os.environ["THESIS_SPLIT"] = a.split
    if a.patience: HP["patience"] = a.patience
    DEVICE = torch.device("cuda")                      # CUDA_VISIBLE_DEVICES set by runner
    LOG = RUNS_DIR / f"log_{a.name}.txt"

    def log(msg):
        line = f"{now()} | {a.name} | {msg}"
        print(line, flush=True)
        with open(LOG, "a") as f:
            f.write(line + "\n")

    if a.split == "random":
        root = WORK / "runs_random"
        train_df, val_df = (pd.read_csv(root / f"random_{k}.csv").fillna({"mask": ""}) for k in ("train", "val"))
        tag = "_random"
    else:
        root = RUNS_DIR
        train_df, val_df, _, _ = load_split(log=lambda m: None)
        tag = ""
    DCT_STATS = torch.load(root / "dct_stats.pt")
    if a.smoke:
        train_df = train_df.groupby("label", group_keys=False).apply(lambda d: d.sample(32, random_state=0))
        val_df = val_df.groupby("label", group_keys=False).apply(lambda d: d.sample(24, random_state=0))
        root = WORK / "smoke"
    for item in a.runs.split(","):
        cfg, seed = item.split(":")
        try:
            res = train_run(cfg, int(seed), train_df, val_df, DCT_STATS, DEVICE, deadline=a.deadline,
                            run_root=root, epochs=a.epochs, log=log, tag=tag + ("_smoke" if a.smoke else ""))
        except Exception as e:
            import traceback
            log(f"FAILED {cfg}:{seed}: {type(e).__name__}: {e}\n{traceback.format_exc()}")
            raise
        if res is None:
            log("time guard reached; stopping this worker cleanly"); break
        log(f"DONE {res['run']}: best epoch {res['best_epoch']}/{res['epochs_run']} | "
            f"val F1 {res['best_row']['val_f1']:.4f} | deg-F1 {res['best_row']['val_deg_f1']:.4f}")
    log("worker finished")

if __name__ == "__main__":
    main()
