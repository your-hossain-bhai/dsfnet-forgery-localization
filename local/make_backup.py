# Builds E:\Thesis\THESIS_BACKUP_<date>.zip: code, results, logs, checkpoints (best.pt/last.pt), all .md.
# Dataset images are NOT included (CASIA v1/v2, COVERAGE, Columbia raw images and GT masks);
# their manifests (csv/json) are included so every result can be traced back to file names.
import os, sys, zipfile, hashlib, datetime
from pathlib import Path

T = Path(r"E:\Thesis")
OUT = T / f"THESIS_BACKUP_{sys.argv[1] if len(sys.argv) > 1 else datetime.date.today().strftime('%Y%m%d')}.zip"
IMG = {".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
items = []                                   # (src, arcname)

def add_tree(src, arc, skip_img=False, only_ext=None):
    for dp, dn, fs in os.walk(src):
        dn[:] = [d for d in dn if d not in ("__pycache__", ".venv")]
        for f in fs:
            p = Path(dp) / f; ext = p.suffix.lower()
            if p.name.endswith(".tmp") or ext == ".pyc":
                continue
            if skip_img and ext in IMG:
                continue
            if only_ext and ext not in only_ext:
                continue
            items.append((p, Path(arc) / p.relative_to(src)))

add_tree(T / "local" / "code", "local/code")
add_tree(T / "local" / "kaggle" / "working", "local/kaggle/working", skip_img=True)   # runs, eval results, logs
add_tree(T / "local" / "kaggle" / "input", "local/kaggle/input_manifests", only_ext={".csv", ".json", ".txt"})
add_tree(T / "handoff", "handoff")
add_tree(T / "dsfnet_pack", "dsfnet_pack")
for f in (T / "local").glob("*.md"):
    items.append((f, Path("local") / f.name))
for f in T.iterdir():
    if f.is_file() and f.suffix.lower() in {".md", ".py", ".ipynb", ".tex"}:
        items.append((f, Path("root") / f.name))
# the GT-match helper inputs we created (masks themselves excluded: they are dataset files)
# drop dataset images that live under input/ (only manifests were taken there)

tmp = OUT.with_suffix(".zip.tmp")
with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for src, arc in items:
        z.write(src, arc.as_posix())
os.replace(tmp, OUT)
with zipfile.ZipFile(OUT) as z:
    bad = z.testzip(); names = z.namelist()
assert bad is None, f"corrupt member {bad}"
n_pt = sum(n.endswith(".pt") for n in names)
print(f"{OUT} | {len(names)} files | {n_pt} .pt checkpoints | {OUT.stat().st_size / 2**20:.1f} MiB | testzip OK")
print("checkpoints:", sorted(n for n in names if n.endswith(".pt")))
