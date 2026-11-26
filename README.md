# DSF-Net: Lightweight Spatial–Frequency Image Forgery Localization

Code for a B.Sc. thesis on lightweight spatial–frequency image forgery localization (Department of CSE, International Islamic University Chittagong).

- **Students:** Muhammad Hossain (C231304), Shahriar Mohammad Aqib (C231325), Kazi Md. Salahuddin (C231003)
- **Supervisor:** Md. Saiful Islam, Assistant Professor, Dept. of CSE, IIUC
- **Live demo:** https://huggingface.co/spaces/Hossainbhatkhay/dsfnet-forgery-localization

The model marks spliced and copy-moved regions in an image. It is not trained on AI-generated images or face deepfakes.

## What is in this repository

| Folder | Contents |
|---|---|
| `kaggle/` | Training and evaluation library used on Kaggle (2× Tesla T4): `thesis_lib.py` (data, split, model, training), `thesis_eval.py` (final evaluation, bootstrap, efficiency), `worker.py` (one training process per GPU), `dsfnet.py` (DSF-Net model, registers configs R0–R4 and M0–M4), `run_dsf.py` |
| `kaggle/cells/` | Notebook cells. `run_cell.py` is the runner; each other cell runs only for its `SESSION` value |
| `local/` | The same code ported to a Windows workstation (RTX 3080), plus `casia1_eval.py` (CASIA v1.0 test) and `external_eval.py` (COVERAGE, Columbia). `CHANGES.md` lists every change from the Kaggle version |
| `demo/` | The Gradio app served on Hugging Face Spaces (`app.py`, `model.py`) |
| `results/` | Summary of the main results |

SHA-256 of the Kaggle files used for the reported runs: `thesis_lib.py` `849c1225…1335`, `thesis_eval.py` `0c060d61…2e75b`, `dsfnet.py` `fa011258…b8e4`.

## Models

| Model | Encoder | Frequency stream | Params |
|---|---|---|---|
| C | MobileNetV3-Small | none | 1.15 M |
| D | MobileNetV3-Small | 8×8 block DCT of luma, concatenation at 1/8 and 1/16 | 1.16 M |
| E | MobileNetV3-Small | DCT + local adaptive gate | 1.16 M |
| F, G, H | MobileNetV3-Small | static gate / squeeze-and-excitation / wider spatial only | 1.16–1.17 M |
| **DSF-Net M0** | **MobileNetV3-Large** | **DCT concatenation at 1/8 and 1/16, U-Net decoder (width 48)** | **3.23 M** |
| DSF-Net M2 / M4 | MobileNetV3-Large | M0 + SRM noise stream / + boundary loss and DCT at 1/32 | 3.27 M / 3.29 M |

All models are trained on CASIA v2.0 with a **source-disjoint split** (no source photograph shared between train, validation and test; train 9,847 / val 1,305 / test 1,291), JPEG and resampling augmentation, AdamW, BCE + Dice loss, up to 25 epochs with early stopping, and checkpoint selection on validation only.

## Data (not included)

- CASIA v2.0 (Kaggle mirror `divg07/casia-20-image-tampering-detection-dataset`) and the corrected masks
- COVERAGE (Kaggle mirror; masks derived from the forged–original difference)
- Columbia Uncompressed Image Splicing Detection (Kaggle mirror)
- CASIA v1.0 (Kaggle `sophatvathana/casia-dataset`) with masks from https://github.com/namtpham/casia1groundtruth

The split manifests are read from two Kaggle datasets of the authors (`thesis-d-original-archive`, `thesis-progress-backup`); `load_split()` checks group and pixel-hash leakage before every run.

## Reproducing on Kaggle

1. Create a notebook with 2× T4 and internet on, and attach the datasets above.
2. Add `thesis_lib.py`, `worker.py` and `thesis_eval.py` as `%%writefile /kaggle/working/<name>` cells, then the runner `kaggle/cells/run_cell.py`, then the session cells.
3. Set `SESSION` in the runner (for example `phase1`, `phase2`, then `final_eval`; `dsf` for DSF-Net) and use *Save & Run All*.

## Main results

See [`results/RESULTS.md`](results/RESULTS.md). In short, on the CASIA v2 strict test split (per-image F1, threshold 0.5): D 0.337, D + ResNet-34 0.486, **DSF-Net M0 0.453 ± 0.017** (3 seeds); with flip TTA, a 4-model ensemble and a threshold chosen on validation, 0.498.

## License

Code: MIT (see `LICENSE`). The datasets keep their own licences and are not redistributed here.
