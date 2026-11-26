# Local changes (vs. E:\Thesis\handoff originals, which stay untouched)
2026-11-25
- Copied handoff/*.py to local/code/.
- Removed the Jupyter `%%writefile ...` first lines (thesis_eval.py, worker.py).
- Added at top of each patched file: KAGGLE_INPUT / KAGGLE_WORKING from env vars, defaulting to /kaggle/input and /kaggle/working (Kaggle behaviour unchanged).
- Replaced every Path("/kaggle/input"), Path("/kaggle/working"), sys.path "/kaggle/working" and "/kaggle/working/<file>" literal with those variables (thesis_lib.py WORK, find_casia_root, find_file, run discovery; thesis_eval.py COVERAGE/Columbia search; runner cells).
- Embedded worker scripts inside *_cell.py read KAGGLE_WORKING from os.environ themselves.
Local run: set KAGGLE_INPUT=E:\Thesis\local\kaggle\input, KAGGLE_WORKING=E:\Thesis\local\kaggle\working
- thesis_lib.py: new make_encoder(); ForgeryNet(encoder=...) supports mnv3s (default, unchanged keys), mnv3l (feature idx 3,6,12,16), resnet18/34/50 (layer1-4). Old Kaggle D_s42 best.pt loads with all keys matched.
- build_model(cfg, encoder=None, width=None); env THESIS_ENCODER / THESIS_WIDTH select encoder and decoder width.
- train_run: run name gets _<encoder> suffix for non-default encoders (no overwrite of old runs); config.json records encoder and THESIS_SPLIT.
- working/runs/dct_stats.pt copied from Kaggle all_runs_backup (same train-only DCT stats as earlier runs).
- worker.py: body wrapped in main() + __main__ guard (Windows spawn-safe DataLoader workers); imports thesis_lib from its own folder; new --encoder/--width flags.
- make_loader: env THESIS_PERSISTENT=1 enables persistent_workers + prefetch_factor 4 (Windows spawn startup ~30 s per loader otherwise). Worker RNG then continues across epochs instead of re-seeding each epoch.
- runs_random/random_{train,val,test}.csv regenerated locally with the boost_cell.py A1 code (random_state=0); leakage stat 98.8% matches the Kaggle run. DCT stats refit on random train (n=300) as in boost_cell.
- worker.py: --split strict|random (random uses runs_random/ manifests, own dct_stats, run tag _random), --patience override.
- casia1_eval.py: new CASIA v1 evaluator (boost_cell metrics); results + backup in local/backups/casia1_eval_20261125.zip
- train_run: env THESIS_EVAL_WORKERS sets workers of the 3 eval loaders (Windows: each worker ~1.45 GB commit; 28 workers exhausted the pagefile).
- external_eval.py: COVERAGE/Columbia eval with thesis_eval builders + boost_cell metrics (results in working/external_eval).
- 2026-11-25 DSF: copied dsfnet_pack/{dsfnet.py,run_dsf.py,DSF_PLAN.md} into local/code (originals in E:\Thesis\dsfnet_pack untouched).
  - local dsfnet.py: build_model(cfg, pretrained, encoder=None, width=None) so it matches the local thesis_lib.build_model call in train_run (otherwise TypeError); DSFNet.encoder_name="resnet34".
  - thesis_lib.train_run: config.json "encoder"/"init" now read model.encoder_name when present (A-H unchanged).
  - 14:42 replaced by the new dsfnet_pack version (M0-M4 added); same build_model signature patch re-applied. Previous local copy kept as dsfnet_v1_local.py / DSF_PLAN_v1.md.
  - thesis_lib.train_run: config splat now skips the 'encoder' key (DSF configs carry it; caused TypeError duplicate kwarg). Encoder still recorded from model.encoder_name.
- casia1_eval.py: --dsf flag imports dsfnet so DSF runs (R*/M*) can be evaluated; load_dir now calls TL.build_model.
- make_backup.py: builds E:\Thesis\THESIS_BACKUP_<date>.zip (code, results, logs, .pt, .md; no dataset images).
- external_eval.py: --dsf flag (dsfnet imported via casia1_eval).
- compare_m0.py: M0 vs D+MNv3-S vs D+ResNet-34 table (eval_dsf_M0/comparison_M0_vs_D.csv).
