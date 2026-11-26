---
title: DSF-Net Forgery Localization
emoji: 🔍
colorFrom: blue
colorTo: red
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
---

Demo of DSF-Net, a lightweight spatial-frequency network for image forgery (splicing / copy-move) localization.
B.Sc. thesis, Department of CSE, International Islamic University Chittagong (IIUC).
Students: Muhammad Hossain, Shahriar Mohammad Aqib, Kazi Md. Salahuddin. Supervisor: Md. Saiful Islam.

Model: MobileNetV3-Large spatial stream + fixed 8x8 block-DCT frequency stream, concatenation fusion, U-Net decoder (3.23 M parameters).
Trained on CASIA v2.0 (source-disjoint split). Not trained on AI-generated images or deepfakes.
