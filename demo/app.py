import os
import csv
import time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import gradio as gr
import spaces
from model import load_model, MEAN, STD

SIZE = 512
torch.set_num_threads(2)
MODEL = load_model("checkpoints/dsfnet_m0_seed42.pt")
N_PARAMS = sum(p.numel() for p in MODEL.parameters())


@spaces.GPU(duration=10)
def _gpu_probe():
    # ZeroGPU requires one decorated function; inference itself runs on CPU so the
    # demo never depends on the daily GPU quota.
    return torch.cuda.is_available()


def to_tensor(img):
    x = torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1).float() / 255.0
    return ((x - MEAN) / STD)[None]


@torch.no_grad()
def analyze(image, threshold, use_tta):
    if image is None:
        return None, None, "Upload an image first."
    img = image.convert("RGB")
    W, H = img.size
    x = to_tensor(img.resize((SIZE, SIZE), Image.Resampling.BILINEAR))
    t0 = time.time()
    p = torch.sigmoid(MODEL(x))
    if use_tta:
        p = 0.5 * (p + torch.sigmoid(MODEL(torch.flip(x, dims=[3]))).flip(dims=[3]))
    ms = (time.time() - t0) * 1000
    score = float(p.flatten().topk(int(SIZE * SIZE * 0.01)).values.mean())
    prob = F.interpolate(p, size=(H, W), mode="bilinear", align_corners=False)[0, 0].numpy()
    mask = prob >= threshold
    base = np.asarray(img, dtype=np.float32)
    red = np.zeros_like(base); red[..., 0] = 255
    a = (0.55 * prob)[..., None]
    overlay = (base * (1 - a) + red * a).clip(0, 255).astype(np.uint8)
    edge = np.zeros((H, W), bool)
    edge[1:-1, 1:-1] = mask[1:-1, 1:-1] & ~(mask[:-2, 1:-1] & mask[2:, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:])
    overlay[edge] = [255, 255, 0]
    mask_img = (mask * 255).astype(np.uint8)
    verdict = "likely manipulated" if score >= 0.5 else "no clear manipulation found"
    text = (f"Image-level score: {score:.2f} ({verdict})\n"
            f"Area marked as manipulated at threshold {threshold:.2f}: {100 * mask.mean():.1f}% of the image\n"
            f"Inference: {ms:.0f} ms on CPU ({'with' if use_tta else 'without'} flip TTA), "
            f"model DSF-Net M0, {N_PARAMS / 1e6:.2f} M parameters")
    return Image.fromarray(overlay), Image.fromarray(mask_img), text


DESC = """
**DSF-Net: lightweight spatial-frequency image forgery localization** (B.Sc. thesis, Dept. of CSE, IIUC; supervisor: Md. Saiful Islam).

Upload an image. The model marks the regions it believes were **spliced or copy-moved**. Red shows the manipulation probability; the yellow outline is the region above the threshold.

**What the model was trained for:** splicing and copy-move edits (trained on CASIA v2.0, source-disjoint split).
**Known limitations:** it is not trained on AI-generated images or face deepfakes; copy-move and very small edited regions are its weakest cases; strong recompression lowers accuracy.
On held-out CASIA v2 test images the single model reaches a per-image F1 of about 0.45, so many results are partial.
"""

with gr.Blocks() as demo:
    gr.Markdown(DESC)
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="Input image")
            thr = gr.Slider(0.05, 0.95, value=0.5, step=0.05, label="Pixel threshold")
            tta = gr.Checkbox(value=False, label="Flip test-time augmentation")
            btn = gr.Button("Analyze", variant="primary")
            gt_view = gr.Image(label="Ground-truth mask (examples only)", interactive=False)
        with gr.Column():
            out_overlay = gr.Image(label="Manipulation heatmap")
            out_mask = gr.Image(label="Predicted mask")
            out_text = gr.Textbox(label="Result", lines=3)
    btn.click(analyze, [inp, thr, tta], [out_overlay, out_mask, out_text])
    meta = "examples/meta.csv"
    if os.path.exists(meta):
        with open(meta, newline="") as f:
            rows = list(csv.DictReader(f))
        gr.Markdown("### Examples\nFrom the held-out CASIA v2 test split and the Columbia dataset (never used for training). "
                    "They include good cases, typical cases, failures and authentic images, so the demo shows both strengths and weaknesses. "
                    "Datasets: CASIA v2.0 (Dong et al., 2013) and Columbia Uncompressed Image Splicing Detection (Hsu and Chang, 2006).")
        gr.Examples(examples=[[f"examples/{r['file']}", f"examples/{r['gt']}"] for r in rows],
                    inputs=[inp, gt_view],
                    example_labels=[f"{r['dataset']}: {r['note']}" for r in rows])

demo.launch()
