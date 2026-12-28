import os
import torch
import matplotlib.pyplot as plt
from torchgeo.datasets import OSCD
from src.inference import load_model, predict, differencing, to_rgb
from src.metrics import confusion

device = "cuda" if torch.cuda.is_available() else "cpu"
CKPT = "checkpoints/v2_norm_sqrtw_cosine.pt"
THRESHOLD = 0.4        # chosen on VALIDATION. Never change it based on test results.

model, mean, std = load_model(CKPT, device)
ds = OSCD(root="data/oscd", split="test", download=True)
os.makedirs("figures/test", exist_ok=True)


def f1_from(tp, fp, fn):
    p, r = tp / (tp + fp + 1e-8), tp / (tp + fn + 1e-8)
    return 2 * p * r / (p + r + 1e-8), p, r


totals = {"diff": [0, 0, 0], "net": [0, 0, 0]}
rows = []
for i in range(len(ds)):
    region, dates = ds.files[i]["region"], ds.files[i]["dates"]
    sample = ds[i]
    image, truth = sample["image"], sample["mask"][0].bool()

    preds = {"diff": differencing(image), "net": predict(model, image, mean, std, device) > THRESHOLD}
    f1s = {}
    for name, pred in preds.items():
        tp, fp, fn, _ = confusion(pred, truth)
        totals[name] = [a + b for a, b in zip(totals[name], [tp, fp, fn])]
        f1s[name] = f1_from(tp, fp, fn)[0]

    pct = 100 * truth.float().mean().item()
    rows.append((region, dates, pct, f1s["diff"], f1s["net"]))

    panels = [(to_rgb(image[0]), "Before"), (to_rgb(image[1]), "After"), (truth, "Truth"),
              (preds["diff"], f"Differencing  F1={f1s['diff']:.2f}"),
              (preds["net"], f"Network  F1={f1s['net']:.2f}")]
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.5))
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img, cmap="gray")
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(f"TEST  {region}  ({dates[0]} -> {dates[1]})")
    fig.tight_layout()
    fig.savefig(f"figures/test/{region}.png", dpi=120)
    plt.close(fig)

print(f"{'city':<14}{'dates':<22}{'change%':>8}{'diff F1':>9}{'net F1':>8}")
for region, dates, pct, fd, fnet in sorted(rows, key=lambda r: r[4] - r[3]):
    print(f"{region:<14}{dates[0] + ' -> ' + dates[1]:<22}{pct:>8.2f}{fd:>9.3f}{fnet:>8.3f}")

print()
for name, (tp, fp, fn) in totals.items():
    f1, p, r = f1_from(tp, fp, fn)
    print(f"TEST SET (10 cities, pooled)  {name:<5} F1 {f1:.3f}  P {p:.2f}  R {r:.2f}")