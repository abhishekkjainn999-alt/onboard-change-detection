import os
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from src.levir import LEVIRCrops
from src.model import SiamUNet
from src.metrics import confusion

CKPT = "checkpoints/levir_v2.pt"
THRESHOLD = 0.5            # chosen on VALIDATION. Do not change based on test results.
N_FIGURES = 4              # how many example figures to save


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(CKPT, map_location=device)
    model = SiamUNet(in_ch=ckpt["in_ch"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    mean, std = ckpt["mean"].to(device), ckpt["std"].to(device)

    test_ds = LEVIRCrops(split="test")
    loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=4)
    os.makedirs("figures/levir_test", exist_ok=True)

    tp = fp = fn = 0
    per_image = []
    with torch.no_grad():
        for i, (images, masks) in enumerate(loader):
            images, masks = images.to(device), masks.to(device)
            prob = torch.sigmoid(model((images - mean) / std))[:, 0]
            pred = prob > THRESHOLD
            a, b, c, _ = confusion(pred, masks.bool())
            tp, fp, fn = tp + a, fp + b, fn + c
            per_image.append((2 * a / (2 * a + b + c + 1e-8), int(masks.sum()), int(pred.sum())))

            if i < N_FIGURES or i==83:
                panels = [(images[0, 0].permute(1, 2, 0).cpu(), "Before"),
                          (images[0, 1].permute(1, 2, 0).cpu(), "After"),
                          (masks[0].cpu(), "Truth"), (pred[0].cpu(), "Network")]
                fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
                for ax, (img, title) in zip(axes, panels):
                    ax.imshow(img, cmap="gray")
                    ax.set_title(title)
                    ax.axis("off")
                fig.tight_layout()
                fig.savefig(f"figures/levir_test/test_{i}.png", dpi=100)
                plt.close(fig)

    p, r = tp / (tp + fp + 1e-8), tp / (tp + fn + 1e-8)
    f1 = 2 * p * r / (p + r + 1e-8)
    iou = tp / (tp + fp + fn + 1e-8)
    print(f"LEVIR-CD TEST ({len(test_ds)} pairs, pooled)  F1 {f1:.3f}  IoU {iou:.3f}  P {p:.2f}  R {r:.2f}")
    worst = sorted(range(len(per_image)), key=lambda k: per_image[k][0])[:5]
    for k in worst:
        f1_k, truth_px, pred_px = per_image[k]
        print(f"image {k:3d}: F1 {f1_k:.2f}  true change px {truth_px:7d}  predicted px {pred_px:7d}")

if __name__ == "__main__":
    main()