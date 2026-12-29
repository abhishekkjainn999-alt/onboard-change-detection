import os
import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from src.data import OSCDPatches
from src.model import SiamUNet
from src.metrics import confusion

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS, BATCH, LR = 50, 16, 1e-3
VAL_REGIONS = ["mumbai", "bordeaux", "rennes"]
RUN_NAME = "v3_photometric"          # change this for every experiment

# ---------- data ----------
train_ds = OSCDPatches(exclude=VAL_REGIONS)
val_ds   = OSCDPatches(regions=VAL_REGIONS)
train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
val_loader   = DataLoader(val_ds, batch_size=BATCH, shuffle=False)


all_train = torch.stack(train_ds.images)                   # (N, 2, 13, 96, 96)
mean = all_train.mean(dim=(0, 1, 3, 4)).view(13, 1, 1).to(device)
std  = all_train.std(dim=(0, 1, 3, 4)).view(13, 1, 1).to(device)
del all_train

def normalise(images):
    return (images - mean) / std                            # broadcasts over (B, 2, 13, H, W)

# ---------- FIX 2: softer class weight ----------
n_change = sum(m.sum().item() for m in train_ds.masks)
n_total  = sum(m.numel() for m in train_ds.masks)
ratio = (n_total - n_change) / n_change
pos_weight = math.sqrt(ratio)
print(f"Change pixels: {100 * n_change / n_total:.2f}%  ratio {ratio:.1f}  -> pos_weight = {pos_weight:.1f}")

model = SiamUNet().to(device)
loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)


def augment(images, masks):
    if torch.rand(1)<0.5:
        images,masks=images.flip(-1),masks.flip(-1)
    if torch.rand(1)<0.5:
        images,masks=images.flip(-2),masks.flip(-2)
    k=int(torch.randint(0,4,(1,)))
    images,masks=images.rot90(k,dims=(-2,-1)),masks.rot90(k,dims=(-2,-1))

    B=images.shape[0]
    dev=images.device
    gain=torch.empty(B,2,1,1,1,device=dev).uniform_(0.8,1.2)
    band=torch.empty(B,2,13,1,1,device=dev).uniform_(0.95,1.05)
    bias=torch.empty(B,2,1,1,1,device=dev).uniform_(-0.02,0.02)
    apply=(torch.rand(B,1,1,1,1,device=dev)<0.8).float()
    jittered=images*gain*band+bias
    images=apply*jittered+(1-apply)*images
    return images,masks


def evaluate(model, loader, threshold=0.5):
    """F1 over ALL validation pixels (counts summed across batches)."""
    model.eval()
    tp = fp = fn = 0
    with torch.no_grad():
        for images, masks in loader:
            images, masks = normalise(images.to(device)), masks.to(device)
            pred = (torch.sigmoid(model(images)) > threshold)[:, 0]
            a, b, c, _ = confusion(pred, masks.bool())
            tp, fp, fn = tp + a, fp + b, fn + c
    p = tp / (tp + fp + 1e-8)
    r = tp / (tp + fn + 1e-8)
    return 2 * p * r / (p + r + 1e-8), p, r



os.makedirs("checkpoints", exist_ok=True)
ckpt_path = f"checkpoints/{RUN_NAME}.pt"
best_f1 = 0.0
for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0.0
    for images, masks in train_loader:
        images, masks = augment(images.to(device), masks.to(device))
        images = normalise(images)

        logits = model(images)
        loss = loss_fn(logits, masks.unsqueeze(1).float())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    scheduler.step()

    f1, p, r = evaluate(model, val_loader)
    flag = ""
    if f1 > best_f1:
        best_f1 = f1
        torch.save({"model": model.state_dict(), "mean": mean.cpu(), "std": std.cpu()}, ckpt_path)
        flag = "  <- best, saved"
    print(f"epoch {epoch:2d}  loss {total_loss / len(train_loader):.3f}  "
          f"val F1 {f1:.3f}  P {p:.2f}  R {r:.2f}{flag}")


model.load_state_dict(torch.load(ckpt_path)["model"])
print(f"\nBest val F1 at threshold 0.5: {best_f1:.3f}")
for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    f1, p, r = evaluate(model, val_loader, threshold=t)
    print(f"  threshold {t:.1f}:  F1 {f1:.3f}  P {p:.2f}  R {r:.2f}")