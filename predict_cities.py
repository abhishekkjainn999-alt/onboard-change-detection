import os
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchgeo.datasets import OSCD
from src.model import SiamUNet
from src.metrics import score, confusion

device = "cuda" if torch.cuda.is_available() else "cpu"
CKPT="checkpoints/v2_norm_sqrtw_cosine.pt"
THRESHOLD=0.4
CITIES=["mumbai","bordeaux","rennes"]

ckpt=torch.load(CKPT,map_location=device)
model=SiamUNet().to(device)
model.load_state_dict(ckpt["model"])
model.eval()
mean,std=ckpt["mean"].to(device),ckpt["std"].to(device)

def predict(image):
    x=(image.to(device)/10000-mean)/std
    H,W=x.shape[-2:]
    ph,pw=(8-H%8)%8,(8-W%8)%8#padding size multiples of 8
    x=F.pad(x,(0,pw,0,ph),mode="reflect")
    with torch.no_grad():
        prob=torch.sigmoid(model(x.unsqueeze(0)))
    return prob[0,0,:H,:W].cpu()

def differencing(image):
    diff=(image[1]/10000-image[0]/10000).abs().mean(dim=0)
    return diff>diff.quantile(0.95)

def to_rgb(img):
    rgb=img[[3,2,1]].float()
    lo, hi= rgb.quantile(0.02),rgb.quantile(0.98)
    return ((rgb-lo)/(hi-lo)).clamp(0,1).permute(1,2,0)

ds=OSCD(root="data/oscd",split="train",download=True)
os.makedirs("figures",exist_ok=True)
totals={"diff":[0,0,0],"net":[0,0,0]}

for i in range(len(ds)):
    region= ds.files[i]["region"]
    if region not in CITIES:
        continue
    sample=ds[i]
    image,truth=sample["image"],sample["mask"][0].bool()

    net_pred=predict(image)>THRESHOLD
    diff_pred=differencing(image)

    for name, pred in [("diff",diff_pred),("net",net_pred)]:
        tp,fp,fn,_=confusion(pred,truth)
        totals[name]=[a+b for a,b in zip(totals[name],[tp,fp,fn])]

    f1_d,f1_n = score(diff_pred,truth)["f1"], score(net_pred,truth)["f1"]
    print(f"{region:<10} differencing F1 {f1_d:.3f} network F1 {f1_n:.3f}")

    panels = [(to_rgb(image[0]), "Before"), (to_rgb(image[1]), "After"),
              (truth, "Truth"), (diff_pred, f"Differencing  F1={f1_d:.2f}"),
              (net_pred, f"Network  F1={f1_n:.2f}")]
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.5))
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img, cmap="gray")
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(f"{region}  ({ds.files[i]['dates'][0]} -> {ds.files[i]['dates'][1]})")
    fig.tight_layout()
    fig.savefig(f"figures/{region}.png", dpi=120)
    plt.close(fig)

print()

for name,(tp,fp,fn) in totals.items():
    p, r = tp / (tp + fp + 1e-8), tp / (tp + fn + 1e-8)
    print(f"ALL 3 CITIES  {name:<5} F1 {2 * p * r / (p + r + 1e-8):.3f}  P {p:.2f}  R {r:.2f}")
print("Figures saved in figures/")