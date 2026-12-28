import torch
import torch.nn.functional as F
from src.model import SiamUNet

def load_model(ckpt_path,device):
    ckpt=torch.load(ckpt_path,map_location=device)
    model=SiamUNet().to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt["mean"].to(device),ckpt["std"].to(device)

def predict(model,image,mean,std,device):
    x=(image.to(device)/10000-mean)/std
    H,W=x.shape[-2:]
    ph,pw=(8-H%8)%8,(8-W%8)%8
    x=F.pad(x,(0,pw,0,ph),mode="reflect")
    with torch.no_grad():
        prob=torch.sigmoid(model(x.unsqueeze(0)))
    return prob[0,0,:H,:W].cpu()

def differencing(image,top=0.05):
    diff=(image[1]/10000-image[0]/10000).abs().mean(dim=0)
    return diff>diff.quantile(1-top)

def to_rgb(img):
    rgb=img[[3,2,1]].float()
    lo,hi=rgb.quantile(0.02),rgb.quantile(0.98)
    return ((rgb-lo)/(hi-lo)).clamp(0,1).permute(1,2,0)

