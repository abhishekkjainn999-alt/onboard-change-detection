"""Export the trained v2 model to ONNX and check it against PyTorch.

The ONNX model expects NORMALISED input of shape (1, 2, 13, 96, 96):
    x = (sentinel2_digital_numbers / 10000 - mean) / std
where mean and std (one value per band) are stored in the checkpoint.
"""
import numpy as np
import onnx
import onnxruntime as ort
import torch
from src.model import SiamUNet

CKPT = "checkpoints/v2_norm_sqrtw_cosine.pt"
OUT = "siamunet.onnx"
TOLERANCE = 1e-3          # largest allowed difference in any output logit

ckpt = torch.load(CKPT, map_location="cpu")
model = SiamUNet()
model.load_state_dict(ckpt["model"])
model.eval()
mean, std = ckpt["mean"], ckpt["std"]

torch.manual_seed(0)
dummy = torch.randn(1, 2, 13, 96, 96)      # 1 patch, 2 dates, 13 bands, already normalised
torch.onnx.export(model, (dummy,), OUT,
                  input_names=["images"], output_names=["logits"])

# The exporter stores local file paths as debug metadata: remove them
proto = onnx.load(OUT, load_external_data=False)
for item in [proto, proto.graph, *proto.graph.node, *proto.graph.value_info,
             *proto.graph.input, *proto.graph.output, *proto.graph.initializer]:
    item.ClearField("metadata_props")
onnx.save(proto, OUT)

# Compare ONNX Runtime with PyTorch on inputs the exporter has not seen
session = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
worst = 0.0
for _ in range(10):
    reflectance = torch.rand(1, 2, 13, 96, 96) * 0.5
    x = (reflectance - mean) / std
    with torch.no_grad():
        expected = model(x).numpy()
    actual = session.run(["logits"], {"images": x.numpy()})[0]
    worst = max(worst, float(np.abs(expected - actual).max()))

print(f"Largest PyTorch vs ONNX Runtime difference: {worst:.2e}")
if worst > TOLERANCE:
    raise SystemExit(f"FAILED: difference is above {TOLERANCE}, do not use {OUT}")
print(f"Saved {OUT}")
