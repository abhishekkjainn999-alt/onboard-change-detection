# Onboard change detection

Detects urban change between two Sentinel-2 satellite images, using a model small enough to aim for edge hardware.

**Status: ongoing, early stage.** The model trains, runs and exports to ONNX, but it still raises many false alarms and has not been tested on an edge device.

![Mumbai: before, after, ground truth, simple differencing, network](figures/mumbai.png)

*Mumbai, a city the model never trained on. Left to right: before, after, ground truth, simple image differencing, network.*

## Model

- Siamese U-Net (FC-Siam-diff style) in PyTorch, 484,881 parameters
- Input: two dates, 13 Sentinel-2 bands, trained on 96x96 patches
- Output: a change score for every pixel
- Trained on 11 cities from the OSCD dataset; Mumbai, Bordeaux and Rennes are held out for validation

## Results

![Change detection on Milano (unseen test city)](figures/test/milano.png)

## Results (OSCD test set: 10 cities never used for training or tuning)

| Method | F1 | Precision | Recall |
|---|---|---|---|
| Image differencing (classical baseline) | 0.386 | 0.39 | 0.38 |
| **Siamese U-Net (ours, 485k params, 1.9 MB)** | **0.407** | 0.29 | 0.71 |

- Beats the classical baseline on **9 of 10** unseen cities (e.g. Milano 0.16 → 0.60).
- Known failure: scene-wide false alarms when the two dates differ strongly in illumination (Valencia).
- Full experiment log: [results.md](results.md)

F1 on the full image of each held-out city, at threshold 0.4. "Differencing" is a simple baseline that marks the 5% of pixels that changed most.

| City (never trained on) | Differencing F1 | Network F1 |
|---|---|---|
| Mumbai | 0.25 | **0.44** |
| Bordeaux | **0.13** | 0.10 |
| Rennes | 0.40 | **0.49** |
| All three, pixels pooled | 0.26 | 0.27 |

Best F1 on the 96x96 validation patches:

| Version | Validation F1 | Main change |
|---|---|---|
| v1 | 0.192 | weighted loss, flips and rotations |
| v2 | 0.286 (threshold 0.4) | per-band normalisation, softer class weight, cosine learning rate |

v1 score is from the training log; its checkpoint was not kept.

The experiment log is in [results.md](results.md).

## Limits

- **False alarms.** In [Bordeaux](figures/bordeaux.png) the model marks the river as change because the water changed colour. Bordeaux produces 77% of all the network's false alarms; without it, pooled F1 would be 0.455 against 0.293 for differencing.
- **Validation, not a final test.** The three cities were never trained on, but they were used to pick the best epoch and the threshold, so these scores may be slightly optimistic. The OSCD test cities have not been evaluated.

## How to run

Developed with Python 3.14.

```bash
git clone https://github.com/abhishekkjainn999-alt/onboard-change-detection.git
cd onboard-change-detection
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python predict_cities.py   # city scores and figures, using the included v2 checkpoint
python train.py            # train from scratch
python export_model.py     # export to ONNX and compare with PyTorch
```

The first run of `predict_cities.py` or `train.py` downloads OSCD into `data/` (about a 0.5 GB download, 1.3 GB on disk).

### Using the ONNX model

Keep `siamunet.onnx` and `siamunet.onnx.data` in the same folder. The input `images` has shape `(1, 2, 13, 96, 96)` and **must be normalised** with the mean and std stored in the checkpoint:

```python
ckpt = torch.load("checkpoints/v2_norm_sqrtw_cosine.pt", map_location="cpu")
x = (image / 10000 - ckpt["mean"]) / ckpt["std"]   # image: raw Sentinel-2 values
```

The output `logits` has shape `(1, 1, 96, 96)`. Apply a sigmoid, then threshold at 0.4.

## Next steps (not done yet)

- [ ] Reduce false alarms
- [ ] Try the LEVIR-CD dataset
- [ ] Int8 quantisation
- [ ] Measure latency on a Raspberry Pi or Jetson

## Credits and licence

- Dataset: Onera Satellite Change Detection (OSCD), R. Caye Daudt, B. Le Saux, A. Boulch, Y. Gousseau, "Urban Change Detection for Multispectral Earth Observation Using Convolutional Neural Networks", IGARSS 2018.
- Architecture: R. Caye Daudt, B. Le Saux, A. Boulch, "Fully Convolutional Siamese Networks for Change Detection", ICIP 2018.

The code is under the [MIT licence](LICENSE). The OSCD dataset is not included and has its own licence.
