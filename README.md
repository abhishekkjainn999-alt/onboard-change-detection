# Onboard change detection

Detects new construction between two satellite images, using a model small enough to aim for edge hardware.

**Status: ongoing.** The model is trained and tested on two public datasets and exports to ONNX. It has not been quantised or run on an edge device yet.

![Mumbai: before, after, ground truth, simple differencing, network](figures/mumbai.png)

*Mumbai, a validation city the model never trained on. Left to right: before, after, ground truth, simple image differencing, network.*

## Summary

| Dataset | Images | Test F1 | Simple baseline | Published FC-Siam-diff |
|---|---|---|---|---|
| OSCD | Sentinel-2, 13 bands, 10 m | 0.407 | 0.386 (image differencing) | 0.579 [1] |
| LEVIR-CD | RGB, 0.5 m | 0.853 | not run | 0.863 [2] |

The model is close to the published result on LEVIR-CD and **well below it on OSCD**. I have not found the cause of the OSCD gap yet. See [Limits](#limits).

F1, precision and recall are for the change class, with pixels pooled over all test images.

## Model

- Siamese U-Net (FC-Siam-diff style) in PyTorch
- 484,881 parameters, 1.9 MB in 32-bit floats (13-band version)
- Input: two images of the same place on different dates
- Output: a change score for every pixel
- The same design is trained separately on each dataset

## Results on OSCD

Trained on 11 of the 14 OSCD training cities. Mumbai, Bordeaux and Rennes were held out to choose the best epoch and the threshold (0.4). The 10 test cities were not used for training or for any choice.

| Method | F1 | Precision | Recall |
|---|---|---|---|
| Image differencing | 0.386 | 0.39 | 0.38 |
| **This model (v2)** | **0.407** | 0.29 | 0.71 |

Image differencing marks the 5% of pixels that changed most.

- The model beats differencing on 9 of 10 test cities, but the pooled gain is small (+0.02).
- It finds more of the real change (recall 0.71) and raises more false alarms (precision 0.29).

![Milano: before, after, ground truth, simple differencing, network](figures/test/milano.png)

*Milano, the largest improvement over differencing (F1 0.16 to 0.60).*

Validation cities, full images:

| City | Differencing F1 | Model F1 |
|---|---|---|
| Mumbai | 0.25 | **0.44** |
| Rennes | 0.40 | **0.49** |
| Bordeaux | **0.13** | 0.10 |
| All three, pooled | 0.26 | 0.27 |

### Versions

| Version | Best F1 on validation patches | What changed |
|---|---|---|
| v1 | 0.192 | Weighted loss, flips and rotations |
| **v2 (used here)** | 0.286 | Per-band normalisation, softer class weight and cosine learning rate |
| v3 | 0.263 | v2 plus random brightness changes on each date |

The three v2 changes were made together, so their separate effects are not known. v3 changed one thing and scored lower on validation, so v2 was kept.

## Results on LEVIR-CD

Trained on 256x256 crops and tested on the 128 full-size test pairs at threshold 0.5.

| Version | Validation F1 | Test F1 | Test IoU | Precision | Recall |
|---|---|---|---|---|---|
| v1 (50 epochs) | 0.845 | 0.842 | 0.727 | 0.86 | 0.83 |
| **v2 (100 epochs)** | 0.857 | **0.853** | 0.744 | 0.86 | 0.84 |

v2 was chosen because it scored higher on validation. Very small changes can still be missed: in one test pair, the only change is 230 pixels and the model finds none of it.

The full experiment log is in [results.md](results.md).

## Limits

- **OSCD gap.** The original FC-Siam-diff paper reports 0.579 on OSCD with 13 bands. This model reaches 0.407. One known difference is that three training cities are held out here for validation. I have not tested how much that matters.
- **Valencia fails.** The model raises false alarms across the whole scene (F1 0.01). Random brightness changes during training (v3) did not fix it, so a simple brightness shift does not seem to explain it.
- **Bordeaux.** The model marks the [river](figures/bordeaux.png) as change because the water changed colour. Bordeaux produces 77% of the false alarms in the three validation cities.
- **Weak baseline.** Image differencing is a simple method. Beating it does not make this a strong detector.
- **No edge results yet.** Speed and accuracy on a real device have not been measured.

## How to run

Developed with Python 3.14.

```bash
git clone https://github.com/abhishekkjainn999-alt/onboard-change-detection.git
cd onboard-change-detection
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

| Command | What it does |
|---|---|
| `python predict_cities.py` | OSCD validation scores and figures, using the included v2 checkpoint |
| `python evaluate_test.py` | OSCD test scores and figures, using the included v2 checkpoint |
| `python train.py` | Trains the OSCD model (currently the v3 settings) |
| `python train_levir.py` | Trains the LEVIR-CD model |
| `python evaluatelevirtest.py` | LEVIR-CD test scores (run `train_levir.py` first) |
| `python export_model.py` | Exports the OSCD model to ONNX and compares it with PyTorch |

The v2 training script for OSCD is in commit `a29a73f`. The first run downloads the dataset into `data/`. OSCD is about a 0.5 GB download and takes 1.3 GB on disk.

### Using the ONNX model

Keep `siamunet.onnx` and `siamunet.onnx.data` in the same folder. The input `images` has shape `(1, 2, 13, 96, 96)` and **must be normalised** with the mean and std stored in the checkpoint:

```python
ckpt = torch.load("checkpoints/v2_norm_sqrtw_cosine.pt", map_location="cpu")
x = (image / 10000 - ckpt["mean"]) / ckpt["std"]   # image: raw Sentinel-2 values
```

The output `logits` has shape `(1, 1, 96, 96)`. Apply a sigmoid, then threshold at 0.4.

## Next steps

- [x] Train and test on LEVIR-CD
- [ ] Find the cause of the OSCD gap
- [ ] Diagnose the Valencia failure band by band
- [ ] Int8 quantisation
- [ ] Measure accuracy and latency on a Raspberry Pi

## References

1. R. Caye Daudt, B. Le Saux, A. Boulch, "Fully Convolutional Siamese Networks for Change Detection", ICIP 2018. [arXiv:1810.08462](https://arxiv.org/abs/1810.08462). Source of the architecture and the published OSCD score.
2. I. Corley, C. Robinson, A. Ortiz, "A Change Detection Reality Check", 2024. [arXiv:2402.06994](https://arxiv.org/abs/2402.06994). Source of the published LEVIR-CD score.
3. OSCD dataset: R. Caye Daudt, B. Le Saux, A. Boulch, Y. Gousseau, "Urban Change Detection for Multispectral Earth Observation Using Convolutional Neural Networks", IGARSS 2018.
4. LEVIR-CD dataset: H. Chen, Z. Shi, "A Spatial-Temporal Attention-Based Method and a New Dataset for Remote Sensing Image Change Detection", Remote Sensing, 2020.

## Licence

The code is under the [MIT licence](LICENSE). The datasets are not included and have their own licences.
