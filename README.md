# ✨ WaDCD✨

**A PyTorch Implementation for Multi-Class Unsupervised Anomaly Detection**

> **WaDCD: Wavelet-Aware Deviation-Correction Diffusion for Multi-Class Unsupervised Anomaly Detection**

---

## Approach

<img width="1714" height="818" alt="framework1" src="https://github.com/user-attachments/assets/ef99f207-8c56-44ee-b34a-9b0ddb7faab5" />
<img width="1777" height="739" alt="framework2" src="https://github.com/user-attachments/assets/6b57449b-4dc6-4844-bf5e-745f53bd0ec2" />




---

## Getting Started

### 🛠️ Environment Setup

We use **Python 3.11** for all experiments.

Install the required packages with:

```bash
pip3 install -r requirements.txt
```

---

## Datasets

Please download the datasets from the official sources:

- [MVTec-AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)
- [VisA](https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar)

After downloading, organize the dataset and specify its path using `--data-dir`.

---

## Training

Train WaDCD with the following command:

```
torchrun train_WaDCD.py \
    --dataset mvtec \
    --data-dir /path/to/dataset \
    --model-size UNet_L \
    --object-category all \
    --image-size 288 \
    --center-size 256 \
    --center-crop True \
    --wavelet-loss True \
    --dual-schedule True \
    --noise-schedule-low squaredcos_cap_v2 \
    --noise-schedule-high linear \
    --use-wavelet-sdem-gate true \
    --wavelet-combine-mode sum
```

## Training-free Memory Bank

We provide the DINOv2 patch memory banks used in the paper for direct
evaluation without rebuilding::

- MVTec-AD: [dino_bank_mvtec_p32.pt](https://github.com/SDUSTVIGroup/WaDCD/releases/download/v1.0-memory-bank/dino_bank_mvtec_p32.pt)
- VisA: [dino_bank_visa_p32.pt](https://github.com/SDUSTVIGroup/WaDCD/releases/download/v1.0-memory-bank/dino_bank_visa_p32.pt)

DINOv2 ViT-B/14 backbone weights:[dinov2_vitb14_pretrain.pth](https://github.com/SDUSTVIGroup/WaDCD/releases/download/v1.0-memory-bank/dinov2_vitb14_pretrain.pth)

### Build a bank from scratch
```bash
python tools/build_dinobank.py --dataset mvtec --data-dir ./mvtec-dataset \
  --out ./banks/dino_bank_mvtec_p32.pt
```

## Testing

After training, evaluate the model using:

```
python evaluation_WaDCD.py \
    --dataset mvtec \
    --data-dir /path/to/dataset \
    --model-size UNet_L \
    --object-category all \
    --anomaly-class all \
    --image-size 288 \
    --center-size 256 \
    --center-crop True \
    --model-path /path/to/pretrained_weights.pt \
    --dual-schedule True \
    --noise-schedule-low squaredcos_cap_v2 \
    --noise-schedule-high linear \
    --dual-schedule-sampling true \
    --use-wavelet-sdem-gate true \
    --wavelet-combine-mode sum \
    --dinobank-path ./banks/dino_bank_mvtec_p32.pt \ # mvtec or visa
    --dinobank-alpha 0.3
```

## Pretrained Weights

For convenience, we provide pretrained weights for WaDCD (UNet_L). These
weights can be used for rapid inference and further experimentation:

- **MVTec-AD**: [WaDCD_mvtec_UNet_L.pt](https://github.com/SDUSTVIGroup/WaDCD/releases/download/v1.0/WaDCD_mvtec_UNet_L.pt)
- **VisA**: [WaDCD_VisA_UNet_L.pt](https://github.com/SDUSTVIGroup/WaDCD/releases/download/v1.0/WaDCD_VisA_UNet_L.pt)

---

## Results

The performance of WaDCD on MVTec-AD and VisA is reported in the table below.

Below are the performances of WaDCD on the MVTec-AD and VisA datasets using the best trained models (provided weights). These results illustrate the high efficacy of WaDCD in detecting anomalies in a multi-class UAD setting.

| Dataset | I-AUROC | I-AP | I-f1max | P-AUROC | P-AP | P-f1max | P-AUPRO |
|---|---:|---:|---:|---:|---:|---:|---:|
| MVTec-AD | 99.3 | 99.8 | 98.9 | 98.9 | 77.6 | 72.0 | 95.0 |
| VisA | 95.7 | 96.6 | 92.4 | 98.8 | 54.2 | 52.8 | 91.0 |

---

## Sample Results

Below are some sample outputs showing the performance of WaDCD on real anomaly detection data.

<img width="1517" height="857" alt="Fig 3" src="https://github.com/user-attachments/assets/3195d267-5f46-4721-8d3e-aa6a3a0f73bc" />
<img width="1516" height="853" alt="Fig 4" src="https://github.com/user-attachments/assets/6f700767-8064-469b-baa3-4c3654e90bde" />

---

## Citation

If you find this project useful, please consider starring this repository.

Citation information will be updated once the paper is available.
