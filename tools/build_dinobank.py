"""Build a global DINOv2 patch memory bank from a dataset's training normals.

    python tools/build_dinobank.py --dataset mvtec --data-dir ./mvtec-dataset \
        --out revision_groupB/dino_bank_mvtec.pt

    python tools/build_dinobank.py --dataset visa --data-dir ./VisA \
        --out revision_groupB/dino_bank_visa.pt

Only normal training images are touched.  10% of them are held out (never put
into the bank) and used to estimate the distance scale, so no test image is
involved anywhere.
"""
import argparse
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tools.dinobank import DinoBank                      # noqa: E402

MVTEC_CLASSES = ["bottle", "cable", "capsule", "hazelnut", "metal_nut", "pill",
                 "screw", "toothbrush", "transistor", "zipper", "carpet", "grid",
                 "leather", "tile", "wood"]
VISA_CLASSES = ["candle", "cashew", "fryum", "macaroni2", "pcb2", "pcb4",
                "capsules", "chewinggum", "macaroni1", "pcb1", "pcb3", "pipe_fryum"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="mvtec", choices=["mvtec", "visa", "realiad"])
    p.add_argument("--data-dir", default="./mvtec-dataset")
    p.add_argument("--out", required=True)
    p.add_argument("--per-image", type=int, default=32)
    p.add_argument("--cap", type=int, default=30000)
    p.add_argument("--scale-frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--weights", default="./weights/dinov2_vitb14_pretrain.pth")
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()

    if args.dataset == "mvtec":
        from MVTECDataLoader import MVTECDataset as DS
        classes = MVTEC_CLASSES
    elif args.dataset == "visa":
        from VISADataLoader import VISADataset as DS
        classes = VISA_CLASSES
    else:
        from RealIADDataLoader import RealIADDataset as DS, CATEGORIES
        classes = CATEGORIES
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3, inplace=True),
    ])

    bank = DinoBank(weights=args.weights)
    # Separate RNGs: changing per_image must not change the image split.
    rng_split = np.random.default_rng(args.seed)
    rng_patch = np.random.default_rng(args.seed + 100000)
    patches, scale_feats = [], []
    counter = n_bank_img = n_calib_img = 0
    for cat in classes:
        ds = DS("train", object_class=cat, rootdir=args.data_dir,
                transform=tf, normal=True, anomaly_class="good",
                image_size=288, center_size=256, center_crop=True)
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4)
        for x, _, _ in dl:
            x_u8 = ((x.numpy().transpose(0, 2, 3, 1) + 1) * 127.5).astype(np.uint8)
            f = bank.features(x_u8).cpu()
            for b in range(f.shape[0]):
                sel = rng_patch.choice(f.shape[1], args.per_image, replace=False)
                if rng_split.random() < args.scale_frac:
                    scale_feats.append(f[b][sel].reshape(-1, f.shape[2]))
                    n_calib_img += 1
                else:
                    patches.append(f[b][sel].reshape(-1, f.shape[2]))
                    n_bank_img += 1
                counter += 1
    print(f"[bank] {counter} training normals, {sum(p.shape[0] for p in patches)} patches")
    n_candidates = sum(p.shape[0] for p in patches)
    bank.bank = torch.cat(patches, 0)
    if bank.bank.shape[0] > args.cap:
        idx = torch.from_numpy(np.random.default_rng(args.seed + 200000).choice(
            bank.bank.shape[0], args.cap, replace=False))
        bank.bank = bank.bank[idx]
    import torch.nn.functional as F
    bank.bank = F.normalize(bank.bank.float(), dim=1)
    hold = F.normalize(torch.cat(scale_feats, 0).float(), dim=1)
    from tools.dinobank import DEVICE
    b = bank.bank.to(DEVICE)
    dmax = []
    for s in range(0, hold.shape[0], 4096):
        sim = hold[s:s + 4096].to(DEVICE) @ b.T
        dmax.append((1.0 - sim.max(1).values).cpu())
    bank.scale = float(torch.quantile(torch.cat(dmax), 0.99).item()) + 1e-8
    bank.bank = bank.bank.half()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    metadata = {
        "dataset": args.dataset, "encoder": "dinov2_vitb14",
        "input_size": 224, "layers": [8, 11], "pool_kernel": 3,
        "feature_dim": 1536, "per_image": args.per_image, "cap": args.cap,
        "seed": args.seed, "scale_frac": args.scale_frac,
        "scale_percentile": 99, "num_train_images": counter,
        "num_bank_images": n_bank_img, "num_calib_images": n_calib_img,
        "num_candidate_patches": n_candidates,
        "num_bank_patches": int(bank.bank.shape[0]),
        "s99": float(bank.scale), "storage_dtype": "float16",
    }
    bank.save(args.out, metadata=metadata)
    print(f"[bank] meta: {metadata}")
    print(f"[bank] saved {args.out} ({bank.bank.shape[0]} patches, scale {bank.scale:.4f})")


if __name__ == "__main__":
    main()
