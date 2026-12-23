"""DINOv2 patch-memory-bank branch (inference-time, no training).

A frozen DINOv2 ViT-B/14 encodes an image into 14x14 patch features.  Each
patch is compared with the cosine nearest neighbour in a memory bank built
from the *training* normal images of the dataset; the resulting distance map
is upsampled and fused geometrically with the WaDCD anomaly map.

    m_final = m_geo ** (1 - alpha) * m_bank ** alpha

Usage:
    bank = DinoBank().load("revision_groupB/dino_bank_global_mvtec.pt")
    m_bank = bank.score(x_uint8)       # (B, 256, 256), [0, 1]
"""
import numpy as np
import torch
import torch.nn.functional as F
import timm

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(DEVICE)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(DEVICE)
DEFAULT_WEIGHTS = "./weights/dinov2_vitb14_pretrain.pth"


class DinoBank:
    def __init__(self, layers=(8, 11), size=224, k=1, weights=DEFAULT_WEIGHTS):
        self.layers = tuple(layers)
        self.size = size
        self.k = k
        self.weights = weights
        self.net = None
        self.bank = None
        self.scale = None
        self._bank_f = None

    # ---------------------------------------------------------------- model
    def _ensure_net(self):
        if self.net is not None:
            return
        net = timm.create_model("vit_base_patch14_dinov2", pretrained=False,
                                img_size=518, dynamic_img_size=True, num_classes=0)
        sd = torch.load(self.weights, map_location="cpu")
        net.load_state_dict(sd, strict=False)
        self.net = net.eval().to(DEVICE)

    @torch.no_grad()
    def features(self, x_u8):
        """x_u8: (B, H, W, 3) uint8 -> (B, 256, 2*768) patch features."""
        self._ensure_net()
        t = torch.from_numpy(np.asarray(x_u8)).permute(0, 3, 1, 2).float().to(DEVICE) / 255.0
        t = F.interpolate(t, size=(self.size, self.size), mode="bilinear",
                          align_corners=False)
        t = (t - MEAN) / STD
        outs = self.net.forward_intermediates(t, indices=list(self.layers),
                                              intermediates_only=True)
        fs = [F.normalize(F.avg_pool2d(o, 3, 1, 1), dim=1) for o in outs]
        f = torch.cat(fs, dim=1)                      # (B, 2*768, 16, 16)
        return f.permute(0, 2, 3, 1).reshape(len(x_u8), -1, f.shape[1])

    # ---------------------------------------------------------------- bank
    @staticmethod
    def make_bank(feats, scale_from, per_image=32, cap=30000, seed=0):
        """feats: (N, 256, D) CPU tensor of training normals.
        scale_from: indices of held-out normals for the scale."""
        rng = np.random.default_rng(seed)
        n = feats.shape[0]
        train_ids = np.setdiff1d(np.arange(n), np.asarray(scale_from))
        sel = np.stack([rng.choice(feats.shape[1], min(per_image, feats.shape[1]),
                                   replace=False) for _ in train_ids])
        bank = torch.stack([feats[i][s] for i, s in zip(train_ids, sel)], 0).reshape(-1, feats.shape[2])
        if bank.shape[0] > cap:
            idx = torch.from_numpy(rng.choice(bank.shape[0], cap, replace=False))
            bank = bank[idx]
        bank = F.normalize(bank.float(), dim=1)
        hold = F.normalize(feats[np.asarray(scale_from)].reshape(-1, feats.shape[2]).float(), dim=1)
        b = bank.to(DEVICE)
        dmax = []
        for s in range(0, hold.shape[0], 4096):
            sim = hold[s:s + 4096].to(DEVICE) @ b.T
            dmax.append((1.0 - sim.max(1).values).cpu())
        scale = float(torch.quantile(torch.cat(dmax), 0.99).item()) + 1e-8
        return bank.half(), scale

    def save(self, path, metadata=None):
        torch.save({"bank": self.bank, "scale": self.scale,
                    "metadata": metadata or {}}, path)

    def load(self, path):
        ck = torch.load(path, map_location="cpu")
        self.bank, self.scale = ck["bank"], ck["scale"]
        self._bank_f = None
        return self

    # ---------------------------------------------------------------- score
    @torch.no_grad()
    def score(self, x_u8, out_size=256):
        assert self.bank is not None, "load or build a bank first"
        f = F.normalize(self.features(x_u8).float(), dim=2)
        if self._bank_f is None:
            self._bank_f = self.bank.float().to(DEVICE)
        b = self._bank_f
        dists = []
        for i in range(f.shape[0]):
            sim = f[i] @ b.T
            top = sim.topk(self.k, dim=1).values.mean(1)
            dists.append((1.0 - top).reshape(16, 16))
        d = torch.stack(dists, 0).unsqueeze(1)
        d = F.interpolate(d, size=(out_size, out_size), mode="bilinear",
                          align_corners=False)
        m = (d.squeeze(1) / self.scale).clamp(0, 1).cpu().numpy()
        return m


def fuse(m_geo, m_bank, alpha=0.3, eps=1e-6):
    """Geometric fusion: m_geo^(1-alpha) * m_bank^alpha."""
    return np.exp((1 - alpha) * np.log(np.clip(m_geo, 0, 1) + eps)
                  + alpha * np.log(np.clip(m_bank, 0, 1) + eps))
