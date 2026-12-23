"""
db2 (Daubechies-2 / D4) wavelet transform using PyWavelets backend.

Same interface as freq_wavelet.py (HaarDWT / HaarIWT), allowing drop-in
replacement by changing the import.

Channel order: LL, HL, LH, HH — consistent with freq_wavelet.HaarDWT.

Requires: pip install PyWavelets
"""

import numpy as np
import torch
import torch.nn as nn
import pywt

__all__ = ["db2DWT", "db2IWT"]


class _DWT2D_Function(torch.autograd.Function):
    """2D DWT as autograd Function.  Backward = IDWT (orthogonal transform)."""

    @staticmethod
    def forward(ctx, x, wavelet_name):
        # x: (B, C, H, W)
        ctx.wavelet_name = wavelet_name
        B, C, H, W = x.shape
        x_np = x.detach().cpu().numpy()
        coeffs_np = np.empty((B, 4, C, H // 2, W // 2), dtype=np.float32)
        for b in range(B):
            for c in range(C):
                img = x_np[b, c]
                cA, (cH, cV, cD) = pywt.dwt2(img, wavelet_name, mode="periodization")
                coeffs_np[b, 0, c] = cA   # LL
                coeffs_np[b, 1, c] = cH   # HL
                coeffs_np[b, 2, c] = cV   # LH
                coeffs_np[b, 3, c] = cD   # HH
        result = torch.from_numpy(coeffs_np).to(x.device)
        # Reshape to (B, 4C, H/2, W/2)
        result = result.reshape(B, 4 * C, H // 2, W // 2)
        ctx.save_for_backward(x)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        # grad_output: (B, 4C, H/2, W/2)
        x, = ctx.saved_tensors
        B, C, H, W = x.shape
        # Reshape grad to (B, 4, C, H/2, W/2)
        grad_np = grad_output.detach().cpu().numpy().reshape(B, 4, C, H // 2, W // 2)
        rec_np = np.empty((B, C, H, W), dtype=np.float32)
        for b in range(B):
            for c in range(C):
                coeffs = (grad_np[b, 0, c],          # LL
                          (grad_np[b, 1, c],          # HL
                           grad_np[b, 2, c],          # LH
                           grad_np[b, 3, c]))         # HH
                rec_np[b, c] = pywt.idwt2(coeffs, ctx.wavelet_name, mode="periodization")
        return torch.from_numpy(rec_np).to(grad_output.device), None


class _IDWT2D_Function(torch.autograd.Function):
    """2D IDWT as autograd Function.  Backward = DWT."""

    @staticmethod
    def forward(ctx, coeffs, wavelet_name):
        # coeffs: (B, 4C, H/2, W/2)
        ctx.wavelet_name = wavelet_name
        B, C4, Hh, Wh = coeffs.shape
        C = C4 // 4
        coeffs_np = coeffs.detach().cpu().numpy().reshape(B, 4, C, Hh, Wh)
        rec_np = np.empty((B, C, Hh * 2, Wh * 2), dtype=np.float32)
        for b in range(B):
            for c in range(C):
                tup = (coeffs_np[b, 0, c],
                       (coeffs_np[b, 1, c],
                        coeffs_np[b, 2, c],
                        coeffs_np[b, 3, c]))
                rec_np[b, c] = pywt.idwt2(tup, wavelet_name, mode="periodization")
        return torch.from_numpy(rec_np).to(coeffs.device)

    @staticmethod
    def backward(ctx, grad_output):
        # grad_output: (B, C, H, W)
        B, C, H, W = grad_output.shape
        grad_np = grad_output.detach().cpu().numpy()
        coeffs_np = np.empty((B, 4, C, H // 2, W // 2), dtype=np.float32)
        for b in range(B):
            for c in range(C):
                cA, (cH, cV, cD) = pywt.dwt2(grad_np[b, c], ctx.wavelet_name,
                                              mode="periodization")
                coeffs_np[b, 0, c] = cA
                coeffs_np[b, 1, c] = cH
                coeffs_np[b, 2, c] = cV
                coeffs_np[b, 3, c] = cD
        result = torch.from_numpy(coeffs_np).to(grad_output.device)
        return result.reshape(B, 4 * C, H // 2, W // 2), None


class db2DWT(nn.Module):
    """2D db2 DWT: (B, C, H, W) → (B, 4C, H//2, W//2), order [LL, HL, LH, HH].
    Requires H, W to be even (power-of-2 preferred for periodization mode).
    """

    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _DWT2D_Function.apply(x, "db2")


class db2IWT(nn.Module):
    """2D db2 IDWT: (B, 4C, H//2, W//2) → (B, C, H, W)."""

    def __init__(self):
        super().__init__()

    def forward(self, coeffs: torch.Tensor) -> torch.Tensor:
        return _IDWT2D_Function.apply(coeffs, "db2")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(42)
    x = torch.randn(2, 4, 32, 32)
    dwt_fn = db2DWT()
    iwt_fn = db2IWT()

    coeffs = dwt_fn(x)
    x_rec = iwt_fn(coeffs)

    print(f"Input:   {x.shape}")
    print(f"Coeffs:  {coeffs.shape}")
    print(f"Recon:   {x_rec.shape}")
    err = (x - x_rec).abs().max().item()
    print(f"Max reconstruction error: {err:.2e}")
    print("PASS" if err < 1e-5 else "FAIL")

    # Gradient test
    x.requires_grad_(True)
    coeffs2 = dwt_fn(x)
    loss = (coeffs2 ** 2).sum()
    loss.backward()
    print(f"\nGradient test: grad norm = {x.grad.norm().item():.4f}")
    print("PASS (grad)" if x.grad is not None and x.grad.abs().max() > 0 else "FAIL (grad)")

    # Compare with Haar
    from freq_wavelet import HaarDWT
    h_c = HaarDWT()(x.detach())
    print(f"\nHaar  coeffs: mean={h_c.mean():.4f} std={h_c.std():.4f}")
    print(f"db2   coeffs: mean={coeffs.mean():.4f} std={coeffs.std():.4f}")
