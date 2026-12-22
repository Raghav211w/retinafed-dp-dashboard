import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .model_engine import LOCK
from .preprocessing import build_fundus_mask

MAPS = {
    "Turbo": cv2.COLORMAP_TURBO,
    "Inferno": cv2.COLORMAP_INFERNO,
    "Jet": cv2.COLORMAP_JET,
}


@torch.enable_grad()
def gradcam(
    model: torch.nn.Module,
    img_tensor: torch.Tensor,
    pred_class: int,
    target_bit: int | None = None,
) -> np.ndarray:
    with LOCK:
        model.zero_grad(set_to_none=True)
        feats = model.features(img_tensor)
        acts = F.relu(feats, inplace=False)
        acts.retain_grad()
        logits = model.classifier(F.adaptive_avg_pool2d(acts, (1, 1)).flatten(1))
        logits[0, pred_class if target_bit is None else target_bit].backward()
        weights = acts.grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * acts.detach()).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, (256, 256), mode="bilinear", align_corners=False)[0, 0]
        model.zero_grad(set_to_none=True)
        if cam.max() <= 1e-8:
            return np.zeros((256, 256), np.float32)
        return ((cam - cam.min()) / (cam.max() - cam.min() + 1e-8)).cpu().numpy()


def overlay(a: np.ndarray, cam: np.ndarray, cmap: str, opacity: float) -> np.ndarray:
    if not cam.any():
        return a.copy()
    heat = cv2.applyColorMap((cam * 255).astype("uint8"), MAPS[cmap])[:, :, ::-1]
    return np.where(
        build_fundus_mask(a)[:, :, None],
        cv2.addWeighted(a, 1 - opacity, heat, opacity, 0),
        a,
    )


def compute_cam_alignment(
    cam_a: np.ndarray, cam_b: np.ndarray
) -> tuple[float, float, float]:
    a, b = [x.astype(float).ravel() for x in (cam_a, cam_b)]

    def cosine(x, y):
        den = np.linalg.norm(x) * np.linalg.norm(y)
        return float(x @ y / den) if den else float("nan")

    def top(x):
        k = int(np.ceil(0.2 * x.size))
        m = np.zeros_like(x, bool)
        m[np.argsort(-x, kind="stable")[:k]] = True
        return m & (x > 0)

    u, v = top(a), top(b)
    return (
        cosine(a, b),
        cosine(a - a.mean(), b - b.mean()),
        float((u & v).sum() / (u | v).sum()) if (u | v).any() else float("nan"),
    )
