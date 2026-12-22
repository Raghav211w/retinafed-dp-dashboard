from pathlib import Path
from threading import RLock
from time import perf_counter

import streamlit as st
import torch
from torch import nn
from torchvision.models import densenet121

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cpu":
    torch.set_num_threads(min(torch.get_num_threads(), 4))
LOCK = RLock()


def build_model() -> nn.Module:
    model = densenet121(weights=None)
    model.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(1024, 5))
    return model.eval()


@st.cache_resource(max_entries=8)
def load_model(path: Path, modified_ns: int) -> nn.Module:
    state = torch.load(path, map_location=DEVICE, weights_only=True)
    state = state.get("model_state_dict", state.get("state_dict", state))
    model = build_model().to(DEVICE)
    model.load_state_dict(
        {k.removeprefix("module."): v for k, v in state.items()}, strict=True
    )
    return model.eval()


@torch.no_grad()
def infer(model: nn.Module, x: torch.Tensor, threshold: float = 0.5) -> dict:
    with LOCK:
        if x.is_cuda:
            torch.cuda.synchronize()
        start = perf_counter()
        probs = torch.sigmoid(model(x)[0])
        grade = int(torch.clamp((probs > threshold).sum() - 1, 0, 4).item())
        return {
            "grade": grade,
            "probs": probs.tolist(),
            "referable_dr_prob": float(probs[2].item()),
            "latency_ms": (perf_counter() - start) * 1000,
        }
