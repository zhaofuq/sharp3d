from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from .api import DepthAnything3
from .utils.model_loading import filter_incompatible_state_dict


@dataclass
class DA3InitConfig:
    model_name: str = "da3-large"
    checkpoint: Optional[str] = None
    return_api: bool = False
    device: Optional[str] = None
    eval_mode: bool = False


def create_da3_model(cfg: DA3InitConfig) -> nn.Module:
    """
    Unified DA3 constructor.

    - If cfg.checkpoint is set, load via HF-style `from_pretrained`.
    - Otherwise create by `model_name`.
    - Default returns trainable core network (`api.model`), not inference API wrapper.
    """
    if cfg.checkpoint:
        checkpoint_path = Path(cfg.checkpoint)
        if checkpoint_path.exists():
            api = DepthAnything3(model_name=cfg.model_name)
            state_dict = _load_local_da3_checkpoint(checkpoint_path)
            state_dict, skipped = filter_incompatible_state_dict(api, state_dict)
            missing, unexpected = api.load_state_dict(state_dict, strict=False)
            if skipped:
                print("Skipped incompatible DA3 checkpoint keys:", skipped)
            if missing:
                print("Missing DA3 checkpoint keys:", missing)
            if unexpected:
                print("Unexpected DA3 checkpoint keys:", unexpected)
        else:
            api = DepthAnything3.from_pretrained(cfg.checkpoint)
    else:
        api = DepthAnything3(model_name=cfg.model_name)

    model: nn.Module = api if cfg.return_api else api.model

    if cfg.device:
        model = model.to(torch.device(cfg.device))
    if cfg.eval_mode:
        model.eval()
    return model


__all__ = [
    "DepthAnything3",
    "DA3InitConfig",
    "create_da3_model",
]


def _load_local_da3_checkpoint(checkpoint_path: Path) -> dict[str, torch.Tensor]:
    if checkpoint_path.is_dir():
        safetensors_path = checkpoint_path / "model.safetensors"
        if safetensors_path.exists():
            from safetensors.torch import load_file

            return load_file(str(safetensors_path), device="cpu")
        for candidate in ("pytorch_model.bin", "model.bin", "checkpoint.pt", "model.pt"):
            candidate_path = checkpoint_path / candidate
            if candidate_path.exists():
                checkpoint_path = candidate_path
                break
        else:
            raise FileNotFoundError(f"No supported checkpoint file found under {checkpoint_path}")

    state = torch.load(str(checkpoint_path), map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        return state["state_dict"]
    if isinstance(state, dict) and "model_state_dict" in state and isinstance(state["model_state_dict"], dict):
        return state["model_state_dict"]
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported checkpoint payload type: {type(state)!r}")
    return state

