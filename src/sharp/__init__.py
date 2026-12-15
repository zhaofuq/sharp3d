"""For licensing see accompanying LICENSE file.

Copyright (C) 2025 Apple Inc. All Rights Reserved.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from .models import PredictorParams, create_predictor


@dataclass
class SharpInitConfig:
    params: PredictorParams = field(default_factory=PredictorParams)
    checkpoint: Optional[str] = None
    strict: bool = False
    device: Optional[str] = None
    eval_mode: bool = False


def create_sharp_model(cfg: SharpInitConfig) -> nn.Module:
    """
    Unified SHARP constructor.
    """
    model = create_predictor(cfg.params)

    if cfg.checkpoint:
        checkpoint_path = Path(cfg.checkpoint)
        state = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        model.load_state_dict(state, strict=cfg.strict)

    if cfg.device:
        model = model.to(torch.device(cfg.device))
    if cfg.eval_mode:
        model.eval()
    return model


__all__ = [
    "PredictorParams",
    "SharpInitConfig",
    "create_sharp_model",
]
