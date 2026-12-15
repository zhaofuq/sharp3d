from __future__ import annotations

import logging
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig

LOGGER = logging.getLogger(__name__)


def load_model(
    cfg: DictConfig,
    checkpoint_path: Path | None,
    device: torch.device,
) -> torch.nn.Module:
    """Instantiate `cfg.model` and optionally load a finetuned state dict."""
    if checkpoint_path is not None:
        if "da3_checkpoint" in cfg.model:
            cfg.model.da3_checkpoint = None
        if "sharp_checkpoint" in cfg.model:
            cfg.model.sharp_checkpoint = None
        cfg.model.pretrained_checkpoint = ""
    model = instantiate(cfg.model, _recursive_=False).to(device)
    if checkpoint_path is not None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        model_state = checkpoint["model"] if "model" in checkpoint else checkpoint
        missing, unexpected = model.load_state_dict(model_state, strict=False)
        LOGGER.info(
            "Loaded finetuned checkpoint %s (missing=%d, unexpected=%d)",
            checkpoint_path,
            len(missing),
            len(unexpected),
        )
    model.eval()
    return model
