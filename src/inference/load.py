from __future__ import annotations

import logging
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig

LOGGER = logging.getLogger(__name__)


def _unused_in_inference(key: str) -> bool:
    # DA3 decodes camera poses from features and discards its auxiliary ray maps.
    # SHARP receives no alignment target and skips the coarsest skip connection.
    return key.startswith((
        "da3.da3.cam_enc.",
        "sharp.depth_alignment.",
        "sharp.monodepth_model.monodepth_predictor.encoder.image_encoder.head.",
        "sharp.monodepth_model.monodepth_predictor.encoder.patch_encoder.head.",
        "sharp.monodepth_model.monodepth_predictor.decoder.fusions.4.resnet1.",
        "sharp.feature_model.decoder.fusions.4.resnet1.",
    )) or (key.startswith("da3.da3.head.scratch.") and "_aux." in key)


def load_weights(model: torch.nn.Module, path: Path) -> None:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    state = payload.get("model", payload)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if "notices" in payload and "licenses" in payload:
        required = [key for key in missing if not _unused_in_inference(key)]
        if required or unexpected:
            raise RuntimeError(f"Invalid inference bundle: missing={required}, unexpected={unexpected}")
        LOGGER.info("Loaded %d inference tensors from %s (%d unused keys omitted)",
                    len(state), path, len(missing))
        return
    LOGGER.info("Loaded %s (missing=%d, unexpected=%d)", path, len(missing), len(unexpected))
    if missing or unexpected:
        LOGGER.warning("Checkpoint mismatch: missing=%s, unexpected=%s", missing[:20], unexpected[:20])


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
        load_weights(model, checkpoint_path)
    model.eval()
    return model
