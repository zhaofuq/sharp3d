from __future__ import annotations

import contextlib
import logging
import os
from collections import OrderedDict
from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp.autocast_mode import autocast
from tqdm import tqdm

from da3 import DA3InitConfig, create_da3_model
from da3.model.utils.head_utils import custom_interpolate
from da3.utils.geometry import affine_inverse
from da3.utils.io.input_processor import InputProcessor

from sharp import PredictorParams, SharpInitConfig, create_sharp_model
from sharp.utils.gaussians import (
    Gaussians3D,
    apply_rigid_transform,
    merge_gaussians,
    unproject_gaussians,
)
from sharp.utils.gsplat import GSplatRenderer

LOGGER = logging.getLogger(__name__)


def _repo_root() -> Path:
    """``src/inference/model.py`` → repository root (parent of ``src``)."""
    return Path(__file__).resolve().parents[2]


def _resolve_merged_pretrained_path(pretrained_checkpoint: str | None) -> Path | None:
    if pretrained_checkpoint is not None:
        s = str(pretrained_checkpoint).strip()
        if s == "":
            return None
        p = Path(s).expanduser()
        return p if p.is_absolute() else (Path.cwd() / p).resolve()
    return _repo_root() / "checkpoints" / "checkpoint_pretrained.pt"


def _load_merged_model_state(path: Path) -> OrderedDict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu")
    state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    if not isinstance(state, dict):
        raise TypeError(f"Expected checkpoint state dict at {path}, got {type(state)}")
    return OrderedDict(state)


def _log_merged_load_result(missing: list[str], unexpected: list[str], merged_path: Path) -> None:
    LOGGER.info(
        "Loaded merged pretrained %s (missing=%d, unexpected=%d)",
        merged_path,
        len(missing),
        len(unexpected),
    )
    legacy_head_prefix = "sharp.monodepth_model.monodepth_predictor.head."
    unsupported_missing = [key for key in missing if not key.startswith(legacy_head_prefix)]
    if unsupported_missing:
        LOGGER.warning(
            "Merged checkpoint is missing non-legacy keys; first entries: %s",
            unsupported_missing[:20],
        )
    if unexpected:
        LOGGER.warning("Merged checkpoint has unexpected keys; first entries: %s", unexpected[:20])


def _estimate_default_focal_px(width: int, height: int) -> float:
    return 30.0 * sqrt(float(width**2 + height**2)) / sqrt(float(36**2 + 24**2))


@dataclass(frozen=True)
class InferenceGeometryResult:
    gaussians: Gaussians3D
    images: torch.Tensor
    da3_rgb_images: torch.Tensor
    depth: torch.Tensor
    intrinsics: torch.Tensor
    extrinsics: torch.Tensor
    image_hw: tuple[int, int]


class DA3SharpModel(nn.Module):
    """Multi-view DA3 + SHARP — inference-only subset (no training `forward`)."""

    def __init__(
        self,
        da3_checkpoint: str | None = None,
        da3_model_name: str = "da3nested-giant-large",
        sharp_checkpoint: str | None = None,
        pretrained_checkpoint: str | None = None,
        ref_view_strategy: str = "saddle_balanced",
        da3_process_res: int | None = 504,
        da3_process_res_method: str = "upper_bound_resize",
        da3_patch_size: int = 14,
        da3_normalize: bool = True,
        gs_head_xyz_warmup_steps: int = 0,
        gs_head_alpha_warmup_steps: int = 0,
        gs_head_chunk_size: int | None = None,
        train_render_res: int | None = None,
        use_input_camera_params: bool = False,
        min_depth_value: float = 1e-3,
        use_gs_conditioning_maps: bool = True,
    ):
        super().__init__()
        self.ref_view_strategy = ref_view_strategy
        self.da3_process_res = da3_process_res
        self.da3_process_res_method = da3_process_res_method
        self.da3_patch_size = da3_patch_size
        self.da3_normalize = da3_normalize
        self.gs_head_xyz_warmup_steps = int(gs_head_xyz_warmup_steps)
        self.gs_head_alpha_warmup_steps = int(gs_head_alpha_warmup_steps)
        self.gs_head_chunk_size = (
            int(gs_head_chunk_size)
            if gs_head_chunk_size is not None and int(gs_head_chunk_size) > 0
            else None
        )
        self.train_render_res = (
            int(train_render_res)
            if train_render_res is not None and int(train_render_res) > 0
            else None
        )
        self.use_input_camera_params = bool(use_input_camera_params)
        self.min_depth_value = float(min_depth_value)
        self.use_gs_conditioning_maps = bool(use_gs_conditioning_maps)
        self.da3_input_processor: Any = InputProcessor()

        pretrained_path = _resolve_merged_pretrained_path(pretrained_checkpoint)
        use_pretrained = pretrained_path is not None and pretrained_path.is_file()
        if use_pretrained:
            LOGGER.info("Initializing from merged pretrained weights: %s", pretrained_path)
            da3_checkpoint = None
            sharp_checkpoint = None
        else:
            if pretrained_path is not None and pretrained_checkpoint is not None and str(pretrained_checkpoint).strip():
                LOGGER.warning(
                    "pretrained_checkpoint path not found (%s); falling back to separate DA3/SHARP checkpoints.",
                    pretrained_path,
                )
            elif pretrained_path is not None:
                LOGGER.info(
                    "No merged pretrained at %s; loading DA3 and SHARP from separate checkpoints.",
                    pretrained_path,
                )

        self.da3: Any = create_da3_model(
            DA3InitConfig(
                model_name=da3_model_name,
                checkpoint=da3_checkpoint,
                return_api=False,
                eval_mode=False,
            )
        )

        predictor_params = PredictorParams()
        self.sharp: Any = create_sharp_model(
            SharpInitConfig(
                predictor_params,
                sharp_checkpoint,
                False,
                None,
                False,
            )
        )
        self.conditioning_renderer = GSplatRenderer(color_space="linearRGB", background_color="black")
        # Flattened SHARP-base opacities aligned with `inference()` output gaussian layout (set each forward).
        self._last_sharp_base_opacities_flat: torch.Tensor | None = None

        if use_pretrained:
            assert pretrained_path is not None
            state = _load_merged_model_state(pretrained_path)
            missing, unexpected = self.load_state_dict(state, strict=False)
            _log_merged_load_result(list(missing), list(unexpected), pretrained_path)


    # -------------------------------------------------------------------------
    # Common helpers
    # Shared preprocessing, layout normalization, camera geometry, and
    # SHARP coordinate conversion used by both single- and multi-image paths.

    def _boundary_resize_hw(self, h: int, w: int) -> tuple[int, int]:
        if self.da3_process_res is None:
            return h, w
        target = int(self.da3_process_res)
        method = self.da3_process_res_method
        if method.startswith("upper_bound"):
            scale = target / float(max(h, w))
        elif method.startswith("lower_bound"):
            scale = target / float(min(h, w))
        else:
            raise ValueError(f"Unsupported da3_process_res_method: {method}")
        nh = max(1, int(round(h * scale)))
        nw = max(1, int(round(w * scale)))
        return nh, nw


    @staticmethod
    def _cuda_autocast_disabled(enabled: bool):
        if enabled:
            return autocast(enabled=False)
        return contextlib.nullcontext()


    @staticmethod
    def _inference_to_tensor(value: np.ndarray | torch.Tensor, name: str) -> torch.Tensor:
        if isinstance(value, np.ndarray):
            return torch.from_numpy(value)
        if torch.is_tensor(value):
            return value
        raise TypeError(f"{name} item must be np.ndarray or torch.Tensor, got {type(value)}")


    def _prepare_images_for_inference(
        self,
        images: list[np.ndarray | torch.Tensor],
    ) -> tuple[torch.Tensor, tuple[int, int], int]:
        if not isinstance(images, (list, tuple)) or len(images) == 0:
            raise ValueError("images must be a non-empty list/tuple of image tensors/arrays.")

        device = next(self.parameters()).device
        image_tensors = []
        for idx, image in enumerate(images):
            tensor = self._inference_to_tensor(image, "images").detach()
            if tensor.dim() != 3:
                raise ValueError(
                    f"images[{idx}] must be 3D (H,W,3) or (3,H,W), got {tuple(tensor.shape)}"
                )
            if tensor.shape[0] == 3:
                chw = tensor
            elif tensor.shape[-1] == 3:
                chw = tensor.permute(2, 0, 1).contiguous()
            else:
                raise ValueError(
                    f"images[{idx}] must have 3 channels, got shape {tuple(tensor.shape)}"
                )
            chw = chw.float()
            if chw.max() > 1.0 or chw.min() < 0.0:
                chw = chw / 255.0
            image_tensors.append(chw.clamp(0.0, 1.0))

        image_hw = image_tensors[0].shape[-2:]
        for idx, image in enumerate(image_tensors[1:], start=1):
            if image.shape[-2:] != image_hw:
                raise ValueError(
                    f"All images must have same H/W, got {image_hw} and {tuple(image.shape[-2:])} "
                    f"at index {idx}"
                )

        seq_size = len(image_tensors)
        images_tensor = torch.stack(image_tensors, dim=0).unsqueeze(0).to(device=device)
        return images_tensor, image_hw, seq_size


    def _prepare_manual_geometry_for_inference(
        self,
        depth: list[np.ndarray | torch.Tensor],
        intrinsics: list[np.ndarray | torch.Tensor],
        extrinsics: list[np.ndarray | torch.Tensor] | None,
        seq_size: int,
        device: torch.device,
        require_extrinsics: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if len(depth) != seq_size or len(intrinsics) != seq_size:
            raise ValueError(
                "depth/intrinsics lengths must match images length "
                f"({seq_size}), got {len(depth)}/{len(intrinsics)}."
            )
        if extrinsics is not None and len(extrinsics) != seq_size:
            raise ValueError(
                "extrinsics length must match images length "
                f"({seq_size}), got {len(extrinsics)}."
            )
        if require_extrinsics and extrinsics is None:
            raise ValueError("extrinsics is required when image count >= 2.")

        depth_tensors = []
        for idx, value in enumerate(depth):
            dep = self._inference_to_tensor(value, "depth").detach().float()
            if dep.dim() == 2:
                dep = dep.unsqueeze(0)
            elif dep.dim() == 3 and dep.shape[0] in {1, 2}:
                pass
            elif dep.dim() == 3 and dep.shape[-1] in {1, 2}:
                dep = dep.permute(2, 0, 1).contiguous()
            else:
                raise ValueError(
                    f"depth[{idx}] must be (H,W), (C,H,W), or (H,W,C) "
                    f"with C in {{1,2}}, got {tuple(dep.shape)}"
                )
            depth_tensors.append(dep)
        da3_depth = torch.stack(depth_tensors, dim=0).unsqueeze(0).to(device=device)
        da3_depth = da3_depth.clamp_min(self.min_depth_value)

        intr_tensors = []
        for idx, intr_value in enumerate(intrinsics):
            intr = self._inference_to_tensor(intr_value, "intrinsics").detach().float()
            if intr.shape != (4, 4):
                raise ValueError(f"intrinsics[{idx}] must be shape (4,4), got {tuple(intr.shape)}")
            intr_tensors.append(intr)
        da3_intr = torch.stack(intr_tensors, dim=0).unsqueeze(0).to(device=device)

        da3_extr = None
        if extrinsics is not None:
            extr_tensors = []
            for idx, extr_value in enumerate(extrinsics):
                extr = self._inference_to_tensor(extr_value, "extrinsics").detach().float()
                if extr.shape != (4, 4):
                    raise ValueError(f"extrinsics[{idx}] must be shape (4,4), got {tuple(extr.shape)}")
                extr_tensors.append(extr)
            da3_extr = torch.stack(extr_tensors, dim=0).unsqueeze(0).to(device=device)

        return da3_depth, da3_intr, da3_extr


    def _prepare_da3_inputs(
        self,
        images: torch.Tensor,
    ) -> torch.Tensor:
        b, s, c, h, w = images.shape
        x = images.reshape(b * s, c, h, w)
        if self.da3_process_res is None:
            if self.da3_normalize:
                mean = torch.tensor([0.485, 0.456, 0.406], dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225], dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
                x = (x - mean) / std
            return x.reshape(b, s, 3, x.shape[-2], x.shape[-1])

        image_list = list(
            x.detach()
            .clamp(0.0, 1.0)
            .mul(255.0)
            .round()
            .to(torch.uint8)
            .permute(0, 2, 3, 1)
            .cpu()
            .numpy()
        )
        proc_images, _, _ = self.da3_input_processor(
            image=image_list,
            process_res=int(self.da3_process_res),
            process_res_method=self.da3_process_res_method,
            num_workers=1,
            print_progress=False,
            sequential=True,
            desc=None,
        )
        proc_images = proc_images.to(device=images.device, dtype=images.dtype)
        return proc_images.reshape(b, s, 3, proc_images.shape[-2], proc_images.shape[-1])


    def _prepare_sharp_inputs(
        self,
        images: torch.Tensor,
        depth: torch.Tensor,
        intrinsics: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sharp_input_res = int(self.sharp.internal_resolution())
        sharp_hw = (sharp_input_res, sharp_input_res)
        depth_hw = (depth.shape[-2], depth.shape[-1])
        image_resized_pt = F.interpolate(
            images,
            size=sharp_hw,
            mode="bilinear",
            align_corners=True,
        )

        depth_resized_pt = F.interpolate(
            depth,
            size=sharp_hw,
            mode="bilinear",
            align_corners=True,
        )
        if depth_resized_pt.shape[1] == 1:
            depth_resized_pt = depth_resized_pt.repeat(1, 2, 1, 1)
        elif depth_resized_pt.shape[1] != 2:
            raise ValueError(
                f"SHARP depth must have 1 or 2 channels, got {depth_resized_pt.shape[1]}."
            )

        intrinsics_resized = self._map_da3_intrinsics_to_target_resolution(
            intrinsics,
            source_hw=depth_hw,
            target_hw=sharp_hw,
        )

        return image_resized_pt, depth_resized_pt, intrinsics_resized


    def _cache_single_sharp_inputs(
        self,
        image_resized_pt: torch.Tensor,
        depth_resized_pt: torch.Tensor,
        intr_for_sharp: torch.Tensor,
    ) -> None:
        from PIL import Image

        cache_dir = Path.cwd() / "output/single_sharp_inference_cache"
        image_cache_path = cache_dir / "sharp_inference_image.png"
        depth_cache_path = cache_dir / "sharp_inference_depth.npy"
        intr_cache_path = cache_dir / "sharp_inference_intr.npy"
        cache_dir.mkdir(parents=True, exist_ok=True)

        image_np = (
            image_resized_pt.detach()
            .cpu()
            .clamp(0.0, 1.0)[0]
            .permute(1, 2, 0)
            .numpy()
        )
        image_u8 = (image_np * 255.0).round().astype(np.uint8)
        Image.fromarray(image_u8).save(image_cache_path, format="PNG")

        depth_for_cache = depth_resized_pt[0].detach().cpu()
        np.save(depth_cache_path, depth_for_cache.numpy())
        np.save(intr_cache_path, intr_for_sharp[0].detach().cpu().numpy())


    def _map_da3_intrinsics_to_target_resolution(
        self,
        intrinsics: torch.Tensor,
        source_hw: tuple[int, int],
        target_hw: tuple[int, int],
    ) -> torch.Tensor:
        src_h, src_w = source_hw
        tgt_h, tgt_w = target_hw
        intrinsics_mapped = intrinsics.clone()
        scale_x = tgt_w / float(src_w)
        scale_y = tgt_h / float(src_h)
        intrinsics_mapped[..., 0, :] *= scale_x
        intrinsics_mapped[..., 1, :] *= scale_y
        return intrinsics_mapped


    @staticmethod
    def _to_homo_extr(extrinsics: torch.Tensor) -> torch.Tensor:
        if extrinsics.shape[-2:] == (4, 4):
            return extrinsics
        if extrinsics.shape[-2:] == (3, 4):
            pad = torch.zeros_like(extrinsics[..., :1, :])
            pad[..., 0, 3] = 1.0
            return torch.cat([extrinsics, pad], dim=-2)
        raise ValueError(f"Unsupported extrinsics shape: {tuple(extrinsics.shape)}")


    @staticmethod
    def _to_homo_intr(intrinsics: torch.Tensor) -> torch.Tensor:
        if intrinsics.shape[-2:] == (4, 4):
            return intrinsics
        if intrinsics.shape[-2:] == (3, 3):
            out = torch.eye(4, dtype=intrinsics.dtype, device=intrinsics.device).expand(
                *intrinsics.shape[:-2], 4, 4
            ).clone()
            out[..., :3, :3] = intrinsics
            return out
        raise ValueError(f"Unsupported intrinsics shape: {tuple(intrinsics.shape)}")


    @staticmethod
    def _ensure_batch_seq_layout(
        tensor: torch.Tensor,
        batch_size: int,
        seq_size: int,
        name: str,
    ) -> torch.Tensor:
        if tensor.dim() < 2:
            raise ValueError(f"{name} must have at least 2 dims, got {tuple(tensor.shape)}")
        leading = tuple(tensor.shape[:2])
        if leading == (batch_size, seq_size):
            return tensor
        if leading == (seq_size, batch_size):
            return tensor.transpose(0, 1).contiguous()
        raise ValueError(
            f"Unexpected {name} leading dims {leading}, expected "
            f"({batch_size}, {seq_size}) or ({seq_size}, {batch_size})"
        )


    @staticmethod
    def _canonicalize_single_channel_map(
        tensor: torch.Tensor,
        batch_size: int,
        seq_size: int,
        name: str,
    ) -> torch.Tensor:
        tensor = DA3SharpModel._ensure_batch_seq_layout(tensor, batch_size, seq_size, name)
        if tensor.dim() == 4:
            return tensor.unsqueeze(2)
        if tensor.dim() == 5 and tensor.shape[2] >= 1:
            return tensor[:, :, :1]
        raise ValueError(f"Expected {name} as [B,S,H,W] or [B,S,1,H,W], got {tuple(tensor.shape)}")


    def _compute_depth_quality(
        self,
        depth: torch.Tensor,
        conf: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        depth = depth.float()
        conf = conf.float()
        valid_mask = torch.isfinite(depth) & (depth > self.min_depth_value)
        valid_ratio = valid_mask.float().mean()

        conf_mask = torch.isfinite(conf) & valid_mask
        if conf_mask.any():
            conf_mean = conf[conf_mask].clamp(0.0, 1.0).mean()
        else:
            conf_mean = torch.zeros((), device=depth.device, dtype=depth.dtype)

        if valid_mask.any():
            depth_min = depth[valid_mask].amin()
        else:
            depth_min = torch.zeros((), device=depth.device, dtype=depth.dtype)

        return {
            "da3_depth_valid_ratio": valid_ratio,
            "da3_depth_conf_mean": conf_mean,
            "da3_depth_min": depth_min,
        }


    @staticmethod
    def _flatten_gaussians_batch(gaussians: Gaussians3D) -> Gaussians3D:
        if gaussians.mean_vectors.dim() < 3 or gaussians.mean_vectors.shape[0] == 1:
            return gaussians
        return Gaussians3D(
            mean_vectors=gaussians.mean_vectors.flatten(0, 1).unsqueeze(0),
            singular_values=gaussians.singular_values.flatten(0, 1).unsqueeze(0),
            quaternions=gaussians.quaternions.flatten(0, 1).unsqueeze(0),
            colors=gaussians.colors.flatten(0, 1).unsqueeze(0),
            opacities=gaussians.opacities.flatten(0, 1).unsqueeze(0),
        )


    @staticmethod
    def _collapse_sharp_gaussians(
        sharp_gaussians_ndc: Gaussians3D,
        sharp_intrinsics: torch.Tensor,
        batch_size: int,
        seq_size: int,
        sharp_gs_hw: tuple[int, int],
        image_shape: tuple[int, int],
    ) -> Gaussians3D:
        flat_views = batch_size * seq_size
        h, w = sharp_gs_hw
        per_layer_count = h * w
        total_count = sharp_gaussians_ndc.mean_vectors.shape[1]
        if total_count % per_layer_count != 0:
            raise ValueError(
                "SHARP gaussian count is not divisible by the requested spatial shape: "
                f"{total_count} vs {per_layer_count}"
            )
        sharp_eye = torch.eye(
            4,
            dtype=sharp_intrinsics.dtype,
            device=sharp_intrinsics.device,
        ).expand(flat_views, 4, 4)
        with torch.no_grad():
            sharp_cam = unproject_gaussians(
                sharp_gaussians_ndc,
                sharp_eye,
                sharp_intrinsics,
                image_shape,
            )
        return sharp_cam


    # -------------------------------------------------------------------------
    # Single-image pipeline
    # One-image inference either runs SHARP directly, or uses caller-provided
    # depth/intrinsics to build the SHARP gaussian base before flattening output.

    def _build_sharp_base_gaussians(
        self,
        images: torch.Tensor,
        depth: torch.Tensor,
        intrinsics: torch.Tensor,
        cache_sharp_inputs: bool = False,
    ) -> Gaussians3D:
        depth_for_sharp = depth if depth.dim() == 5 else depth.unsqueeze(2)
        images_for_sharp_flat = images.reshape(
            1,
            3,
            images.shape[-2],
            images.shape[-1],
        )
        depth_for_sharp_flat = depth_for_sharp.reshape(
            1,
            depth_for_sharp.shape[2],
            depth_for_sharp.shape[-2],
            depth_for_sharp.shape[-1],
        )
        intr_for_sharp_src = intrinsics.reshape(1, 4, 4)
        image_resized_pt, depth_resized_pt, intr_for_sharp = self._prepare_sharp_inputs(
            images_for_sharp_flat,
            depth_for_sharp_flat,
            intrinsics=intr_for_sharp_src,
        )
        if cache_sharp_inputs:
            self._cache_single_sharp_inputs(
                image_resized_pt=image_resized_pt,
                depth_resized_pt=depth_resized_pt,
                intr_for_sharp=intr_for_sharp,
            )

        with self._cuda_autocast_disabled(image_resized_pt.is_cuda):
            sharp_gaussians_ndc = self.sharp.forward_with_depth(
                image_resized_pt.float(), depth=depth_resized_pt.float(),
            )

        sharp_output_res = int(self.sharp.output_resolution)
        sharp_gs_hw = (sharp_output_res, sharp_output_res)
        sharp_base_gaussians_cam = self._collapse_sharp_gaussians(
            sharp_gaussians_ndc=sharp_gaussians_ndc,
            sharp_intrinsics=intr_for_sharp,
            batch_size=1,
            seq_size=1,
            sharp_gs_hw=sharp_gs_hw,
            image_shape=(image_resized_pt.shape[-1], image_resized_pt.shape[-2]),
        )
        return sharp_base_gaussians_cam


    def _inference_single_view_from_prepared(
        self,
        images_tensor: torch.Tensor,
        da3_depth: torch.Tensor,
        da3_intr: torch.Tensor,
    ) -> Gaussians3D:
        sharp_base_gaussians_cam = self._build_sharp_base_gaussians(
            images=images_tensor,
            depth=da3_depth,
            intrinsics=da3_intr,
            cache_sharp_inputs=False,
        )
        flat = self._flatten_gaussians_batch(sharp_base_gaussians_cam)
        self._last_sharp_base_opacities_flat = flat.opacities.detach()
        return flat


    def _inference_single_view_sharp_only(
        self,
        images_tensor: torch.Tensor,
        image_hw: tuple[int, int],
    ) -> Gaussians3D:
        height, width = image_hw
        image_pt = images_tensor[:, 0]
        sharp_input_res = int(self.sharp.internal_resolution())
        sharp_hw = (sharp_input_res, sharp_input_res)
        image_resized_pt = F.interpolate(
            image_pt,
            size=sharp_hw,
            mode="bilinear",
            align_corners=True,
        )

        f_px = _estimate_default_focal_px(width, height)
        intrinsics = torch.tensor(
            [
                [f_px, 0.0, width / 2.0, 0.0],
                [0.0, f_px, height / 2.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            device=image_pt.device,
            dtype=image_pt.dtype,
        ).unsqueeze(0)
        disparity_factor = torch.tensor(
            [f_px / float(width)],
            device=image_pt.device,
            dtype=image_pt.dtype,
        )

        intrinsics_resized = intrinsics.clone()
        intrinsics_resized[:, 0] *= sharp_input_res / float(width)
        intrinsics_resized[:, 1] *= sharp_input_res / float(height)

        cache_sharp_inputs = True
        with self._cuda_autocast_disabled(image_resized_pt.is_cuda):
            monodepth_output = self.sharp.monodepth_model(image_resized_pt.float())
            monodepth_disparity = monodepth_output.disparity
            monodepth = (
                disparity_factor.float()[:, None, None, None]
                / monodepth_disparity.clamp(min=1e-4, max=1e4)
            )
            monodepth, _ = self.sharp.depth_alignment(
                monodepth,
                None,
                monodepth_output.decoder_features,
            )
            if cache_sharp_inputs:
                self._cache_single_sharp_inputs(
                    image_resized_pt=image_resized_pt,
                    depth_resized_pt=monodepth,
                    intr_for_sharp=intrinsics_resized,
                )

            init_output = self.sharp.init_model(image_resized_pt.float(), monodepth)
            image_features = self.sharp.feature_model(
                init_output.feature_input,
                encodings=monodepth_output.output_features,
            )
            delta_values = self.sharp.prediction_head(image_features)
            sharp_gaussians_ndc = self.sharp.gaussian_composer(
                delta=delta_values,
                base_values=init_output.gaussian_base_values,
                global_scale=init_output.global_scale,
            )

        extrinsics = torch.eye(
            4,
            dtype=intrinsics_resized.dtype,
            device=intrinsics_resized.device,
        ).unsqueeze(0)
        sharp_gaussians = unproject_gaussians(
            sharp_gaussians_ndc,
            extrinsics,
            intrinsics_resized,
            (sharp_input_res, sharp_input_res),
        )
        flat = self._flatten_gaussians_batch(sharp_gaussians)
        self._last_sharp_base_opacities_flat = flat.opacities.detach()
        return flat


    def _inference_single_view(
        self,
        images: list[np.ndarray | torch.Tensor],
        depth: list[np.ndarray | torch.Tensor] | None = None,
        intrinsics: list[np.ndarray | torch.Tensor] | None = None,
        extrinsics: list[np.ndarray | torch.Tensor] | None = None,
    ) -> Gaussians3D:
        images_tensor, image_hw, seq_size = self._prepare_images_for_inference(images)
        if seq_size != 1:
            raise ValueError(f"_inference_single_view expects exactly 1 image, got {seq_size}.")
        self._last_inference_timing = {
            "post_optimize_projection": 0.0,
            "incremental_merge": 0.0,
        }

        if depth is None and intrinsics is None and extrinsics is None:
            return self._inference_single_view_sharp_only(
                images_tensor=images_tensor,
                image_hw=image_hw,
            )
        else:
            if depth is None or intrinsics is None:
                raise ValueError(
                    "depth and intrinsics must be provided together, or all geometry inputs omitted to run SHARP."
                )
            da3_depth, da3_intr, _ = self._prepare_manual_geometry_for_inference(
                depth=depth,
                intrinsics=intrinsics,
                extrinsics=extrinsics,
                seq_size=seq_size,
                device=images_tensor.device,
                require_extrinsics=False,
            )
        return self._inference_single_view_from_prepared(
            images_tensor=images_tensor,
            da3_depth=da3_depth,
            da3_intr=da3_intr,
        )


    # -------------------------------------------------------------------------
    # Multi-image pipeline
    # Multi-view inference obtains DA3 depth/camera context, renders SHARP
    # conditioning maps, then fuses DA3 gs_head predictions with SHARP bases.

    def _resolve_da3_core(self) -> Any:
        if hasattr(self.da3, "forward_depth") and hasattr(self.da3, "forward_gaussian"):
            return self.da3
        if hasattr(self.da3, "da3"):
            da3_core = self.da3.da3
            if hasattr(da3_core, "forward_depth") and hasattr(da3_core, "forward_gaussian"):
                return da3_core
        raise RuntimeError("Current DA3 model does not support forward_depth/forward_gaussian.")


    def _forward_da3_depth_with_context(
        self,
        da3_images: torch.Tensor,
    ) -> tuple[Any, Dict[str, torch.Tensor], Any]:
        da3_core = self._resolve_da3_core()
        da3_output, da3_forward_ctx = da3_core.forward_depth(
            da3_images,
            export_feat_layers=[],
            use_ray_pose=False,
            ref_view_strategy=self.ref_view_strategy,
            return_forward_context=True,
        )
        if hasattr(self.da3, "da3_metric"):
            metric_output = self.da3.da3_metric(da3_images)
            da3_output = self.da3._apply_metric_scaling(da3_output, metric_output)
            da3_output = self.da3._apply_depth_alignment(da3_output, metric_output)
            da3_output = self.da3._handle_sky_regions(da3_output, metric_output)
        return da3_output, da3_forward_ctx, da3_core


    def _run_da3_depth_branch(
        self,
        images: torch.Tensor,
    ) -> Dict[str, Any]:
        if images.dim() != 5:
            raise ValueError(f"Expected images shape (B,S,3,H,W), got {tuple(images.shape)}")

        bsz, seq = images.shape[:2]
        da3_images = self._prepare_da3_inputs(images)
        with self._cuda_autocast_disabled(images.is_cuda):
            da3_images_fp32 = da3_images.float()
            da3_full_out, da3_forward_ctx, da3_core = self._forward_da3_depth_with_context(
                da3_images_fp32
            )

        da3_depth = self._ensure_batch_seq_layout(da3_full_out.depth, bsz, seq, "da3_depth")
        da3_conf = self._ensure_batch_seq_layout(da3_full_out.depth_conf, bsz, seq, "da3_conf")
        da3_intr = self._ensure_batch_seq_layout(
            self._to_homo_intr(da3_full_out.intrinsics), bsz, seq, "da3_intr"
        )
        da3_extr = self._ensure_batch_seq_layout(
            self._to_homo_extr(da3_full_out.extrinsics), bsz, seq, "da3_extr"
        )
        da3_depth_map = self._canonicalize_single_channel_map(da3_depth, bsz, seq, "da3_depth")
        da3_conf_map = self._canonicalize_single_channel_map(da3_conf, bsz, seq, "da3_conf")

        return {
            "batch_size": bsz,
            "seq_size": seq,
            "images": images,
            "da3_images": da3_images,
            "depth": da3_depth,
            "conf": da3_conf,
            "depth_map": da3_depth_map,
            "conf_map": da3_conf_map,
            "intrinsics": da3_intr,
            "extrinsics": da3_extr,
            "forward_ctx": da3_forward_ctx,
            "da3_core": da3_core,
            "depth_quality": self._compute_depth_quality(da3_depth_map, da3_conf_map),
        }


    def _build_sharp_base_gaussians_from_da3(
        self,
        images: torch.Tensor,
        da3_depth: torch.Tensor,
        da3_intrinsics: torch.Tensor,
        da3_extrinsics: torch.Tensor,
        batch_size: int,
        seq_size: int,
        cache_sharp_inputs: bool = False,
    ) -> Dict[str, Any]:
        depth_for_sharp = da3_depth if da3_depth.dim() == 5 else da3_depth.unsqueeze(2)
        images_for_sharp_flat = images.reshape(
            batch_size * seq_size,
            3,
            images.shape[-2],
            images.shape[-1],
        )
        depth_for_sharp_flat = depth_for_sharp.reshape(
            batch_size * seq_size,
            depth_for_sharp.shape[2],
            depth_for_sharp.shape[-2],
            depth_for_sharp.shape[-1],
        )
        intr_for_sharp_src = da3_intrinsics.reshape(batch_size * seq_size, 4, 4)
        extr_for_sharp = da3_extrinsics.reshape(batch_size * seq_size, 4, 4)

        image_resized_pt, depth_resized_pt, intr_for_sharp = self._prepare_sharp_inputs(
            images_for_sharp_flat,
            depth_for_sharp_flat,
            intrinsics=intr_for_sharp_src,
        )

        if cache_sharp_inputs:
            from PIL import Image
            # debug cache: persist SHARP inputs for reuse across runs.
            cache_dir = Path.cwd() / "output/multi_sharp_inference_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(batch_size * seq_size):
                image_resized_pt_idx = image_resized_pt[idx]
                depth_resized_pt_idx = depth_resized_pt[idx]
                intr_for_sharp_idx = intr_for_sharp[idx]
                extr_for_sharp_idx = extr_for_sharp[idx]
                image_cache_path = cache_dir / f"sharp_inference_image_{idx}.png"
                depth_cache_path = cache_dir / f"sharp_inference_depth_{idx}.npy"
                intr_cache_path = cache_dir / f"sharp_inference_intr_{idx}.npy"
                extr_cache_path = cache_dir / f"sharp_inference_extr_{idx}.npy"
            
                image_np = (image_resized_pt_idx.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy())
                image_u8 = (image_np * 255.0).round().astype(np.uint8)
                Image.fromarray(image_u8).save(image_cache_path, format="JPEG", quality=95)
                np.save(depth_cache_path, depth_resized_pt_idx.detach().cpu().numpy())
                np.save(intr_cache_path, intr_for_sharp_idx.detach().cpu().numpy())
                np.save(extr_cache_path, extr_for_sharp_idx.detach().cpu().numpy())

        with self._cuda_autocast_disabled(image_resized_pt.is_cuda):
            sharp_gaussians_ndc = self.sharp.forward_with_depth(
                image_resized_pt.float(), depth=depth_resized_pt.float(),
            )

        sharp_output_res = int(self.sharp.output_resolution)
        sharp_gs_hw = (sharp_output_res, sharp_output_res)
        sharp_base_gaussians_cam = self._collapse_sharp_gaussians(
            sharp_gaussians_ndc=sharp_gaussians_ndc,
            sharp_intrinsics=intr_for_sharp,
            batch_size=batch_size,
            seq_size=seq_size,
            sharp_gs_hw=sharp_gs_hw,
            image_shape=(image_resized_pt.shape[-1], image_resized_pt.shape[-2]),
        )
        return {
            "sharp_base_gaussians_cam": sharp_base_gaussians_cam,
            "intr_for_sharp": intr_for_sharp,
            "extr_for_sharp": extr_for_sharp,
            "sharp_gs_hw": sharp_gs_hw,
            "sharp_image_shape": (image_resized_pt.shape[-1], image_resized_pt.shape[-2]),
        }


    def _render_cross_view_merged_outputs(
        self,
        sharp_base_gaussians_cam: Gaussians3D,
        extrinsics: torch.Tensor,
        intrinsics: torch.Tensor,
        image_shape: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq = extrinsics.shape[:2]
        flat_views = bsz * seq
        image_height, image_width = image_shape

        c2w = affine_inverse(extrinsics.reshape(flat_views, 4, 4))
        sharp_base_gaussians_world = apply_rigid_transform(sharp_base_gaussians_cam, c2w)

        render_colors = []
        render_depths = []
        render_dtype = torch.float32
        with torch.no_grad():
            for batch_idx in range(bsz):
                start = batch_idx * seq
                end = start + seq
                merged_scene = merge_gaussians(
                    [
                        Gaussians3D(
                            mean_vectors=sharp_base_gaussians_world.mean_vectors[idx : idx + 1],
                            singular_values=sharp_base_gaussians_world.singular_values[idx : idx + 1],
                            quaternions=sharp_base_gaussians_world.quaternions[idx : idx + 1],
                            colors=sharp_base_gaussians_world.colors[idx : idx + 1],
                            opacities=sharp_base_gaussians_world.opacities[idx : idx + 1],
                        )
                        for idx in range(start, end)
                    ]
                )
                rendering = self.conditioning_renderer(
                    gaussians=Gaussians3D(
                        mean_vectors=merged_scene.mean_vectors.to(render_dtype),
                        singular_values=merged_scene.singular_values.to(render_dtype),
                        quaternions=merged_scene.quaternions.to(render_dtype),
                        colors=merged_scene.colors.to(render_dtype),
                        opacities=merged_scene.opacities.to(render_dtype),
                    ),
                    extrinsics=extrinsics[batch_idx].to(render_dtype),
                    intrinsics=intrinsics[batch_idx].to(render_dtype),
                    image_width=image_width,
                    image_height=image_height,
                )
                color = rendering.color.to(extrinsics.dtype)
                depth = rendering.depth.to(extrinsics.dtype)
                alpha = rendering.alpha.to(extrinsics.dtype)
                color = torch.where(alpha > 1e-4, color, torch.zeros_like(color))
                depth = torch.where(alpha > 1e-4, depth, torch.zeros_like(depth))
                render_colors.append(color)
                render_depths.append(depth)

        return torch.stack(render_colors, dim=0).detach(), torch.stack(render_depths, dim=0).detach()


    def _save_debug_final_gs_input_view_renders(
        self,
        gaussians_world: Gaussians3D,
        extrinsics: torch.Tensor,
        intrinsics: torch.Tensor,
        image_shape: tuple[int, int],
    ) -> None:
        from PIL import Image

        image_width, image_height = image_shape
        output_dir = Path.cwd() / "output/multi_final_gs_render_debug"
        output_dir.mkdir(parents=True, exist_ok=True)

        render_dtype = torch.float32
        with torch.no_grad(), self._cuda_autocast_disabled(gaussians_world.mean_vectors.is_cuda):
            rendering = self.conditioning_renderer(
                gaussians=Gaussians3D(
                    mean_vectors=gaussians_world.mean_vectors.to(render_dtype),
                    singular_values=gaussians_world.singular_values.to(render_dtype),
                    quaternions=gaussians_world.quaternions.to(render_dtype),
                    colors=gaussians_world.colors.to(render_dtype),
                    opacities=gaussians_world.opacities.to(render_dtype),
                ),
                extrinsics=extrinsics.to(render_dtype),
                intrinsics=intrinsics.to(render_dtype),
                image_width=image_width,
                image_height=image_height,
            )

        colors = rendering.color.detach().cpu().clamp(0.0, 1.0)
        alphas = rendering.alpha.detach().cpu().clamp(0.0, 1.0)
        depths = rendering.depth.detach().cpu()
        for view_idx, color in enumerate(colors):
            image_np = (color.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
            alpha_np = (alphas[view_idx, 0].numpy() * 255.0).round().astype(np.uint8)
            Image.fromarray(image_np).save(output_dir / f"view_{view_idx:03d}.png")
            Image.fromarray(alpha_np).save(output_dir / f"view_{view_idx:03d}_alpha.png")
            np.save(output_dir / f"view_{view_idx:03d}_depth.npy", depths[view_idx].numpy())


    @staticmethod
    def _build_gs_conditioning_maps(
        merged_render_color: torch.Tensor,
        merged_render_depth: torch.Tensor,
        da3_depth_map: torch.Tensor,
        gt_images: torch.Tensor,
    ) -> torch.Tensor:
        rgb_abs_diff = (merged_render_color - gt_images).abs()
        depth_diff = merged_render_depth - da3_depth_map
        aux_maps = torch.cat(
            [
                merged_render_color,
                rgb_abs_diff,
                merged_render_depth,
                da3_depth_map,
                depth_diff,
            ],
            dim=2,
        )
        return aux_maps.detach()


    def _build_gs_head_aux_maps(
        self,
        sharp_base_gaussians_cam: Gaussians3D,
        da3_extrinsics: torch.Tensor,
        da3_intrinsics: torch.Tensor,
        da3_depth_map: torch.Tensor,
        gt_images: torch.Tensor,
    ) -> torch.Tensor | None:
        if not self.use_gs_conditioning_maps:
            return None
        render_hw = (int(da3_depth_map.shape[-2]), int(da3_depth_map.shape[-1]))
        merged_render_color, merged_render_depth = self._render_cross_view_merged_outputs(
            sharp_base_gaussians_cam=sharp_base_gaussians_cam,
            extrinsics=da3_extrinsics,
            intrinsics=da3_intrinsics,
            image_shape=render_hw,
        )
        gt_images_render = gt_images
        if gt_images_render.shape[-2:] != render_hw:
            bsz, seq = gt_images_render.shape[:2]
            gt_images_render = F.interpolate(
                gt_images_render.reshape(
                    bsz * seq,
                    gt_images_render.shape[2],
                    gt_images_render.shape[-2],
                    gt_images_render.shape[-1],
                ),
                size=render_hw,
                mode="bilinear",
                align_corners=False,
            ).reshape(bsz, seq, gt_images_render.shape[2], *render_hw)
        return self._build_gs_conditioning_maps(
            merged_render_color=merged_render_color,
            merged_render_depth=merged_render_depth,
            da3_depth_map=da3_depth_map,
            gt_images=gt_images_render,
        )


    def _forward_da3_gs_head(
        self,
        da3_core: nn.Module,
        forward_ctx: Dict[str, torch.Tensor],
        aux_maps: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        feats = forward_ctx["feats"]
        h = int(forward_ctx["H"])
        w = int(forward_ctx["W"])
        images = forward_ctx["x"]
        gs_head = getattr(da3_core, "gs_head", None)
        if gs_head is None:
            raise RuntimeError("Current DA3 model does not have a gs_head.")
        extra_kwargs = {}
        if self.gs_head_chunk_size is not None:
            extra_kwargs["chunk_size"] = self.gs_head_chunk_size
        return gs_head(
            feats=feats,
            H=h,
            W=w,
            patch_start_idx=0,
            images=images,
            aux_maps=aux_maps,
            **extra_kwargs,
        )


    @staticmethod
    def _postprocess_da3_gs_head_outputs(
        da3_gs_head_out: Dict[str, torch.Tensor],
        batch_size: int,
        seq_size: int,
        sharp_gs_hw: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        da3_gs_map = da3_gs_head_out.get("raw_gs", None)
        da3_gs_conf = da3_gs_head_out.get("raw_gs_conf", None)

        if da3_gs_map is None:
            raise RuntimeError(
                "DA3 gs_head.forward did not return `raw_gs`. Please ensure "
                "the DA3 gs head is configured correctly."
            )
        da3_gs_map = DA3SharpModel._ensure_batch_seq_layout(da3_gs_map, batch_size, seq_size, "da3_gs_map")
        da3_gs_map = da3_gs_map.permute(0, 1, 4, 2, 3).reshape(
            batch_size * seq_size,
            da3_gs_map.shape[-1],
            *da3_gs_map.shape[2:4],
        )
        da3_gs_map = custom_interpolate(
            da3_gs_map,
            size=sharp_gs_hw,
            mode="bilinear",
            align_corners=False,
        )
        da3_gs_map = da3_gs_map.reshape(
            batch_size,
            seq_size,
            da3_gs_map.shape[1],
            sharp_gs_hw[0],
            sharp_gs_hw[1],
        ).permute(0, 1, 3, 4, 2).contiguous()

        if da3_gs_conf is None:
            raise RuntimeError(
                "DA3 gs_head.forward did not return `raw_gs_conf`. Please ensure "
                "the DA3 gs head is configured correctly."
            )
        da3_gs_conf = DA3SharpModel._ensure_batch_seq_layout(
            da3_gs_conf, batch_size, seq_size, "da3_gs_conf"
        )
        if da3_gs_conf.dim() == 5:
            da3_gs_conf = da3_gs_conf.permute(0, 1, 4, 2, 3).reshape(
                batch_size * seq_size,
                da3_gs_conf.shape[-1],
                *da3_gs_conf.shape[2:4],
            )
        else:
            da3_gs_conf = da3_gs_conf.reshape(batch_size * seq_size, 1, *da3_gs_conf.shape[2:4])
        da3_gs_conf = custom_interpolate(
            da3_gs_conf,
            size=sharp_gs_hw,
            mode="bilinear",
            align_corners=False,
        )
        da3_gs_conf = da3_gs_conf.reshape(
            batch_size,
            seq_size,
            da3_gs_conf.shape[1],
            sharp_gs_hw[0],
            sharp_gs_hw[1],
        )
        if da3_gs_conf.shape[2] == 1:
            da3_gs_conf = da3_gs_conf[:, :, 0]
        else:
            da3_gs_conf = da3_gs_conf.permute(0, 1, 3, 4, 2).contiguous()
        return da3_gs_map, da3_gs_conf


    def _inference_multi_view_from_prepared(
        self,
        images_tensor: torch.Tensor,
        da3_depth: torch.Tensor,
        da3_intr: torch.Tensor,
        da3_extr: torch.Tensor,
        seq_size: int,
        da3_prediction: Dict[str, Any] | None = None,
    ) -> Gaussians3D:
        sharp_prepared = self._build_sharp_base_gaussians_from_da3(
            images=images_tensor,
            da3_depth=da3_depth,
            da3_intrinsics=da3_intr,
            da3_extrinsics=da3_extr,
            batch_size=1,
            seq_size=seq_size,
            cache_sharp_inputs=True,
        )
        sharp_base_gaussians_cam = sharp_prepared["sharp_base_gaussians_cam"]
        sharp_base_flat = self._flatten_gaussians_batch(sharp_base_gaussians_cam)
        self._last_sharp_base_opacities_flat = sharp_base_flat.opacities.detach()
        intr_for_sharp = sharp_prepared["intr_for_sharp"]
        extr_for_sharp = sharp_prepared["extr_for_sharp"]
        sharp_gs_hw = sharp_prepared["sharp_gs_hw"]
        sharp_image_shape = sharp_prepared["sharp_image_shape"]

        if da3_prediction is None:
            LOGGER.warning(
                "FFN fusion requires DA3 forward context; fallback to SHARP-only merge for manual geometry."
            )
            cam2world = affine_inverse(extr_for_sharp)
            sharp_gaussians = apply_rigid_transform(sharp_base_gaussians_cam, cam2world)
            gaussians_out = self._flatten_gaussians_batch(sharp_gaussians)
            # self._save_debug_final_gs_input_view_renders(
            #     gaussians_world=gaussians_out,
            #     extrinsics=extr_for_sharp,
            #     intrinsics=intr_for_sharp,
            #     image_shape=sharp_image_shape,
            # )
            return gaussians_out

        da3_core = da3_prediction.get("da3_core", None)
        da3_forward_ctx = da3_prediction.get("forward_ctx", None)
        da3_depth_map = da3_prediction.get("depth_map", None)
        da3_conf_map = da3_prediction.get("conf_map", None)
        if da3_core is None or da3_forward_ctx is None or da3_depth_map is None or da3_conf_map is None:
            raise RuntimeError(
                "FFN fusion requires DA3 outputs: da3_core, forward_ctx, depth_map, conf_map."
            )

        gs_conditioning_maps = self._build_gs_head_aux_maps(
            sharp_base_gaussians_cam=sharp_base_gaussians_cam,
            da3_extrinsics=da3_extr,
            da3_intrinsics=da3_intr,
            da3_depth_map=da3_depth_map,
            gt_images=images_tensor,
        )
        da3_gs_head_out = self._forward_da3_gs_head(
            da3_core,
            da3_forward_ctx,
            aux_maps=gs_conditioning_maps,
        )
        da3_gs_map_for_sharp, da3_gs_conf_for_sharp = self._postprocess_da3_gs_head_outputs(
            da3_gs_head_out=da3_gs_head_out,
            batch_size=1,
            seq_size=seq_size,
            sharp_gs_hw=sharp_gs_hw,
        )
        gs_adapter = getattr(da3_core, "gs_adapter", None)
        if gs_adapter is None:
            raise RuntimeError("Current DA3 model does not have a gs_adapter.")
        sharp_gaussians, _ = gs_adapter.fuse_with_sharp_base(
            sharp_base_gaussians_cam=sharp_base_gaussians_cam,
            sharp_intrinsics=intr_for_sharp,
            extrinsics=extr_for_sharp,
            raw_gaussians=da3_gs_map_for_sharp,
            raw_confs=da3_gs_conf_for_sharp,
            sharp_image_shape=sharp_image_shape,
            xyz_blend=1.0,
            alpha_blend=1.0,
        )
        # flatten gaussians to single-scene layout
        gaussians_out = self._flatten_gaussians_batch(sharp_gaussians)
        # self._save_debug_final_gs_input_view_renders(
        #     gaussians_world=gaussians_out,
        #     extrinsics=extr_for_sharp,
        #     intrinsics=intr_for_sharp,
        #     image_shape=sharp_image_shape,
        # )
        return gaussians_out


    def _inference_multi_view(
        self,
        images: list[np.ndarray | torch.Tensor],
        depth: list[np.ndarray | torch.Tensor] | None = None,
        intrinsics: list[np.ndarray | torch.Tensor] | None = None,
        extrinsics: list[np.ndarray | torch.Tensor] | None = None,
    ) -> Gaussians3D:
        images_tensor, image_hw, seq_size = self._prepare_images_for_inference(images)
        if seq_size < 2:
            raise ValueError(f"_inference_multi_view expects at least 2 images, got {seq_size}.")
        self._last_inference_timing = {
            "post_optimize_projection": 0.0,
            "incremental_merge": 0.0,
        }

        da3_prediction: Dict[str, Any] | None = None
        if depth is None and intrinsics is None and extrinsics is None:
            da3_prediction = self._run_da3_depth_branch(images_tensor)
            da3_depth = da3_prediction["depth"]
            da3_intr = da3_prediction["intrinsics"]
            da3_extr = da3_prediction["extrinsics"]
        else:
            if depth is None or intrinsics is None:
                raise ValueError(
                    "depth and intrinsics must be provided together, or all geometry inputs omitted to run DA3."
                )
            da3_depth, da3_intr, da3_extr = self._prepare_manual_geometry_for_inference(
                depth=depth,
                intrinsics=intrinsics,
                extrinsics=extrinsics,
                seq_size=seq_size,
                device=images_tensor.device,
                require_extrinsics=True,
            )
            if da3_extr is None:
                raise RuntimeError("extrinsics is required for multi-view inference.")

        return self._inference_multi_view_from_prepared(
            images_tensor=images_tensor,
            da3_depth=da3_depth,
            da3_intr=da3_intr,
            da3_extr=da3_extr,
            seq_size=seq_size,
            da3_prediction=da3_prediction,
        )



    @staticmethod
    def _validate_geometry_result_tensor(
        value: torch.Tensor,
        *,
        name: str,
        shape_tail: tuple[int, ...],
        require_homogeneous: bool = False,
    ) -> torch.Tensor:
        if tuple(value.shape[-len(shape_tail):]) != shape_tail:
            raise ValueError(f"{name} must end with shape {shape_tail}, got {tuple(value.shape)}")
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"{name} must contain only finite values")
        if require_homogeneous:
            row = value[..., 3, :]
            target = torch.zeros_like(row)
            target[..., 3] = 1.0
            if not torch.allclose(row, target, atol=1e-4, rtol=1e-4):
                raise ValueError(f"{name} must have canonical homogeneous bottom row")
        return value

    def _da3_rgb_targets(self, da3_images: torch.Tensor) -> torch.Tensor:
        if da3_images.dim() != 5 or da3_images.shape[2] != 3:
            raise ValueError(f"DA3 images must be [B,V,3,H,W], got {tuple(da3_images.shape)}")
        if self.da3_process_res is None and not self.da3_normalize:
            return da3_images.clamp(0.0, 1.0)
        mean = da3_images.new_tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
        std = da3_images.new_tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
        return ((da3_images * std) + mean).clamp(0.0, 1.0)

    @torch.no_grad()
    def inference_with_geometry(
        self,
        images: list[np.ndarray | torch.Tensor],
        depth: list[np.ndarray | torch.Tensor] | None = None,
        extrinsics: list[np.ndarray | torch.Tensor] | None = None,
        intrinsics: list[np.ndarray | torch.Tensor] | None = None,
    ) -> InferenceGeometryResult:
        if not isinstance(images, (list, tuple)) or len(images) < 2:
            raise ValueError("inference_with_geometry requires at least two images")
        provided = (depth is not None, intrinsics is not None, extrinsics is not None)
        if any(provided) and not all(provided):
            raise ValueError("depth, intrinsics, and extrinsics must be provided together")
        images_tensor, image_hw, seq_size = self._prepare_images_for_inference(images)
        if all(provided):
            da3_depth, da3_intr, da3_extr = self._prepare_manual_geometry_for_inference(
                depth=depth,
                intrinsics=intrinsics,
                extrinsics=extrinsics,
                seq_size=seq_size,
                device=images_tensor.device,
                require_extrinsics=True,
            )
            da3_prediction = None
            da3_images = self._prepare_da3_inputs(images_tensor)
        else:
            da3_prediction = self._run_da3_depth_branch(images_tensor)
            da3_depth = da3_prediction["depth"]
            da3_intr = da3_prediction["intrinsics"]
            da3_extr = da3_prediction["extrinsics"]
            da3_images = da3_prediction["da3_images"]
        if da3_extr is None:
            raise ValueError("inference_with_geometry requires explicit camera extrinsics")
        if da3_depth.dim() == 4 and da3_depth.shape[:2] == (1, seq_size):
            da3_depth = da3_depth.unsqueeze(2)
        if da3_depth.dim() != 5 or da3_depth.shape[:2] != (1, seq_size) or da3_depth.shape[2] != 1:
            raise ValueError(
                f"depth must have canonical shape [1,{seq_size},1,H,W], got {tuple(da3_depth.shape)}"
            )
        self._validate_geometry_result_tensor(
            da3_depth,
            name="depth",
            shape_tail=(1, int(da3_depth.shape[-2]), int(da3_depth.shape[-1])),
        )
        self._validate_geometry_result_tensor(da3_intr, name="intrinsics", shape_tail=(4, 4), require_homogeneous=True)
        self._validate_geometry_result_tensor(da3_extr, name="extrinsics", shape_tail=(4, 4), require_homogeneous=True)
        gaussians = self._inference_multi_view_from_prepared(
            images_tensor=images_tensor,
            da3_depth=da3_depth,
            da3_intr=da3_intr,
            da3_extr=da3_extr,
            seq_size=seq_size,
            da3_prediction=da3_prediction,
        )
        return InferenceGeometryResult(
            gaussians=gaussians,
            images=images_tensor,
            da3_rgb_images=self._da3_rgb_targets(da3_images),
            depth=da3_depth,
            intrinsics=da3_intr,
            extrinsics=da3_extr,
            image_hw=image_hw,
        )

    # -------------------------------------------------------------------------
    # Public inference entrypoint
    # Dispatches to the single- or multi-image pipeline based on image count.

    def inference(
        self,
        images: list[np.ndarray | torch.Tensor],
        depth: list[np.ndarray | torch.Tensor] | None = None,
        extrinsics: list[np.ndarray | torch.Tensor] | None = None,
        intrinsics: list[np.ndarray | torch.Tensor] | None = None,
    ) -> Gaussians3D:
        self._last_sharp_base_opacities_flat = None
        if not isinstance(images, (list, tuple)) or len(images) == 0:
            raise ValueError("images must be a non-empty list/tuple of image tensors/arrays.")
        if len(images) == 1:
            return self._inference_single_view(
                images=images,
                depth=depth,
                intrinsics=intrinsics,
                extrinsics=extrinsics,
            )
        return self._inference_multi_view(
            images=images,
            depth=depth,
            intrinsics=intrinsics,
            extrinsics=extrinsics,
        )
