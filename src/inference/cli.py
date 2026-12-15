from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Sequence, cast

import numpy as np
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig
from PIL import Image

from inference.load import load_model
from sharp.utils.gaussians import Gaussians3D, save_ply


def _inference_config_dir() -> str:
    return str(Path(__file__).resolve().parent / "config")


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DA3+SHARP inference on 1..N images.")
    parser.add_argument(
        "--config",
        type=str,
        default="default_inference",
        help="Config name in inference/config (without .yaml).",
    )
    parser.add_argument(
        "--checkpoint",
        "--resume",
        dest="checkpoint",
        type=str,
        default=None,
        help="Optional finetuned checkpoint path (.pt). If omitted, uses cfg.model base checkpoints.",
    )
    parser.add_argument(
        "--image",
        dest="images",
        action="append",
        default=[],
        help="Input image path. Repeat this flag to provide multiple images.",
    )
    parser.add_argument(
        "--depth",
        dest="depths",
        action="append",
        default=[],
        help="Optional depth path (.npy preferred). Repeat this flag for 1..N views.",
    )
    parser.add_argument(
        "--intrinsics",
        dest="intrinsics",
        action="append",
        default=[],
        help="Optional intrinsics path (.npy, shape 4x4). Repeat this flag for 1..N views.",
    )
    parser.add_argument(
        "--extrinsics",
        dest="extrinsics",
        action="append",
        default=[],
        help="Optional extrinsics path (.npy, shape 4x4). Repeat this flag for 1..N views.",
    )
    parser.add_argument("--image1", type=str, default=None, help="(Deprecated) First input image.")
    parser.add_argument("--image2", type=str, default=None, help="(Deprecated) Second input image.")
    parser.add_argument("--output", type=str, required=True, help="Output PLY path.")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Inference device: cuda or cpu.",
    )
    parser.add_argument(
        "--opacity-threshold",
        type=float,
        default=0.05,
        help="Keep gaussians with final opacity >= threshold.",
    )
    args = parser.parse_args()
    legacy_images = [path for path in [args.image1, args.image2] if path]
    if legacy_images:
        if args.images:
            parser.error("Use either --image (repeatable) or legacy --image1/--image2, not both.")
        args.images = legacy_images
    if not args.images:
        parser.error("At least one --image must be provided.")
    has_depth = len(args.depths) > 0
    has_intrinsics = len(args.intrinsics) > 0
    has_extrinsics = len(args.extrinsics) > 0
    if has_depth or has_intrinsics or has_extrinsics:
        if not (has_depth and has_intrinsics):
            parser.error(
                "--depth and --intrinsics must be provided together, or all geometry inputs omitted."
            )
        if len(args.depths) != len(args.images):
            parser.error(
                f"--depth count ({len(args.depths)}) must equal --image count ({len(args.images)})."
            )
        if len(args.intrinsics) != len(args.images):
            parser.error(
                f"--intrinsics count ({len(args.intrinsics)}) must equal --image count ({len(args.images)})."
            )
        if len(args.images) >= 2:
            if not has_extrinsics:
                parser.error("--extrinsics is required when image count >= 2.")
            if len(args.extrinsics) != len(args.images):
                parser.error(
                    f"--extrinsics count ({len(args.extrinsics)}) must equal --image count ({len(args.images)})."
                )
        elif has_extrinsics and len(args.extrinsics) != len(args.images):
            parser.error(
                f"--extrinsics count ({len(args.extrinsics)}) must equal --image count ({len(args.images)})."
            )
    return args


def _load_config(config_name: str) -> DictConfig:
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=_inference_config_dir()):
        cfg = compose(config_name=config_name)
    if "amp" in cfg:
        cfg.amp.enabled = False
    return cfg


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if device_arg == "cuda":
        logging.warning("CUDA requested but unavailable, falling back to CPU.")
    return torch.device("cpu")


def _cuda_sync_if_needed(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def _load_image_tensor(path: Path) -> torch.Tensor:
    with Image.open(path) as pil:
        image_np = np.asarray(pil.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(image_np).permute(2, 0, 1).contiguous().clamp(0.0, 1.0)


def _load_depth_tensor(path: Path) -> torch.Tensor:
    if path.suffix.lower() == ".npy":
        depth_np = np.asarray(np.load(path), dtype=np.float32)
    else:
        with Image.open(path) as pil:
            depth_np = np.asarray(pil.convert("F"), dtype=np.float32)
    if depth_np.ndim == 4 and depth_np.shape[0] == 1:
        depth_np = depth_np[0]
    if depth_np.ndim == 3 and depth_np.shape[0] == 1:
        depth_np = depth_np[0]
    if depth_np.ndim == 3 and depth_np.shape[-1] == 1:
        depth_np = depth_np[..., 0]
    if depth_np.ndim == 3 and depth_np.shape[-1] == 2:
        depth_np = np.moveaxis(depth_np, -1, 0)
    if not (depth_np.ndim == 2 or (depth_np.ndim == 3 and depth_np.shape[0] in {1, 2})):
        raise ValueError(
            "Depth must resolve to 2D, (C,H,W), or (H,W,C) with C in {1,2}; "
            f"got shape {tuple(depth_np.shape)} from {path}"
        )
    return torch.from_numpy(depth_np).contiguous()


def _load_pose_matrix(path: Path, name: str) -> torch.Tensor:
    if path.suffix.lower() != ".npy":
        raise ValueError(f"{name} must be a .npy file, got {path}")
    mat = np.asarray(np.load(path), dtype=np.float32)
    if mat.ndim == 3 and mat.shape[0] == 1:
        mat = mat[0]
    if mat.shape != (4, 4):
        raise ValueError(f"{name} must have shape (4,4), got {tuple(mat.shape)} from {path}")
    return torch.from_numpy(mat).contiguous()


def _align_depth_and_intrinsics_to_image(
    depth: torch.Tensor,
    intrinsics: torch.Tensor,
    image_hw: tuple[int, int],
    *,
    view_idx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    depth_hw = (int(depth.shape[-2]), int(depth.shape[-1]))
    image_h, image_w = image_hw

    if depth_hw != image_hw:
        depth_h, depth_w = depth_hw
        logging.info(
            "Resizing depth for view %d from %sx%s to image resolution %sx%s.",
            view_idx,
            depth_w,
            depth_h,
            image_w,
            image_h,
        )
        # Bilinear interpolation expects NCHW, including for a single HxW map.
        if depth.ndim == 2:
            depth = depth.unsqueeze(0)
        depth = F.interpolate(
            depth.unsqueeze(0),
            size=image_hw,
            mode="bilinear",
            align_corners=True,
        ).squeeze(0)

    intrinsics_resized = intrinsics.clone()
    cx = float(intrinsics_resized[0, 2].item())
    cy = float(intrinsics_resized[1, 2].item())
    image_cx = image_w / 2.0
    image_cy = image_h / 2.0
    if not (
        np.isclose(cx, image_cx, rtol=0.0, atol=1e-3)
        and np.isclose(cy, image_cy, rtol=0.0, atol=1e-3)
    ):
        intr_w = 2.0 * cx
        intr_h = 2.0 * cy
        if intr_w <= 0.0 or intr_h <= 0.0:
            raise ValueError(
                "Cannot infer intrinsics resolution from principal point "
                f"(cx={cx:.6f}, cy={cy:.6f}) for view {view_idx}."
            )
        scale_x = image_w / intr_w
        scale_y = image_h / intr_h
        logging.info(
            "Scaling intrinsics for view %d from inferred resolution %.3fx%.3f to image resolution %sx%s.",
            view_idx,
            intr_w,
            intr_h,
            image_w,
            image_h,
        )
        intrinsics_resized[0] *= scale_x
        intrinsics_resized[1] *= scale_y

    return depth.contiguous(), intrinsics_resized.contiguous()


def _align_manual_geometry_to_images(
    depth: list[torch.Tensor],
    intrinsics: list[torch.Tensor],
    image_hw: tuple[int, int],
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    aligned_depth = []
    aligned_intrinsics = []
    for idx, (dep, intr) in enumerate(zip(depth, intrinsics)):
        dep_aligned, intr_aligned = _align_depth_and_intrinsics_to_image(
            depth=dep,
            intrinsics=intr,
            image_hw=image_hw,
            view_idx=idx,
        )
        aligned_depth.append(dep_aligned)
        aligned_intrinsics.append(intr_aligned)
    return aligned_depth, aligned_intrinsics


def _build_batch(
    image_paths: Sequence[Path],
    device: torch.device,
) -> tuple[list[torch.Tensor], tuple[int, int]]:
    images = [_load_image_tensor(path) for path in image_paths]
    image_shapes = [tuple(image.shape[-2:]) for image in images]
    if len(set(image_shapes)) != 1:
        raise ValueError(
            "Input images must share the same original resolution for batched inference. "
            f"Got image shapes: {image_shapes}"
        )
    images = [image.to(device=device, non_blocking=True) for image in images]
    return images, (int(images[0].shape[-2]), int(images[0].shape[-1]))


def _flatten_scene_gaussians(gaussians: Gaussians3D) -> Gaussians3D:
    if gaussians.mean_vectors.dim() < 3 or gaussians.mean_vectors.shape[0] == 1:
        return gaussians
    return Gaussians3D(
        mean_vectors=gaussians.mean_vectors.flatten(0, 1).unsqueeze(0),
        singular_values=gaussians.singular_values.flatten(0, 1).unsqueeze(0),
        quaternions=gaussians.quaternions.flatten(0, 1).unsqueeze(0),
        colors=gaussians.colors.flatten(0, 1).unsqueeze(0),
        opacities=gaussians.opacities.flatten(0, 1).unsqueeze(0),
    )


def _filter_gaussians_by_opacity(
    gaussians: Gaussians3D,
    threshold: float,
) -> tuple[Gaussians3D, int, int]:
    """Filter by predicted opacity without modifying retained Gaussian attributes."""
    gaussians = _flatten_scene_gaussians(gaussians)
    mask = gaussians.opacities[0] >= float(threshold)
    total = int(mask.numel())
    kept = int(mask.sum().item())
    if kept == 0:
        raise ValueError(
            f"No gaussians remain after opacity filtering with threshold={threshold:.6f}."
        )
    filtered = Gaussians3D(
        mean_vectors=gaussians.mean_vectors[:, mask, :],
        singular_values=gaussians.singular_values[:, mask, :],
        quaternions=gaussians.quaternions[:, mask, :],
        colors=gaussians.colors[:, mask, :],
        opacities=gaussians.opacities[:, mask],
    )
    return filtered, kept, total


def main() -> None:
    _setup_logging()
    args = _parse_args()

    image_paths = [Path(path) for path in args.images]
    depth_paths = [Path(path) for path in args.depths]
    intrinsics_paths = [Path(path) for path in args.intrinsics]
    extrinsics_paths = [Path(path) for path in args.extrinsics]
    for image_path in image_paths:
        if not image_path.is_file():
            raise FileNotFoundError(f"Input image not found: {image_path}")
    for depth_path in depth_paths:
        if not depth_path.is_file():
            raise FileNotFoundError(f"Input depth not found: {depth_path}")
    for intr_path in intrinsics_paths:
        if not intr_path.is_file():
            raise FileNotFoundError(f"Input intrinsics not found: {intr_path}")
    for extr_path in extrinsics_paths:
        if not extr_path.is_file():
            raise FileNotFoundError(f"Input extrinsics not found: {extr_path}")

    checkpoint_path = Path(args.checkpoint).expanduser() if args.checkpoint else None
    if checkpoint_path is not None and not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    wall_t0 = time.perf_counter()
    device = _resolve_device(args.device)

    # Avoid falling back to uninitialized weights if setup was skipped.
    cfg = _load_config(args.config)
    if checkpoint_path is None and not Path(cfg.model.pretrained_checkpoint).is_file():
        raise FileNotFoundError("Run python prepare.py from the repository root first.")

    images, input_hw = _build_batch(image_paths=image_paths, device=device)
    manual_geometry = len(depth_paths) > 0
    if manual_geometry:
        depth_cpu = [_load_depth_tensor(path) for path in depth_paths]
        intrinsics_cpu = [_load_pose_matrix(path, "intrinsics") for path in intrinsics_paths]
        depth_cpu, intrinsics_cpu = _align_manual_geometry_to_images(
            depth=depth_cpu,
            intrinsics=intrinsics_cpu,
            image_hw=input_hw,
        )
        depth = [tensor.to(device=device, non_blocking=True) for tensor in depth_cpu]
        intrinsics = [tensor.to(device=device, non_blocking=True) for tensor in intrinsics_cpu]
        extrinsics = [
            _load_pose_matrix(path, "extrinsics").to(
                device=device,
                non_blocking=True,
            )
            for path in extrinsics_paths
        ] or None
    else:
        depth = None
        intrinsics = None
        extrinsics = None

    model = load_model(cfg=cfg, checkpoint_path=checkpoint_path, device=device)

    with torch.no_grad():
        inference_fn = getattr(model, "inference", None)
        if inference_fn is None or not callable(inference_fn):
            raise AttributeError("Loaded model does not implement `inference`.")
        _cuda_sync_if_needed(device)
        t0 = time.perf_counter()
        inference_kwargs = {"images": images}
        if manual_geometry:
            inference_kwargs.update(
                depth=depth,
                intrinsics=intrinsics,
                extrinsics=extrinsics,
            )
        gaussians = cast(Gaussians3D, inference_fn(**inference_kwargs))
        _cuda_sync_if_needed(device)
        t_network = time.perf_counter() - t0
    filter_threshold = args.opacity_threshold
    filtered, kept, total = _filter_gaussians_by_opacity(
        gaussians=gaussians,
        threshold=filter_threshold,
    )
    save_ply(filtered, f_px=0.0, image_shape=input_hw, path=output_path)

    logging.info("Saved %d/%d Gaussians to %s (forward %.3fs, total %.3fs)",
                 kept, total, output_path, t_network, time.perf_counter() - wall_t0)


if __name__ == "__main__":
    main()
