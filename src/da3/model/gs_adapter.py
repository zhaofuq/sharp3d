# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Optional
import torch
from einops import rearrange, repeat
from torch import nn

from da3.specs import Gaussians
from da3.utils.geometry import (
    affine_inverse,
    get_world_rays,
    sample_image_grid,
)
from da3.utils.pose_align import batch_align_poses_umeyama
from sharp.utils.gaussians import (
    Gaussians3D as SharpGaussians3D,
    apply_rigid_transform as sharp_apply_rigid_transform,
)
from sharp.utils.linalg import (
    quaternions_from_rotation_matrices,
    rotation_matrices_from_quaternions,
)


class GaussianAdapter(nn.Module):
    RAW_GS_DIM = 13
    OFFSET_XY_SLICE = slice(0, 2)
    DEPTH_RESIDUAL_INDEX = 2
    SCALE_SLICE = slice(3, 6)
    ROTATION_SLICE = slice(6, 10)
    COLOR_SLICE = slice(10, 13)

    def __init__(
        self,
        sh_degree: int = 0,
        pred_color: bool = False,
        pred_offset_depth: bool = False,
        pred_offset_xy: bool = True,
        gaussian_scale_min: float = 1e-5,
        gaussian_scale_max: float = 30.0,
        higher_layer_alpha_gate_power: float = 2.0,
        higher_layer_alpha_gate_scale: float = 0.75,
        max_offset_px: float = 30.0,
        max_depth_residual_ratio: float = 0.2,
        residual_layer_decay: float = 0.7,
        opacity_identity_conf: float = 0.5,
    ):
        super().__init__()
        self.sh_degree = sh_degree
        self.pred_color = pred_color
        self.pred_offset_depth = pred_offset_depth
        self.pred_offset_xy = pred_offset_xy
        self.gaussian_scale_min = gaussian_scale_min
        self.gaussian_scale_max = gaussian_scale_max
        self.higher_layer_alpha_gate_power = higher_layer_alpha_gate_power
        self.higher_layer_alpha_gate_scale = higher_layer_alpha_gate_scale
        self.max_offset_px = float(max_offset_px)
        self.max_depth_residual_ratio = float(max_depth_residual_ratio)
        self.residual_layer_decay = float(residual_layer_decay)
        self.opacity_identity_conf = float(opacity_identity_conf)

    def forward(
        self,
        extrinsics: torch.Tensor,  # "*#batch 4 4"
        intrinsics: torch.Tensor,  # "*#batch 3 3"
        depths: torch.Tensor,  # "*#batch"
        opacities: torch.Tensor,  # "*#batch" | "*#batch _"
        raw_gaussians: torch.Tensor,  # "*#batch _"
        image_shape: tuple[int, int],
        eps: float = 1e-8,
        gt_extrinsics: Optional[torch.Tensor] = None,  # "*#batch 4 4"
        **kwargs,
    ) -> Gaussians:
        device = extrinsics.device
        dtype = raw_gaussians.dtype
        H, W = image_shape
        b, v = raw_gaussians.shape[:2]
        components = self._split_raw_gaussians(raw_gaussians)

        # get cam2worlds and intr_normed to adapt to 3DGS codebase
        cam2worlds = affine_inverse(extrinsics)
        intr_normed = intrinsics.clone().detach()
        intr_normed[..., 0, :] /= W
        intr_normed[..., 1, :] /= H

        # 1. compute 3DGS means
        # 1.1) offset the predicted depth if needed
        if self.pred_offset_depth:
            gs_depths = depths + components["depth_residual"]
        else:
            gs_depths = depths
        # 1.2) align predicted poses with GT if needed
        if gt_extrinsics is not None and not torch.equal(extrinsics, gt_extrinsics):
            try:
                _, _, pose_scales = batch_align_poses_umeyama(
                    gt_extrinsics.detach().float(),
                    extrinsics.detach().float(),
                )
            except Exception:
                pose_scales = torch.ones_like(extrinsics[:, 0, 0, 0])
            pose_scales = torch.clamp(pose_scales, min=1 / 3.0, max=3.0)
            cam2worlds[:, :, :3, 3] = cam2worlds[:, :, :3, 3] * rearrange(
                pose_scales, "b -> b () ()"
            )  # [b, i, j]
            gs_depths = gs_depths * rearrange(pose_scales, "b -> b () () ()")  # [b, v, h, w]
        # 1.3) casting xy in image space
        xy_ray, _ = sample_image_grid((H, W), device)
        xy_ray = xy_ray[None, None, ...].expand(b, v, -1, -1, -1)  # b v h w xy
        # offset xy if needed
        if self.pred_offset_xy:
            pixel_size = 1 / torch.tensor((W, H), dtype=xy_ray.dtype, device=device)
            xy_ray = xy_ray + components["offset_xy"] * pixel_size
        # 1.4) unproject depth + xy to world ray
        origins, directions = get_world_rays(
            xy_ray,
            repeat(cam2worlds, "b v i j -> b v h w i j", h=H, w=W),
            repeat(intr_normed, "b v i j -> b v h w i j", h=H, w=W),
        )
        gs_means_world = origins + directions * gs_depths[..., None]
        gs_means_world = rearrange(gs_means_world, "b v h w d -> b (v h w) d")

        # 2. compute other GS attributes
        pixel_size = 1 / torch.tensor((W, H), dtype=dtype, device=device)
        multiplier = self.get_scale_multiplier(intr_normed, pixel_size)
        base_scales = gs_depths[..., None] * multiplier[..., None, None, None]
        gs_scales = self._apply_scale_residual(base_scales, components["scale_residual"])
        gs_scales = rearrange(gs_scales, "b v h w d -> b (v h w) d")

        # 2.2) 3DGS quaternion (world space), treating the 4 channels as a
        # residual on top of the identity rotation in SHARP's wxyz convention.
        identity_quat = self._identity_quaternion(components["rotation_residual"])
        cam_quat_wxyz = self._apply_quaternion_residual(
            identity_quat,
            components["rotation_residual"],
            eps=eps,
        )
        cam_quat_wxyz = rearrange(cam_quat_wxyz, "b v h w c -> b (v h w) c")
        c2w_mat = repeat(
            cam2worlds,
            "b v i j -> b (v h w) i j",
            h=H,
            w=W,
        )
        cam_rotmat = rotation_matrices_from_quaternions(cam_quat_wxyz)
        world_rotmat = torch.matmul(c2w_mat[..., :3, :3], cam_rotmat)
        world_quat_wxyz = quaternions_from_rotation_matrices(world_rotmat)
        gs_rotations_world = world_quat_wxyz  # b (v h w) c

        # 2.3) 3DGS color / SH coefficient (world space)
        base_colors = torch.full_like(components["color_residual"], 0.5)
        gs_colors = self._apply_color_residual(base_colors, components["color_residual"])
        gs_sh_world = gs_colors.unsqueeze(-1)
        gs_sh_world = rearrange(gs_sh_world, "b v h w xyz d_sh -> b (v h w) xyz d_sh")

        # 2.4) 3DGS opacity
        if opacities.dim() == 5 and opacities.shape[-1] == 1:
            opacities = opacities[..., 0]
        gs_opacities = rearrange(opacities, "b v h w -> b (v h w)")

        return Gaussians(
            means=gs_means_world,
            harmonics=gs_sh_world,
            opacities=gs_opacities,
            scales=gs_scales,
            rotations=gs_rotations_world,
        )

    def fuse_with_sharp_base(
        self,
        sharp_base_gaussians_cam: SharpGaussians3D,
        sharp_intrinsics: torch.Tensor,
        extrinsics: torch.Tensor,
        raw_gaussians: torch.Tensor,
        raw_confs: torch.Tensor,
        sharp_image_shape: tuple[int, int],
        xyz_blend: float | torch.Tensor = 1.0,
        alpha_blend: float | torch.Tensor = 1.0,
        eps: float = 1e-8,
    ) -> tuple[SharpGaussians3D, dict[str, Optional[torch.Tensor]]]:
        """Correct SHARP means and opacity while preserving SHARP appearance attributes."""
        if raw_gaussians.dim() != 5:
            raise ValueError(f"Expected raw_gaussians as [B,V,H,W,C], got {tuple(raw_gaussians.shape)}")
        components = self._split_raw_gaussians(raw_gaussians)

        if raw_confs.dim() == 5 and raw_confs.shape[-1] == 1:
            raw_confs = raw_confs[..., 0]
        if raw_confs.dim() != 4:
            raise ValueError(f"Expected raw_confs as [B,V,H,W], got {tuple(raw_confs.shape)}")

        b, v, h, w, _ = raw_gaussians.shape
        flat_views = b * v
        per_layer_count = h * w
        total_count = sharp_base_gaussians_cam.mean_vectors.shape[1]
        if total_count % per_layer_count != 0:
            raise ValueError(
                "SHARP gaussian count must be divisible by DA3 GS-head spatial size: "
                f"{total_count} vs {per_layer_count}"
            )
        num_layers = total_count // per_layer_count

        xyz_blend_tensor = torch.as_tensor(
            xyz_blend,
            dtype=raw_gaussians.dtype,
            device=raw_gaussians.device,
        ).clamp_(0.0, 1.0)
        alpha_blend_tensor = torch.as_tensor(
            alpha_blend,
            dtype=raw_gaussians.dtype,
            device=raw_gaussians.device,
        ).clamp_(0.0, 1.0)
        xyz_blend_scalar = xyz_blend_tensor.reshape(1, 1, 1, 1, 1, 1)
        alpha_blend_scalar = alpha_blend_tensor.reshape(1, 1, 1, 1, 1)

        merged_means = sharp_base_gaussians_cam.mean_vectors.reshape(b, v, num_layers, h, w, 3)
        merged_scales = sharp_base_gaussians_cam.singular_values.reshape(b, v, num_layers, h, w, 3)
        merged_rotations = sharp_base_gaussians_cam.quaternions.reshape(b, v, num_layers, h, w, 4)
        merged_colors = sharp_base_gaussians_cam.colors.reshape(b, v, num_layers, h, w, 3)
        merged_opacities = sharp_base_gaussians_cam.opacities.reshape(b, v, num_layers, h, w).clamp(0.0, 1.0)

        residual_intrinsics = sharp_intrinsics.reshape(b, v, 4, 4).clone()
        residual_intrinsics[..., 0, :] *= w / float(sharp_image_shape[0])
        residual_intrinsics[..., 1, :] *= h / float(sharp_image_shape[1])
        residual_intrinsics_layers = residual_intrinsics.unsqueeze(2).expand(-1, -1, num_layers, -1, -1)
        residual_intrinsics_layers = residual_intrinsics_layers.reshape(b, v * num_layers, 4, 4)

        base_depth = merged_means[..., 2].clamp_min(1e-3)
        offset_xy_raw = components["offset_xy"] if self.pred_offset_xy else None
        depth_residual_raw = components["depth_residual"] if self.pred_offset_depth else None
        offset_xy = self._bound_offset_xy(offset_xy_raw)
        depth_residual = self._bound_depth_residual(
            depth_residual_raw,
            base_depth=base_depth.mean(dim=2),
        )
        base_depth_flat = base_depth.reshape(b, v * num_layers, h, w)
        # GS-head predicts one residual map per view; broadcast it to every SHARP layer.
        offset_xy_layers = offset_xy.unsqueeze(2).expand(-1, -1, num_layers, -1, -1, -1) if offset_xy is not None else None
        depth_residual_layers = (
            depth_residual.unsqueeze(2).expand(-1, -1, num_layers, -1, -1) if depth_residual is not None else None
        )
        layer_weights = self._residual_layer_weights(num_layers, raw_gaussians.device, raw_gaussians.dtype)
        if offset_xy_layers is not None:
            offset_xy_layers = offset_xy_layers * layer_weights.reshape(1, 1, num_layers, 1, 1, 1)
        if depth_residual_layers is not None:
            depth_residual_layers = depth_residual_layers * layer_weights.reshape(1, 1, num_layers, 1, 1)
        offset_xy_layers_flat = (
            offset_xy_layers.reshape(b, v * num_layers, h, w, 2) if offset_xy_layers is not None else None
        )
        depth_residual_layers_flat = (
            depth_residual_layers.reshape(b, v * num_layers, h, w) if depth_residual_layers is not None else None
        )
        baseline_points = self._camera_points_from_offsets(
            intrinsics=residual_intrinsics_layers,
            depths=base_depth_flat,
            image_shape=(h, w),
            offset_xy=None,
            depth_offset=None,
        )

        residual_points = self._camera_points_from_offsets(
            intrinsics=residual_intrinsics_layers,
            depths=base_depth_flat,
            image_shape=(h, w),
            offset_xy=offset_xy_layers_flat,
            depth_offset=depth_residual_layers_flat,
        )
        baseline_points = baseline_points.reshape(b, v, num_layers, h, w, 3)
        residual_points = residual_points.reshape(b, v, num_layers, h, w, 3)
        corrected_means = merged_means + xyz_blend_scalar * (residual_points - baseline_points)

        # target_scales = self._apply_scale_residual(merged_scales, components["scale_residual"])
        # corrected_scales = merged_scales + xyz_blend_scalar * (target_scales - merged_scales)
        corrected_scales = merged_scales

        # target_rotations = self._apply_quaternion_residual(merged_rotations, components["rotation_residual"], eps=eps)
        # corrected_rotations = self._blend_quaternions(merged_rotations, target_rotations, xyz_blend_tensor, eps=eps)
        corrected_rotations = merged_rotations

        # color_residual = components["color_residual"]
        # color_residual = color_residual.unsqueeze(2).expand(-1, -1, num_layers, -1, -1, -1)
        # target_colors = self._apply_color_residual(merged_colors, color_residual)
        # corrected_colors = merged_colors + alpha_blend_scalar * (target_colors - merged_colors)
        corrected_colors = merged_colors

        keep_prob = self._opacity_keep_probability(raw_confs)
        keep_prob_layers = keep_prob.unsqueeze(2).expand(-1, -1, num_layers, -1, -1)
        opacity_gate = (1.0 - alpha_blend_scalar) + alpha_blend_scalar * keep_prob_layers
        corrected_opacities = torch.clamp(merged_opacities * opacity_gate, 0.0, 1.0)
        # residual_points_minus_baseline_points = xyz_blend_scalar * (residual_points - baseline_points)
        # print("residual_points_minus_baseline_points: ", residual_points_minus_baseline_points[..., 0].mean(), residual_points_minus_baseline_points[..., 0].min(), residual_points_minus_baseline_points[..., 0].max())      
        # print("residual_points_minus_baseline_points: ", residual_points_minus_baseline_points[..., 1].mean(), residual_points_minus_baseline_points[..., 1].min(), residual_points_minus_baseline_points[..., 1].max())      
        # print("residual_points_minus_baseline_points: ", residual_points_minus_baseline_points[..., 2].mean(), residual_points_minus_baseline_points[..., 2].min(), residual_points_minus_baseline_points[..., 2].max())      
        # print("opacity_residual: ", opacity_residual.mean(), opacity_residual.min(), opacity_residual.max())

        cam2world = affine_inverse(extrinsics.reshape(flat_views, 4, 4))
        corrected_world = sharp_apply_rigid_transform(
            SharpGaussians3D(
                mean_vectors=corrected_means.reshape(flat_views, total_count, 3),
                singular_values=corrected_scales.reshape(flat_views, total_count, 3),
                quaternions=corrected_rotations.reshape(flat_views, total_count, 4),
                colors=corrected_colors.reshape(flat_views, total_count, 3),
                opacities=corrected_opacities.reshape(flat_views, total_count),
            ),
            cam2world,
        )

        fused = SharpGaussians3D(
            mean_vectors=corrected_world.mean_vectors,
            singular_values=corrected_world.singular_values,
            quaternions=corrected_world.quaternions,
            colors=corrected_world.colors,
            opacities=corrected_world.opacities,
        )
        aux = {
            "offset_xy": offset_xy,
            "offset_xy_raw": offset_xy_raw,
            "depth_residual": depth_residual,
            "depth_residual_raw": depth_residual_raw,
            "scale_residual": components["scale_residual"],
            "rotation_residual": components["rotation_residual"],
            "color_residual": components["color_residual"],
            "base_depth": base_depth,
            "raw_opacity_conf": raw_confs,
            "keep_prob": keep_prob,
            "opacity_gate": opacity_gate,
            "corrected_opacities": corrected_opacities,
            "residual_layer_weights": layer_weights,
        }
        return fused, aux

    def _bound_offset_xy(self, offset_xy: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if offset_xy is None:
            return None
        max_offset = max(self.max_offset_px, 0.0)
        if max_offset == 0:
            return torch.zeros_like(offset_xy)
        return max_offset * torch.tanh(offset_xy / max_offset)

    def _bound_depth_residual(
        self,
        depth_residual: Optional[torch.Tensor],
        *,
        base_depth: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        if depth_residual is None:
            return None
        max_ratio = max(self.max_depth_residual_ratio, 0.0)
        if max_ratio == 0:
            return torch.zeros_like(depth_residual)
        max_abs_depth = max_ratio * base_depth.clamp_min(1e-3)
        return max_abs_depth * torch.tanh(depth_residual / max_abs_depth.clamp_min(1e-6))

    def _residual_layer_weights(
        self,
        num_layers: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if num_layers <= 1:
            return torch.ones(num_layers, device=device, dtype=dtype)
        decay = min(max(self.residual_layer_decay, 0.0), 1.0)
        layer_ids = torch.arange(num_layers, device=device, dtype=dtype)
        return decay ** layer_ids

    def _opacity_keep_probability(self, raw_confs: torch.Tensor) -> torch.Tensor:
        conf = raw_confs.clamp(0.0, 1.0)
        identity = min(max(self.opacity_identity_conf, 1e-6), 1.0)
        return (conf / identity).clamp(0.0, 1.0)

    def _split_raw_gaussians(self, raw_gaussians: torch.Tensor) -> dict[str, torch.Tensor]:
        if raw_gaussians.shape[-1] != self.d_in:
            raise ValueError(
                f"Expected raw_gaussians last dim {self.d_in}, got {raw_gaussians.shape[-1]}"
            )
        return {
            "offset_xy": raw_gaussians[..., self.OFFSET_XY_SLICE],
            "depth_residual": raw_gaussians[..., self.DEPTH_RESIDUAL_INDEX],
            "scale_residual": raw_gaussians[..., self.SCALE_SLICE],
            "rotation_residual": raw_gaussians[..., self.ROTATION_SLICE],
            "color_residual": raw_gaussians[..., self.COLOR_SLICE],
        }

    def _scale_activation_constants(self) -> tuple[float, float]:
        min_scale = self.gaussian_scale_min
        max_scale = self.gaussian_scale_max
        constant_a = (max_scale - min_scale) / (1 - min_scale) / (max_scale - 1)
        scale_ref = torch.tensor((1.0 - min_scale) / (max_scale - min_scale), dtype=torch.float32)
        constant_b = torch.log(scale_ref / (1.0 - scale_ref)).item()
        return constant_a, constant_b

    def _apply_scale_residual(
        self,
        base: torch.Tensor,
        learned_delta: torch.Tensor,
    ) -> torch.Tensor:
        constant_a, constant_b = self._scale_activation_constants()
        scale_factor = (self.gaussian_scale_max - self.gaussian_scale_min) * torch.sigmoid(
            constant_a * learned_delta + constant_b
        ) + self.gaussian_scale_min
        return base * scale_factor

    def _identity_quaternion(self, like: torch.Tensor) -> torch.Tensor:
        identity = torch.zeros(*like.shape[:-1], 4, dtype=like.dtype, device=like.device)
        identity[..., 0] = 1.0
        return identity

    def _apply_quaternion_residual(
        self,
        base: torch.Tensor,
        learned_delta: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        quat = base + learned_delta
        quat = quat / quat.norm(dim=-1, keepdim=True).clamp_min(eps)
        return torch.where(quat[..., :1] < 0, -quat, quat)

    def _blend_quaternions(
        self,
        base: torch.Tensor,
        target: torch.Tensor,
        blend: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        blend = blend.reshape(1, 1, 1, 1, 1)
        quat = base + blend * (target - base)
        quat = quat / quat.norm(dim=-1, keepdim=True).clamp_min(eps)
        return torch.where(quat[..., :1] < 0, -quat, quat)

    def _apply_color_residual(
        self,
        base: torch.Tensor,
        learned_delta: torch.Tensor,
    ) -> torch.Tensor:
        base = base.clamp(0.01, 0.99)
        return torch.sigmoid(torch.logit(base, eps=1e-6) + learned_delta)

    def _camera_points_from_offsets(
        self,
        intrinsics: torch.Tensor,
        depths: torch.Tensor,
        image_shape: tuple[int, int],
        offset_xy: Optional[torch.Tensor] = None,
        depth_offset: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Build camera-space points from per-pixel depth plus optional GS-head offsets."""
        b, v, h, w = depths.shape
        device = depths.device

        # Some upstream branches can output [V, B, ...] while others use [B, V, ...].
        # Align intrinsics to the depth layout here to avoid downstream einsum
        # broadcasting errors in get_world_rays/unproject.
        if intrinsics.shape[:2] == (v, b):
            intrinsics = intrinsics.transpose(0, 1).contiguous()
        elif intrinsics.shape[:2] != (b, v):
            raise ValueError(
                "intrinsics/depths leading dims mismatch: "
                f"intrinsics={tuple(intrinsics.shape[:2])}, depths={(b, v)}"
            )

        intr_normed = intrinsics.clone()
        intr_normed[..., 0, :] /= image_shape[1]
        intr_normed[..., 1, :] /= image_shape[0]

        xy_ray, _ = sample_image_grid(image_shape, device)
        xy_ray = xy_ray[None, None].expand(b, v, -1, -1, -1)
        if offset_xy is not None:
            pixel_size = torch.tensor(
                (1.0 / image_shape[1], 1.0 / image_shape[0]),
                dtype=xy_ray.dtype,
                device=device,
            )
            xy_ray = xy_ray + offset_xy.to(dtype=xy_ray.dtype, device=device) * pixel_size

        if depth_offset is not None:
            depths = depths + depth_offset
        depths = depths.clamp_min(1e-3)

        # Local camera-space unprojection avoids ellipsis-based broadcasting
        # mismatches from get_world_rays/unproject in mixed [B,V]/[V,B] paths.
        xy_h = torch.cat(
            [xy_ray, torch.ones_like(xy_ray[..., :1])],
            dim=-1,
        )  # [B, V, H, W, 3]
        intr_inv = intr_normed[..., :3, :3].float().inverse().to(intr_normed.dtype)  # [B, V, 3, 3]
        directions = torch.einsum("bvij,bvhwj->bvhwi", intr_inv, xy_h)
        directions = directions / directions.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return directions * depths[..., None]

    def get_scale_multiplier(
        self,
        intrinsics: torch.Tensor,  # "*#batch 3 3"
        pixel_size: torch.Tensor,  # "*#batch 2"
        multiplier: float = 0.1,
    ) -> torch.Tensor:  # " *batch"
        xy_multipliers = multiplier * torch.einsum(
            "...ij,j->...i",
            intrinsics[..., :2, :2].float().inverse().to(intrinsics),
            pixel_size,
        )
        return xy_multipliers.sum(dim=-1)

    @property
    def d_sh(self) -> int:
        return 1

    @property
    def d_in(self) -> int:
        return self.RAW_GS_DIM
