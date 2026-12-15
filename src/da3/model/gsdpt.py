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

from typing import Dict as TyDict
from typing import List, Sequence, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from addict import Dict

from da3.model.dinov2.layers.rope import RotaryPositionEmbedding2D
from da3.model.dpt import DPT
from da3.model.utils.attention import Attention, Mlp
from da3.model.utils.head_utils import activate_head_gs, custom_interpolate


class CrossViewAuxBlock(nn.Module):
    """One block with spatial self-attention, cross-view attention, and FFN."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        rope_frequency: float = 100.0,
    ) -> None:
        """Initialize attention and feed-forward layers."""
        super().__init__()
        mlp_hidden = max(8, int(dim * mlp_ratio))
        self_rope = (
            RotaryPositionEmbedding2D(frequency=rope_frequency)
            if rope_frequency > 0
            else None
        )
        cross_rope = (
            RotaryPositionEmbedding2D(frequency=rope_frequency)
            if rope_frequency > 0
            else None
        )

        self.self_attn_norm = nn.LayerNorm(dim)
        self.self_attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=True,
            proj_bias=True,
            rope=self_rope,
        )

        self.cross_attn_norm = nn.LayerNorm(dim)
        self.cross_attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=True,
            proj_bias=True,
            rope=cross_rope,
        )

        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = Mlp(in_features=dim, hidden_features=mlp_hidden, act_layer=nn.GELU)

    def _apply_spatial_self_attention(
        self,
        tokens: torch.Tensor,
        batch_size: int,
        seq_size: int,
        height_tokens: int,
        width_tokens: int,
        spatial_pos: torch.Tensor,
    ) -> torch.Tensor:
        """Attend within each view's patch grid."""
        hidden = tokens.shape[-1]
        spatial = tokens.reshape(batch_size * seq_size, height_tokens * width_tokens, hidden)
        spatial = spatial + self.self_attn(self.self_attn_norm(spatial), pos=spatial_pos)
        return spatial.reshape(batch_size, seq_size, height_tokens, width_tokens, hidden)

    def _apply_cross_view_attention(
        self,
        tokens: torch.Tensor,
        batch_size: int,
        seq_size: int,
        height_tokens: int,
        width_tokens: int,
        patch_chunk_size: int,
        cross_view_pos: torch.Tensor,
    ) -> torch.Tensor:
        """Attend over all view patches in each batch item."""
        hidden = tokens.shape[-1]
        global_tokens = tokens.reshape(batch_size, seq_size * height_tokens * width_tokens, hidden)
        seq_len = seq_size * height_tokens * width_tokens
        batch_chunk = max(1, patch_chunk_size // max(1, seq_len))
        chunks = []
        for start in range(0, batch_size, batch_chunk):
            end = min(start + batch_chunk, batch_size)
            chunk = global_tokens[start:end]
            chunk = chunk + self.cross_attn(
                self.cross_attn_norm(chunk),
                pos=cross_view_pos[start:end],
            )
            chunks.append(chunk)
        global_tokens = torch.cat(chunks, dim=0)
        return global_tokens.reshape(batch_size, seq_size, height_tokens, width_tokens, hidden)

    def forward(
        self,
        tokens: torch.Tensor,
        batch_size: int,
        seq_size: int,
        height_tokens: int,
        width_tokens: int,
        patch_chunk_size: int,
        spatial_pos: torch.Tensor,
        cross_view_pos: torch.Tensor,
    ) -> torch.Tensor:
        """Apply spatial attention, cross-view attention, and an FFN."""
        tokens = self._apply_spatial_self_attention(
            tokens,
            batch_size,
            seq_size,
            height_tokens,
            width_tokens,
            spatial_pos,
        )
        tokens = self._apply_cross_view_attention(
            tokens,
            batch_size,
            seq_size,
            height_tokens,
            width_tokens,
            patch_chunk_size,
            cross_view_pos,
        )
        flat = tokens.reshape(batch_size * seq_size * height_tokens * width_tokens, -1)
        flat = flat + self.ffn(self.ffn_norm(flat))
        return flat.reshape(batch_size, seq_size, height_tokens, width_tokens, -1)


class CrossViewAuxMapsMerger(nn.Module):
    """Patchify aux maps, run cross-view transformer blocks, then inject full-res features."""

    expects_aux_maps_5d = True

    def __init__(
        self,
        aux_maps_dim: int,
        out_channels: int,
        hidden_channels: int = 64,
        num_heads: int = 4,
        depth: int = 12,
        mlp_ratio: float = 4.0,
        rope_frequency: float = 100.0,
        patch_stride: int = 14,
        patch_chunk_size: int = 8192,
    ) -> None:
        """Initialize local and cross-view aux-map fusion branches."""
        super().__init__()
        hidden_channels = max(8, int(hidden_channels))
        if hidden_channels % 4 != 0:
            hidden_channels += 4 - (hidden_channels % 4)
        num_heads = max(1, min(int(num_heads), hidden_channels))
        while (
            num_heads > 1
            and (
                hidden_channels % num_heads != 0
                or (hidden_channels // num_heads) % 4 != 0
            )
        ):
            num_heads -= 1
        if (hidden_channels // num_heads) % 4 != 0:
            raise ValueError(
                "cross-view aux RoPE requires hidden_channels / num_heads divisible by 4, "
                f"got hidden_channels={hidden_channels}, num_heads={num_heads}"
            )
        self.patch_stride = max(1, int(patch_stride))
        self.patch_chunk_size = max(1, int(patch_chunk_size))
        self.depth = max(1, int(depth))

        local_hidden = max(8, hidden_channels // 2)
        self.local_encoder = nn.Sequential(
            nn.Conv2d(aux_maps_dim, local_hidden, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(local_hidden, hidden_channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
        )
        self.patch_encoder = nn.Sequential(
            nn.Conv2d(aux_maps_dim, hidden_channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                kernel_size=3,
                stride=self.patch_stride,
                padding=1,
            ),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.ModuleList(
            [
                CrossViewAuxBlock(
                    dim=hidden_channels,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    rope_frequency=rope_frequency,
                )
                for _ in range(self.depth)
            ]
        )
        self.out_norm = nn.LayerNorm(hidden_channels)
        self.out_proj = nn.Conv2d(
            hidden_channels * 2,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
        )
        nn.init.zeros_(self.out_proj.weight)
        if self.out_proj.bias is not None:
            nn.init.zeros_(self.out_proj.bias)

    @staticmethod
    def _make_spatial_positions(
        batch_size: int,
        height_tokens: int,
        width_tokens: int,
        device: torch.device,
    ) -> torch.Tensor:
        y_coords = torch.arange(height_tokens, device=device)
        x_coords = torch.arange(width_tokens, device=device)
        positions = torch.cartesian_prod(y_coords, x_coords)
        return positions.view(1, height_tokens * width_tokens, 2).expand(
            batch_size,
            -1,
            -1,
        )

    def forward(self, aux_maps: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
        """Return full-resolution cross-view aux features as [B*S,C,H,W]."""
        if aux_maps.dim() != 5:
            raise ValueError(f"Expected aux_maps as [B,S,C,H,W], got {tuple(aux_maps.shape)}")

        batch_size, seq_size, channels, aux_h, aux_w = aux_maps.shape
        height, width = target_hw
        aux_flat = aux_maps.reshape(batch_size * seq_size, channels, aux_h, aux_w)
        if aux_flat.shape[-2:] != (height, width):
            aux_flat = F.interpolate(
                aux_flat,
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )

        local_feat = self.local_encoder(aux_flat)
        patch_feat = self.patch_encoder(aux_flat)
        hidden = patch_feat.shape[1]
        height_tokens, width_tokens = patch_feat.shape[-2:]
        tokens = patch_feat.reshape(batch_size, seq_size, hidden, height_tokens, width_tokens)
        tokens = tokens.permute(0, 1, 3, 4, 2)
        spatial_pos = self._make_spatial_positions(
            batch_size * seq_size,
            height_tokens,
            width_tokens,
            aux_maps.device,
        )
        cross_view_pos = spatial_pos.reshape(
            batch_size,
            seq_size,
            height_tokens * width_tokens,
            2,
        ).reshape(batch_size, seq_size * height_tokens * width_tokens, 2)

        for block in self.blocks:
            tokens = block(
                tokens,
                batch_size,
                seq_size,
                height_tokens,
                width_tokens,
                self.patch_chunk_size,
                spatial_pos,
                cross_view_pos,
            )

        context_feat = self.out_norm(tokens.reshape(batch_size * seq_size, -1, hidden))
        context_feat = context_feat.reshape(
            batch_size * seq_size,
            height_tokens,
            width_tokens,
            hidden,
        )
        context_feat = context_feat.permute(0, 3, 1, 2)
        context_feat = F.interpolate(
            context_feat,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        return self.out_proj(torch.cat([local_feat, context_feat], dim=1))


class GSDPT(DPT):
    """DA3 Gaussian DPT head with image and cross-view aux-map conditioning."""

    def __init__(
        self,
        dim_in: int,
        patch_size: int = 14,
        output_dim: int = 4,
        activation: str = "linear",
        conf_activation: str = "sigmoid",
        features: int = 256,
        out_channels: Sequence[int] = (256, 512, 1024, 1024),
        pos_embed: bool = True,
        feature_only: bool = False,
        down_ratio: int = 1,
        conf_dim: int = 1,
        aux_maps_dim: int = 7,
        cross_view_aux_hidden_channels: int = 64,
        cross_view_aux_num_heads: int = 4,
        cross_view_aux_depth: int = 12,
        cross_view_aux_mlp_ratio: float = 4.0,
        cross_view_aux_rope_frequency: float = 100.0,
        cross_view_aux_patch_stride: int | None = None,
        cross_view_aux_patch_chunk_size: int = 8192,
        norm_type: str = "idt",  # use to match legacy GS-DPT head, "idt" / "layer"
        fusion_block_inplace: bool = False,
    ) -> None:
        """Initialize the Gaussian head and its image/auxiliary conditioning branches."""
        super().__init__(
            dim_in=dim_in,
            patch_size=patch_size,
            output_dim=output_dim,
            activation=activation,
            conf_activation=conf_activation,
            features=features,
            out_channels=out_channels,
            pos_embed=pos_embed,
            down_ratio=down_ratio,
            head_name="raw_gs",
            use_sky_head=False,
            norm_type=norm_type,
            fusion_block_inplace=fusion_block_inplace,
        )
        self.conf_dim = conf_dim
        self.aux_maps_dim = aux_maps_dim
        if conf_dim and conf_dim > 1:
            assert (
                conf_activation == "linear"
            ), "use linear prediction when using view-dependent opacity"
        output_conv2 = cast(nn.Sequential, self.scratch.output_conv2)
        final_conv = output_conv2[-1]
        if isinstance(final_conv, nn.Conv2d):
            nn.init.zeros_(final_conv.weight)
            if final_conv.bias is not None:
                nn.init.zeros_(final_conv.bias)

        merger_out_dim = features if feature_only else features // 2
        self.images_merger = nn.Sequential(
            nn.Conv2d(3, merger_out_dim // 4, 3, 1, 1),  # fewer channels first
            nn.GELU(),
            nn.Conv2d(merger_out_dim // 4, merger_out_dim // 2, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(merger_out_dim // 2, merger_out_dim, 3, 1, 1),
            nn.GELU(),
        )
        self.aux_maps_merger = CrossViewAuxMapsMerger(
            aux_maps_dim=aux_maps_dim,
            out_channels=merger_out_dim,
            hidden_channels=cross_view_aux_hidden_channels,
            num_heads=cross_view_aux_num_heads,
            depth=cross_view_aux_depth,
            mlp_ratio=cross_view_aux_mlp_ratio,
            rope_frequency=cross_view_aux_rope_frequency,
            patch_stride=(
                patch_size
                if cross_view_aux_patch_stride is None
                else cross_view_aux_patch_stride
            ),
            patch_chunk_size=cross_view_aux_patch_chunk_size,
        )

    # -------------------------------------------------------------------------
    # Public forward (keeps full view context for cross-view aux map fusion)
    # -------------------------------------------------------------------------
    def forward(
        self,
        feats: List[torch.Tensor],
        H: int,
        W: int,
        patch_start_idx: int,
        chunk_size: int = 8,
        **kwargs,
    ) -> Dict:
        """Run the GS head while preserving full-view context for aux-map fusion."""
        B, S, N, C = feats[0][0].shape
        feat_views = [feat[0] for feat in feats]
        images: torch.Tensor | None = kwargs.get("images")
        aux_maps: torch.Tensor | None = kwargs.get("aux_maps")

        if images is None:
            raise ValueError("GSDPT.forward requires `images`.")
        if images.shape[:2] != (B, S):
            raise ValueError(
                f"Expected images leading dims {(B, S)}, got {tuple(images.shape[:2])}"
            )
        if aux_maps is not None and aux_maps.shape[:2] != (B, S):
            raise ValueError(
                f"Expected aux_maps leading dims {(B, S)}, got {tuple(aux_maps.shape[:2])}"
            )
        if aux_maps is not None and aux_maps.shape[2] != self.aux_maps_dim:
            raise ValueError(
                f"Expected aux_maps with {self.aux_maps_dim} channels, got {aux_maps.shape[2]}"
            )

        ph, pw = H // self.patch_size, W // self.patch_size
        h_out = int(ph * self.patch_size / self.down_ratio)
        w_out = int(pw * self.patch_size / self.down_ratio)
        aux_features: torch.Tensor | None = None
        if aux_maps is not None:
            aux_features = self.aux_maps_merger(aux_maps, target_hw=(h_out, w_out))
            aux_features = aux_features.view(B, S, *aux_features.shape[1:])

        def forward_range(s0: int, s1: int) -> TyDict[str, torch.Tensor]:
            chunk_feats = [feat[:, s0:s1].reshape(B * (s1 - s0), N, C) for feat in feat_views]
            chunk_images = images[:, s0:s1].reshape(B * (s1 - s0), *images.shape[2:])
            chunk_aux_features = (
                aux_features[:, s0:s1].reshape(B * (s1 - s0), *aux_features.shape[2:])
                if aux_features is not None
                else None
            )
            return self._forward_impl(
                chunk_feats,
                H,
                W,
                patch_start_idx,
                images=chunk_images,
                aux_features=chunk_aux_features,
            )

        if chunk_size is None or chunk_size >= S:
            flat_out = forward_range(0, S)
            out_dict = {key: value.view(B, S, *value.shape[1:]) for key, value in flat_out.items()}
        else:
            out_dicts: List[TyDict[str, torch.Tensor]] = []
            for s0 in range(0, S, chunk_size):
                s1 = min(s0 + chunk_size, S)
                flat_out = forward_range(s0, s1)
                out_dicts.append(
                    {
                        key: value.view(B, s1 - s0, *value.shape[1:])
                        for key, value in flat_out.items()
                    }
                )
            out_dict = {
                key: torch.cat([chunk_out[key] for chunk_out in out_dicts], dim=1)
                for key in out_dicts[0].keys()
            }
        return Dict(out_dict)

    # -------------------------------------------------------------------------
    # Internal forward (single chunk)
    # -------------------------------------------------------------------------
    def _forward_impl(
        self,
        feats: List[torch.Tensor],
        H: int,
        W: int,
        patch_start_idx: int,
        images: torch.Tensor,
        **kwargs,
    ) -> TyDict[str, torch.Tensor]:
        aux_features: torch.Tensor | None = kwargs.get("aux_features")
        B, _, C = feats[0].shape
        ph, pw = H // self.patch_size, W // self.patch_size
        resized_feats = []
        for stage_idx, take_idx in enumerate(self.intermediate_layer_idx):
            x = feats[take_idx][:, patch_start_idx:]  # [B*S, N_patch, C]
            x = self.norm(x)
            x = x.permute(0, 2, 1).reshape(B, C, ph, pw)  # [B*S, C, ph, pw]

            x = self.projects[stage_idx](x)
            if self.pos_embed:
                x = self._add_pos_embed(x, W, H)
            x = self.resize_layers[stage_idx](x)  # Align scale
            resized_feats.append(x)

        # 2) Fusion pyramid (main branch only)
        fused = self._fuse(resized_feats)
        fused = self.scratch.output_conv1(fused)

        # 3) Upsample to target resolution, optionally add position encoding again
        h_out = int(ph * self.patch_size / self.down_ratio)
        w_out = int(pw * self.patch_size / self.down_ratio)

        fused = custom_interpolate(fused, (h_out, w_out), mode="bilinear", align_corners=True)

        # inject the image information here
        fused = fused + self.images_merger(images)
        if aux_features is not None:
            if aux_features.shape[1:] != fused.shape[1:]:
                raise ValueError(
                    f"Expected aux_features shape like {tuple(fused.shape)}, "
                    f"got {tuple(aux_features.shape)}"
                )
            fused = fused + aux_features

        if self.pos_embed:
            fused = self._add_pos_embed(fused, W, H)

        # 4) Shared neck1
        # feat = self.scratch.output_conv1(fused)
        feat = fused

        # 5) Main head: logits -> activate_head or single channel activation
        main_logits = self.scratch.output_conv2(feat)
        outs: TyDict[str, torch.Tensor] = {}
        if self.has_conf:
            pred, conf = activate_head_gs(
                main_logits,
                activation=self.activation,
                conf_activation=self.conf_activation,
                conf_dim=self.conf_dim,
            )
            outs[self.head_main] = pred.squeeze(1)
            outs[f"{self.head_main}_conf"] = conf.squeeze(1)
        else:
            outs[self.head_main] = self._apply_activation_single(main_logits).squeeze(1)

        return outs
