import os
from typing import Optional, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from timm.models.layers import DropPath
from timm.models.vision_transformer import Mlp
from transformers import PretrainedConfig, PreTrainedModel

from opensora.acceleration.checkpoint import auto_grad_checkpoint
from opensora.acceleration.communications import gather_forward_split_backward, split_forward_gather_backward
from opensora.acceleration.parallel_states import get_sequence_parallel_group
from opensora.models.layers.blocks import (
    Attention,
    CaptionEmbedder,
    MultiHeadCrossAttention,
    PatchEmbed3D,
    PositionEmbedding2D,
    SeqParallelAttention,
    SeqParallelMultiHeadCrossAttention,
    SizeEmbedder,
    T2IFinalLayer,
    TimestepEmbedder,
    approx_gelu,
    get_layernorm,
    t2i_modulate,
)
from opensora.models.layers.rotary_embedding_torch import RotaryEmbedding
from opensora.registry import MODELS
from opensora.utils.ckpt_utils import load_checkpoint


class STDiT3Block(nn.Module):
    def __init__(
        self,
        hidden_size,
        num_heads,
        mlp_ratio=4.0,
        drop_path=0.0,
        rope=None,
        qk_norm=False,
        temporal=False,
        enable_flash_attn=False,
        enable_layernorm_kernel=False,
        enable_sequence_parallelism=False,
        kernel_size: Optional[Sequence[int]] = None,
    ):
        super().__init__()
        self.temporal = temporal
        self.hidden_size = hidden_size
        self.enable_flash_attn = enable_flash_attn
        self.enable_sequence_parallelism = enable_sequence_parallelism

        if self.enable_sequence_parallelism:
            attn_cls = SeqParallelAttention
            mha_cls = SeqParallelMultiHeadCrossAttention
            attn_kwargs = dict(kernel_size=kernel_size, temporal=temporal)
        else:
            attn_cls = Attention
            mha_cls = MultiHeadCrossAttention
            attn_kwargs = dict(kernel_size=kernel_size)

        self.norm1 = get_layernorm(hidden_size, eps=1e-6, affine=False, use_kernel=enable_layernorm_kernel)
        self.attn = attn_cls(
            hidden_size,
            num_heads=num_heads,
            qkv_bias=True,
            qk_norm=qk_norm,
            rope=rope,
            enable_flash_attn=enable_flash_attn,
            **attn_kwargs,
        )
        self.cross_attn = mha_cls(hidden_size, num_heads)
        self.norm2 = get_layernorm(hidden_size, eps=1e-6, affine=False, use_kernel=enable_layernorm_kernel)
        self.mlp = Mlp(
            in_features=hidden_size, hidden_features=int(hidden_size * mlp_ratio), act_layer=approx_gelu, drop=0
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.scale_shift_table = nn.Parameter(torch.randn(6, hidden_size) / hidden_size**0.5)
        self.enable_2d_rope = rope is not None and not temporal

    def t_mask_select(self, x_mask, x, masked_x, T, S):
        # x: [B, (T, S), C]
        # mased_x: [B, (T, S), C]
        # x_mask: [B, T]
        x = rearrange(x, "B (T S) C -> B T S C", T=T, S=S)
        masked_x = rearrange(masked_x, "B (T S) C -> B T S C", T=T, S=S)
        x = torch.where(x_mask[:, :, None, None], x, masked_x)
        x = rearrange(x, "B T S C -> B (T S) C")
        return x

    def forward(
        self,
        x,
        y,
        t,
        mask=None,
        x_mask=None,
        t0=None,
        T=None,
        S=None,
        H=None,
        W=None,
        scale=None,
        mask_index=None,
        y_null=None,
    ):
        B, N, C = x.shape
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.scale_shift_table[None] + t.reshape(B, 6, -1)
        ).chunk(6, dim=1)
        if x_mask is not None:
            shift_msa_zero, scale_msa_zero, gate_msa_zero, shift_mlp_zero, scale_mlp_zero, gate_mlp_zero = (
                self.scale_shift_table[None] + t0.reshape(B, 6, -1)
            ).chunk(6, dim=1)

        x_m = t2i_modulate(self.norm1(x), shift_msa, scale_msa)
        if x_mask is not None:
            x_m_zero = t2i_modulate(self.norm1(x), shift_msa_zero, scale_msa_zero)
            x_m = self.t_mask_select(x_mask, x_m, x_m_zero, T, S)

        if self.temporal:
            if getattr(self.attn, "kernel_size", None) is not None:
                x_m = rearrange(x_m, "B (T H W) C -> B H W T C", T=T, H=H, W=W)
                x_m = self.attn(x_m, scale=scale)
                x_m = rearrange(x_m, "B H W T C -> B (T H W) C", T=T, H=H, W=W)
            else:
                x_m = rearrange(x_m, "B (T S) C -> (B S) T C", T=T, S=S)
                x_m = self.attn(x_m)
                x_m = rearrange(x_m, "(B S) T C -> B (T S) C", T=T, S=S)
        else:
            if self.enable_2d_rope:
                x_m = rearrange(x_m, "B (T S) C -> (B T) S C", T=T, S=S)
                x_m = self.attn(x_m, H=H, W=W, scale=scale)
                x_m = rearrange(x_m, "(B T) S C -> B (T S) C", T=T, S=S)
            else:
                x_m = rearrange(x_m, "B (T S) C -> (B T) S C", T=T, S=S)
                x_m = self.attn(x_m)
                x_m = rearrange(x_m, "(B T) S C -> B (T S) C", T=T, S=S)

        x_m_s = gate_msa * x_m
        if x_mask is not None:
            x_m_s_zero = gate_msa_zero * x_m
            x_m_s = self.t_mask_select(x_mask, x_m_s, x_m_s_zero, T, S)

        x = x + self.drop_path(x_m_s)

        if mask_index is not None and len(mask_index) > 0:
            x = rearrange(x, "B (T S) C -> B T S C", T=T, S=S)
            x_rec = x[:, mask_index, :, :]
            assert len([i for i in mask_index if i < 0]) == 0
            rest_mask = [i for i in range(x.shape[1]) if i not in mask_index]
            x_pred = x[:, rest_mask, :, :]
            rec_frames = len(mask_index)
            pred_frames = len(rest_mask)
            x_rec = rearrange(x_rec, "B T S C -> B (T S) C", T=rec_frames, S=S)
            x_pred = rearrange(x_pred, "B T S C -> B (T S) C", T=pred_frames, S=S)
            x_rec = x_rec + self.cross_attn(x_rec, y_null, mask)
            x_pred = x_pred + self.cross_attn(x_pred, y, mask)
            x_rec = rearrange(x_rec, "B (T S) C -> B T S C", T=rec_frames, S=S)
            x_pred = rearrange(x_pred, "B (T S) C -> B T S C", T=pred_frames, S=S)
            x[:, mask_index] = x_rec
            x[:, rest_mask] = x_pred
            x = rearrange(x, "B T S C -> B (T S) C", T=T, S=S)
        else:
            x = x + self.cross_attn(x, y, mask)

        x_m = t2i_modulate(self.norm2(x), shift_mlp, scale_mlp)
        if x_mask is not None:
            x_m_zero = t2i_modulate(self.norm2(x), shift_mlp_zero, scale_mlp_zero)
            x_m = self.t_mask_select(x_mask, x_m, x_m_zero, T, S)

        x_m = self.mlp(x_m)

        x_m_s = gate_mlp * x_m
        if x_mask is not None:
            x_m_s_zero = gate_mlp_zero * x_m
            x_m_s = self.t_mask_select(x_mask, x_m_s, x_m_s_zero, T, S)

        x = x + self.drop_path(x_m_s)

        return x


class STDiT3VACEFullConfig(PretrainedConfig):
    model_type = "STDiT3VACEFull"

    def __init__(
        self,
        input_size=(None, None, None),
        input_sq_size=512,
        in_channels=16,
        vace_in_channels=16,
        patch_size=(1, 2, 2),
        hidden_size=1152,
        depth=28,
        num_heads=16,
        mlp_ratio=4.0,
        class_dropout_prob=0.1,
        pred_sigma=True,
        drop_path=0.0,
        caption_channels=4096,
        model_max_length=300,
        qk_norm=True,
        enable_flash_attn=False,
        enable_layernorm_kernel=False,
        enable_sequence_parallelism=False,
        only_train_temporal=False,
        freeze_y_embedder=False,
        skip_temporal=False,
        skip_y_embedder=False,
        kernel_size=None,
        use_spatial_rope=False,
        **kwargs,
    ):
        self.input_size = input_size
        self.input_sq_size = input_sq_size
        self.in_channels = in_channels
        self.vace_in_channels = vace_in_channels
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.depth = depth
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.class_dropout_prob = class_dropout_prob
        self.pred_sigma = pred_sigma
        self.drop_path = drop_path
        self.caption_channels = caption_channels
        self.model_max_length = model_max_length
        self.qk_norm = qk_norm
        self.enable_flash_attn = enable_flash_attn
        self.enable_layernorm_kernel = enable_layernorm_kernel
        self.enable_sequence_parallelism = enable_sequence_parallelism
        self.only_train_temporal = only_train_temporal
        self.freeze_y_embedder = freeze_y_embedder
        self.skip_y_embedder = skip_y_embedder
        self.skip_temporal = skip_temporal
        self.kernel_size = kernel_size
        self.use_spatial_rope = use_spatial_rope
        super().__init__(**kwargs)


class STDiT3VACEFull(PreTrainedModel):
    config_class = STDiT3VACEFullConfig

    def __init__(self, config):
        super().__init__(config)
        self.pred_sigma = config.pred_sigma
        self.in_channels = config.in_channels
        self.vace_in_channels = config.vace_in_channels
        expected_vace_channels = self.in_channels
        if self.vace_in_channels != expected_vace_channels:
            raise ValueError(
                "Input and conditioning channels must match, "
                f"got {self.vace_in_channels} != {expected_vace_channels}"
            )
        self.out_channels = config.in_channels * 2 if config.pred_sigma else config.in_channels

        self.depth = config.depth
        self.mlp_ratio = config.mlp_ratio
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads

        self.drop_path = config.drop_path
        self.enable_flash_attn = config.enable_flash_attn
        self.enable_layernorm_kernel = config.enable_layernorm_kernel
        self.enable_sequence_parallelism = config.enable_sequence_parallelism

        self.patch_size = config.patch_size
        self.input_sq_size = config.input_sq_size
        self.pos_embed = PositionEmbedding2D(config.hidden_size)
        self.kernel_size = config.kernel_size
        rotation_dim = self.hidden_size // self.num_heads
        if self.kernel_size is not None:
            rotation_dim = rotation_dim // 3
        self.rope = RotaryEmbedding(dim=rotation_dim, cache_if_possible=False)

        self.x_embedder = PatchEmbed3D(config.patch_size, config.in_channels, config.hidden_size)
        self.x_embedder_cond = PatchEmbed3D(config.patch_size, config.in_channels, config.hidden_size)
        self.x_embedder_cond_mask = PatchEmbed3D(config.patch_size, config.in_channels, config.hidden_size)

        self.t_embedder = TimestepEmbedder(config.hidden_size)
        self.fps_embedder = SizeEmbedder(self.hidden_size)
        self.t_block = nn.Sequential(
            nn.SiLU(),
            nn.Linear(config.hidden_size, 6 * config.hidden_size, bias=True),
        )
        self.y_embedder = CaptionEmbedder(
            in_channels=config.caption_channels,
            hidden_size=config.hidden_size,
            uncond_prob=config.class_dropout_prob,
            act_layer=approx_gelu,
            token_num=config.model_max_length,
        )

        drop_path = [x.item() for x in torch.linspace(0, self.drop_path, config.depth)]
        assert not config.use_spatial_rope or self.kernel_size is not None, "Spatial rope requires kernel_size"
        self.spatial_blocks = nn.ModuleList(
            [
                STDiT3Block(
                    hidden_size=config.hidden_size,
                    num_heads=config.num_heads,
                    mlp_ratio=config.mlp_ratio,
                    drop_path=drop_path[i],
                    qk_norm=config.qk_norm,
                    enable_flash_attn=config.enable_flash_attn,
                    enable_layernorm_kernel=config.enable_layernorm_kernel,
                    enable_sequence_parallelism=config.enable_sequence_parallelism,
                    rope=self.rope.rotate_queries_or_keys if config.use_spatial_rope else None,
                )
                for i in range(config.depth)
            ]
        )

        self.skip_temporal = config.skip_temporal
        if not self.skip_temporal:
            drop_path = [x.item() for x in torch.linspace(0, self.drop_path, config.depth)]
            self.temporal_blocks = nn.ModuleList(
                [
                    STDiT3Block(
                        hidden_size=config.hidden_size,
                        num_heads=config.num_heads,
                        mlp_ratio=config.mlp_ratio,
                        drop_path=drop_path[i],
                        qk_norm=config.qk_norm,
                        enable_flash_attn=config.enable_flash_attn,
                        enable_layernorm_kernel=config.enable_layernorm_kernel,
                        enable_sequence_parallelism=config.enable_sequence_parallelism,
                        temporal=True,
                        rope=self.rope.rotate_queries_or_keys,
                        kernel_size=config.kernel_size,
                    )
                    for i in range(config.depth)
                ]
            )

        self.final_layer = T2IFinalLayer(config.hidden_size, np.prod(self.patch_size), self.out_channels)

        self.initialize_weights()
        if config.only_train_temporal:
            for param in self.parameters():
                param.requires_grad = False
            for block in self.temporal_blocks:
                for param in block.parameters():
                    param.requires_grad = True

        if config.freeze_y_embedder:
            for param in self.y_embedder.parameters():
                param.requires_grad = False

    def expand_vace_input_embedder(self):
        """Initialize the noisy and conditioning channels from the same patch kernel."""

        old_embedder = self.x_embedder
        expanded_channels = self.in_channels + self.vace_in_channels
        if old_embedder.in_chans == expanded_channels:
            return
        if old_embedder.in_chans != self.in_channels:
            raise ValueError(
                f"Expected an unexpanded {self.in_channels}-channel T2V embedder, "
                f"got {old_embedder.in_chans} channels"
            )

        expanded = PatchEmbed3D(self.patch_size, expanded_channels, self.hidden_size)
        expanded = expanded.to(
            device=old_embedder.proj.weight.device,
            dtype=old_embedder.proj.weight.dtype,
        )
        with torch.no_grad():
            expanded.proj.weight.zero_()
            expanded.proj.weight[:, : self.in_channels].copy_(old_embedder.proj.weight)
            expanded.proj.weight[:, self.in_channels : 2 * self.in_channels].copy_(old_embedder.proj.weight)
            expanded.proj.bias.copy_(old_embedder.proj.bias)
        self.x_embedder = expanded

    def initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        torch.nn.init.zeros_(self.x_embedder_cond.proj.weight)
        torch.nn.init.zeros_(self.x_embedder_cond.proj.bias)
        torch.nn.init.zeros_(self.x_embedder_cond_mask.proj.weight)
        torch.nn.init.zeros_(self.x_embedder_cond_mask.proj.bias)

        nn.init.normal_(self.fps_embedder.mlp[0].weight, std=0.02)
        nn.init.constant_(self.fps_embedder.mlp[0].bias, 0)
        nn.init.constant_(self.fps_embedder.mlp[2].weight, 0)
        nn.init.constant_(self.fps_embedder.mlp[2].bias, 0)

        if not self.skip_temporal:
            for block in self.temporal_blocks:
                nn.init.constant_(block.attn.proj.weight, 0)
                nn.init.constant_(block.cross_attn.proj.weight, 0)
                nn.init.constant_(block.mlp.fc2.weight, 0)

    def get_dynamic_size(self, x):
        _, _, T, H, W = x.size()
        if T % self.patch_size[0] != 0:
            T += self.patch_size[0] - T % self.patch_size[0]
        if H % self.patch_size[1] != 0:
            H += self.patch_size[1] - H % self.patch_size[1]
        if W % self.patch_size[2] != 0:
            W += self.patch_size[2] - W % self.patch_size[2]
        T = T // self.patch_size[0]
        H = H // self.patch_size[1]
        W = W // self.patch_size[2]
        return (T, H, W)

    def encode_text(self, y, mask=None, uncond_prob=None):
        y = self.y_embedder(y, self.training, uncond_prob=uncond_prob)  # [B, 1, N_token, C]
        if mask is not None:
            if mask.shape[0] != y.shape[0]:
                mask = mask.repeat(y.shape[0] // mask.shape[0], 1)
            mask = mask.squeeze(1).squeeze(1)
            y = (
                y.squeeze(1).masked_select(mask.unsqueeze(-1) != 0).view(1, -1, self.hidden_size)
            )  # [B, valid_id_count, 1152] --> [1, B*valid_id_count, 1152]
            y_lens = mask.sum(dim=1).tolist()
        else:
            y_lens = [y.shape[2]] * y.shape[0]
            y = y.squeeze(1).view(1, -1, self.hidden_size)
        return y, y_lens

    def forward(
        self,
        x,
        timestep,
        y,
        mask=None,
        x_mask=None,
        fps=None,
        height=None,
        width=None,
        cond=None,
        cond_mask=None,
        mask_index=None,
        y_null=None,
        text_uncond_prob=None,
        vace_context=None,
        **kwargs,
    ):
        dtype = self.x_embedder.proj.weight.dtype
        B = x.size(0)
        x = x.to(dtype)
        y = y.to(dtype)
        expected_embedder_channels = self.in_channels + self.vace_in_channels
        if self.x_embedder.in_chans != expected_embedder_channels:
            raise RuntimeError(
                "VACE-FULL input embedder has not been expanded after loading the T2V checkpoint"
            )
        if vace_context is None:
            vace_context = x.new_zeros(B, self.vace_in_channels, *x.shape[2:])
        else:
            vace_context = vace_context.to(device=x.device, dtype=dtype)
            expected_context_shape = (B, self.vace_in_channels, *x.shape[2:])
            if tuple(vace_context.shape) != expected_context_shape:
                raise ValueError(
                    f"Expected VACE context shape {expected_context_shape}, got {tuple(vace_context.shape)}"
                )

        _, _, Tx, Hx, Wx = x.size()
        T, H, W = self.get_dynamic_size(x)

        if self.enable_sequence_parallelism:
            sp_size = dist.get_world_size(get_sequence_parallel_group())
            if H % sp_size != 0:
                h_pad_size = sp_size - H % sp_size
            else:
                h_pad_size = 0

            if h_pad_size > 0:
                hx_pad_size = h_pad_size * self.patch_size[1]

                H += h_pad_size
                x = F.pad(x, (0, 0, 0, hx_pad_size))
                vace_context = F.pad(vace_context, (0, 0, 0, hx_pad_size))

        S = H * W
        base_size = round(S**0.5)
        resolution_sq = (height[0].item() * width[0].item()) ** 0.5
        scale = resolution_sq / self.input_sq_size
        pos_emb = self.pos_embed(x, H, W, scale=scale, base_size=base_size)

        t = self.t_embedder(timestep, dtype=x.dtype)  # [B, C]
        fps = self.fps_embedder(fps.unsqueeze(1), B)
        t = t + fps
        t_mlp = self.t_block(t)
        t0 = t0_mlp = None
        if x_mask is not None:
            t0_timestep = torch.zeros_like(timestep)
            t0 = self.t_embedder(t0_timestep, dtype=x.dtype)
            t0 = t0 + fps
            t0_mlp = self.t_block(t0)

        if self.config.skip_y_embedder:
            y_lens = mask
            if isinstance(y_lens, torch.Tensor):
                y_lens = y_lens.long().tolist()
        else:
            y, y_lens = self.encode_text(y, mask, uncond_prob=text_uncond_prob)
            if y_null is not None:
                y_null, _ = self.encode_text(y_null, mask, uncond_prob=text_uncond_prob)

        # Checkpoint channel order is noisy latents followed by the clean condition.
        x = self.x_embedder(torch.cat([x, vace_context], dim=1))  # [B, N, C]

        if mask_index is not None:
            x = x + self.x_embedder_cond(cond) + self.x_embedder_cond_mask(cond_mask)

        x = rearrange(x, "B (T S) C -> B T S C", T=T, S=S)
        x = x + pos_emb

        if self.enable_sequence_parallelism:
            x = split_forward_gather_backward(x, get_sequence_parallel_group(), dim=2, grad_scale="down")
            S = S // dist.get_world_size(get_sequence_parallel_group())
            H = H // dist.get_world_size(get_sequence_parallel_group())

        x = rearrange(x, "B T S C -> B (T S) C", T=T, S=S)

        if not self.skip_temporal:
            for spatial_block, temporal_block in zip(self.spatial_blocks, self.temporal_blocks):
                x = auto_grad_checkpoint(
                    spatial_block,
                    x,
                    y,
                    t_mlp,
                    y_lens,
                    x_mask,
                    t0_mlp,
                    T,
                    S,
                    H,
                    W,
                    scale,
                    mask_index=mask_index,
                    y_null=y_null,
                )
                x = auto_grad_checkpoint(
                    temporal_block,
                    x,
                    y,
                    t_mlp,
                    y_lens,
                    x_mask,
                    t0_mlp,
                    T,
                    S,
                    H,
                    W,
                    scale,
                    mask_index=mask_index,
                    y_null=y_null,
                )
        else:
            for spatial_block in self.spatial_blocks:
                x = auto_grad_checkpoint(
                    spatial_block,
                    x,
                    y,
                    t_mlp,
                    y_lens,
                    x_mask,
                    t0_mlp,
                    T,
                    S,
                    H,
                    W,
                    scale,
                    mask_index=mask_index,
                    y_null=y_null,
                )

        if self.enable_sequence_parallelism:
            x = rearrange(x, "B (T S) C -> B T S C", T=T, S=S)
            x = gather_forward_split_backward(x, get_sequence_parallel_group(), dim=2, grad_scale="up")
            S = S * dist.get_world_size(get_sequence_parallel_group())
            H = H * dist.get_world_size(get_sequence_parallel_group())
            x = rearrange(x, "B T S C -> B (T S) C", T=T, S=S)

        x = self.final_layer(x, t, x_mask, t0, T, S)
        x = self.unpatchify(x, T, H, W, Tx, Hx, Wx)

        x = x.to(torch.float32)
        return x

    def unpatchify(self, x, N_t, N_h, N_w, R_t, R_h, R_w):
        """
        Args:
            x (torch.Tensor): of shape [B, N, C]

        Return:
            x (torch.Tensor): of shape [B, C_out, T, H, W]
        """

        T_p, H_p, W_p = self.patch_size
        x = rearrange(
            x,
            "B (N_t N_h N_w) (T_p H_p W_p C_out) -> B C_out (N_t T_p) (N_h H_p) (N_w W_p)",
            N_t=N_t,
            N_h=N_h,
            N_w=N_w,
            T_p=T_p,
            H_p=H_p,
            W_p=W_p,
            C_out=self.out_channels,
        )
        x = x[:, :, :R_t, :R_h, :R_w]
        return x


@MODELS.register_module("STDiT3-VACE-FULL-XL/2")
def STDiT3_VACE_FULL_XL_2(from_pretrained=None, **kwargs):
    force_huggingface = kwargs.pop("force_huggingface", False)
    adapt_16ch = kwargs.pop("adapt_16ch", False)
    if force_huggingface or from_pretrained is not None and not os.path.exists(from_pretrained):
        model = STDiT3VACEFull.from_pretrained(from_pretrained, **kwargs)
    else:
        config = STDiT3VACEFullConfig(depth=28, hidden_size=1152, patch_size=(1, 2, 2), num_heads=16, **kwargs)
        model = STDiT3VACEFull(config)
        if from_pretrained is not None:
            load_checkpoint(model, from_pretrained, adapt_16ch=adapt_16ch)
    model.expand_vace_input_embedder()
    return model
