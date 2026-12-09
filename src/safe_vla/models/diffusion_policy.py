"""Language-conditioned Visuomotor Diffusion Policy with ResNet-18 FiLM + SpatialSoftmax."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from safe_vla.models.text_encoder import InstructionEncoder


@dataclass(frozen=True)
class DiffusionPolicyConfig:
    """Architecture and diffusion schedule configuration."""

    image_size: int = 96
    state_dim: int = 10
    action_dim: int = 7
    action_horizon: int = 16
    num_train_timesteps: int = 100
    num_inference_steps: int = 10
    vision_feature_dim: int = 64
    text_dim: int = 64
    hidden_dim: int = 160
    pretrained_vision: bool = False


class SpatialSoftmax(nn.Module):
    """Differentiable 2D spatial expectation pooling converting feature maps to (x, y) keypoints."""

    def __init__(self, height: int, width: int) -> None:
        super().__init__()
        pos_y, pos_x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height),
            torch.linspace(-1.0, 1.0, width),
            indexing="ij",
        )
        self.register_buffer("pos_x", pos_x.reshape(-1), persistent=False)
        self.register_buffer("pos_y", pos_y.reshape(-1), persistent=False)

    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        """Map ``(B, C, H, W)`` to ``(B, 2*C)`` normalized keypoint coordinates."""
        b, c, h, w = feature_map.shape
        softmax_attn = F.softmax(feature_map.reshape(b, c, h * w), dim=-1)
        pos_x = self.pos_x
        pos_y = self.pos_y
        assert isinstance(pos_x, torch.Tensor) and isinstance(pos_y, torch.Tensor)
        exp_x = torch.sum(softmax_attn * pos_x, dim=-1)
        exp_y = torch.sum(softmax_attn * pos_y, dim=-1)
        return torch.cat([exp_x, exp_y], dim=-1)


class VisionFiLMEncoder(nn.Module):
    """Dual-mode (ResNet-18 or ConvNet) encoder with pre-pooling Language FiLM conditioning."""

    def __init__(
        self,
        image_size: int,
        feature_dim: int,
        text_dim: int,
        pretrained_vision: bool = False,
    ) -> None:
        super().__init__()
        self.register_buffer(
            "img_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "img_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
            persistent=False,
        )

        if pretrained_vision:
            backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
            # Stop after layer2 so 96x96 maps to (B, 128, 12, 12) preserving spatial detail
            self.backbone = nn.Sequential(
                backbone.conv1,
                backbone.bn1,
                backbone.relu,
                backbone.maxpool,
                backbone.layer1,
                backbone.layer2,
            )
            spatial_size = math.ceil(image_size / 8)
        else:
            self.backbone = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
                nn.GroupNorm(4, 32),
                nn.Mish(),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, 64),
                nn.Mish(),
                nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, 128),
                nn.Mish(),
            )
            spatial_size = math.ceil(math.ceil(math.ceil(image_size / 2) / 2) / 2)

        self.text_film = nn.Linear(text_dim, 128 * 2)
        self.reduce_conv = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1),
            nn.GroupNorm(8, 64),
            nn.Mish(),
        )
        self.spatial_softmax = SpatialSoftmax(spatial_size, spatial_size)
        self.proj = nn.Sequential(
            nn.Linear(64 * 2, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.Mish(),
        )

    def forward(self, image: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, 3, H, W)`` RGB modulated by ``(B, text_dim)`` before SpatialSoftmax."""
        img_mean = self.img_mean
        img_std = self.img_std
        assert isinstance(img_mean, torch.Tensor) and isinstance(img_std, torch.Tensor)
        normed = (image - img_mean) / img_std

        feats = self.backbone(normed)
        gamma, beta = self.text_film(text_emb).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
        modulated = feats * (1.0 + gamma) + beta
        reduced = self.reduce_conv(modulated)
        keypoints = self.spatial_softmax(reduced)
        out: torch.Tensor = self.proj(keypoints)
        return out


class SinusoidalPosEmb(nn.Module):
    """Standard sinusoidal diffusion timestep embedding."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self._dim = dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """Embed integer/float timesteps ``(B,)`` into ``(B, dim)``."""
        half_dim = self._dim // 2
        freq_scale = math.log(10000.0) / max(1, half_dim - 1)
        freqs = torch.exp(
            torch.arange(half_dim, device=timesteps.device, dtype=torch.float32) * -freq_scale
        )
        args = timesteps.float()[:, None] * freqs[None, :]
        emb = torch.cat([args.sin(), args.cos()], dim=-1)
        if self._dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class ConditionalResBlock1D(nn.Module):
    """1D temporal residual block with FiLM conditioning on observation + timestep."""

    def __init__(self, channels: int, cond_dim: int) -> None:
        super().__init__()
        groups = min(8, channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.film = nn.Linear(cond_dim, channels * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Apply FiLM-modulated 1D residual block over ``(B, C, H)``."""
        gamma_beta = self.film(cond).unsqueeze(-1)
        gamma, beta = gamma_beta.chunk(2, dim=1)

        h = F.mish(self.norm1(self.conv1(x)))
        h = h * (1.0 + gamma) + beta
        h = F.mish(self.norm2(self.conv2(h)))
        return x + h


class VisuomotorDiffusionPolicy(nn.Module):
    """DDPM/DDIM action-chunking VLA conditioned on dual RGB, language, and proprioception."""

    def __init__(self, config: DiffusionPolicyConfig) -> None:
        super().__init__()
        self.cfg = config

        self.text_encoder = InstructionEncoder(text_dim=config.text_dim)
        self.overhead_encoder = VisionFiLMEncoder(
            config.image_size,
            config.vision_feature_dim,
            text_dim=config.text_dim,
            pretrained_vision=config.pretrained_vision,
        )
        self.wrist_encoder = VisionFiLMEncoder(
            config.image_size,
            config.vision_feature_dim,
            text_dim=config.text_dim,
            pretrained_vision=config.pretrained_vision,
        )

        obs_dim = config.vision_feature_dim * 2 + config.text_dim + config.state_dim
        time_dim = 64
        cond_dim = config.hidden_dim

        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.Mish(),
        )
        self.cond_proj = nn.Sequential(
            nn.Linear(obs_dim + time_dim, cond_dim),
            nn.Mish(),
            nn.Linear(cond_dim, cond_dim),
            nn.Mish(),
        )

        self.in_conv = nn.Conv1d(config.action_dim, config.hidden_dim, kernel_size=3, padding=1)
        self.res_blocks = nn.ModuleList(
            [ConditionalResBlock1D(config.hidden_dim, cond_dim) for _ in range(4)]
        )
        self.out_conv = nn.Conv1d(config.hidden_dim, config.action_dim, kernel_size=1)

        betas = self._cosine_beta_schedule(config.num_train_timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas, persistent=False)
        self.register_buffer("alphas_cumprod", alphas_cumprod, persistent=False)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod), persistent=False)
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod), persistent=False
        )

    @staticmethod
    def _cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1.0 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 1e-4, 0.999).float()

    def encode_observations(
        self,
        overhead_rgb: torch.Tensor,
        wrist_rgb: torch.Tensor,
        state: torch.Tensor,
        token_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Fuse language-modulated dual RGB features, text embedding, and proprioceptive state."""
        text_emb = self.text_encoder(token_ids)
        f_over = self.overhead_encoder(overhead_rgb, text_emb)
        f_wrist = self.wrist_encoder(wrist_rgb, text_emb)
        return torch.cat([f_over, f_wrist, text_emb, state], dim=-1)

    def predict_noise(
        self,
        noisy_actions: torch.Tensor,
        timesteps: torch.Tensor,
        obs_cond: torch.Tensor,
    ) -> torch.Tensor:
        """Predict added Gaussian noise epsilon given noisy action chunk ``(B, H, A)``."""
        t_emb = self.time_mlp(timesteps)
        cond = self.cond_proj(torch.cat([obs_cond, t_emb], dim=-1))

        x = self.in_conv(noisy_actions.transpose(1, 2))
        for block in self.res_blocks:
            x = block(x, cond)
        eps: torch.Tensor = self.out_conv(x).transpose(1, 2)
        return eps

    def compute_loss(
        self,
        overhead_rgb: torch.Tensor,
        wrist_rgb: torch.Tensor,
        state: torch.Tensor,
        token_ids: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """Compute MSE noise-prediction objective on a training mini-batch."""
        bsz = actions.shape[0]
        device = actions.device
        timesteps = torch.randint(
            0, self.cfg.num_train_timesteps, (bsz,), device=device, dtype=torch.long
        )
        noise = torch.randn_like(actions)

        sqrt_a = self.sqrt_alphas_cumprod
        sqrt_1ma = self.sqrt_one_minus_alphas_cumprod
        assert isinstance(sqrt_a, torch.Tensor) and isinstance(sqrt_1ma, torch.Tensor)

        c1 = sqrt_a[timesteps][:, None, None]
        c2 = sqrt_1ma[timesteps][:, None, None]
        noisy_actions = c1 * actions + c2 * noise

        obs_cond = self.encode_observations(overhead_rgb, wrist_rgb, state, token_ids)
        pred_noise = self.predict_noise(noisy_actions, timesteps, obs_cond)
        return F.mse_loss(pred_noise, noise)

    @torch.no_grad()
    def predict_action_chunk(
        self,
        overhead_rgb: torch.Tensor,
        wrist_rgb: torch.Tensor,
        state: torch.Tensor,
        token_ids: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample an action chunk ``(B, H, A)`` via deterministic DDIM denoising."""
        bsz = state.shape[0]
        device = state.device
        obs_cond = self.encode_observations(overhead_rgb, wrist_rgb, state, token_ids)

        sample = torch.randn(
            (bsz, self.cfg.action_horizon, self.cfg.action_dim),
            device=device,
            dtype=state.dtype,
            generator=generator,
        )

        alphas_cumprod = self.alphas_cumprod
        assert isinstance(alphas_cumprod, torch.Tensor)

        step_indices = torch.linspace(
            self.cfg.num_train_timesteps - 1,
            0,
            self.cfg.num_inference_steps,
            device=device,
        ).long()

        for i, t_curr in enumerate(step_indices):
            t_batch = t_curr.expand(bsz)
            pred_eps = self.predict_noise(sample, t_batch, obs_cond)

            alpha_bar_t = alphas_cumprod[t_curr]
            pred_x0 = (sample - torch.sqrt(1.0 - alpha_bar_t) * pred_eps) / torch.sqrt(alpha_bar_t)
            pred_x0 = torch.clamp(pred_x0, -3.5, 3.5)

            if i == len(step_indices) - 1:
                sample = pred_x0
            else:
                t_next = step_indices[i + 1]
                alpha_bar_next = alphas_cumprod[t_next]
                sample = (
                    torch.sqrt(alpha_bar_next) * pred_x0
                    + torch.sqrt(1.0 - alpha_bar_next) * pred_eps
                )
        return sample
