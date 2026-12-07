"""Adapted from PixelDistill inference commit 819d8ce, by Nizben.

PixelDistill student at inference: Iris-3B (frozen, bf16) plus the distilled LoRA, a 4-step pixel generator at 1024 x 1024.

A checkpoint (ema_*.pt) holds only the LoRA: {"lora": {name: tensor}, "rank", "alpha", "targets", "grid"}.
Sampling (Iris's conventions): sigma = 1 is noise, x = (1 - sigma) x0 + sigma eps, model time 1000 sigma, velocity v = eps - x0, so
x0 = x - sigma v. Each step predicts x0; the next step re-noises it with fresh noise to the next sigma of the grid; the output is the
last x0. One CUDA generator per image draws its initial noise and every re-noising.
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

TARGETS = ("qkv_x", "qkv_y", "q_proj_x", "k_proj_x", "v_proj_x", "q_proj_y", "k_proj_y", "v_proj_y", "proj_x", "proj_y",
           "qkv", "q_proj", "k_proj", "v_proj", "attn_proj", "compress", "expand")   # the Linear layers that carry the LoRA


class LoRALinear(nn.Module):
    """A frozen Linear plus the low-rank update scale * B A (fp32 weights, cast to the activation dtype)."""

    def __init__(self, base, r, alpha):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device), requires_grad=False)
        self.lora_B = nn.Parameter(torch.empty(base.out_features, r, device=base.weight.device), requires_grad=False)

    def forward(self, x):
        y = self.base(x)
        return y + self.scale * F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))


class IrisStudent:
    def __init__(self, ckpt, iris="speridlabs/iris-3b", device="cuda"):
        import iris3b.text  # noqa: F401  (registers the text encoder)
        from iris3b.config import inference_config
        from iris3b.models.dit import IrisDiT
        from iris3b.registry import TEXT_ENCODERS
        from iris3b.sampling import load_for_inference

        if not os.path.isdir(iris):
            from huggingface_hub import snapshot_download
            iris = snapshot_download(iris, ignore_patterns=["depth/*", "upscaler/*", "turbo/*"])
        raw, weights = load_for_inference(iris)
        cfg = inference_config(raw, [])
        with torch.device("meta"):
            tf = IrisDiT(cfg.model)
        tf.load_state_dict(weights, strict=True, assign=True)
        self.tf = tf.to(device, torch.bfloat16).requires_grad_(False)

        c = torch.load(ckpt, map_location="cpu", weights_only=True)
        assert c["targets"] == "narrow", f"unsupported LoRA targets {c['targets']}"
        for name, mod in list(self.tf.named_modules()):
            parent, _, leaf = name.rpartition(".")
            if isinstance(mod, nn.Linear) and leaf in TARGETS:
                setattr(self.tf.get_submodule(parent), leaf, LoRALinear(mod, c["rank"], c["alpha"]))
        missing, unexpected = self.tf.load_state_dict({k: v.to(device) for k, v in c["lora"].items()}, strict=False)
        assert not unexpected and not any("lora_" in k for k in missing), "checkpoint LoRA does not match the model"
        self.tf.eval()

        self.text = TEXT_ENCODERS.build(cfg.text_encoder.name, cfg.text_encoder, device=device)
        self.grid, self.channels, self.device = c["grid"], cfg.model.in_channels, device

    @torch.no_grad()
    def __call__(self, prompts, seeds, *, source=None, steps=None):
        """One 1024 x 1024 image per (prompt, seed), as uint8 arrays (N, H, W, 3)."""
        gens = [torch.Generator(device=self.device).manual_seed(s) for s in seeds]
        x = torch.cat([torch.randn(1, self.channels, 1024, 1024, generator=g, device=self.device) for g in gens])
        grid = self.grid
        if source is not None:
            # Start from the crop noised at a distilled grid point. Skip the
            # near-pure-noise entry so even the strongest edit retains a crop signal.
            if steps is None or not 1 <= steps <= len(grid) - 2:
                raise ValueError(f"Choose 1–{len(grid) - 2} PixelDistill refinement steps")
            grid = grid[-(steps + 1):]
            source = source.to(device=self.device, dtype=x.dtype)
            x = (1 - grid[0]) * source + grid[0] * x
        e = self.text.encode(list(prompts))
        y, m = e.embeddings.to(self.device, torch.bfloat16), e.mask.to(self.device)
        for i, s in enumerate(grid[:-1]):
            sigma = torch.full((x.shape[0],), s, device=self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v = self.tf(x.to(torch.bfloat16), (1000.0 * sigma).float(), y, y_mask=m).x.float()
            x0 = x - s * v
            if i < len(grid) - 2:                     # re-noise to the next sigma; the last step's x0 is the image
                t = grid[i + 1]
                eps = torch.cat([torch.randn(1, *x.shape[1:], generator=g, device=self.device) for g in gens])
                x = (1 - t) * x0 + t * eps
        return ((x0.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
