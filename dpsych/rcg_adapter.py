"""Pretrained RCG representation diffusion model (Li, Katabi & He 2024, "Return of Unconditional Generation",
arXiv 2312.03701; code github.com/LTH14/rcg, kept outside this repo): an UNCONDITIONAL diffusion model (RDM, SimpleMLP,
12 blocks, width 1536) over 256-d MoCo v3 ViT-B representations of ImageNet photographs, trained without labels.
Exposed through the dccg interface (dpsych/zw_core.py): model(x_t, t).sample = eps, scheduler.alphas_cumprod.

Faithful to RCG's code (rdm/models/diffusion/ddpm.py, RDM.get_input; config mocov3vitb_simplemlp_l12_w1536.yaml):
  image in [0, 1] -> ImageNet mean/std -> bicubic to 224 -> MoCo v3 ViT-B forward_features (CLS token after the final
  norm) -> MoCo projection head (3-layer MLP to 256) -> per-sample standardisation (rep - mean) / std over the 256 dims.
  Schedule: LDM 'linear' (betas linear in sqrt between 0.0015 and 0.0195), 1000 steps. Parameterisation x0: the network
  predicts x0, so eps = (x_t - sqrt(ab) x0_hat) / sqrt(1 - ab). use_context is False in the config (unconditional).
Our deviation: current timm (RCG pins 0.3.2, incompatible with torch 2); forward_features of 0.3.2 returned the
normalised CLS token, which we take explicitly ([:, 0]).
"""
from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

RCG_CODE = "/coc/flash10/ksingara3/data/pretrained/rcg_code"
RDM_CKPT = "/coc/flash10/ksingara3/data/pretrained/rcg_ckpt/rdm_mocov3vitb_uncond.pth"
MOCO_CKPT = "/coc/flash10/ksingara3/data/pretrained/rcg_ckpt/mocov3_vitb.pth.tar"


def _shim_timm():
    import timm.layers as tl
    import timm.models as tm
    if "timm.models.layers.helpers" not in sys.modules:
        helpers = types.ModuleType("timm.models.layers.helpers")
        helpers.to_2tuple = tl.to_2tuple
        sys.modules["timm.models.layers.helpers"] = helpers
    if not hasattr(tm, "layers"):
        tm.layers = tl


def build_mlp(num_layers, input_dim, mlp_dim, output_dim, last_bn=True):  # copied from RCG models_pretrained_enc.py
    mlp = []
    for l in range(num_layers):
        dim1 = input_dim if l == 0 else mlp_dim
        dim2 = output_dim if l == num_layers - 1 else mlp_dim
        mlp.append(nn.Linear(dim1, dim2, bias=False))
        if l < num_layers - 1:
            mlp.append(nn.BatchNorm1d(dim2))
            mlp.append(nn.ReLU(inplace=True))
        elif last_bn:
            mlp.append(nn.BatchNorm1d(dim2, affine=False))
    return nn.Sequential(*mlp)


def _sub(sd, prefix):
    return {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}


def load_rcg(device, verbose=True):
    _shim_timm()
    if RCG_CODE not in sys.path:
        sys.path.insert(0, RCG_CODE)
    import pretrained_enc.moco_v3.vits as moco_vits
    from rdm.modules.diffusionmodules.latentmlp import SimpleMLP

    ck = torch.load(RDM_CKPT, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck.get("model", ck))
    if verbose:
        heads = sorted({k.split(".")[0] for k in sd})
        print("RDM checkpoint top-level keys:", heads, "| n tensors", len(sd), flush=True)
    mlp = SimpleMLP(in_channels=256, time_embed_dim=256, model_channels=1536, bottleneck_channels=1536,
                    out_channels=256, num_res_blocks=12)
    ema = _sub(sd, "model_ema.")
    if ema:  # LDM LitEma stores names without dots; map them onto the module's parameter names
        named = {k.replace(".", ""): k for k in _sub(sd, "model.diffusion_model.")}
        ema_sd = {named[k[len("diffusion_model"):]]: v for k, v in ema.items()
                  if k.startswith("diffusion_model") and k[len("diffusion_model"):] in named}
        missing = mlp.load_state_dict(ema_sd, strict=False)
        src = "EMA"
    else:
        missing = mlp.load_state_dict(_sub(sd, "model.diffusion_model."), strict=False)
        src = "raw"
    if verbose:
        print(f"SimpleMLP weights: {src}; missing {len(missing.missing_keys)} unexpected {len(missing.unexpected_keys)}",
              flush=True)
    assert not missing.missing_keys, missing.missing_keys[:5]

    enc = moco_vits.vit_base()
    hidden = enc.head.weight.shape[1]
    del enc.head
    enc.head = build_mlp(3, hidden, 4096, 256)
    esd = _sub(sd, "pretrained_encoder.")
    if not esd:  # fall back to the MoCo v3 release, renamed exactly as RCG's load_pretrained_moco does
        msd = torch.load(MOCO_CKPT, map_location="cpu", weights_only=False)["state_dict"]
        esd = {}
        for k, v in msd.items():
            if k.startswith("module.base_encoder."):
                nk = k[len("module.base_encoder."):]
                nk = nk.replace("norm13", "norm1").replace("fc13", "fc1").replace("norm14", "norm2").replace("fc14", "fc2")
                esd[nk] = v
    m2 = enc.load_state_dict(esd, strict=False)
    if verbose:
        print(f"MoCo v3 encoder: missing {len(m2.missing_keys)} unexpected {len(m2.unexpected_keys)}", flush=True)
    assert not m2.missing_keys, m2.missing_keys[:5]

    betas = torch.linspace(0.0015 ** 0.5, 0.0195 ** 0.5, 1000, dtype=torch.float64) ** 2
    ac = torch.cumprod(1.0 - betas, 0).float()
    return RdmEps(mlp.to(device).eval().requires_grad_(False), ac), enc.to(device).eval().requires_grad_(False)


class RdmEps(nn.Module):
    def __init__(self, mlp, alphas_cumprod):
        super().__init__()
        self.mlp = mlp
        self.scheduler = SimpleNamespace(alphas_cumprod=alphas_cumprod)

    def forward(self, x_t, t):
        t = t.reshape(-1).to(x_t.device)
        if t.numel() == 1:
            t = t.expand(x_t.shape[0])
        ab = self.scheduler.alphas_cumprod.to(x_t.device)[t].view(-1, 1, 1, 1)
        x0 = self.mlp(x_t, t, context=torch.zeros(x_t.shape[0], 1, 512, device=x_t.device)).float().reshape(x_t.shape)
        return SimpleNamespace(sample=(x_t - torch.sqrt(ab) * x0) / torch.sqrt(1 - ab))


@torch.no_grad()
def rcg_reps(enc, photos_uint8_nhwc, device, batch=64):
    """RCG RDM.get_input: [0,1] pixels -> ImageNet norm -> 224 bicubic -> CLS -> projection -> per-sample standardise."""
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    out = []
    for i in range(0, len(photos_uint8_nhwc), batch):
        x = torch.from_numpy(np.ascontiguousarray(photos_uint8_nhwc[i:i + batch])).permute(0, 3, 1, 2).float().to(device) / 255
        x = torch.nn.functional.interpolate((x - mean) / std, 224, mode="bicubic", align_corners=False)
        f = enc.forward_features(x)
        f = f[:, 0] if f.dim() == 3 else f
        r = enc.head(f)
        r = (r - r.mean(1, keepdim=True)) / r.std(1, keepdim=True)
        out.append(r)
    return torch.cat(out)[:, :, None, None]
