"""ssl_mim_b.py - Phase 3 SSL B: masked image modelling variants on Crop36, first-pass check (S).

    python p3/ssl_mim_b.py --model beit_v2   # beit_v2 beit_3 milan maskdistill maskalign splitmask dbot pixmim
Same protocol as ssl_img.py: pre-training on Crop36 train crops (labels unused), ViT-Tiny style encoder (dim 192,
depth 12, patch 8 -> 8 x 8 tokens), linear probe on frozen features (36 classes); reference the same probe on the
randomly initialised encoder. Pass: pre-training loss decreased and probe accuracy above the reference.
Workshop deviation shared by the distillation-target methods: the CLIP teacher is replaced by the frozen ImageNet
ResNet-18 of p3common.backbone (layer3, 256 x 8 x 8 = one 256-d target per 8 x 8 patch).
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import backbone, common, finish, loss_decreased, make_run, seed  # noqa: E402
from sslkit import ViT, block_mask, extract, linear_probe, norm_pix, patchify, rand_theta, random_mask, warp  # noqa

NOTES = {
    "beit_v2": "BEiT v2 (Peng et al. 2022): blockwise masking 40 %, predict the semantic visual token of masked "
               "patches; tokenizer = VQ-KD reduced to a k-means codebook (512) of the teacher's patch features",
    "beit_3": "BEiT-3 (Wang et al. 2023) vision branch: Multiway transformer blocks (shared self-attention, a "
              "vision-expert FFN; the language / vision-language experts unused without text) trained with the "
              "BEiT v2 masked-token objective (block mask 40 %)",
    "milan": "MILAN (Hou et al. 2022): MAE-style encoder on 25 % visible patches chosen by semantic-aware sampling "
             "(teacher feature norm as saliency, kept with probability ~ saliency), prompting decoder (frozen "
             "encoder outputs as prompts, mask tokens updated), target = normalised teacher features, cosine loss",
    "maskdistill": "MaskDistill (Peng et al. 2022): mask-token encoder (block mask 40 %), a linear head regresses "
                   "the layer-normalised teacher features of masked patches, smooth L1",
    "maskalign": "MaskAlign (Xue et al. 2023): student sees only 30 % visible patches (no reconstruction); dynamic "
                 "alignment - adapters on the last 4 student blocks, learned softmax weights - aligned to the "
                 "teacher features of the visible patches (cosine)",
    "splitmask": "SplitMask (El-Nouby et al. 2021): patches split into two random disjoint halves; each half alone "
                 "through the encoder; a shared decoder predicts the other half's normalised pixels; InfoNCE "
                 "(T 0.2) between the two halves' pooled features",
    "dbot": "dBOT (Liu et al. 2022): MIM with bootstrapped teachers - 3 stages; stage 1 teacher = a randomly "
            "initialised encoder, each later teacher = the previous student, the student re-initialised each "
            "stage; target = teacher's layer-normalised full-image features at masked patches (random mask 65 %)",
    "pixmim": "PixMIM (Liu et al. 2023): MAE (75 % masked, 2-block decoder) with low-frequency targets "
              "(Gaussian-blurred pixels, sigma 1) and a simple resize crop (scale 0.8-1.0) instead of RandomResizedCrop",
}
TEACH = ("beit_v2", "beit_3", "milan", "maskdistill", "maskalign")


class MultiwayViT(ViT):
    """BEiT-3 style block: shared attention, modality-expert FFN (only the vision expert used)."""

    def __init__(self):
        super().__init__()
        self.vis_ffn = nn.ModuleList([nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 768), nn.GELU(),
                                                    nn.Linear(768, 192)) for _ in range(len(self.blocks))])
        for b in self.blocks:
            b.linear1.requires_grad_(False)
            b.linear2.requires_grad_(False)

    def forward(self, x, mask=None, keep=None, all_layers=False):
        t = self.tokens(x)
        if mask is not None:
            t = torch.where(mask[..., None], self.mask_token.expand_as(t), t)
        t = t + self.pos[:, 1:]
        t = torch.cat([self.cls.expand(len(t), -1, -1) + self.pos[:, :1], t], 1)
        for b, ffn in zip(self.blocks, self.vis_ffn):
            h = b.norm1(t)
            t = t + b.self_attn(h, h, h, need_weights=False)[0]
            t = t + ffn(t)
        return self.norm(t)


class Decoder(nn.Module):
    def __init__(self, out, depth=2, dim=128):
        super().__init__()
        self.inp = nn.Linear(192, dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, 64, dim) * 0.02)
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(dim, 4, 4 * dim, 0.0, "gelu", batch_first=True,
                                                                norm_first=True) for _ in range(depth)])
        self.out = nn.Linear(dim, out)

    def forward(self, vis_tok, keep, prompt=False):
        n = len(vis_tok)
        full = self.mask_token.expand(n, 64, -1).clone()
        v = self.inp(vis_tok)
        full = full.scatter(1, keep[..., None].expand(-1, -1, v.shape[2]), v)
        full = full + self.pos
        if prompt:                                              # MILAN prompting decoder: visible tokens fixed
            vis = torch.zeros(n, 64, 1, device=full.device).scatter(1, keep[..., None], 1.0)
            for b in self.blocks:
                full = vis * full + (1 - vis) * b(full)
        else:
            for b in self.blocks:
                full = b(full)
        return self.out(full)


def keep_from_mask(mask):
    """bool [N, 64] masked -> long [N, K] visible indices (same K for every row)."""
    k = int((~mask[0]).sum())
    return (~mask).float().argsort(1, descending=True)[:, :k].sort(1).values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--max-min", type=float, default=90)
    a = ap.parse_args()
    s = seed()
    rng = np.random.default_rng(s)
    torch.manual_seed(s)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, _ = common.load_crops(dev)
    xtr, ytr = data["train"]
    xte, yte = data["test"]
    m = a.model
    run = make_run(f"sslb_{m}", "SSL_B", "S-train", a.max_min)
    try:
        bb = backbone(dev) if m in TEACH else None
    except OSError as e:
        return finish(run, "blocked", f"teacher weights: {e}"[:200], notes=NOTES[m])

    def tfeat(x):                                                    # [N, 64, 256]
        return bb(x)[2].flatten(2).transpose(1, 2)
    net = (MultiwayViT() if m == "beit_3" else ViT()).to(dev)
    ref_net = copy.deepcopy(net).eval()
    extra = nn.ModuleList()
    if m in ("beit_v2", "beit_3"):
        with torch.no_grad():
            sub = xtr[torch.from_numpy(rng.choice(len(xtr), min(2000, len(xtr)), replace=False)).to(dev)]
            P = torch.cat([tfeat(sub[i:i + 256]) for i in range(0, len(sub), 256)]).reshape(-1, 256)
            P = F.normalize(P, dim=1)
            g = torch.Generator().manual_seed(777)
            C = P[torch.randperm(len(P), generator=g)[:512].to(dev)].clone()
            C = torch.cat([C, P[:512 - len(C)]]) if len(C) < 512 else C
            for _ in range(15):
                asg = (P @ C.T).argmax(1)
                for j in range(512):
                    sel = asg == j
                    if sel.any():
                        C[j] = F.normalize(P[sel].mean(0), dim=0)
        extra.append(nn.Linear(192, 512))
    elif m == "milan":
        extra.append(Decoder(256))
    elif m == "maskdistill":
        extra.append(nn.Linear(192, 256))
    elif m == "maskalign":
        extra.append(nn.ModuleList([nn.Linear(192, 256) for _ in range(4)]))
        alpha = nn.Parameter(torch.zeros(4, device=dev))
    elif m in ("splitmask", "pixmim"):
        extra.append(Decoder(64))
    elif m == "dbot":
        extra.append(nn.Linear(192, 192))
        teacher = copy.deepcopy(net).eval()
    extra = extra.to(dev)

    def make_opt():
        ps = list(net.parameters()) + list(extra.parameters()) + ([alpha] if m == "maskalign" else [])
        o = torch.optim.AdamW([p for p in ps if p.requires_grad], 1.5e-4, weight_decay=0.05)
        return o, torch.optim.lr_scheduler.LambdaLR(o, lambda i: min(1.0, (i + 1) / 200)), ps
    opt, sched, params = make_opt()
    blur = torch.tensor([1., 4., 6., 4., 1.], device=dev)
    blur = (blur[:, None] * blur[None]) / 256
    stage_len = a.steps // 3
    step = 0
    for step in range(a.steps):
        if m == "dbot" and step > 0 and step % stage_len == 0 and step // stage_len < 3:
            teacher = copy.deepcopy(net).eval()                       # bootstrap: previous student -> teacher
            net = ViT().to(dev)
            extra = nn.ModuleList([nn.Linear(192, 192)]).to(dev)
            opt, sched, params = make_opt()
        x = xtr[torch.from_numpy(rng.choice(len(xtr), a.bs, replace=False)).to(dev)]
        n = len(x)
        scale = (0.8, 1.0) if m == "pixmim" else (0.6, 1.0)
        x = warp(x, rand_theta(n, dev, scale), (64, 64))
        if m in ("beit_v2", "beit_3", "maskdistill"):
            mask = block_mask(n, 8, 8, 0.4, dev, rng)
            out = net(x, mask=mask)[:, 1:]
            with torch.no_grad():
                tf = tfeat(x)
            if m == "maskdistill":
                loss = F.smooth_l1_loss(extra[0](out[mask]), F.layer_norm(tf, (256,))[mask])
            else:
                tgt = (F.normalize(tf, dim=2) @ C.T).argmax(2)
                loss = F.cross_entropy(extra[0](out[mask]), tgt[mask])
        elif m == "milan":
            with torch.no_grad():
                tf = tfeat(x)
                sal = tf.norm(dim=2)
                sal = sal / sal.sum(1, keepdim=True)
                keep = torch.multinomial(sal, 16).sort(1).values
                mask = torch.ones(n, 64, dtype=torch.bool, device=dev).scatter(1, keep, False)
            vt = net(x, keep=keep)[:, 1:]
            pred = extra[0](vt, keep, prompt=True)
            loss = (1 - F.cosine_similarity(pred[mask], F.layer_norm(tf, (256,))[mask], dim=1)).mean()
        elif m == "maskalign":
            keep = torch.rand(n, 64, device=dev).argsort(1)[:, :19].sort(1).values
            t = net.tokens(x) + net.pos[:, 1:]
            t = torch.gather(t, 1, keep[..., None].expand(-1, -1, 192))
            t = torch.cat([net.cls.expand(n, -1, -1) + net.pos[:, :1], t], 1)
            outs = []
            for b in net.blocks:
                t = b(t)
                outs.append(t)
            w = F.softmax(alpha, 0)
            pred = sum(w[k] * extra[0][k](net.norm(outs[-4 + k])[:, 1:]) for k in range(4))
            with torch.no_grad():
                tv = torch.gather(F.layer_norm(tfeat(x), (256,)), 1, keep[..., None].expand(-1, -1, 256))
            loss = (1 - F.cosine_similarity(pred, tv, dim=2)).mean()
        elif m == "splitmask":
            perm = torch.rand(n, 64, device=dev).argsort(1)
            ka, kb = perm[:, :32].sort(1).values, perm[:, 32:].sort(1).values
            tgt = norm_pix(patchify(x, 8))
            ta, tb = net(x, keep=ka), net(x, keep=kb)
            pa, pb = extra[0](ta[:, 1:], ka), extra[0](tb[:, 1:], kb)
            ma = torch.ones(n, 64, dtype=torch.bool, device=dev).scatter(1, ka, False)        # positions of b
            rec = F.mse_loss(pa[ma], tgt[ma]) + F.mse_loss(pb[~ma], tgt[~ma])
            za, zb = F.normalize(ta[:, 1:].mean(1), dim=1), F.normalize(tb[:, 1:].mean(1), dim=1)
            logits = za @ zb.T / 0.2
            lab = torch.arange(n, device=dev)
            loss = rec + 0.5 * (F.cross_entropy(logits, lab) + F.cross_entropy(logits.T, lab))
        elif m == "dbot":
            mask = random_mask(n, 64, 0.65, dev)
            out = net(x, mask=mask)[:, 1:]
            with torch.no_grad():
                tgt = F.layer_norm(teacher(x)[:, 1:], (192,))
            loss = F.smooth_l1_loss(extra[0](out[mask]), tgt[mask])
        else:                                                                              # pixmim
            mask = random_mask(n, 64, 0.75, dev)
            keep = keep_from_mask(mask)
            vt = net(x, keep=keep)[:, 1:]
            pred = extra[0](vt, keep)
            low = F.conv2d(x, blur[None, None], padding=2)
            loss = F.mse_loss(pred[mask], norm_pix(patchify(low, 8))[mask])
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 3.0)
        opt.step()
        sched.step()
        if step % 25 == 0:
            run.log(step, loss=loss.item())
        if run.out_of_time():
            run.log(step, stopped="time cap")
            break
    net.eval()
    ftr, fte = extract(net.features, xtr), extract(net.features, xte)
    acc = linear_probe(ftr, ytr, fte, yte, 36)
    ref = linear_probe(extract(ref_net.features, xtr), ytr, extract(ref_net.features, xte), yte, 36)
    conv = loss_decreased(run)
    if m == "dbot":                                             # the loss restarts per stage: compare within stage 3
        import json
        pts = [json.loads(line) for line in open(run.dir / "curve.jsonl") if '"loss"' in line]
        last = [p_["loss"] for p_ in pts if p_["step"] >= 2 * stage_len]
        if len(last) >= 10:
            k = max(1, len(last) // 10)
            f0, f1 = np.mean(last[:k]), np.mean(last[-k:])
            conv = f1 < f0 - abs(f0) * 0.1
    ok = conv and acc > ref
    reason = "converged, probe above random-init" if ok else ("no loss decrease" if not conv else
                                                              "probe not above random-init")
    finish(run, "pass" if ok else "fail", reason, "linear-probe top-1 (36 classes)", acc, ref,
           NOTES[m] + f"; pre-training {step + 1} steps x {a.bs} crops; probe on {len(xtr)} / {len(xte)} crops"
           + ("; loss-decrease rule applied within stage 3 (losses restart per stage)" if m == "dbot" else ""))


if __name__ == "__main__":
    main()
