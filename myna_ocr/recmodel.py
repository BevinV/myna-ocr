"""The line recognizer.  A small CNN reads the line crop, 1D convolution blocks and windowed attention
read its frames, and a CTC head classifies them.  ComposedHead lets one small head cover thousands of
classes: the first n_free classes keep a learned prototype each; every other class's prototype is composed
from three small shared tables (its script, its visual family and its member index) plus nothing per class
but a bias.  AuxDecoder is a training-only attention decoder (joint CTC / attention training).
"""
from __future__ import annotations

import math
import unicodedata

import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaleNorm2d(nn.Module):
    """BatchNorm2d without the shift: x * weight / rms, the batch's second moment
    over the lines' own columns while training, a running one in eval.  Zero stays
    zero, so a batch's padding stays zero through the 2D stages with no mask."""

    frac = 1.0  # training: fraction of the batch's columns inside its lines (Recognizer.features)

    def __init__(self, c, momentum=0.1, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.register_buffer("running_ms", torch.ones(c))
        self.momentum, self.eps = momentum, eps

    def forward(self, x):
        if self.training:
            ms = x.float().pow(2).mean((0, 2, 3)) / ScaleNorm2d.frac  # the padding adds only zeros
            with torch.no_grad():
                self.running_ms.lerp_(ms.detach(), self.momentum)
        else:
            ms = self.running_ms
        return x * (self.weight * torch.rsqrt(ms + self.eps)).to(x.dtype)[:, None, None]


def bn_act(c, act=True, dim=2):
    """The norm (ScaleNorm2d in the 2D stages, BatchNorm1d in the 1D blocks), then ReLU unless act=False."""
    bn = ScaleNorm2d(c) if dim == 2 else nn.BatchNorm1d(c)
    return nn.Sequential(bn, nn.ReLU()) if act else bn


class Block2d(nn.Module):
    """RepViT-style: depthwise 3x3 token mixer + 1x1 FFN (x2), both residual."""

    def __init__(self, c, ratio=2):
        super().__init__()
        self.dw = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, groups=c, bias=False), bn_act(c, False))
        self.ffn = nn.Sequential(
            nn.Conv2d(c, c * ratio, 1, bias=False), bn_act(c * ratio),
            nn.Conv2d(c * ratio, c, 1, bias=False), bn_act(c, False),
        )

    def forward(self, x):
        x = x + self.dw(x)
        return x + self.ffn(x)


class Down2d(nn.Module):
    """Halve the height only: depthwise 3x3 stride (2,1), then pointwise."""

    def __init__(self, cin, cout):
        super().__init__()
        self.m = nn.Sequential(
            nn.Conv2d(cin, cin, 3, (2, 1), 1, groups=cin, bias=False), bn_act(cin, False),
            nn.Conv2d(cin, cout, 1, bias=False), bn_act(cout),
        )

    def forward(self, x):
        return self.m(x)


class SE1d(nn.Module):
    def __init__(self, c, r=4):
        super().__init__()
        self.f1, self.f2 = nn.Conv1d(c, c // r, 1), nn.Conv1d(c // r, c, 1)

    def forward(self, x, mask):
        s = (x * mask).sum(-1, keepdim=True) / mask.sum(-1, keepdim=True).clamp(min=1)
        return x * torch.sigmoid(self.f2(F.relu(self.f1(s))))


class Block1d(nn.Module):
    def __init__(self, d, k=9, ratio=2, se=False):
        super().__init__()
        self.dw = nn.Sequential(nn.Conv1d(d, d, k, 1, k // 2, groups=d, bias=False), bn_act(d, False, 1))
        self.ffn = nn.Sequential(
            nn.Conv1d(d, d * ratio, 1, bias=False), bn_act(d * ratio, dim=1),
            nn.Conv1d(d * ratio, d, 1, bias=False), bn_act(d, False, 1),
        )
        self.se = SE1d(d) if se else None

    def forward(self, x, mask):
        x = x + self.dw(x)
        y = self.ffn(x)
        if self.se is not None:
            y = self.se(y, mask)
        return x + y


class WindowAttn(nn.Module):
    """Pre-norm block: conv positional encoding, windowed MHSA (optionally
    shifted by half a window), FFN.  Works on [B, T, d] with T padded to a
    multiple of the window, or on a line shorter than one window as it is
    (one window of T frames: the same attention, no padded frames).  Padded
    frames are zeroed first, so the positional conv reads them as zeros."""

    def __init__(self, d, heads=4, window=128, shift=False, ratio=2):
        super().__init__()
        self.h, self.win, self.shift = heads, window, shift
        self.pe = nn.Conv1d(d, d, 9, 1, 4, groups=d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ffn = nn.Sequential(nn.Linear(d, d * ratio), nn.ReLU(), nn.Linear(d * ratio, d))

    def forward(self, x, keep, w=None):  # x [B, T, d], keep [B, T] bool, w: window (default self.win)
        x = x * keep[..., None].to(x.dtype)
        x = x + self.pe(x.transpose(1, 2)).transpose(1, 2)
        B, T, d = x.shape
        w, s = self.win if w is None else w, self.win // 2 if self.shift else 0
        y = self.n1(x)
        k = keep
        if s:
            y, k = torch.roll(y, -s, 1), torch.roll(k, -s, 1)
        nw = T // w
        qkv = self.qkv(y).reshape(B * nw, w, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        bias = (~k.reshape(B * nw, 1, 1, w)).float() * -1e4
        a = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=bias)
        a = self.proj(a.transpose(1, 2).reshape(B, T, d))
        if s:
            a = torch.roll(a, s, 1)
        x = x + a
        return x + self.ffn(self.n2(x))


class ComposedHead(nn.Module):
    """x up frame upsampling + cosine prototype CTC head with a factored blank, whose prototypes for classes
    beyond the first n_free are composed:
        proto[c] = S[script(c)] + A[family(c)] + B[member(c)]       (c >= n_free)
    codes: LongTensor [V, 3] (script, family, member) for every class (rows < n_free unused).
    A per-class logit bias (V floats) lets frequent composed classes win close calls.

    Training: log-probs [B, up * T, V + 1], class 0 = blank.  Inference (infer = True, the exported model):
    decoder outputs, see forward."""

    def __init__(self, d, vocab, codes, n_free, rank=48, up=2, n_script=32, n_family=128, n_member=128):
        super().__init__()
        self.up, self.r = up, rank
        self.norm = nn.LayerNorm(d)
        self.to_q = nn.Linear(d, up * rank)
        self.to_blank = nn.Linear(d, up)
        self.log_scale = nn.Parameter(torch.tensor(math.log(16.0)))
        self.infer = False   # export: decoder outputs instead of the full log-probs
        self.k = 8           # export: 0 greedy (ids, conf); > 0 also the top k classes per frame
        self.sparse = False  # export: top-k only on frames where blank is not near-certain (sparse_topk)
        self.n_free = n_free
        self.free = nn.Parameter(torch.randn(n_free, rank) / math.sqrt(rank))
        self.S = nn.Parameter(torch.randn(n_script, rank) / math.sqrt(rank))
        self.A = nn.Parameter(torch.randn(n_family, rank) / math.sqrt(rank))
        self.Bm = nn.Parameter(torch.randn(n_member, rank) / math.sqrt(rank))
        self.bias = nn.Parameter(torch.zeros(vocab))
        self.register_buffer("codes", codes.long())
        self.folded = None
        self.active = None   # training: LongTensor of class indices (0-based) to score; None = all
        self.accent = None

    def set_accents(self, base_idx, mark_idx):
        """Accent composition (accent_codes): a decomposable letter's prototype also gets a vector of its
        base letter and one per combining mark (o + U+0302 + U+0300 for ồ), shared by every letter that
        carries them; free or composed alike.  Both tables start at zero (a trained head is unchanged
        until they learn); folded away at export like the rest."""
        r = self.S.shape[1]
        self.register_buffer("base_idx", base_idx.long())          # [V] 0 = none, else 1..n_base
        self.register_buffer("mark_idx", mark_idx.long())          # [V, 2] 0 = none, else 1..n_mark
        self.Gb = nn.Parameter(torch.zeros(int(base_idx.max()) + 1, r))
        self.Mk = nn.Parameter(torch.zeros(int(mark_idx.max()) + 1, r))
        self.accent = True

    def prototypes(self):  # [V, r]
        if self.folded is not None:
            return self.folded
        c = self.codes[self.n_free:]
        comp = self.S[c[:, 0]] + self.A[c[:, 1]] + self.Bm[c[:, 2]]
        p = torch.cat([self.free, comp], 0)
        if self.accent:
            p = p + self.Gb[self.base_idx] * (self.base_idx > 0)[:, None] \
                + (self.Mk[self.mark_idx] * (self.mark_idx > 0)[..., None]).sum(1)
        return p

    def fold(self):
        """Freeze the composed prototypes into one [V, r] tensor (export: a constant of the graph).  The
        per-class bias stays a separate term, added to the logits by every decoder."""
        with torch.no_grad():
            self.folded = self.prototypes().clone()

    def forward(self, x):  # [B, T, d]
        B, T, _ = x.shape
        x = self.norm(x)
        q = F.normalize(self.to_q(x).reshape(B, T * self.up, self.r), dim=-1)
        p = F.normalize(self.prototypes(), dim=-1)        # [V, r]
        scale = self.log_scale.exp()
        b = self.to_blank(x).reshape(B, T * self.up)
        if not self.infer:
            bias = self.bias
            if self.active is not None:           # sampled softmax: only these classes (targets remapped)
                p, bias = p[self.active], bias[self.active]
            logits = scale * (q @ p.t()) + bias
            return torch.cat([F.logsigmoid(b)[..., None], F.logsigmoid(-b)[..., None] + logits.log_softmax(-1)], -1)
        if self.k == 0:
            return self.greedy(q, p, scale, b)
        if self.sparse:
            return self.sparse_topk(q, p, scale, b)
        logits = scale * (q @ p.t())
        logits = logits + self.bias
        # log P(c) = logsigmoid(-b) + logit_c - logsumexp(logits), only for the top k.
        # Cosine logits lie in [-scale, scale]: shifting by scale needs no max pass
        # and keeps every exponent <= 0 (safe in fp16).
        # The decoder contract (recognize.py): blank [N] log-probs; topv / topi the k best classes
        # (blank = 0 included) and their log-probs; ids / conf the greedy class.
        lse = scale + (logits - scale).exp().sum(-1, keepdim=True).log()
        topv, topi = logits.topk(self.k, -1)
        topv = F.logsigmoid(-b)[..., None] + topv - lse
        blank = F.logsigmoid(b)
        allv = torch.cat([blank[..., None], topv], -1)
        alli = torch.cat([torch.zeros_like(topi[..., :1]), topi + 1], -1)
        topv, order = allv.topk(self.k, -1)
        topi = alli.gather(-1, order)
        return topi[..., 0], topv[..., 0].exp(), blank, topv, topi

    def greedy(self, q, p, scale, b):
        """Greedy decoder outputs (ids, conf) with class scores only where blank can
        lose: P(blank) >= 1/2 (b >= 0) beats every class, so those frames are blank
        with conf P(blank).  Most frames of a line are blank."""
        B, N = b.shape
        lb = F.logsigmoid(b).reshape(-1)
        # [S] frames a class may win; frame 0 always (ONNX Runtime's ReduceMax fails on S = 0;
        # a frame where blank wins comes out the same either way)
        sel = torch.nonzero((b.reshape(-1) < 0) | (torch.arange(B * N, device=b.device) == 0)).squeeze(1)
        logits = scale * (q.reshape(B * N, self.r)[sel] @ p.t())        # [S, V]
        logits = logits + self.bias
        lse = scale + (logits - scale).exp().sum(-1).log()
        v, i = logits.max(-1)
        lc, ls = F.logsigmoid(-b).reshape(-1)[sel] + v - lse, lb[sel]
        ids = torch.zeros_like(lb, dtype=torch.long).scatter(0, sel, torch.where(ls > lc, torch.zeros_like(i), i + 1))
        conf = lb.exp().scatter(0, sel, torch.maximum(ls, lc).exp())
        return ids.reshape(B, N), conf.reshape(B, N)

    def sparse_topk(self, q, p, scale, b, margin=2.2):
        """The rescoring outputs (ids, conf, blank, topv, topi) with class scores only on frames where
        P(blank) < sigmoid(margin) (0.9): elsewhere the top-k is blank alone (log-prob ~0 vs <= log 0.1
        for any class), so the beam search there only extends with blank.  Most frames are such."""
        B, N = b.shape
        k = self.k
        lb = F.logsigmoid(b).reshape(-1)
        sel = torch.nonzero((b.reshape(-1) < margin) | (torch.arange(B * N, device=b.device) == 0)).squeeze(1)
        logits = scale * (q.reshape(B * N, self.r)[sel] @ p.t())        # [S, V]
        logits = logits + self.bias
        lse = scale + (logits - scale).exp().sum(-1, keepdim=True).log()
        tv, ti = logits.topk(k, -1)
        tv = F.logsigmoid(-b).reshape(-1)[sel][:, None] + tv - lse
        allv = torch.cat([lb[sel][:, None], tv], -1)
        alli = torch.cat([torch.zeros_like(ti[:, :1]), ti + 1], -1)
        tv, order = allv.topk(k, -1)
        ti = alli.gather(-1, order)
        topv = torch.cat([lb[:, None], torch.full_like(lb[:, None], -1e4).expand(-1, k - 1)], -1)
        topi = torch.zeros_like(topv, dtype=torch.long)
        idx = sel[:, None].expand(-1, k)
        topv, topi = topv.scatter(0, idx, tv), topi.scatter(0, idx, ti)
        topv, topi = topv.reshape(B, N, k), topi.reshape(B, N, k)
        return topi[..., 0], topv[..., 0].exp(), lb.reshape(B, N), topv, topi


class Recognizer(nn.Module):
    """Line crops [B, 1, height, W] (ink = 1, zero-padded to the batch's widest line) and their widths [B] ->
    the head's output over up x W / 4 slots, script logits [B, n_scripts] and pooled frame features [B, d].

    stem and three 2D stages (RepViT-style blocks with ScaleNorm2d) -> max-pool over the height -> 1D
    convolution blocks -> windowed attention blocks -> ComposedHead.  The arguments stem_full, act, head,
    mask_pad, zero2d and tie_refine name the one architecture built here (the trainers pass them); any
    other value is rejected."""

    def __init__(self, vocab=1698, height=32, d=128, n_local=4, n_global=2, window=128,
                 rank=48, up=2, n_scripts=8, widths2d=(32, 64, 96, 128), depths2d=(2, 2, 1),
                 stem_full=False, act="relu", head="composed", mask_pad="1d", zero2d=True,
                 tie_refine=True, codes=None, n_free=None, stem_v=2):
        if (stem_full, act, head, mask_pad, zero2d, tie_refine) != (False, "relu", "composed", "1d", True, True):
            raise ValueError("Recognizer builds only stem_full=False, act='relu', head='composed', mask_pad='1d', "
                             "zero2d=True, tie_refine=True")
        super().__init__()
        c0, c1, c2, c3 = widths2d
        self.window = window
        self.stem = nn.Sequential(
            nn.Conv2d(1, c0, 3, 2, 1, bias=False), bn_act(c0),
            # stem_v: the depthwise conv's vertical stride.  1 keeps twice the rows through the 2D stages (16 / 8 / 4
            # at 32 input, height max-pooled from 4 rows, not 2) for small marks; same parameters, more compute.
            nn.Conv2d(c0, c0, 3, (stem_v, 2), 1, groups=c0, bias=False), bn_act(c0, False),
            nn.Conv2d(c0, c1, 1, bias=False), bn_act(c1),
        )
        n1, n2, n3 = depths2d
        self.s1 = nn.Sequential(*[Block2d(c1) for _ in range(n1)])
        self.s2 = nn.Sequential(Down2d(c1, c2), *[Block2d(c2) for _ in range(n2)])
        self.s3 = nn.Sequential(Down2d(c2, c3), *[Block2d(c3) for _ in range(n3)])
        self.proj = nn.Conv1d(c3, d, 1) if c3 != d else nn.Identity()
        self.zone = None
        self._zone_in = c2 * height // 8 + c3 * height // 16
        self.local = nn.ModuleList(Block1d(d, se=i == n_local - 1) for i in range(n_local))
        self.glob = nn.ModuleList(WindowAttn(d, window=window, shift=i % 2 == 1) for i in range(n_global))
        self.head = ComposedHead(d, vocab, codes, n_free, rank, up,
                                 n_script=int(codes[:, 0].max()) + 1, n_family=int(codes[:, 1].max()) + 1,
                                 n_member=int(codes[:, 2].max()) + 1)
        # Refinement: the global blocks run a second time, over their own output plus a learned offset
        # (pass_emb) that tells the second pass from the first; they add no weights of their own.  Training:
        # both readings are trained (the first through self.aux["fast"]).  Inference (refine_lines): the lines
        # with a frame below refine_tau confidence take the second reading.  refine_tau is 1.0 and nothing
        # changes it, so in practice every line is refined.
        self.pass_emb = nn.Parameter(torch.zeros(d))
        self.register_buffer("refine_tau", torch.tensor(1.0), persistent=False)
        self.aux = None
        self.script = nn.Linear(d, n_scripts)
        self.up = up
        # Padded frames are zeroed after every 1D block (and before every attention block), so a line reads
        # the same however far its batch is padded.  The 2D stages need no mask: ScaleNorm2d has no shift,
        # so zero padding stays zero (2D masks cost ~7% on CPU: ONNX Runtime reorders its blocked conv
        # layout around each one).

    def set_zone(self):
        """Zone path: the height max-pool keeps WHETHER a column has ink, not WHERE (above the letter, on it,
        below it), which is what tells a mark (accent, Thai vowel / tone, dot) from its neighbours.  The rows of
        the last two 2D stages (4 + 2 rows at 32 input) side by side -> one 1x1 conv added to the pooled frames.
        Zero-initialised: a network loaded from weights without it starts out unchanged."""
        d = self.proj.out_channels if isinstance(self.proj, nn.Conv1d) else self.script.in_features
        self.zone = nn.Conv1d(self._zone_in, d, 1)
        nn.init.zeros_(self.zone.weight); nn.init.zeros_(self.zone.bias)
        return self

    def features(self, x, widths):
        if self.training:
            ScaleNorm2d.frac = float(widths.sum()) / (x.shape[0] * x.shape[-1])
        f2 = self.s2(self.s1(self.stem(x)))
        f3 = self.s3(f2)                                 # [B, c3, h, W/4]
        f = self.proj(f3.amax(2))                        # height collapse by max-pool
        if self.zone is not None:                        # + where in the column (see set_zone)
            f = f + self.zone(torch.cat([f2.flatten(1, 2), f3.flatten(1, 2)], 1))
        T = f.shape[-1]
        tw = torch.div(widths + 3, 4, rounding_mode="floor")
        keep = torch.arange(T, device=x.device)[None] < tw[:, None]
        m = keep[:, None].float()
        f = f * m
        for blk in self.local:
            f = blk(f, m)
            f = f * m
        return f, keep, m

    def attend(self, blocks, f, keep):
        """Windowed attention blocks over [B, T, d] frames (padded to whole windows and back)."""
        T = f.shape[1]
        # A line shorter than a window is one window of its own length (traced
        # as a shape op, so the ONNX graph keeps it per batch)
        w = torch.clamp(T, max=self.window) if torch.is_tensor(T) else min(T, self.window)
        pad = (-T) % w
        f = F.pad(f, (0, 0, 0, pad))
        keep_p = F.pad(keep, (0, pad))
        for blk in blocks:
            f = blk(f, keep_p, w)
        return f[:, :T]

    def encode(self, x, widths):
        """Per-frame features [B, T, d] after the global blocks, valid-frame mask."""
        f, keep, m = self.features(x, widths)
        return self.attend(self.glob, f.transpose(1, 2), keep), keep, m

    def refine_lines(self, out, f, keep, widths):
        """The second reading for the lines with a frame below refine_tau confidence (line 0 always, so the
        batch is never empty); the first reading for the rest.  With refine_tau = 1.0 that is every line
        with any frame short of full confidence."""
        lengths = torch.div(widths + 3, 4, rounding_mode="floor") * self.up
        conf = out[1]
        on = torch.arange(conf.shape[1], device=conf.device)[None] < lengths[:, None]
        low = torch.where(on, conf, torch.ones_like(conf)).amin(1) < self.refine_tau
        sel = torch.nonzero(low | (torch.arange(conf.shape[0], device=conf.device) == 0)).squeeze(1)
        ref = self.head(self.attend(self.glob, f[sel] + self.pass_emb, keep[sel]))
        res = []
        for o, r in zip(out, ref):
            o = o.clone()
            o[sel] = r
            res.append(o)
        return tuple(res)

    def forward(self, x, widths):
        """Training: (log-probs [B, up * T, V + 1], script logits, pooled).  Inference (head.infer): (ids, conf,
        lengths, [blank, topv, topi,] script logits, pooled)."""
        f, keep, m = self.encode(x, widths)
        if not self.head.infer:  # the trainer's extra losses read self.aux
            self.aux = {"keep": keep}
            if len(self.glob):
                self.aux["fast"] = self.head(f)
                f = self.attend(self.glob, f + self.pass_emb, keep)
            self.aux["feats"] = f
        out = self.head(f)
        if len(self.glob) and self.head.infer:
            out = self.refine_lines(out, f, keep, widths)
        pooled = (f * m.transpose(1, 2)).sum(1) / m.sum(-1).clamp(min=1)
        if self.head.infer:
            lengths = torch.div(widths + 3, 4, rounding_mode="floor") * self.up
            return out[0], out[1], lengths, *out[2:], self.script(pooled), pooled
        return out, self.script(pooled), pooled


def accent_codes(chars):
    """For accent composition: chars (class order) -> base_idx [V] and mark_idx [V, 2] (0 = none).
    A class is decomposable when its NFD form is one base character plus 1-2 combining marks."""
    bases, marks, bi, mi = {}, {}, [], []
    for c in chars:
        d = unicodedata.normalize("NFD", c) if len(c) == 1 else ""
        ms = [m for m in d[1:] if unicodedata.combining(m)]
        if len(d) >= 2 and ms and len(ms) == len(d) - 1 and len(ms) <= 2:
            bi.append(bases.setdefault(d[0], len(bases) + 1))
            mi.append([marks.setdefault(m, len(marks) + 1) for m in ms] + [0] * (2 - len(ms)))
        else:
            bi.append(0); mi.append([0, 0])
    return torch.tensor(bi), torch.tensor(mi)


class AuxDecoder(nn.Module):
    """Training only (never exported): an attention decoder that reads the encoder's frames and
    predicts the label one token at a time.  Its cross-entropy, next to CTC, makes each frame carry
    the context its character needs (joint CTC / attention training).  Tokens: 0 pad, 1..V the
    classes, V + 1 start, V + 2 end."""

    def __init__(self, d, vocab, layers=2, heads=4, max_len=192):
        super().__init__()
        self.V, self.max_len = vocab, max_len
        self.emb = nn.Embedding(vocab + 3, d, padding_idx=0)
        self.pos = nn.Embedding(max_len + 1, d)
        self.mem_pos = nn.Conv1d(d, d, 9, 1, 4, groups=d)
        layer = nn.TransformerDecoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, vocab + 3)

    def forward(self, feats, keep, targets):
        """feats [B, T, d], keep [B, T] bool, targets: list of [L] class ids (1..V) -> mean CE."""
        dev = feats.device
        L = min(self.max_len, max(len(t) for t in targets)) + 1
        inp = torch.zeros(len(targets), L, dtype=torch.long, device=dev)
        tgt = torch.zeros_like(inp)
        for i, t in enumerate(targets):
            t = t[: L - 1].to(dev)
            inp[i, 0] = self.V + 1
            inp[i, 1:len(t) + 1] = t
            tgt[i, :len(t)] = t
            tgt[i, len(t)] = self.V + 2
        x = self.emb(inp) + self.pos(torch.arange(L, device=dev))[None]
        mem = feats + self.mem_pos(feats.transpose(1, 2)).transpose(1, 2)
        causal = torch.triu(torch.full((L, L), float("-inf"), device=dev), 1)
        h = self.dec(x, mem, tgt_mask=causal, tgt_key_padding_mask=inp == 0, memory_key_padding_mask=~keep)
        logits = self.out(self.norm(h))
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), tgt.reshape(-1), ignore_index=0)
