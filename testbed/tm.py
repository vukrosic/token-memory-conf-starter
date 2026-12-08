"""Fact-memorization bed (--facts N): sequences of (a, b, v) triplets, a,b from --ents entity tokens, v from --vals value tokens;
N random (a,b)->v facts; loss and accuracy only on v. Without --facts: word-level text as before.
MoE experts trained as a shared base plus per-expert deltas (W_e = alpha*B + D_e), merged at inference (zero inference cost).
  --bd 1  base-delta experts (mode plain only); --alpha base scale; --dinit init std multiplier of the deltas
Word-level data: --data w4k (FineWeb, top-4,000 GPT-2 tokens + unknown) or bytes.

Byte-level FineWeb (vocabulary 256). Pre-norm transformer: RMSNorm, RoPE, QK-norm, SwiGLU experts, no biases, untied head.
Muon on attention and expert matrices (one orthogonalized update per expert, or per pool with --pool); Adam on the rest.
  --mode plain  E disjoint SwiGLU experts of hidden h, top-k softmax router (weights renormalized), switch aux loss
         dense  one SwiGLU of hidden k*h
         sw2    experts own gate/up (d x h) but share one down projection (h x d): y = W2 (sum_e g_e h_e)
         ovl    one pool of P hidden units; expert e is the window [e*stride, e*stride+h) mod P (neighbours share units)
usage: python3 moe.py --mode ovl --E 16 --h 32 --P 256 --stride 16 --tag name
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--mode", default="plain", choices=["plain", "dense", "sw2", "ovl"])
p.add_argument("--E", type=int, default=8); p.add_argument("--h", type=int, default=32); p.add_argument("--k", type=int, default=2)
p.add_argument("--P", type=int, default=256); p.add_argument("--stride", type=int, default=16); p.add_argument("--pool", type=int, default=0)
p.add_argument("--aux", type=float, default=0.01); p.add_argument("--bd", type=int, default=0); p.add_argument("--alpha", type=float, default=1.0); p.add_argument("--dinit", type=float, default=1.0); p.add_argument("--data", default="w4k"); p.add_argument("--ident", type=int, default=0); p.add_argument("--escale", type=float, default=1.0)
p.add_argument("--facts", type=int, default=0); p.add_argument("--ents", type=int, default=128); p.add_argument("--vals", type=int, default=256)
p.add_argument("--rc", default="none", choices=["none", "act", "w", "rand"]); p.add_argument("--rc_every", type=int, default=50); p.add_argument("--rc_stop", type=float, default=0.7)
p.add_argument("--mem", default="none", choices=["none", "tok", "vec"]); p.add_argument("--S", type=int, default=512); p.add_argument("--mk", type=int, default=4)
p.add_argument("--pk", type=int, default=0, help="product keys: n sub-keys per half, S = n*n slots")
p.add_argument("--mtemp", type=float, default=0.0, help=">0: unit-normalize query halves and sub-keys, scores x mtemp")
p.add_argument("--kmeans", type=float, default=0.0, help=">0: sub-keys are EMA k-means centroids of the query halves (no gradient)")
p.add_argument("--tevery", type=int, default=1, help="refresh slot tokens every n steps")
p.add_argument("--mwrite", type=int, default=1)
p.add_argument("--mlr", type=float, default=0.02); p.add_argument("--malpha", type=float, default=1.0); p.add_argument("--mgamma", type=float, default=0.99)
p.add_argument("--mconf", type=int, default=0, help="scale each slot by its vote share top/total (refreshed with tokens)")
p.add_argument("--mgate", type=float, default=0.0, help="!=0: per-position gate sigmoid(x.g + b), b init = this value")
p.add_argument("--kreset", type=int, default=0, help=">0: every n steps re-seed sub-keys that were nobody's top-1 with random current query halves")
p.add_argument("--mpos", type=int, default=-1, help="tok memory: -1 = logit bump at the output; i>=0 = read after block i and add alpha * head row of the slot token to the residual")
p.add_argument("--width", type=int, default=32); p.add_argument("--layers", type=int, default=2); p.add_argument("--heads", type=int, default=4)
p.add_argument("--L", type=int, default=64); p.add_argument("--batch", type=int, default=32); p.add_argument("--steps", type=int, default=300)
p.add_argument("--lr", type=float, default=0.07); p.add_argument("--elr", type=float, default=0.2); p.add_argument("--olr", type=float, default=0.06)
p.add_argument("--beta", type=float, default=0.8); p.add_argument("--eps", type=float, default=1e-8)
p.add_argument("--warm", type=int, default=30); p.add_argument("--cool", type=float, default=0.3)
p.add_argument("--mres", type=float, default=0.0, help=">0: vote weight x (1 - p_model(y))^mres, so slots learn what the model misses"); p.add_argument("--mmix", type=float, default=0.0, help="!=0: mixture p = p_head*(1 - sum w*lam) + sum w*lam*onehot(tok), lam = sigmoid(per-slot logit), logit init = this value"); p.add_argument("--mhg", type=float, default=0.0, help=">0: additive bump x (1 - max p_head)^mhg (detached), so the memory speaks only where the head is unsure"); p.add_argument("--dumptok", default=""); p.add_argument("--mpmi", type=float, default=0.0, help=">0: slot token = argmax C[s,v] / G[v]^mpmi (G = total votes per token), the token most specific to the slot"); p.add_argument("--mcenter", type=float, default=0.0, help=">0: subtract an EMA mean (this rate) of the queries before splitting/normalizing, to stop k-means collapse on a common direction"); p.add_argument("--diag", type=int, default=0); p.add_argument("--threads", type=int, default=1); p.add_argument("--dev", default="cpu"); p.add_argument("--tag", default=""); p.add_argument("--out", default="results.jsonl")
a = p.parse_args(); torch.set_num_threads(a.threads); torch.manual_seed(0)
ACC = 0.0
HERE = os.path.dirname(os.path.abspath(__file__)); V = a.ents + a.vals if a.facts else 3999


def rope(x):
    t, d = x.shape[-2], x.shape[-1]
    f = 1.0 / 10000 ** (torch.arange(0, d, 2, device=x.device).float() / d); ang = torch.outer(torch.arange(t, device=x.device).float(), f); c, sn = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]; return torch.stack([x1 * c - x2 * sn, x1 * sn + x2 * c], -1).flatten(-2)


class MoE(nn.Module):
    def __init__(s, d):
        super().__init__(); E, h = a.E, a.h; r = lambda *sh: nn.Parameter(torch.randn(*sh) * sh[-2] ** -0.5)
        if a.mode == "dense":
            s.w1, s.w3, s.w2 = r(d, a.k * h), r(d, a.k * h), r(a.k * h, d); return
        s.router = nn.Parameter(torch.randn(E, d) * 0.01)
        if a.mode == "plain": s.w1, s.w3, s.w2 = r(E, d, h), r(E, d, h), r(E, h, d)
        if a.bd:
            s.b1, s.b3, s.b2 = r(d, h), r(d, h), r(h, d)
            with torch.no_grad():
                for w in (s.w1, s.w3, s.w2): w.mul_(a.dinit)
        if a.mode == "plain" and not a.bd:
            with torch.no_grad():
                for w in (s.w1, s.w3, s.w2):
                    if a.ident: w.copy_(w[0:1].expand_as(w))
                    w.mul_(a.escale)
        elif a.mode == "sw2": s.w1, s.w3, s.w2 = r(E, d, h), r(E, d, h), r(h, d)
        elif a.mode == "ovl":
            s.w1, s.w3, s.w2 = r(d, a.P), r(d, a.P), r(a.P, d)
            s.register_buffer("idx", (torch.arange(E)[:, None] * a.stride + torch.arange(h)[None]) % a.P)

    def forward(s, x):
        b, t, d = x.shape; x = x.reshape(-1, d)
        if a.mode == "dense": return ((F.silu(x @ s.w1) * (x @ s.w3)) @ s.w2).reshape(b, t, d), 0.0
        pr = F.softmax(x @ s.router.T, 1); v, i = pr.topk(a.k, 1); g = torch.zeros_like(pr).scatter(1, i, v); g = g / g.sum(1, keepdim=True)
        if a.mode == "ovl":
            M = torch.zeros(a.E, a.P, device=x.device).scatter_(1, s.idx, 1.0); c = g @ M  # per-unit gate = sum of gates of the windows holding it
            y = ((F.silu(x @ s.w1) * (x @ s.w3)) * c) @ s.w2
        else:
            w1, w3, w2 = (s.w1 + a.alpha * s.b1, s.w3 + a.alpha * s.b3, s.w2 + a.alpha * s.b2) if a.bd else (s.w1, s.w3, s.w2)
            E, _, h = w1.shape; W1 = w1.permute(1, 0, 2).reshape(d, E * h); W3 = w3.permute(1, 0, 2).reshape(d, E * h)
            hr = F.silu(x @ W1) * (x @ W3); s.hraw = hr.detach(); hid = hr * g.repeat_interleave(h, 1)
            y = hid.view(-1, E, h).sum(1) @ w2 if a.mode == "sw2" else hid @ w2.reshape(E * h, d)
        frac = (g > 0).float().mean(0); aux = a.E * (frac * pr.mean(0)).sum() / a.k
        s.load = frac.detach()
        return y.reshape(b, t, d), aux


class Block(nn.Module):
    def __init__(s, d, H):
        super().__init__(); s.H, s.dk = H, d // H
        s.n1, s.n2, s.qn, s.kn = nn.RMSNorm(d), nn.RMSNorm(d), nn.RMSNorm(d // H), nn.RMSNorm(d // H)
        s.q, s.k, s.v, s.o = (nn.Linear(d, d, bias=False) for _ in range(4)); s.moe = MoE(d)

    def forward(s, x):
        b, t, d = x.shape; h = s.n1(x); sp = lambda z: z.view(b, t, s.H, s.dk).transpose(1, 2)
        y = F.scaled_dot_product_attention(rope(s.qn(sp(s.q(h)))), rope(s.kn(sp(s.k(h)))), sp(s.v(h)), is_causal=True)
        x = x + s.o(y.transpose(1, 2).reshape(b, t, d)); y, aux = s.moe(s.n2(x))
        return x + y, aux


class Mem(nn.Module):  # flat-key top-k memory read from the final residual; tok: each slot holds a token id (logit bump), vec: a d-vector
    def __init__(s, d):
        super().__init__(); S = a.pk * a.pk if a.pk else a.S; s.q = nn.Parameter(torch.randn(d, d) * d ** -0.5)
        if a.pk: s.K1, s.K2 = nn.Parameter(torch.randn(a.pk, d // 2) * d ** -0.5), nn.Parameter(torch.randn(a.pk, d // 2) * d ** -0.5)
        else: s.K = nn.Parameter(torch.randn(S, d) * d ** -0.5)
        if a.mem == "tok":
            s.alpha = nn.Parameter(torch.full((S,), a.mmix if a.mmix else a.malpha)); s.register_buffer("C", torch.zeros(S, V)); s.register_buffer("tok", torch.randint(0, V, (S,))); s.register_buffer("conf", torch.zeros(S) if a.mconf else torch.ones(S))
            if a.mgate: s.g = nn.Parameter(torch.zeros(d)); s.gb = nn.Parameter(torch.tensor(a.mgate))
        else: s.Vv = nn.Parameter(torch.zeros(S, d))

    def forward(s, x):  # x: normed final residual (b, t, d)
        qq = x @ s.q
        if a.mcenter:
            if not hasattr(s, "mu"): s.mu = torch.zeros(qq.shape[-1], device=qq.device)
            if s.training: s.mu = (1 - a.mcenter) * s.mu + a.mcenter * qq.detach().reshape(-1, qq.shape[-1]).mean(0)
            qq = qq - s.mu
        if a.pk:
            h = qq.shape[-1] // 2; q1, q2, K1, K2 = qq[..., :h], qq[..., h:], s.K1, s.K2
            if a.mtemp: q1, q2, K1, K2 = (F.normalize(z, dim=-1) for z in (q1, q2, K1, K2)); q1 = q1 * a.mtemp; q2 = q2 * a.mtemp
            v1, i1 = (q1 @ K1.T).topk(a.mk, -1); v2, i2 = (q2 @ K2.T).topk(a.mk, -1); s.qh = (q1.detach(), q2.detach(), i1[..., 0], i2[..., 0])
            vv = (v1[..., :, None] + v2[..., None, :]).flatten(-2); ii = (i1[..., :, None] * a.pk + i2[..., None, :]).flatten(-2)
            v, j = vv.topk(a.mk, -1); i = ii.gather(-1, j)
        else: v, i = (qq @ s.K.T).topk(a.mk, -1)
        w = F.softmax(v, -1); s.i, s.w = i, w
        if a.mem == "tok":
            if a.mmix: return (w * torch.sigmoid(s.alpha[i]))  # per-read mixture weights
            if a.mpos >= 0: return ((w * s.alpha[i] * s.conf[i])[..., None] * s.headref[0].weight[s.tok[i]]).sum(-2)
            out = torch.zeros(*x.shape[:2], V, device=x.device).scatter_add(-1, s.tok[i], w * s.alpha[i] * s.conf[i])
            return out * torch.sigmoid(x @ s.g + s.gb)[..., None] if a.mgate else out
        return (w[..., None] * s.Vv[i]).sum(-2)

    @torch.no_grad()
    def write(s, y, lg=None):  # decayed vote counts per slot, slot token = most-voted target
        keep = y != -100; i, w, yy = s.i[keep], s.w[keep], y[keep]
        if a.mres and lg is not None: w = w * (1 - F.softmax(lg[keep].float(), -1).gather(1, yy[:, None])).clamp(min=0) ** a.mres
        if a.kmeans:
            for K, q, j in ((s.K1, s.qh[0], s.qh[2]), (s.K2, s.qh[1], s.qh[3])):
                q = F.normalize(q[keep], dim=-1); j = j[keep]; S_ = torch.zeros_like(K).index_add_(0, j, q); n_ = torch.zeros(K.shape[0], device=K.device).index_add_(0, j, torch.ones_like(j, dtype=K.dtype))
                upd = n_ > 0; K.data[upd] = (1 - a.kmeans) * F.normalize(K.data[upd], dim=-1) + a.kmeans * S_[upd] / n_[upd, None]
                if a.kreset:
                    nm = "use1" if K is s.K1 else "use2"; u = getattr(s, nm, torch.zeros_like(n_)) + n_; setattr(s, nm, u)
                    if (getattr(s, "t", 0) + 1) % a.kreset == 0:
                        dead = (u == 0).nonzero().flatten()
                        if len(dead):
                            K.data[dead] = q[torch.randint(0, len(q), (len(dead),), device=q.device)]
                            if a.mem == "tok":
                                sl = (dead[:, None] * a.pk + torch.arange(a.pk, device=q.device)) if K is s.K1 else (torch.arange(a.pk, device=q.device)[:, None] * a.pk + dead)
                                s.C[sl.flatten()] = 0
                        setattr(s, nm, torch.zeros_like(n_))
        if not a.mwrite or a.mem != "tok": return
        s.t = getattr(s, "t", 0) + 1; s.sc = getattr(s, "sc", 1.0) / a.mgamma  # lazy decay: grow the increment instead of shrinking C
        s.C.index_put_((i.flatten(), yy[:, None].expand_as(i).flatten()), w.flatten() * s.sc, accumulate=True)
        if s.sc > 1e6: s.C.div_(s.sc); s.sc = 1.0
        if s.t % a.tevery == 0:
            if a.mpmi: G = s.C.sum(0); sc_ = s.C / (G + 1e-6 * G.max()) ** a.mpmi; top, tk = sc_.max(1); top = s.C.gather(1, tk[:, None])[:, 0]
            else: top, tk = s.C.max(1)
            s.tok.copy_(tk)
            if a.mconf: s.conf.copy_(top / (s.C.sum(1) + 1e-9))


class Model(nn.Module):
    def __init__(s, d, nl, H):
        super().__init__(); s.emb = nn.Embedding(V, d); nn.init.normal_(s.emb.weight, std=d ** -0.5)
        s.blocks = nn.ModuleList(Block(d, H) for _ in range(nl)); s.norm = nn.RMSNorm(d); s.head = nn.Linear(d, V, bias=False)
        s.mem = Mem(d) if a.mem != "none" else None
        if s.mem is not None: s.mem.headref = [s.head]; s.mnorm = nn.RMSNorm(d)

    def forward(s, ids):
        x = s.emb(ids); aux = 0.0
        for bi, blk in enumerate(s.blocks):
            x, ax = blk(x); aux = aux + ax
            if s.mem is not None and a.mpos == bi: x = x + s.mem(s.mnorm(x))
        if s.mem is None or a.mpos >= 0: return s.head(s.norm(x)), aux
        h = s.norm(x)
        if a.mem == "tok" and a.mmix:
            s.lh = s.head(h); lam = s.mem(h); p = F.softmax(s.lh.float(), -1) * (1 - lam.sum(-1, keepdim=True))
            s.lm = torch.zeros_like(p).scatter_add(-1, s.mem.tok[s.mem.i], lam); return torch.log(p + s.lm + 1e-9), aux
        if a.mem == "tok":
            s.lh = s.head(h); s.lm = s.mem(h)
            if a.mhg: s.lm = s.lm * (1 - F.softmax(s.lh.detach().float(), -1).max(-1, keepdim=True).values) ** a.mhg
            return s.lh + s.lm, aux
        return s.head(s.norm(x + s.mem(h))), aux


def ns(G, steps=5):  # batched over leading dims
    A, B, C = 3.4445, -4.7750, 2.0315; X = G / (G.norm(dim=(-2, -1), keepdim=True) + 1e-7); tr = X.shape[-2] > X.shape[-1]
    if tr: X = X.transpose(-2, -1)
    for _ in range(steps): M = X @ X.transpose(-2, -1); X = A * X + (B * M + C * M @ M) @ X
    return X.transpose(-2, -1) if tr else X


class Muon(torch.optim.Optimizer):  # 3-D expert tensors: one update per expert, or one for the stacked pool (--pool)
    def __init__(s, ps, lr, beta): super().__init__(ps, dict(lr=lr, beta=beta))

    @torch.no_grad()
    def step(s):
        for g in s.param_groups:
            for w in g["params"]:
                if w.grad is None: continue
                m = s.state[w].setdefault("m", torch.zeros_like(w)); m.mul_(g["beta"]).add_(w.grad); u = w.grad + g["beta"] * m
                if w.ndim == 3 and a.pool:  # stack experts along the hidden axis: (d, E*h) or (E*h, d)
                    E, r, c = w.shape; up = r < c or (r == c and w is not None and getattr(w, "_down", False))
                    M = u.permute(1, 0, 2).reshape(r, E * c) if not getattr(w, "_down", False) else u.reshape(E * r, c)
                    O = ns(M); O = O.reshape(r, E, c).permute(1, 0, 2) if not getattr(w, "_down", False) else O.reshape(E, r, c)
                    w.add_(O, alpha=-g["lr"] * max(1, M.shape[0] / M.shape[1]) ** 0.5); continue
                w.add_(ns(u), alpha=-g["lr"] * max(1, w.shape[-2] / w.shape[-1]) ** 0.5)


@torch.no_grad()
def recluster(mo, muon):
    E, d, h = mo.w1.shape; U = E * h
    flat = lambda w: w.permute(1, 0, 2).reshape(d, U)
    if a.rc == "act": f = mo.hraw.abs(); f = f - f.mean(0); f = (f / (f.norm(dim=0) + 1e-8)).T  # U x N
    elif a.rc == "w": f = torch.cat([flat(mo.w1), flat(mo.w3)], 0); f = (f / (f.norm(dim=0) + 1e-8)).T
    cur = torch.arange(U) // h
    if a.rc == "rand": asg = cur[torch.randperm(U)]
    else:
        asg = cur.clone()
        for _ in range(5):
            C = torch.stack([f[asg == e].mean(0) for e in range(E)]); C = C / (C.norm(dim=1, keepdim=True) + 1e-8)
            S = f @ C.T; order = S.flatten().argsort(descending=True); asg = torch.full((U,), -1); cap = torch.zeros(E, dtype=torch.long)
            for o in order.tolist():
                u, e = divmod(o, E)
                if asg[u] < 0 and cap[e] < h: asg[u] = e; cap[e] += 1
    perm = torch.cat([torch.nonzero(asg == e).flatten() for e in range(E)])
    for w, kind in ((mo.w1, "in"), (mo.w3, "in"), (mo.w2, "out")):
        for t in [w] + ([muon.state[w]["m"]] if "m" in muon.state[w] else []):
            if kind == "in": t.copy_(flat(t)[:, perm].reshape(d, E, h).permute(1, 0, 2))
            else: t.copy_(t.reshape(U, d)[perm].reshape(E, h, d))
    return int((asg != cur).sum())


def diag(m, lg, y, keep):
    yk = y[keep]; full = F.cross_entropy(lg[keep], yk, reduction="none"); head = F.cross_entropy(m.lh[keep], yk, reduction="none")
    bm = m.lm[keep]; on = bm.gather(1, yk[:, None])[:, 0]; mx = bm.max(1).values; d = full - head
    tr = np.load(os.path.join(HERE, "dataw", "train_w4k.npy"), mmap_mode="r"); cnt = torch.tensor(np.bincount(np.asarray(tr[:2_000_000]), minlength=V)).to(yk.device)
    fq = cnt[yk]; q = torch.quantile(fq.float(), torch.tensor([0.25, 0.5, 0.75], device=yk.device))
    hit = (bm.argmax(1) == yk) & (mx > 0)
    out = dict(full=float(full.mean()), head=float(head.mean()), bump_on_target=float(on.mean()), bump_max=float(mx.mean()), hit=float(hit.float().mean()),
               d_hit=float(d[hit].mean()), d_miss=float(d[~hit].mean()), share_hit=float(hit.float().mean()))
    for nm, sel in (("rare", fq <= q[0]), ("mid", (fq > q[0]) & (fq <= q[2])), ("freq", fq > q[2])): out["d_" + nm] = float(d[sel].mean()); out["n_" + nm] = int(sel.sum())
    hp = F.softmax(m.lh[keep], -1); conf = hp.max(1).values; cq = torch.quantile(conf, torch.tensor([0.5], device=yk.device))[0]
    out["d_headconf_hi"] = float(d[conf > cq].mean()); out["d_headconf_lo"] = float(d[conf <= cq].mean())
    ent_sl = m.mem.C.sum(1); out["slot_vote_share_mean"] = float((m.mem.C.max(1).values / (ent_sl + 1e-9))[ent_sl > 0].mean())
    print("DIAG", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}))
    global DIAGO; DIAGO = out


def main():
    if a.facts:
        fr = np.random.default_rng(1); T = 21; L = 3 * T; ab = fr.choice(a.ents * a.ents, a.facts, replace=False); fv = fr.integers(0, a.vals, a.facts)
        trip = np.stack([ab // a.ents, ab % a.ents, a.ents + fv], 1)  # N x 3
        rng = np.random.default_rng(0); n = a.steps * a.batch
        rows = trip[rng.integers(0, a.facts, (n, T))].reshape(n, L).astype(np.int64)
        idx = np.arange(((a.facts + T - 1) // T) * T) % a.facts; val = torch.tensor(trip[idx].reshape(-1, L).astype(np.int64))
    else:
        tr = np.load(os.path.join(HERE, "dataw", "train_w4k.npy"), mmap_mode="r"); va = np.load(os.path.join(HERE, "dataw", "val_w4k.npy"))
        rng = np.random.default_rng(0); n = a.steps * a.batch; L = a.L
        rows = np.asarray(tr[:n * L]).astype(np.int64).reshape(n, L)[rng.permutation(n)]
        val = torch.tensor(np.stack([va[x:x + L] for x in np.linspace(0, len(va) - L - 1, 400).astype(np.int64)]).astype(np.int64))

    def tgt(x):
        y = x[:, 1:].clone()
        if a.facts: y[:, (torch.arange(y.shape[1]) % 3) != 1] = -100
        return y
    m = Model(a.width, a.layers, a.heads).to(a.dev); d = a.width; val = val.to(a.dev)
    for blk in m.blocks:
        if a.mode != "dense": blk.moe.w2._down = True
    mats = [w for nm, w in m.named_parameters() if nm.startswith("blocks") and w.ndim >= 2 and "router" not in nm]
    if a.kmeans: m.mem.K1.requires_grad_(False); m.mem.K2.requires_grad_(False)
    memp = [w for w in m.mem.parameters() if w.requires_grad] if m.mem is not None else []
    rest = [w for w in m.parameters() if all(w is not z for z in mats + [m.emb.weight, m.head.weight] + memp)]
    muon = Muon(mats, a.lr, a.beta); adam = torch.optim.Adam(rest, lr=a.olr, betas=(0.9, 0.95), eps=a.eps)
    eh = torch.optim.Adam([m.emb.weight, m.head.weight], lr=a.elr, betas=(0.9, 0.95), eps=a.eps)
    mo_ = torch.optim.Adam(memp, lr=a.mlr, betas=(0.9, 0.95), eps=a.eps) if memp else None
    total = sum(w.numel() for w in mats) - (sum(blk.moe.b1.numel() * 3 for blk in m.blocks) if a.bd else 0); moes = [blk.moe for blk in m.blocks]  # total = inference weights

    @torch.no_grad()
    def vloss():
        m.eval(); lg, _ = m(val[:, :-1]); m.train(); y = tgt(val); keep = y != -100
        global ACC; ACC = float((lg.argmax(-1)[keep] == y[keep]).float().mean())
        if a.mem == "tok":
            mm = m.mem; t0_ = mm.tok[mm.i[..., 0]][keep]; print("memacc top1", round(float((t0_ == y[keep]).float().mean()), 3), "any", round(float((mm.tok[mm.i][keep] == y[keep][:, None]).any(-1).float().mean()), 3), "distinct slots used", int(mm.i[keep][:, 0].unique().numel()), "alpha", round(float(mm.alpha.mean()), 2), "w0", round(float(mm.w[keep][:, 0].mean()), 2))
        if a.diag and a.mem == "tok": diag(m, lg, y, keep)
        if a.dumptok:
            ce = F.cross_entropy(lg[keep].float(), y[keep], reduction="none").cpu().numpy(); ex = dict(ce=ce, y=y[keep].cpu().numpy())
            if a.mem == "tok": bm = m.lm[keep]; ex.update(hit=(bm.argmax(1) == y[keep]).cpu().numpy() & (bm.max(1).values > 0).cpu().numpy(), btok=bm.argmax(1).cpu().numpy(), bmax=bm.max(1).values.cpu().numpy())
            np.savez(os.path.join(HERE, a.dumptok), **ex)
        return float(F.cross_entropy(lg.reshape(-1, V), y.reshape(-1), ignore_index=-100))

    t0 = time.time(); loads = []; nmov = []
    for step in range(a.steps):
        sc = min((step + 1) / a.warm, 1.0, (a.steps - step) / (a.cool * a.steps))
        for o, lr in [(muon, a.lr), (adam, a.olr), (eh, a.elr)] + ([(mo_, a.mlr)] if mo_ else []): o.param_groups[0]["lr"] = lr * sc
        x = torch.tensor(rows[step * a.batch:(step + 1) * a.batch]).to(a.dev)
        lg, aux = m(x[:, :-1]); loss = F.cross_entropy(lg.reshape(-1, V), tgt(x).reshape(-1), ignore_index=-100) + a.aux * aux; loss.backward()
        for o in (muon, adam, eh) + ((mo_,) if mo_ else ()): o.step()
        if a.mem != "none": m.mem.write(tgt(x), lg.detach())
        m.zero_grad(set_to_none=True)
        if a.rc != "none" and (step + 1) % a.rc_every == 0 and step < a.rc_stop * a.steps: nmov.append(sum(recluster(mo, muon) for mo in moes))
        if a.mode != "dense" and step >= a.steps - 50: loads.append(float(np.mean([mo.load.max().item() * a.E / a.k for mo in moes])))
    train_s = time.time() - t0; v = vloss()
    rec = dict(name=a.tag, args=vars(a), total=total, memp=sum(w.numel() for w in memp), train_s=round(train_s, 2), val=v, acc=round(ACC, 4), moved=nmov, diag=globals().get("DIAGO"), maxload=round(float(np.mean(loads)), 3) if loads else None)
    with open(os.path.join(HERE, a.out), "a") as fo: fo.write(json.dumps(rec) + "\n")
    print(f"{a.tag:30s} val {v:.4f}  acc {ACC:.3f}  {train_s:.1f}s  total {total}  mem {rec['memp']}  maxload {rec['maxload']}")


if __name__ == "__main__":
    main()
