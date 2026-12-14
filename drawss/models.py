"""Neural spatial pattern backbones (Volumetric 3D U-Net and scalar WSSNet-CL)."""
from __future__ import annotations

from collections import deque

import numpy as np
from scipy import ndimage
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock3D(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(c_in, c_out, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(c_out, affine=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv3d(c_out, c_out, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(c_out, affine=True),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class WSSNet3D(nn.Module):
    """3-level volumetric 3D U-Net with Softplus positive output."""

    def __init__(self, in_ch: int = 5, base_ch: int = 12):
        super().__init__()
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4
        self.enc1 = ConvBlock3D(in_ch, c1)
        self.enc2 = ConvBlock3D(c1, c2)
        self.bot = ConvBlock3D(c2, c3)
        self.up2 = nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock3D(c2 * 2, c2)
        self.up1 = nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = ConvBlock3D(c1 * 2, c1)
        self.head = nn.Conv3d(c1, 1, kernel_size=1)

    def forward(self, x):
        _, _, d, h, w = x.shape
        pd = (4 - d % 4) % 4
        ph = (4 - h % 4) % 4
        pw = (4 - w % 4) % 4
        if pd or ph or pw:
            x = F.pad(x, (0, pw, 0, ph, 0, pd))
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool3d(e1, 2))
        b = self.bot(F.max_pool3d(e2, 2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        out = F.softplus(self.head(d1))
        return out[:, 0, :d, :h, :w]


def pad_to_max(vols: list[np.ndarray], walls: list[np.ndarray], ys: list[np.ndarray]):
    mx = ((max(v.shape[1] for v in vols) + 3) // 4) * 4
    my = ((max(v.shape[2] for v in vols) + 3) // 4) * 4
    mz = ((max(v.shape[3] for v in vols) + 3) // 4) * 4
    B = len(vols)
    C_in = vols[0].shape[0]
    X = np.zeros((B, C_in, mx, my, mz), dtype=np.float32)
    W = np.zeros((B, mx, my, mz), dtype=np.bool_)
    Y = np.zeros((B, mx, my, mz), dtype=np.float32)
    for i, (v, w, y) in enumerate(zip(vols, walls, ys)):
        sx, sy, sz = v.shape[1:]
        X[i, :, :sx, :sy, :sz] = v
        W[i, :sx, :sy, :sz] = w
        Y[i, :sx, :sy, :sz] = y
    return torch.from_numpy(X), torch.from_numpy(W), torch.from_numpy(Y)


class ConvBlock2D(nn.Module):
    def __init__(self, ci: int, co: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ci, co, 3, padding=1, bias=False),
            nn.InstanceNorm2d(co, affine=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(co, co, 3, padding=1, bias=False),
            nn.InstanceNorm2d(co, affine=True),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class WSSNet2DPatch(nn.Module):
    """Scalar centerline-orthogonal 2D U-Net operating on 48x48 aortic wall flatmaps."""

    def __init__(self, in_ch: int = 9, base_ch: int = 24):
        super().__init__()
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4
        self.e1 = ConvBlock2D(in_ch, c1)
        self.e2 = ConvBlock2D(c1, c2)
        self.bot = ConvBlock2D(c2, c3)
        self.u2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.d2 = ConvBlock2D(c2 * 2, c2)
        self.u1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.d1 = ConvBlock2D(c1 * 2, c1)
        self.head = nn.Conv2d(c1, 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        b = self.bot(F.max_pool2d(e2, 2))
        d2 = self.d2(torch.cat([self.u2(b), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return F.softplus(self.head(d1))[:, 0]


def extract_centerline_bishop_frame(mask: np.ndarray, n_cl: int = 64):
    skel = skeletonize(mask.astype(bool))
    pts = np.argwhere(skel)
    if len(pts) < 8:
        dist = distance_transform_edt(mask)
        pts = np.argwhere(dist >= np.quantile(dist[mask], 0.85))
    tree = cKDTree(pts)
    adj = tree.query_ball_point(pts, r=1.8)

    def bfs_farthest(start):
        dist_g = [-1] * len(pts)
        parent = [-1] * len(pts)
        dist_g[start] = 0
        q = deque([start])
        far = start
        while q:
            u = q.popleft()
            if dist_g[u] > dist_g[far]:
                far = u
            for v in adj[u]:
                if dist_g[v] == -1:
                    dist_g[v] = dist_g[u] + 1
                    parent[v] = u
                    q.append(v)
        return far, parent

    u0, _ = bfs_farthest(0)
    u1, parent = bfs_farthest(u0)
    path = []
    cur = u1
    while cur != -1:
        path.append(cur)
        cur = parent[cur]
    path = path[::-1]
    cl_raw = pts[path].astype(np.float64)
    if len(cl_raw) < 6:
        wc = np.argwhere(mask).astype(np.float64)
        c0 = wc.mean(0)
        _, _, vt = np.linalg.svd(wc - c0, full_matrices=False)
        t_proj = (wc - c0) @ vt[0]
        ts = np.linspace(t_proj.min(), t_proj.max(), n_cl)
        cl = c0 + ts[:, None] * vt[0][None, :]
    else:
        ds = np.linalg.norm(np.diff(cl_raw, axis=0), axis=1)
        s_cum = np.concatenate([[0.0], np.cumsum(ds)])
        s_grid = np.linspace(0.0, s_cum[-1], n_cl)
        cl = np.column_stack([np.interp(s_grid, s_cum, cl_raw[:, d]) for d in range(3)])
        for d in range(3):
            cl[:, d] = ndimage.gaussian_filter1d(cl[:, d], sigma=2.0, mode="nearest")

    T = np.gradient(cl, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    N1 = np.zeros_like(T)
    N2 = np.zeros_like(T)
    ref = np.array([1.0, 0.0, 0.0]) if abs(T[0, 0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    n1 = ref - np.dot(ref, T[0]) * T[0]
    n1 /= np.linalg.norm(n1)
    N1[0] = n1
    N2[0] = np.cross(T[0], N1[0])
    for i in range(1, len(T)):
        v = np.cross(T[i - 1], T[i])
        s_ang = np.linalg.norm(v)
        c_ang = np.clip(np.dot(T[i - 1], T[i]), -1.0, 1.0)
        if s_ang < 1e-9:
            N1[i] = N1[i - 1]
        else:
            axis = v / s_ang
            ang = np.arctan2(s_ang, c_ang)
            n_prev = N1[i - 1]
            N1[i] = (
                n_prev * np.cos(ang)
                + np.cross(axis, n_prev) * np.sin(ang)
                + axis * np.dot(axis, n_prev) * (1.0 - np.cos(ang))
            )
        N1[i] -= np.dot(N1[i], T[i]) * T[i]
        N1[i] /= np.maximum(np.linalg.norm(N1[i]), 1e-9)
        N2[i] = np.cross(T[i], N1[i])
    return cl, T, N1, N2


def unwrap_centerline_orthogonal_flatmap(vol: np.ndarray, wall: np.ndarray, y_vol: np.ndarray, grid_n: int = 48):
    mask = vol[3] > 0.5
    cl, T, N1, N2 = extract_centerline_bishop_frame(mask, n_cl=64)
    wc = np.argwhere(wall).astype(np.float64)
    tree = cKDTree(cl)
    _, ci = tree.query(wc, k=1)

    s_norm = ci.astype(np.float32) / max(len(cl) - 1, 1)
    rel = wc - cl[ci]
    p1 = np.sum(rel * N1[ci], axis=1)
    p2 = np.sum(rel * N2[ci], axis=1)
    theta = np.arctan2(p2, p1).astype(np.float32)

    s_bin = np.clip((s_norm * (grid_n - 1)).astype(int), 0, grid_n - 1)
    t_bin = np.clip(((theta + np.pi) / (2.0 * np.pi) * (grid_n - 1)).astype(int), 0, grid_n - 1)

    ii, jj, kk = wc[:, 0].astype(int), wc[:, 1].astype(int), wc[:, 2].astype(int)
    U_w = np.stack([vol[0, ii, jj, kk], vol[1, ii, jj, kk], vol[2, ii, jj, kk]], axis=1).astype(np.float64)
    e_r = np.cos(theta)[:, None] * N1[ci] + np.sin(theta)[:, None] * N2[ci]
    e_th = -np.sin(theta)[:, None] * N1[ci] + np.cos(theta)[:, None] * N2[ci]
    u_T = np.sum(U_w * T[ci], axis=1).astype(np.float32)
    u_r = np.sum(U_w * e_r, axis=1).astype(np.float32)
    u_th = np.sum(U_w * e_th, axis=1).astype(np.float32)
    umag = np.linalg.norm(U_w, axis=1).astype(np.float32)
    dist = vol[4, ii, jj, kk].astype(np.float32)
    u_mag_3d = np.sqrt(vol[0] ** 2 + vol[1] ** 2 + vol[2] ** 2) * mask
    nb_u = ndimage.uniform_filter(u_mag_3d, size=3, mode="constant")[ii, jj, kk].astype(np.float32)

    feats = np.stack([u_T, u_r, u_th, umag, dist, nb_u, s_norm, np.sin(theta), np.cos(theta)], axis=0)
    fmap = np.zeros((9, grid_n, grid_n), dtype=np.float32)
    cnt = np.zeros((grid_n, grid_n), dtype=np.float32)
    ymap = np.zeros((grid_n, grid_n), dtype=np.float32)
    np.add.at(cnt, (s_bin, t_bin), 1.0)
    for c in range(9):
        np.add.at(fmap[c], (s_bin, t_bin), feats[c])
    valid = cnt > 0
    fmap[:, valid] /= cnt[valid]
    yw = y_vol[ii, jj, kk]
    np.add.at(ymap, (s_bin, t_bin), yw)
    ymap[valid] /= cnt[valid]
    return fmap, ymap, valid, s_bin, t_bin


def train_wssnet_cl_worker(args):
    tag, cfg, seed, fi, tr_s, te_s, fmaps, ymaps, valids, sbins, tbins, ch_idx = args
    torch.set_num_threads(2)
    Xtr_cat = np.concatenate([fmaps[s][ch_idx][:, valids[s]] for s in tr_s], axis=1)
    mu2 = Xtr_cat.mean(axis=1, keepdims=True)[:, :, None]
    sd2 = np.maximum(Xtr_cat.std(axis=1, keepdims=True), 1e-5)[:, :, None]

    X_tr = torch.from_numpy(np.stack([(fmaps[s][ch_idx] - mu2) / sd2 for s in tr_s]))
    M_tr = torch.from_numpy(np.stack([valids[s] for s in tr_s]))
    if cfg["norm_target"]:
        Y_tr = torch.from_numpy(np.stack([ymaps[s] / max(float(ymaps[s][valids[s]].mean()), 1e-4) for s in tr_s]))
    else:
        Y_tr = torch.from_numpy(np.stack([ymaps[s] for s in tr_s]))

    torch.manual_seed(seed * 100 + (fi if fi >= 0 else 99))
    rng = np.random.default_rng(seed * 100 + (fi if fi >= 0 else 99))
    net = WSSNet2DPatch(in_ch=len(ch_idx), base_ch=24)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    epochs = 35
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    net.train()
    for _ in range(epochs):
        perm = rng.permutation(len(tr_s))
        for st in range(0, len(perm), 16):
            bi = perm[st : st + 16]
            opt.zero_grad()
            p = net(X_tr[bi])
            loss = 0.0
            for k in range(len(bi)):
                mk = M_tr[bi[k]]
                pk = p[k][mk]
                if cfg["in_train_norm"]:
                    pk = pk / torch.clamp(pk.mean(), min=1e-5)
                yk = Y_tr[bi[k]][mk]
                l1 = F.smooth_l1_loss(pk, yk, beta=0.25)
                if cfg["corr_w"] > 0.0:
                    pc = pk - pk.mean()
                    yc = yk - yk.mean()
                    corr = (pc * yc).sum() / torch.sqrt((pc**2).sum() * (yc**2).sum() + 1e-8)
                    loss = loss + l1 + cfg["corr_w"] * (1.0 - corr)
                else:
                    loss = loss + l1
            (loss / len(bi)).backward()
            opt.step()
        sched.step()

    net.eval()
    preds = {}
    with torch.no_grad():
        for s in te_s:
            xt = torch.from_numpy(((fmaps[s][ch_idx] - mu2) / sd2)[None])
            pmap = net(xt)[0].numpy()
            preds[s] = pmap[sbins[s], tbins[s]].astype(np.float32)
    sd_cpu = {k: v.cpu().numpy() for k, v in net.state_dict().items()} if fi == -1 else None
    return (tag, seed, fi, preds, sd_cpu, mu2, sd2)
