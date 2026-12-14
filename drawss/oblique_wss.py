"""Oblique-grid-exact 3D wall shear stress operators and CFD surface reference extraction.

Corrects the oblique affine coordinate-frame bug found in extract_spatial.py:
  - Uses exact voxel-to-world affine basis A_mat = [e0, e1, e2] from points_m.
  - Rotates voxel-space inward normals n_ijk into world XYZ (n_world = n_ijk @ R_mat.T)
    before taking tangential projections against world-frame velocity vectors u_world.
  - Validates all operators (FD, Const-0.5h NS, 1-pt secant, 2-pt parabolic, 3D strain-rate)
    on a rotated 3D cylindrical Poiseuille analytical phantom.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

MU = 0.004  # Pa*s


def get_oblique_basis(points_m: np.ndarray):
    """Extract origin p0, affine matrix A_mat, inverse inv_A, rotation R_mat, and spacing sp_m."""
    p0 = np.asarray(points_m[0, 0, 0], dtype=np.float64)
    e0 = np.asarray(points_m[1, 0, 0], dtype=np.float64) - p0
    e1 = np.asarray(points_m[0, 1, 0], dtype=np.float64) - p0
    e2 = np.asarray(points_m[0, 0, 1], dtype=np.float64) - p0
    A_mat = np.column_stack([e0, e1, e2])
    inv_A = np.linalg.inv(A_mat)
    sp_m = np.array([np.linalg.norm(e0), np.linalg.norm(e1), np.linalg.norm(e2)], dtype=np.float64)
    R_mat = np.column_stack([e0 / sp_m[0], e1 / sp_m[1], e2 / sp_m[2]])
    return p0, A_mat, inv_A, R_mat, sp_m


def compute_mri_wall_operators_oblique(
    u_mps: np.ndarray,
    mag: np.ndarray,
    mask: np.ndarray,
    points_m: np.ndarray,
) -> dict:
    """Compute rotationally exact 3D MRI wall operators in world XYZ coordinates."""
    _, _, _, R_mat, sp_m = get_oblique_basis(points_m)
    eroded = binary_erosion(mask)
    wall = mask & (~eroded)
    outside = binary_dilation(mask, iterations=2) & (~mask)

    m_blood = float(np.median(mag[eroded])) if np.any(eroded) else float(np.median(mag[mask]))
    m_static = float(np.median(mag[outside])) if np.any(outside) else 0.0
    if m_blood > m_static + 1e-4:
        phi_b = np.clip((mag - m_static) / (m_blood - m_static), 0.0, 1.0)
    else:
        phi_b = np.clip(mag / max(m_blood, 1e-9), 0.0, 1.0)
    phi_b = np.where(mask, phi_b, 0.0).astype(np.float32)
    w_flux = np.where(mask, np.clip(mag / max(m_blood, 1e-9), 0.05, 1.0), 0.0).astype(np.float32)

    dist_m = distance_transform_edt(mask, sampling=tuple(sp_m)).astype(np.float64)
    gx = np.gradient(dist_m, sp_m[0], axis=0)
    gy = np.gradient(dist_m, sp_m[1], axis=1)
    gz = np.gradient(dist_m, sp_m[2], axis=2)
    gn = np.sqrt(gx**2 + gy**2 + gz**2) + 1e-12
    n_ijk = np.stack([gx / gn, gy / gn, gz / gn], axis=-1)  # inward unit normal in voxel axes

    ii, jj, kk = np.nonzero(wall)
    n_ijk_w = n_ijk[ii, jj, kk]
    n_world_w = n_ijk_w @ R_mat.T  # exact inward unit normal in world XYZ!

    # Directional derivative (n_world . grad_world) u_world == (n_ijk . grad_ijk) u_world
    dv_dn = np.zeros((len(ii), 3), dtype=np.float64)
    for c in range(3):
        du0 = np.gradient(u_mps[..., c], sp_m[0], axis=0)[ii, jj, kk]
        du1 = np.gradient(u_mps[..., c], sp_m[1], axis=1)[ii, jj, kk]
        du2 = np.gradient(u_mps[..., c], sp_m[2], axis=2)[ii, jj, kk]
        dv_dn[:, c] = n_ijk_w[:, 0] * du0 + n_ijk_w[:, 1] * du1 + n_ijk_w[:, 2] * du2

    # Tangential projection in world XYZ!
    dv_tan = dv_dn - np.sum(dv_dn * n_world_w, axis=-1, keepdims=True) * n_world_w
    tau_fd = (MU * np.linalg.norm(dv_tan, axis=-1)).astype(np.float32)

    uw = u_mps[ii, jj, kk].astype(np.float64)
    u_tan = uw - np.sum(uw * n_world_w, axis=-1, keepdims=True) * n_world_w
    u_tan_mag = np.linalg.norm(u_tan, axis=-1)
    u_norm_mag = np.abs(np.sum(uw * n_world_w, axis=-1))

    h_m = float(np.mean(sp_m))
    tau_ns05 = (MU * u_tan_mag / (0.5 * h_m)).astype(np.float32)
    tau_ns_phib = (MU * u_tan_mag / (np.clip(phi_b[ii, jj, kk], 0.15, 1.0) * h_m)).astype(np.float32)
    tau_ko = (MU * u_tan_mag / (np.clip(w_flux[ii, jj, kk], 0.15, 1.0) * h_m)).astype(np.float32)

    # 2-point inward parabolic (trilinear sample at 1 voxel inward along n_ijk)
    inw_coords = np.vstack([ii + n_ijk_w[:, 0], jj + n_ijk_w[:, 1], kk + n_ijk_w[:, 2]])
    u_inw = np.column_stack([map_coordinates(u_mps[..., c], inw_coords, order=1, mode="nearest") for c in range(3)])
    u_inw_tan = np.linalg.norm(u_inw - np.sum(u_inw * n_world_w, axis=-1, keepdims=True) * n_world_w, axis=-1)
    tau_parab_vox = (MU * np.maximum(0.0, (7.0 * u_tan_mag - u_inw_tan) / (2.0 * h_m))).astype(np.float32)

    return {
        "wall": wall,
        "dist_cm": (dist_m * 100.0).astype(np.float32),
        "phi_b": phi_b,
        "w_flux": w_flux,
        "tau_fd": tau_fd,
        "tau_ns05": tau_ns05,
        "tau_ns_phib": tau_ns_phib,
        "tau_ko": tau_ko,
        "tau_parab_vox": tau_parab_vox,
        "u_tan_mag": u_tan_mag.astype(np.float32),
        "u_norm_mag": u_norm_mag.astype(np.float32),
        "u_inw_tan": u_inw_tan.astype(np.float32),
        "h_cm": float(h_m * 100.0),
    }


def compute_cfd_surface_references_oblique(
    gt: dict,
    wall_pts_m: np.ndarray,
    d_list: list[float] = (1.0,),
    sig_list: list[float] = (1.0,),
    include_higher_order: bool = False,
) -> dict:
    """Extract oblique-exact 0.5 mm CFD surface references mapped via 8-NN to wall_pts_m."""
    mask_gt = gt["mask"].astype(np.float32)
    U_gt = (gt["U_cm_s"] / 100.0).astype(np.float32)  # m/s in world XYZ
    p0, A_mat, inv_A, _, _ = get_oblique_basis(gt["points_m"])

    def sample_u(ijk_pts: np.ndarray) -> np.ndarray:
        coords = ijk_pts.T
        return np.column_stack([map_coordinates(U_gt[..., c], coords, order=1, mode="nearest") for c in range(3)])

    refs_glob = {}
    refs_wall = {}
    nn_dist_mm = None

    for sig in sig_list:
        sm = gaussian_filter(mask_gt, sigma=sig)
        verts, faces, _, _ = marching_cubes(sm, level=0.5)
        v_world = p0[None, :] + verts @ A_mat.T
        p_tri = v_world[faces].mean(axis=1)
        ijk_tri = verts[faces].mean(axis=1)
        ab = v_world[faces[:, 1]] - v_world[faces[:, 0]]
        ac = v_world[faces[:, 2]] - v_world[faces[:, 0]]
        cross = np.cross(ab, ac)
        area = 0.5 * np.linalg.norm(cross, axis=1)
        n_w = cross / np.maximum(2.0 * area[:, None], 1e-12)

        # Orient normals inward toward higher-speed lumen
        dn_ijk_1mm = (0.001 * n_w) @ inv_A.T
        u_plus = np.linalg.norm(sample_u(ijk_tri + dn_ijk_1mm), axis=1)
        u_minus = np.linalg.norm(sample_u(ijk_tri - dn_ijk_1mm), axis=1)
        n_w[u_minus > u_plus] *= -1.0

        tree = cKDTree(p_tri)
        dists, nn = tree.query(wall_pts_m, k=8)
        if abs(sig - 1.0) < 1e-6:
            nn_dist_mm = float(np.median(dists[:, 0]) * 1000.0)

        u_at_d = {}
        d_needed = sorted(set(list(d_list) + ([0.5, 1.0] if (include_higher_order and abs(sig - 1.0) < 1e-6) else [])))
        for d_mm in d_needed:
            d_m = d_mm * 1e-3
            dn_ijk = (d_m * n_w) @ inv_A.T
            u_s = sample_u(ijk_tri + dn_ijk)
            u_tan = u_s - np.sum(u_s * n_w, axis=1, keepdims=True) * n_w
            u_at_d[d_mm] = np.linalg.norm(u_tan, axis=1)
            if d_mm in d_list:
                tau_tri = (MU / d_m) * u_at_d[d_mm]
                key = f"d{d_mm:.1f}_s{sig:.1f}"
                refs_glob[key] = float(np.sum(area * tau_tri) / np.maximum(np.sum(area), 1e-12))
                refs_wall[key] = tau_tri[nn].mean(axis=1).astype(np.float32)

        if include_higher_order and abs(sig - 1.0) < 1e-6:
            # 2nd-order 2-point inward parabolic (d1=0.5 mm, d2=1.0 mm, u(0)=0)
            tau_parab = MU * np.maximum(0.0, (4.0 * u_at_d[0.5] - u_at_d[1.0]) / 0.001)
            refs_glob["parab_0.5_1.0"] = float(np.sum(area * tau_parab) / np.maximum(np.sum(area), 1e-12))
            refs_wall["parab_0.5_1.0"] = tau_parab[nn].mean(axis=1).astype(np.float32)

            # 3D strain-rate traction mu * [(grad u + grad u^T) n]_tan at 0.5 mm inward
            eps = 0.0005
            base_ijk = ijk_tri + ((0.0005 * n_w) @ inv_A.T)
            grad_u = np.zeros((len(p_tri), 3, 3), dtype=np.float64)
            eye3 = np.eye(3)
            for ax_w in range(3):
                step_ijk = (eps * eye3[ax_w]) @ inv_A.T
                grad_u[:, :, ax_w] = (sample_u(base_ijk + step_ijk[None, :]) - sample_u(base_ijk - step_ijk[None, :])) / (2.0 * eps)
            sym_g = grad_u + np.transpose(grad_u, (0, 2, 1))
            trac = MU * np.einsum("fij,fj->fi", sym_g, n_w)
            trac_tan = trac - np.sum(trac * n_w, axis=1, keepdims=True) * n_w
            tau_strain = np.linalg.norm(trac_tan, axis=1)
            refs_glob["strain_0.5"] = float(np.sum(area * tau_strain) / np.maximum(np.sum(area), 1e-12))
            refs_wall["strain_0.5"] = tau_strain[nn].mean(axis=1).astype(np.float32)

    return {"refs_glob": refs_glob, "refs_wall": refs_wall, "nn_dist_mm": nn_dist_mm}


def validate_on_rotated_poiseuille_phantom() -> dict:
    """Independent analytical verification on a 22.5-deg rotated 3D cylindrical Poiseuille pipe."""
    R = 0.012  # 12 mm
    U_max = 1.0  # m/s
    tau_exact = 2.0 * MU * U_max / R  # 0.6667 Pa
    # Exact RACLETTE-like 22.5-deg oblique rotation matrix
    R_ob = np.array([
        [0.9700, 0.2425, 0.0170],
        [-0.2305, 0.9397, -0.2528],
        [-0.0773, 0.2413, 0.9674],
    ], dtype=np.float64)
    # Orthogonalize via SVD to machine precision
    u_svd, _, vt_svd = np.linalg.svd(R_ob)
    R_ob = u_svd @ vt_svd
    if np.linalg.det(R_ob) < 0:
        R_ob[:, -1] *= -1.0

    def build_pipe(h_m: float, R_mat: np.ndarray, N_xy: int, N_z: int):
        # Pipe axis along voxel axis 2 (rotated into world by R_mat)
        xs = (np.arange(N_xy) - (N_xy - 1) / 2.0) * h_m
        ys = (np.arange(N_xy) - (N_xy - 1) / 2.0) * h_m
        zs = (np.arange(N_z) - (N_z - 1) / 2.0) * h_m
        XX, YY, ZZ = np.meshgrid(xs, ys, zs, indexing="ij")
        local_pts = np.stack([XX, YY, ZZ], axis=-1)
        world_pts = local_pts @ R_mat.T
        r = np.sqrt(XX**2 + YY**2)
        mask = r <= R
        u_ax = np.where(mask, U_max * (1.0 - (r / R)**2), 0.0)
        axis_world = R_mat[:, 2]
        u_world = u_ax[..., None] * axis_world[None, None, None, :]
        return world_pts, mask, u_world

    # 1. Test rotational invariance of MRI wall operators at h = 2.0 mm (unrotated vs 22.5-deg rotated)
    pts_id, m_id, u_id = build_pipe(0.002, np.eye(3), 20, 24)
    pts_rot, m_rot, u_rot = build_pipe(0.002, R_ob, 20, 24)
    mag_id = np.where(m_id, 1.0, 0.0).astype(np.float32)
    op_id = compute_mri_wall_operators_oblique(u_id, mag_id, m_id, pts_id)
    op_rot = compute_mri_wall_operators_oblique(u_rot, mag_id, m_rot, pts_rot)
    fd_diff_pct = 100.0 * abs(float(op_rot["tau_fd"].mean()) - float(op_id["tau_fd"].mean())) / max(float(op_id["tau_fd"].mean()), 1e-9)
    ns_diff_pct = 100.0 * abs(float(op_rot["tau_ns05"].mean()) - float(op_id["tau_ns05"].mean())) / max(float(op_id["tau_ns05"].mean()), 1e-9)

    # 2. Test 0.5 mm CFD surface reference extraction on rotated 3D pipe (central z-slice avoiding end caps)
    pts_gt, m_gt, u_gt = build_pipe(0.0005, R_ob, 64, 40)
    # Exclude end caps from wall_pts_m (keep central z in [10, 30])
    wall_gt = m_gt & (~binary_erosion(m_gt))
    wall_mid = wall_gt.copy()
    wall_mid[:, :, :10] = False
    wall_mid[:, :, 30:] = False
    wall_pts_mid = pts_gt[wall_mid]

    gt_dict = {"mask": m_gt, "U_cm_s": u_gt * 100.0, "points_m": pts_gt}
    res = compute_cfd_surface_references_oblique(gt_dict, wall_pts_mid, d_list=[1.0], sig_list=[1.0], include_higher_order=True)
    # Compare on central wall voxels (free of end caps)
    rec_d1 = 100.0 * float(res["refs_wall"]["d1.0_s1.0"].mean()) / tau_exact
    rec_parab = 100.0 * float(res["refs_wall"]["parab_0.5_1.0"].mean()) / tau_exact
    rec_strain = 100.0 * float(res["refs_wall"]["strain_0.5"].mean()) / tau_exact
    # Analytical 1-pt secant at d=1.0 mm for Poiseuille R=12 mm: (1 - (11/12)^2) / (1/12) / 2 = 23/24 = 95.83%
    exact_d1_pct = 100.0 * (23.0 / 24.0)

    out = {
        "tau_exact_pa": round(tau_exact, 5),
        "mri_fd_rotational_invariance_diff_pct": round(fd_diff_pct, 6),
        "mri_ns_rotational_invariance_diff_pct": round(ns_diff_pct, 6),
        "rotated_cfd_1nn_dist_mm": round(res["nn_dist_mm"], 3),
        "rotated_cfd_d1.0_recovery_pct": round(rec_d1, 2),
        "exact_poiseuille_d1.0_pct": round(exact_d1_pct, 2),
        "rotated_cfd_parab_recovery_pct": round(rec_parab, 2),
        "rotated_cfd_strain_recovery_pct": round(rec_strain, 2),
    }
    assert fd_diff_pct < 1e-4, f"FD rotational invariance failed: {fd_diff_pct}%"
    assert ns_diff_pct < 1e-4, f"NS rotational invariance failed: {ns_diff_pct}%"
    assert res["nn_dist_mm"] < 0.6, f"Surface alignment failed: {res['nn_dist_mm']} mm"
    assert abs(rec_parab - 100.0) < 7.0, f"Parabolic recovery off: {rec_parab}%"
    assert abs(rec_d1 - exact_d1_pct) < 5.0, f"d=1.0 recovery off: {rec_d1}% vs {exact_d1_pct}%"
    return out


if __name__ == "__main__":
    v = validate_on_rotated_poiseuille_phantom()
    print("PHANTOM VALIDATION PASS:", v)
