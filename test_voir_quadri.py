import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import svd

# === Données ===
uv = np.array([[102, 202], [210, 215], [183, 309], [90, 310]], dtype=np.float64)  # Caméra (pixels)
xy = np.array([[15, 18], [22, 22], [19, 30], [11, 27]], dtype=np.float64)          # Robot (mm)
scale_mm_per_px = 0.1  # Échelle supposée connue

# === Affichage ===
def plot_quad(ax, pts, title, color):
    closed = np.vstack([pts, pts[0]])
    ax.plot(closed[:, 0], closed[:, 1], marker='o', color=color)
    for i, (a, b) in enumerate(pts):
        ax.text(a, b, f"P{i}", fontsize=10)
    ax.set_title(title)
    ax.set_aspect('equal')
    ax.grid(True)

def set_common_limits(axs, all_pts):
    all_pts = np.vstack(all_pts)
    min_x, max_x = np.min(all_pts[:, 0]), np.max(all_pts[:, 0])
    min_y, max_y = np.min(all_pts[:, 1]), np.max(all_pts[:, 1])
    for ax in axs:
        ax.set_xlim(min_x - 5, max_x + 5)
        ax.set_ylim(min_y - 5, max_y + 5)

def show_two_plots(pts1, label1, color1, pts2, label2, color2, title):
    fig, axs = plt.subplots(1, 2, figsize=(12, 6))
    plot_quad(axs[0], pts1, label1, color1)
    plot_quad(axs[1], pts2, label2, color2)
    set_common_limits(axs, [pts1, pts2])
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()

# === Étape 1 : Affichage initial ===
show_two_plots(uv, "Plan caméra (u,v)", "blue", xy, "Plan robot (x,y)", "green", "Étape 1 : Données d'origine")

# === Étape 2 : Transformation affine (caméra -> robot) ===
def compute_affine(uv_pts, xy_pts):
    U = np.hstack([uv_pts, np.ones((len(uv_pts), 1))])
    A = np.linalg.lstsq(U, xy_pts, rcond=None)[0]
    xy_est = U @ A
    return xy_est, A

xy_est_affine, A_affine = compute_affine(uv, xy)
show_two_plots(xy, "Robot réel", "green", xy_est_affine, "Estimation affine", "red", "Étape 2 : Transformation affine")

# === Étape 3 : Correction du robot pour coller à l’estimation affine ===
xy_corrected = xy_est_affine.copy()
show_two_plots(xy_est_affine, "Estimation affine", "red", xy_corrected, "Robot corrigé", "purple", "Étape 3 : Robot corrigé")

# === Étape 4 : Reprojection via l’échelle (px → mm) ===
xy_scaled = uv * scale_mm_per_px
show_two_plots(xy_scaled, "Caméra reprojetée (échelle)", "orange", xy_corrected, "Robot corrigé", "purple", "Étape 4 : Reprojection directe par échelle")

# === Étape 5 : Estimation transformation rigide (xy_scaled -> xy_corrected) ===
def rigid_transform_2D(A, B):
    centroid_A = np.mean(A, axis=0)
    centroid_B = np.mean(B, axis=0)
    AA = A - centroid_A
    BB = B - centroid_B
    H = AA.T @ BB
    U, _, Vt = svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[1,:] *= -1
        R = Vt.T @ U.T
    t = centroid_B - R @ centroid_A
    theta = np.arctan2(R[1, 0], R[0, 0])
    return R, t, theta

R, t, theta = rigid_transform_2D(xy_scaled, xy_corrected)
xy_rigid_est = (R @ xy_scaled.T).T + t

# === Affichage final : estimation rigide vs robot corrigé ===
fig, ax = plt.subplots(figsize=(7, 7))
plot_quad(ax, xy, "Robot", "purple")
plot_quad(ax, xy_rigid_est, "Reprojection rigide", "orange")
for i in range(4):
    ax.arrow(xy_rigid_est[i, 0], xy_rigid_est[i, 1],
             xy_corrected[i, 0] - xy_rigid_est[i, 0],
             xy_corrected[i, 1] - xy_rigid_est[i, 1],
             head_width=0.2, color='gray', linestyle='dotted')
set_common_limits([ax], [xy, xy_rigid_est])
ax.set_title(f"Étape 5 : Transformation rigide\nθ = {np.degrees(theta):.2f}°, tx = {t[0]:.2f}, ty = {t[1]:.2f}")
plt.tight_layout()
plt.show()
