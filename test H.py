import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

# Données brutes
points_camera = np.array([
    [687.2, 1790.8],
    [2465.9, 1783.4],
    [2459.5, 284.7],
    [677.3, 291.0]
])

points_robot = np.array([
    [16, 13],
    [155, 13],
    [155, 130],
    [16, 130]
])

erreur = np.array([
    [0, 0],
    [0, 0],
    [0, 0],
    [0, 0]
])

points_camera = points_camera + erreur

# Échelle (pixels/mm)
scale = 12.76  # px/mm

# --- Transformation affine ---
def fit_affine_transform(src, dst):
    X = np.hstack([src, np.ones((src.shape[0], 1))])
    Y = dst
    theta = np.linalg.lstsq(X, Y, rcond=None)[0]
    return theta[:2].T, theta[2]

A, t = fit_affine_transform(points_camera, points_robot)
projected_affine = points_camera @ A.T + t

# --- Transformation rigide CORRIGÉE ---
def rigid_transform_error(params, src, dst):
    theta = params[0]
    R = np.array([
        [np.cos(theta), np.sin(theta)],
        [-np.sin(theta), np.cos(theta)]
    ])
    # Translation calculée à partir des barycentres
    t = np.mean(dst, axis=0) - (np.mean(src, axis=0) @ R.T)
    transformed = src @ R.T + t
    return (transformed - dst).ravel()

# Conversion et inversion Y
camera_points_mm = points_camera / scale
camera_points_mm[:, 1] = -camera_points_mm[:, 1]  # Inversion Y

# Calcul de la transformation rigide
res = least_squares(rigid_transform_error, [0], args=(camera_points_mm, points_robot))
theta = res.x[0]

R = np.array([
    [np.cos(theta), np.sin(theta)],
    [-np.sin(theta), np.cos(theta)]
])
t_rigid = np.mean(points_robot, axis=0) - (np.mean(camera_points_mm, axis=0) @ R.T)
projected_rigid = camera_points_mm @ R.T + t_rigid

# --- Analyse des erreurs ---
errors_affine = np.linalg.norm(projected_affine - points_robot, axis=1)
errors_rigid = np.linalg.norm(projected_rigid - points_robot, axis=1)

print(f"Erreur RMS affine: {np.sqrt(np.mean(errors_affine**2)):.3f} mm")
print(f"Erreur RMS rigide: {np.sqrt(np.mean(errors_rigid**2)):.3f} mm")
print(f"Rotation rigide: {np.degrees(theta):.2f}°")
print(f"Translation rigide: {t_rigid} mm")

# --- Visualisation ---
bary_cam = np.mean(points_camera, axis=0)
bary_rob = np.mean(points_robot, axis=0)

plt.figure(figsize=(14, 8))
N = 2000  # Nombre de points
markers = ['.', '.', '.', '.']  # Marqueurs distincts
affine_colors = ['red', 'green', 'blue', 'purple']
rigid_colors = ['darkred', 'darkgreen', 'darkblue', 'indigo']

for i in range(4):
    # Génération des points
    cam_pts = np.linspace(bary_cam, points_camera[i], N)
    rob_true = np.linspace(bary_rob, points_robot[i], N)
    
    # Calculs des projections
    rob_affine = cam_pts @ A.T + t
    cam_mm = cam_pts / scale
    cam_mm[:, 1] = -cam_mm[:, 1]
    rob_rigid = cam_mm @ R.T + t_rigid
    
    # Calcul des distances et erreurs
    distances = np.linspace(0, np.linalg.norm(points_robot[i]-bary_rob), N)
    err_affine = np.linalg.norm(rob_true - rob_affine, axis=1)
    err_rigid = np.linalg.norm(rob_true - rob_rigid, axis=1)
    
    # Affichage avec plot (beaucoup plus rapide que scatter)
    plt.plot(distances, err_affine, 
             marker="x", color=affine_colors[i],
             linestyle='', markersize=2,
             label=f'Affine P{i+1}')
    
    plt.plot(distances, err_rigid,
             marker=markers[i], color=rigid_colors[i],
             linestyle='', markersize=2, markeredgewidth=1,
             markerfacecolor='none',
             label=f'Rigide P{i+1}')

plt.axhline(0, color='k', linestyle=':')
plt.xlabel("Distance depuis le barycentre (mm)", fontsize=12)
plt.ylabel("Erreur (mm)", fontsize=12)
plt.title(f"Erreurs par point (N={N})", fontsize=14)
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# 1. Préparation des données (déjà converties en mm avec inversion Y)
points_camera_mm = points_camera / scale
points_camera_mm[:, 1] = -points_camera_mm[:, 1]

# 2. Calcul des directions pour chaque point
angles_robot = []
angles_camera = []
rayons_robot = []
rayons_camera = []

# --- Version finale corrigée ---
# --- 2ème Graphique : Version définitive ---
# 1. Conversion cohérente en mm avec inversion Y
points_camera_mm = points_camera / scale
points_camera_mm[:, 1] = -points_camera_mm[:, 1]

# 2. Paramètres du cercle
bary_rob = np.mean(points_robot, axis=0)
bary_cam_mm = np.mean(points_camera_mm, axis=0)

# 3. Création des cercles uniques (pas d'interpolation)
rayon_robot = np.linalg.norm(points_robot[0] - bary_rob)
rayon_camera = np.linalg.norm(points_camera_mm[0] - bary_cam_mm)

N_angles = 360
angles = np.linspace(0, 2*np.pi, N_angles)

# 4. Génération des points
circle_robot = bary_rob + rayon_robot * np.column_stack([np.cos(angles), np.sin(angles)])
circle_camera_mm = bary_cam_mm + rayon_camera * np.column_stack([np.cos(angles), np.sin(angles)])

# 5. Reprojection rigide
projected_points = circle_camera_mm @ R.T + t_rigid

# 6. Calcul des erreurs brutes
raw_errors = projected_points - circle_robot

# 7. Affichage
plt.figure(figsize=(14, 7))
plt.plot(np.degrees(angles), raw_errors, 'r-', linewidth=2)
plt.xlabel("Angle [°]", fontsize=12)
plt.ylabel("Erreur de reprojection [mm]", fontsize=12)
plt.title("Erreurs angulaires brutes (sans interpolation)", fontsize=14)
plt.grid(True)

# Ajout des points de référence
for i in range(4):
    angle = np.arctan2(points_robot[i,1]-bary_rob[1], points_robot[i,0]-bary_rob[0])+np.pi
    plt.axvline(np.degrees(angle), color='k', linestyle=':', alpha=0.5)

plt.show()

print(f"Erreur moyenne: {np.mean(raw_errors):.2f} mm")
print(f"Erreur maximale: {np.max(raw_errors):.2f} mm")