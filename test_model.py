import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# === 1. Reprise de vos fonctions de calcul de features ===
def moments_order_2(points):
    """Calcule les moments centrés d'ordre 2."""
    centroid = np.mean(points, axis=0)
    x = points[:,0] - centroid[0]
    y = points[:,1] - centroid[1]
    mu20 = np.mean(x**2)
    mu02 = np.mean(y**2)
    mu11 = np.mean(x*y)
    return mu20, mu02, mu11

def area_quadrilateral(points):
    """Calcul de l'aire par la formule de shoelace."""
    x = points[:,0]
    y = points[:,1]
    return 0.5 * np.abs(np.dot(x, np.roll(y,1)) - np.dot(y, np.roll(x,1)))

def perimeter_quadrilateral(points):
    """Calcul du périmètre."""
    dists = np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1)
    return np.sum(dists)

def internal_angles(points):
    """Calcule les 4 angles internes en radians."""
    def angle_between(v1, v2):
        cos_theta = np.clip(np.dot(v1,v2) / (np.linalg.norm(v1)*np.linalg.norm(v2)), -1,1)
        return np.arccos(cos_theta)
    
    angles = []
    for i in range(4):
        p0 = points[i]
        p1 = points[(i-1)%4]
        p2 = points[(i+1)%4]
        v1 = p1 - p0
        v2 = p2 - p0
        angles.append(angle_between(v1, v2))
    return np.array(angles)

def distances_between_points(points):
    """Calcul des 6 distances uniques entre les points."""
    dists = []
    for i in range(4):
        for j in range(i+1,4):
            dists.append(np.linalg.norm(points[i] - points[j]))
    return np.array(dists)

def compute_features(points_ref, points_def):
    """Calcule toutes les features comme dans votre pipeline d'entraînement."""
    # Features pour la référence
    area_ref = area_quadrilateral(points_ref)
    perimeter_ref = perimeter_quadrilateral(points_ref)
    scale_ref = np.sqrt(area_ref)
    
    # Features pour la déformée
    area_def = area_quadrilateral(points_def)
    perimeter_def = perimeter_quadrilateral(points_def)
    
    # Distances normalisées
    dists_ref = distances_between_points(points_ref) / perimeter_ref
    dists_def = distances_between_points(points_def) / perimeter_def
    dist_diffs = np.abs(dists_def - dists_ref)
    
    # Angles
    angles_ref = internal_angles(points_ref)
    angles_def = internal_angles(points_def)
    angle_diffs = np.abs(angles_def - angles_ref)
    angle_diffs = np.minimum(angle_diffs, 2*np.pi - angle_diffs)
    
    # Moments
    mu20_ref, mu02_ref, mu11_ref = moments_order_2(points_ref)
    mu20_def, mu02_def, mu11_def = moments_order_2(points_def)
    
    mu20_ref_n = mu20_ref / area_ref
    mu02_ref_n = mu02_ref / area_ref
    mu11_ref_n = mu11_ref / area_ref
    
    mu20_def_n = mu20_def / area_def
    mu02_def_n = mu02_def / area_def
    mu11_def_n = mu11_def / area_def
    
    moment_diffs = np.array([
        np.abs(mu20_def_n - mu20_ref_n),
        np.abs(mu02_def_n - mu02_ref_n),
        np.abs(mu11_def_n - mu11_ref_n)
    ])
    
    # Rapport d'aspect
    M_ref = np.array([[mu20_ref_n, mu11_ref_n], [mu11_ref_n, mu02_ref_n]])
    M_def = np.array([[mu20_def_n, mu11_def_n], [mu11_def_n, mu02_def_n]])
    
    eigvals_ref, _ = np.linalg.eigh(M_ref)
    eigvals_def, _ = np.linalg.eigh(M_def)
    
    aspect_ratio_ref = np.sqrt(eigvals_ref[1]/eigvals_ref[0]) if eigvals_ref[0] > 1e-6 else 1.0
    aspect_ratio_def = np.sqrt(eigvals_def[1]/eigvals_def[0]) if eigvals_def[0] > 1e-6 else 1.0
    aspect_diff = np.abs(aspect_ratio_def - aspect_ratio_ref)
    
    # Construction du vecteur de features final
    features = np.concatenate([
        dist_diffs,
        angle_diffs,
        moment_diffs,
        [aspect_diff]
    ])
    
    return features, scale_ref

# === 2. Classe du modèle (identique à l'entraînement) ===
class DeformationPredictor(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.main = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, output_dim)
        )
    
    def forward(self, x):
        return self.main(x)

# === 3. Fonction de chargement du modèle ===
def load_model(model_path, input_dim=14, output_dim=8):
    checkpoint = torch.load(model_path, map_location='cpu')
    
    # Création du modèle et chargement des poids
    model = DeformationPredictor(input_dim, output_dim)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    
    # Reconstruction du scaler
    class DualScaler:
        def __init__(self):
            self.feature_scaler = StandardScaler()
            self.target_scaler = MinMaxScaler((-1, 1))
            
        def set_params(self, feature_mean, feature_scale, target_min, target_scale):
            self.feature_scaler.mean_ = feature_mean
            self.feature_scaler.scale_ = feature_scale
            self.target_scaler.min_ = target_min
            self.target_scaler.scale_ = target_scale
    
    scaler = DualScaler()
    scaler.set_params(
        checkpoint['scaler_state']['feature_mean'],
        checkpoint['scaler_state']['feature_scale'],
        checkpoint['scaler_state']['target_min'],
        checkpoint['scaler_state']['target_scale']
    )
    
    return model, scaler

# === 4. Fonction de prédiction ===
def predict_deformation(model, scaler, quad_ref, quad_def):
    # Calcul des features
    features, scale_ref = compute_features(quad_ref, quad_def)
    
    # Normalisation
    features_scaled = (features - scaler.feature_scaler.mean_) / scaler.feature_scaler.scale_
    
    # Prédiction
    with torch.no_grad():
        features_tensor = torch.tensor(features_scaled, dtype=torch.float32).unsqueeze(0)
        pred_scaled = model(features_tensor).numpy()[0]
    
    # Dénormalisation
    pred = pred_scaled * scaler.target_scaler.scale_ + scaler.target_scaler.min_
    
    # Reshape en (4 points, 2 coordonnées)
    deformation_vectors = pred.reshape(4, 2) * scale_ref
    
    return deformation_vectors

# === 5. Visualisation ===
def plot_results(quad_ref, quad_def, deformation_vectors):
    plt.figure(figsize=(10, 8))
    
    # Quadrilatères
    for quad, color, label in zip([quad_ref, quad_def], ['green', 'red'], ['Référence', 'Déformé']):
        closed_quad = np.vstack([quad, quad[0]])
        plt.plot(closed_quad[:,0], closed_quad[:,1], 'o-', color=color, label=label)
    
    # Vecteurs de déformation prédits
    for i, (point, vec) in enumerate(zip(quad_ref, deformation_vectors)):
        plt.arrow(point[0], point[1], vec[0], vec[1], 
                 head_width=0.05, head_length=0.1, fc='blue', ec='blue')
        plt.text(point[0]+vec[0]/2, point[1]+vec[1]/2, f'P{i}', fontsize=12)
    
    plt.title('Prédiction des déformations', fontsize=14)
    plt.legend()
    plt.grid(True)
    plt.axis('equal')
    plt.show()

# === 6. Exemple d'utilisation ===
if __name__ == "__main__":
    # Chargement du modèle (remplacer par votre vrai chemin)
    MODEL_PATH = "best_model.pth"
    model, scaler = load_model(MODEL_PATH)
    
    # Exemple de quadrilatères (remplacer par vos vrais points)
    quad_ref = np.array([
        [5.0, 8.0],
        [1.0, -4.2],
        [1.2, 1.0],
        [0.2, 1.0]
    ])
    
    # Création d'une déformation artificielle pour le test
    quad_def = quad_ref.copy()
    quad_def[0] += [0.1, 0.2]  # Déformation du point 0
    quad_def[2] += [-0.15, 0.1]  # Déformation du point 2
    
    # Angle
    theta=np.pi-0.05
    
    # Translation
    tx=48
    ty=-12
    
    # matrice de rotation 2D
    R = np.array([[np.cos(theta), -np.sin(theta)],
                      [np.sin(theta),  np.cos(theta)]])
        
    # 5. quadrilatère déformé + transformé rigidement
    quad_deformed_transformed = (R @ quad_def.T).T + np.array([tx, ty])
    
    # Prédiction
    deformation_vectors = predict_deformation(model, scaler, quad_ref, quad_deformed_transformed)
    
    print("Vecteurs de déformation prédits:")
    print(deformation_vectors)
    
    # Déformations réelles (pour comparaison)
    real_deformations = quad_def - quad_ref
    print("\nVecteurs de déformation réels:")
    print(real_deformations)
    
    # Erreur
    error = np.linalg.norm(deformation_vectors - real_deformations, axis=1)
    print("\nErreur par point:")
    print(error)
    
    # Visualisation
    plot_results(quad_ref,quad_deformed_transformed, deformation_vectors)