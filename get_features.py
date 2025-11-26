import numpy as np
import pandas as pd
from scipy.spatial import distance
from scipy.linalg import svd

def center_and_align(quad):
    """Centre le quadrilatère à l'origine et aligne le premier segment sur l'axe x."""
    # Centrer à l'origine
    centroid = np.mean(quad, axis=0)
    centered_quad = quad - centroid

    # Aligner le premier segment sur l'axe x
    v = centered_quad[1] - centered_quad[0]
    angle = np.arctan2(v[1], v[0])
    rotation_matrix = np.array([
        [np.cos(-angle), -np.sin(-angle)],
        [np.sin(-angle), np.cos(-angle)]
    ])
    aligned_quad = np.dot(centered_quad, rotation_matrix.T)
    return aligned_quad

def compute_all_features(ref_quad, def_quad):
    """Calcule l'ensemble complet des features géométriques et physiques"""
    features = {}

    # 1. Features géométriques de base
    features.update(compute_geometric_features(ref_quad, def_quad))

    # 2. Features de mécanique des milieux continus
    features.update(compute_continuum_mechanics_features(ref_quad, def_quad))

    # 3. Features topologiques avancées
    features.update(compute_topological_features(ref_quad, def_quad))

    features.update(compute_deformation_gradient_features(ref_quad, def_quad))

    features.update(compute_curvature_features(ref_quad, def_quad))

    return features

def compute_geometric_features(ref_quad, def_quad):
    """Features géométriques traditionnelles"""
    features = {}

    # Distances entre points consécutifs
    ref_dist = [np.linalg.norm(ref_quad[i] - ref_quad[(i+1)%4]) for i in range(4)]
    def_dist = [np.linalg.norm(def_quad[i] - def_quad[(i+1)%4]) for i in range(4)]

    for i in range(4):
        features[f'edge_len_diff_{i}'] = def_dist[i] - ref_dist[i]
        features[f'edge_len_ratio_{i}'] = def_dist[i] / (ref_dist[i] + 1e-8)

    # Angles internes
    ref_angles = compute_internal_angles(ref_quad)
    def_angles = compute_internal_angles(def_quad)

    for i in range(4):
        features[f'angle_diff_{i}'] = np.degrees(def_angles[i] - ref_angles[i])

    # Aire et rapport d'aspect
    features['area_ratio'] = compute_polygon_area(def_quad) / (compute_polygon_area(ref_quad) + 1e-8)

    return features

def compute_continuum_mechanics_features(ref_quad, def_quad):
    """Features basées sur la mécanique des milieux continus"""
    features = {}

    # Décomposition en triangles
    triangles = [
        ([0, 1, 2], 'upper'),
        ([0, 2, 3], 'lower')
    ]

    for i, (indices, position) in enumerate(triangles):
        # Triangles de référence et déformés
        tri_ref = ref_quad[indices]
        tri_def = def_quad[indices]

        # Gradient de déformation F
        F = compute_deformation_gradient_matrix(tri_ref, tri_def)

        if F is not None:
            # Tenseur des déformations Green-Lagrange E = 0.5(F^T F - I)
            E = 0.5 * (F.T @ F - np.eye(2))

            features[f'{position}_E_xx'] = E[0,0]
            features[f'{position}_E_yy'] = E[1,1]
            features[f'{position}_E_xy'] = E[0,1]

            # Invariants de déformation
            features[f'{position}_strain_invariant1'] = np.trace(E)
            features[f'{position}_strain_invariant2'] = np.linalg.det(E)

    return features

def compute_topological_features(ref_quad, def_quad):
    """Features topologiques avancées"""
    features = {}

    # Moments invariants
    ref_moments = compute_moments(ref_quad)
    def_moments = compute_moments(def_quad)

    for i in range(2):
        features[f'moment_ratio_{i}'] = def_moments[i] / (ref_moments[i] + 1e-8)

    # Rapport des diagonales
    ref_diag1 = np.linalg.norm(ref_quad[0] - ref_quad[2])
    ref_diag2 = np.linalg.norm(ref_quad[1] - ref_quad[3])
    def_diag1 = np.linalg.norm(def_quad[0] - def_quad[2])
    def_diag2 = np.linalg.norm(def_quad[1] - def_quad[3])

    features['diag1_stretch'] = def_diag1 / (ref_diag1 + 1e-8) - 1
    features['diag2_stretch'] = def_diag2 / (ref_diag2 + 1e-8) - 1
    features['diag_angle_change'] = np.degrees(
        angle_between(def_quad[0]-def_quad[2], def_quad[1]-def_quad[3]) -
        angle_between(ref_quad[0]-ref_quad[2], ref_quad[1]-ref_quad[3]))

    return features

def compute_curvature_features(ref_quad, def_quad):
    """Calcule les features liées à la courbure"""
    features = {}

    # Vecteurs centroïdes
    centroid_ref = np.mean(ref_quad, axis=0)
    centroid_def = np.mean(def_quad, axis=0)

    curvature_changes = []
    for i in range(4):
        vec_ref = ref_quad[i] - centroid_ref
        vec_def = def_quad[i] - centroid_def
        curvature_changes.append(np.linalg.norm(vec_def) - np.linalg.norm(vec_ref))

    features['max_curvature_change'] = np.max(curvature_changes)
    features['min_curvature_change'] = np.min(curvature_changes)
    features['mean_curvature_change'] = np.mean(curvature_changes)

    return features

def compute_deformation_gradient_features(ref_quad, def_quad):
    """Calcule la norme de la différence du gradient de déformation."""
    features = {}

    # Décomposition en triangles
    triangles = [
        ([0, 1, 2]),
        ([0, 2, 3])
    ]

    deformation_gradient_diff_norms = []
    for indices in triangles:
        tri_ref = ref_quad[indices]
        tri_def = def_quad[indices]

        F_ref = compute_deformation_gradient_matrix(tri_ref, tri_ref) # Should be identity or close
        F_def = compute_deformation_gradient_matrix(tri_ref, tri_def)

        if F_ref is not None and F_def is not None:
            deformation_gradient_diff = F_def - F_ref
            deformation_gradient_diff_norms.append(np.linalg.norm(deformation_gradient_diff, ord='fro')) # Frobenius norm

    if deformation_gradient_diff_norms:
        features['deformation_gradient_diff_norm_mean'] = np.mean(deformation_gradient_diff_norms)
        features['deformation_gradient_diff_norm_max'] = np.max(deformation_gradient_diff_norms)
    else:
        features['deformation_gradient_diff_norm_mean'] = np.nan
        features['deformation_gradient_diff_norm_max'] = np.nan

    return features


def compute_deformation_gradient_matrix(tri_ref, tri_def):
    """Calcule le gradient de déformation F pour un élément triangulaire."""
    # Coordonnées relatives au premier nœud
    X = tri_ref[1:] - tri_ref[0]
    x = tri_def[1:] - tri_def[0]

    # Si la surface du triangle de référence est nulle, le gradient n'est pas bien défini
    if np.linalg.det(X.T) < 1e-9:
        return None

    # Gradient de déformation F = dx dX^{-1}
    return x.T @ np.linalg.inv(X.T)

def compute_internal_angles(points):
    """Calcule les angles internes d'un polygone."""
    angles = []
    for i in range(len(points)):
        p1 = points[(i-1)%4] - points[i]
        p2 = points[(i+1)%4] - points[i]
        angle = np.arctan2(p2[1], p2[0]) - np.arctan2(p1[1], p1[0])
        angle = np.abs(angle % (2*np.pi))
        angles.append(min(angle, 2*np.pi - angle))
    return angles

def angle_between(v1, v2):
    """Calcule l'angle entre deux vecteurs en radians."""
    return np.arctan2(np.linalg.det([v1,v2]), np.dot(v1,v2))

def compute_polygon_area(points):
    """Calcule l'aire d'un polygone avec la formule du shoelace."""
    x, y = points[:,0], points[:,1]
    return 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))

def compute_moments(points):
    """Calcule les moments invariants de Hu."""
    centroid = np.mean(points, axis=0)
    centered = points - centroid

    # Moments bruts
    m00 = np.sum(centered[:,0]**0 * centered[:,1]**0)
    m10 = np.sum(centered[:,0]**1 * centered[:,1]**0)
    m01 = np.sum(centered[:,0]**0 * centered[:,1]**1)
    m20 = np.sum(centered[:,0]**2 * centered[:,1]**0)
    m02 = np.sum(centered[:,0]**0 * centered[:,1]**2)
    m11 = np.sum(centered[:,0]**1 * centered[:,1]**1)
    m30 = np.sum(centered[:,0]**3 * centered[:,1]**0)
    m03 = np.sum(centered[:,0]**0 * centered[:,1]**3)
    m21 = np.sum(centered[:,0]**2 * centered[:,1]**1)
    m12 = np.sum(centered[:,0]**1 * centered[:,1]**2)

    # Moments invariants de Hu (seulement les trois premiers pour cet exemple)
    nu20 = m20 / m00**2
    nu02 = m02 / m00**2
    nu11 = m11 / m00**2

    I1 = nu20 + nu02
    I2 = (nu20 - nu02)**2 + 4 * nu11**2

    return [I1, I2]

def process_dataset(input_csv, output_csv):
    """Processus complet de génération des features."""
    df = pd.read_csv(input_csv)
    features_list = []

    for _, row in df.iterrows():
        # Extraction des quadrilatères
        ref_quad = np.array([
            [row['ref_x0'], row['ref_y0']],
            [row['ref_x1'], row['ref_y1']],
            [row['ref_x2'], row['ref_y2']],
            [row['ref_x3'], row['ref_y3']]
        ])

        def_quad = np.array([
            [row['def_x0'], row['def_y0']],
            [row['def_x1'], row['def_y1']],
            [row['def_x2'], row['def_y2']],
            [row['def_x3'], row['def_y3']]
        ])

        # Centrer et aligner les quadrilatères
        centered_aligned_ref_quad = center_and_align(ref_quad.copy())
        centered_aligned_def_quad = center_and_align(def_quad.copy())

        # Calcul des features
        features = compute_all_features(centered_aligned_ref_quad, centered_aligned_def_quad)

        # Ajout des targets si présentes
        if 'err_dx0' in row:
            for i in range(4):
                features[f'target_dn_{i}'] = np.sqrt(row[f'err_dx{i}']**2+row[f'err_dy{i}']**2)

        features_list.append(features)

    # Création du DataFrame et sauvegarde
    features_df = pd.DataFrame(features_list)
    features_df.to_csv(output_csv, index=False)
    print(f"Features générées et sauvegardées dans {output_csv}")

    return features_df

if __name__ == "__main__":
    # Configuration des chemins
    input_file = "quadrilateres_dataset.csv"
    output_file = "deformation_features.csv"

    # Création d'un fichier CSV d'exemple si inexistant
    try:
        with open(input_file, 'r') as f:
            pass
    except FileNotFoundError:
        data = {
            'ref_x0': [0, 0], 'ref_y0': [0, 1],
            'ref_x1': [1, 1], 'ref_y1': [0, 0],
            'ref_x2': [1, 0], 'ref_y2': [1, 2],
            'ref_x3': [0, 0], 'ref_y3': [1, 0],
            'def_x0': [0.1, 0.2], 'def_y0': [0.1, 1.1],
            'def_x1': [1.2, 1.1], 'def_y1': [0.2, -0.1],
            'def_x2': [1.1, 0.1], 'def_y2': [1.3, 2.1],
            'def_x3': [0.2, -0.1], 'def_y3': [1.1, 0.1],
            'err_dx0': [0.01, 0.02], 'err_dy0': [0.01, 0.01],
            'err_dx1': [0.02, 0.01], 'err_dy1': [0.02, -0.01],
            'err_dx2': [0.01, 0.01], 'err_dy2': [0.03, 0.01],
            'err_dx3': [0.02, -0.01], 'err_dy3': [0.01, 0.01]
        }
        df_example = pd.DataFrame(data)
        df_example.to_csv(input_file, index=False)
        print(f"Fichier CSV d'exemple '{input_file}' créé.")

    # Génération des features
    features_df = process_dataset(input_file, output_file)

    # Analyse rapide
    print("\nStatistiques des principales features :")
    if 'upper_E_xx' in features_df.columns and 'diag1_stretch' in features_df.columns and 'mean_curvature_change' in features_df.columns:
        print(features_df[['upper_E_xx', 'diag1_stretch', 'mean_curvature_change', 'deformation_gradient_diff_norm_mean']].describe())
    else:
        print("Certaines features ne sont pas présentes pour afficher les statistiques.")