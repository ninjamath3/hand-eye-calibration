import numpy as np
import pandas as pd

def generate_dataset(num_samples=100000, error_scale=50, translation_range=1000 ,coord_range=(-500, 500), seed=42):
    """
    Génère un dataset de quadrilatères déformés + transformés.
    
    Args:
        num_samples (int): nombre de quadrilatères générés.
        error_scale (float): amplitude max des vecteurs d'erreur (déformation).
        coord_range (tuple): intervalle de génération des points de référence.
        seed (int): graine aléatoire pour reproductibilité.
    
    Returns:
        pd.DataFrame avec toutes les infos demandées.
    """
    if seed is not None:
        np.random.seed(seed)
    
    data = []
    for _ in range(num_samples):
        # 1. quadrilatère référence : 4 points aléatoires dans le plan
        quad_ref = np.random.uniform(coord_range[0], coord_range[1], size=(4,2))
        
        # 2. vecteurs erreurs (déformations)
        errors = (np.random.rand(4,2)*2 - 1) * error_scale
        
        # 3. quadrilatère déformé localement (sans transformation rigide)
        quad_deformed_local = quad_ref + errors
        
        # 4. génération aléatoire angle + translation
        theta = np.random.uniform(-np.pi, np.pi)   # angle rotation en radians
        tx = np.random.uniform(-translation_range, translation_range)          # translation x
        ty = np.random.uniform(-translation_range, translation_range)          # translation y
        
        # matrice de rotation 2D
        R = np.array([[np.cos(theta), -np.sin(theta)],
                      [np.sin(theta),  np.cos(theta)]])
        
        # 5. quadrilatère déformé + transformé rigidement
        quad_deformed_transformed = (R @ quad_deformed_local.T).T + np.array([tx, ty])
        
        # On stocke dans une ligne :  
        # quad_ref (x0,y0,... x3,y3), quad_def_tr (x0',y0'...), erreurs (dx0,dy0,...), theta, tx, ty
        row = np.hstack([
            quad_ref.flatten(),
            quad_deformed_transformed.flatten(),
            errors.flatten(),
            np.array([theta, tx, ty])
        ])
        
        data.append(row)
    
    # colonnes dynamiques
    columns = []
    for i in range(4):
        columns += [f"ref_x{i}", f"ref_y{i}"]
    for i in range(4):
        columns += [f"def_x{i}", f"def_y{i}"]
    for i in range(4):
        columns += [f"err_dx{i}", f"err_dy{i}"]
    columns += ["theta", "tx", "ty"]
    
    df = pd.DataFrame(data, columns=columns)
    return df

# Exemple d'utilisation et sauvegarde
if __name__ == "__main__":
    df = generate_dataset()
    df.to_csv("quadrilateres_dataset.csv", index=False)
    print("Dataset généré et sauvegardé dans 'quadrilateres_dataset.csv'")
