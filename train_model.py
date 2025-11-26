import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import RobustScaler

# Configuration
file_path = "deformation_features.csv"
TARGETS = ['target_dn_0', 'target_dn_1', 'target_dn_2', 'target_dn_3']
sns.set(style="whitegrid")

# Chargement
df = pd.read_csv(file_path)
features = df.drop(columns=TARGETS)
targets = df[TARGETS]

# Analyse des targets
print("Statistiques sur les cibles :\n")
print(targets.describe())

# Affichage des distributions
plt.figure(figsize=(12, 6))
for i, target in enumerate(TARGETS):
    plt.subplot(2, 2, i + 1)
    sns.histplot(targets[target], kde=True, bins=30)
    plt.title(f"Distribution de {target}")
plt.tight_layout()
plt.show()

# Corrélations avec les cibles
correlations = df.corr(numeric_only=True)[TARGETS].drop(index=TARGETS)
plt.figure(figsize=(12, 6))
sns.heatmap(correlations, annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Corrélation entre les features et les targets")
plt.show()

# Baseline : prédire la moyenne
mean_targets = targets.mean().values
baseline_preds = np.tile(mean_targets, (len(targets), 1))
baseline_mae = mean_absolute_error(targets, baseline_preds)
baseline_r2 = r2_score(targets, baseline_preds)

print(f"\nBASELINE (moyenne constante)")
print(f"MAE: {baseline_mae:.4f}")
print(f"R²: {baseline_r2:.4f}")

# Vérifie la variance des features
print("\nFeatures avec faible variance (potentiellement inutiles) :")
low_variance = features.var()[features.var() < 1e-3]
print(low_variance)

# Vérifie les NaN ou inf
print("\nValeurs manquantes ou infinies :")
print(df.isnull().sum())
print((~np.isfinite(df)).sum())

# Scaler pour aligner avec ton pipeline
x_scaler = RobustScaler()
X_scaled = x_scaler.fit_transform(features)


