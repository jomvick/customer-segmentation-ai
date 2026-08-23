import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# 1. Chargement des données - gère les deux emplacements possibles
possible_paths = ['data/Mall_Customers.csv', 'Mall_Customers.csv', './Mall_Customers.csv']
csv_path = next((p for p in possible_paths if os.path.exists(p)), 'Mall_Customers.csv')
# fallback absolu
if not os.path.exists(csv_path):
    csv_path = '/home/jomvick/Bureau/Kc_Folder/projet/Customer Segmentation/Mall_Customers.csv'

print(f"Chargement depuis: {csv_path}")
df = pd.read_csv(csv_path)
print(f"Dataset: {df.shape[0]} clients, {df.shape[1]} colonnes")
print(df.head())
print(df.describe().round(2))

# Sélection des variables explicatives
X = df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']]

# 2. Normalisation des données
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("\n--- Données normalisées (moyenne ~0, std ~1) ---")
print(f"Mean: {X_scaled.mean(axis=0).round(2)}, Std: {X_scaled.std(axis=0).round(2)}")

# 3. Détermination du nombre de clusters (Méthode du Coude / Elbow Method)
wcss = []
K_range = range(1, 11)
for i in K_range:
    kmeans = KMeans(n_clusters=i, init='k-means++', n_init=10, random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8, 4))
plt.plot(K_range, wcss, marker='o', linestyle='--')
plt.title('Méthode du Coude (Elbow Method)')
plt.xlabel('Nombre de Clusters (K)')
plt.ylabel('WCSS (Inertie)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('elbow_method.png', dpi=150)
print("\n[OK] elbow_method.png sauvegardé")
print("WCSS:", [round(v,1) for v in wcss])

# 4. Entraînement de K-Means (K=5 optimal pour ce dataset)
k_opt = 5
kmeans = KMeans(n_clusters=k_opt, init='k-means++', n_init=10, random_state=42)
df['Cluster'] = kmeans.fit_predict(X_scaled)
print(f"\n--- Répartition K={k_opt} ---")
print(df['Cluster'].value_counts().sort_index())

# 5. Réduction de dimension avec PCA pour visualisation 2D
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
df['PCA1'] = X_pca[:, 0]
df['PCA2'] = X_pca[:, 1]
print(f"\nPCA variance expliquée: {pca.explained_variance_ratio_.round(3)} (total {pca.explained_variance_ratio_.sum():.1%})")

# Visualisation des clusters
plt.figure(figsize=(8, 6))
sns.scatterplot(x='PCA1', y='PCA2', hue='Cluster', data=df, palette='Set1', s=100, edgecolor='black', linewidth=0.5)
plt.scatter(pca.transform(kmeans.cluster_centers_)[:, 0], pca.transform(kmeans.cluster_centers_)[:, 1],
            s=300, c='black', marker='X', label='Centroïdes')
plt.title('Segmentation Clientèle (Visualisation PCA 2D)')
plt.legend()
plt.tight_layout()
plt.savefig('pca_clusters.png', dpi=150)
print("[OK] pca_clusters.png sauvegardé")

# Visualisation alternative: Income vs Spending Score colorié par cluster
plt.figure(figsize=(8, 6))
sns.scatterplot(x='Annual Income (k$)', y='Spending Score (1-100)', hue='Cluster', data=df, palette='Set1', s=100, edgecolor='black', linewidth=0.5)
plt.title('Clusters: Revenu Annuel vs Score de Dépense')
plt.tight_layout()
plt.savefig('income_vs_spending.png', dpi=150)
print("[OK] income_vs_spending.png sauvegardé")

# Affichage du profil moyen par cluster
print("\n--- Profil Moyen des Clusters ---")
profil = df.groupby('Cluster')[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']].mean().round(1)
print(profil)
# Interprétation
print("\n--- Interprétation ---")
for c in sorted(df['Cluster'].unique()):
    row = profil.loc[c]
    print(f"Cluster {c} (n={len(df[df.Cluster==c])}): Age {row['Age']:.0f} ans, Revenu {row['Annual Income (k$)']:.0f}k$, Score {row['Spending Score (1-100)']:.0f}")

# Sauvegarde résultat
df.to_csv('Mall_Customers_clustered.csv', index=False)
print("\n[OK] Mall_Customers_clustered.csv sauvegardé")
