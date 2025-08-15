# Task 8: K-Means Clustering on Mall Customers Dataset
# AI & ML Internship

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# =====================
# 1. Load Dataset
# =====================
df = pd.read_csv("Mall_Customers.csv")

print("=== Dataset Head ===")
print(df.head())
print("\nDataset Shape:", df.shape)

# Optional: Select numerical features only
features = df.select_dtypes(include=['int64', 'float64'])

# =====================
# 2. Standardize Data
# =====================
scaler = StandardScaler()
scaled_data = scaler.fit_transform(features)

# =====================
# 3. PCA for 2D Visualization
# =====================
pca = PCA(n_components=2)
pca_data = pca.fit_transform(scaled_data)

# =====================
# 4. Elbow Method
# =====================
inertia = []
K_range = range(1, 11)
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(scaled_data)
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(6, 4))
plt.plot(K_range, inertia, marker='o')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Inertia')
plt.title('Elbow Method')
plt.grid(True)
plt.savefig("elbow_method.png")
plt.close()
print("Elbow Method plot saved as 'elbow_method.png'.")

# =====================
# 5. Fit KMeans with Optimal K (from elbow, assume K=5 here)
# =====================
optimal_k = 5  # You can change based on elbow curve
kmeans = KMeans(n_clusters=optimal_k, random_state=42)
labels = kmeans.fit_predict(scaled_data)

# =====================
# 6. Evaluate Clustering
# =====================
sil_score = silhouette_score(scaled_data, labels)
print("\n=== Clustering Results ===")
print("Optimal K:", optimal_k)
print("Inertia:", kmeans.inertia_)
print("Silhouette Score:", sil_score)

# =====================
# 7. Visualize Clusters (PCA Reduced Data)
# =====================
plt.figure(figsize=(6, 4))
for cluster in range(optimal_k):
    plt.scatter(
        pca_data[labels == cluster, 0],
        pca_data[labels == cluster, 1],
        label=f'Cluster {cluster}'
    )

plt.xlabel('PCA Component 1')
plt.ylabel('PCA Component 2')
plt.title('K-Means Clusters (PCA)')
plt.legend()
plt.grid(True)
plt.savefig("clusters.png")
plt.close()
print("Cluster visualization saved as 'clusters.png'.")
