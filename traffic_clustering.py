import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.decomposition import PCA

# Load dataset
data = pd.read_csv("traffic_data.csv")

# Select features
X = data[['Vehicle_Count','Average_Speed','Peak_Hour_Traffic','Accident_Count']]

# Standardize data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --------------------
# K-Means Clustering
# --------------------
kmeans = KMeans(n_clusters=3, random_state=42)
data['KMeans_Cluster'] = kmeans.fit_predict(X_scaled)

print("K-Means Clusters:")
print(data[['Area','KMeans_Cluster']])

plt.scatter(data['Vehicle_Count'], data['Average_Speed'], c=data['KMeans_Cluster'])
plt.xlabel("Vehicle Count")
plt.ylabel("Average Speed")
plt.title("K-Means Traffic Clusters")
plt.show()

# --------------------
# DBSCAN Clustering
# --------------------
dbscan = DBSCAN(eps=1.5, min_samples=2)
data['DBSCAN_Cluster'] = dbscan.fit_predict(X_scaled)

print("\nDBSCAN Clusters:")
print(data[['Area','DBSCAN_Cluster']])

plt.scatter(data['Vehicle_Count'], data['Average_Speed'], c=data['DBSCAN_Cluster'])
plt.xlabel("Vehicle Count")
plt.ylabel("Average Speed")
plt.title("DBSCAN Traffic Clusters")
plt.show()

# --------------------
# Hierarchical Clustering
# --------------------
linked = linkage(X_scaled, method='ward')

plt.figure(figsize=(8,5))
dendrogram(linked, labels=data['Area'].values)
plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Area")
plt.ylabel("Distance")
plt.show()

# --------------------
# PCA (Dimensionality Reduction)
# --------------------
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.scatter(X_pca[:,0], X_pca[:,1])
plt.title("PCA Visualization")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.show()