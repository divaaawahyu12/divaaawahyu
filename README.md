import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# -----------------------------
# 1. Load Dataset dari CSV
# -----------------------------
df = pd.read_csv("data_vaksinasi_indonesia_70_daerah.csv")

# Cek data
print(df.head())

# -----------------------------
# 2. Pra-pemrosesan Data
# -----------------------------
X = df[['Kasus_Aktif', 'Kepadatan_Penduduk',
        'Cakupan_Vaksinasi_Persen', 'Fasilitas_Kesehatan']]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# 3. Elbow Method
# -----------------------------
inertia = []
k_range = range(1, 8)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

plt.figure()
plt.plot(k_range, inertia, marker='o')
plt.xlabel('Jumlah Cluster (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method')
plt.show()

# -----------------------------
# 4. Implementasi K-Means
# -----------------------------
kmeans = KMeans(n_clusters=3, random_state=42)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# -----------------------------
# 5. Visualisasi Hasil Clustering
# -----------------------------
plt.figure()
plt.scatter(
    df['Kasus_Aktif'],
    df['Cakupan_Vaksinasi_Persen'],
    c=df['Cluster']
)
plt.xlabel('Kasus Aktif')
plt.ylabel('Cakupan Vaksinasi (%)')
plt.title('Hasil Clustering Wilayah')
plt.show()

# -----------------------------
# 6. Hasil Akhir
# -----------------------------
print(df[['Daerah', 'Cluster']])
