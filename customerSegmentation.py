# =====================================================
# AVM MÜŞTERİ SEGMENTASYONU
# =====================================================

import os
os.environ["OMP_NUM_THREADS"] = "1"
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


# 2) VERİ SETİNİ YÜKLEME
# -----------------------------------------------------

df = pd.read_csv("Mall_Customers.csv")

print("\nİlk 5 Satır:")
print(df.head())

# 3) VERİ KEŞFİ (EDA)
# -----------------------------------------------------

print("\nVeri Seti Bilgisi:")
print(df.info())

print("\nTemel İstatistikler:")
print(df.describe())

print("\nEksik Değer Kontrolü:")
print(df.isnull().sum())

# 4) TEMEL ÖZELLİKLER (Gelir + Harcama)
# -----------------------------------------------------

X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5) ELBOW YÖNTEMİ
# -----------------------------------------------------

wcss = []
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), wcss, marker='o')
plt.title('Elbow Yöntemi')
plt.xlabel('Küme Sayısı (k)')
plt.ylabel('WCSS')
plt.grid(True)
plt.show()

# 6) SILHOUETTE SCORE (GELİŞMİŞ)
# -----------------------------------------------------

silhouette_scores = {}

for k in range(2, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    silhouette_scores[k] = score

print("\nSilhouette Score Sonuçları:")
for k, score in silhouette_scores.items():
    print(f"k={k} → Score = {score:.3f}")

best_k = max(silhouette_scores, key=silhouette_scores.get)
print(f"\nSilhouette'a göre en iyi k: {best_k}")

plt.figure(figsize=(8, 5))
plt.plot(
    list(silhouette_scores.keys()),
    list(silhouette_scores.values()),
    marker='o'
)
plt.title("Silhouette Score Grafiği")
plt.xlabel("Küme Sayısı (k)")
plt.ylabel("Silhouette Score")
plt.grid(True)
plt.show()

# 7) K-MEANS (EN İYİ K İLE)
# -----------------------------------------------------

kmeans = KMeans(n_clusters=best_k, random_state=42)
df['Cluster_KMeans'] = kmeans.fit_predict(X_scaled)

# Küme merkezleri
centers_scaled = kmeans.cluster_centers_
centers = scaler.inverse_transform(centers_scaled)

centers_df = pd.DataFrame(
    centers,
    columns=['Annual Income (k$)', 'Spending Score (1-100)']
)

print("\nK-Means Küme Merkezleri:")
print(centers_df)

# 8) K-MEANS GÖRSELLEŞTİRME
# -----------------------------------------------------

plt.figure(figsize=(10, 6))
sns.scatterplot(
    x='Annual Income (k$)',
    y='Spending Score (1-100)',
    hue='Cluster_KMeans',
    palette='tab10',
    data=df,
    s=100
)

plt.scatter(
    centers_df['Annual Income (k$)'],
    centers_df['Spending Score (1-100)'],
    c='black',
    s=300,
    marker='X',
    label='Merkezler'
)

plt.title("K-Means ile Müşteri Segmentasyonu")
plt.xlabel("Yıllık Gelir")
plt.ylabel("Harcama Skoru")
plt.legend()
plt.grid(True)
plt.show()

# 9) DBSCAN (ALTERNATİF ALGORİTMA)
# -----------------------------------------------------

dbscan = DBSCAN(eps=0.8, min_samples=5)
df['Cluster_DBSCAN'] = dbscan.fit_predict(X_scaled)

print("\nDBSCAN Küme Dağılımı:")
print(df['Cluster_DBSCAN'].value_counts())

plt.figure(figsize=(10, 6))
sns.scatterplot(
    x='Annual Income (k$)',
    y='Spending Score (1-100)',
    hue='Cluster_DBSCAN',
    palette='tab10',
    data=df,
    s=100
)

plt.title("DBSCAN ile Müşteri Segmentasyonu")
plt.xlabel("Yıllık Gelir")
plt.ylabel("Harcama Skoru")
plt.grid(True)
plt.show()

# 10) FEATURE ENGINEERING (CİNSİYET EKLEME)
# -----------------------------------------------------

df['Gender_Encoded'] = df['Gender'].map({'Male': 0, 'Female': 1})

X_adv = df[
    ['Annual Income (k$)', 'Spending Score (1-100)', 'Gender_Encoded']
]

scaler_adv = StandardScaler()
X_adv_scaled = scaler_adv.fit_transform(X_adv)

kmeans_adv = KMeans(n_clusters=best_k, random_state=42)
df['Cluster_Advanced'] = kmeans_adv.fit_predict(X_adv_scaled)

# 11) GELİŞMİŞ KÜME PROFİLLERİ
# -----------------------------------------------------

advanced_profiles = df.groupby('Cluster_Advanced')[[
    'Annual Income (k$)',
    'Spending Score (1-100)',
    'Gender_Encoded'
]].mean().round(2)

print("\nGELİŞMİŞ KÜME PROFİLLERİ:")
print(advanced_profiles)

# 12) PAZARLAMA YORUMLARI
# -----------------------------------------------------

print("\nPAZARLAMA STRATEJİLERİ:")

for cluster in advanced_profiles.index:
    income = advanced_profiles.loc[cluster, 'Annual Income (k$)']
    score = advanced_profiles.loc[cluster, 'Spending Score (1-100)']

    print(f"\nKüme {cluster}:")
    print(f"Ortalama Gelir: {income}")
    print(f"Ortalama Harcama Skoru: {score}")

    if income > 70 and score < 40:
        print("➡ Zengin ama az harcayanlar – Premium indirim kampanyaları")
    elif income < 50 and score > 60:
        print("➡ Orta/Düşük gelir ama çok harcayanlar – Sadakat programları")
    elif income > 70 and score > 60:
        print("➡ Zengin ve çok harcayanlar – VIP müşteri grubu")
    else:
        print("➡ Standart müşteri – Genel kampanyalar")

print("\n--- PROJE TAMAMLANDI ---")

