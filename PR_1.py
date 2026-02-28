import matplotlib.pyplot as plt
import numpy as np

# Kelas 1: Asumsi "Lemari" (Tinggi dominan, x2 besar)
# Data dari baris 1-5 pada tabel
# Marker: Lingkaran (o)
class_1_features = np.array([
    [1.1, 1.3],
    [1.1, 1.5],
    [0.7, 1.5],
    [0.6, 1.9],
    [0.8, 2.0]  #LEMARI
])

# Kelas 2: Asumsi "Buffet" (Panjang dominan, x1 besar)
# Data dari baris 6-12 pada tabel
# Marker: Plus (+)
class_2_features = np.array([
    [1.2, 0.6],
    [1.6, 0.5],
    [1.7, 0.7],
    [2.2, 0.4],
    [2.2, 0.5],
    [2.3, 0.8],
    [1.5, 0.5]  #BUFFET
])

# --- Visualisasi Data (Plotting) ---

# Membuat figure dan axes
plt.figure(figsize=(8, 6))

# Plot Kelas 1 (Lemari)
plt.scatter(class_1_features[:, 0], class_1_features[:, 1], 
            color='#D2691E', marker='o', s=100, label='Lemari (Cluster 1)')

# Plot Kelas 2 (Buffet)
plt.scatter(class_2_features[:, 0], class_2_features[:, 1], 
            color='#A0522D', marker='P', s=100, label='Buffet (Cluster 2)')

# --- Format Grafik ---

# Label Sumbu
plt.xlabel('$x_1$ = panjang', fontsize=12)
plt.ylabel('$x_2$ = tinggi', fontsize=12, rotation=0) # rotasi label y agar tegak lurus
plt.gca().yaxis.set_label_coords(-0.05, 1.02) # Posisi label y di ujung atas sumbu
plt.gca().xaxis.set_label_coords(1.05, -0.02) # Posisi label x di ujung kanan sumbu
plt.xlim(0, 3.0)
plt.ylim(0, 2.5)
plt.gca().spines['top'].set_visible(False)
plt.gca().spines['right'].set_visible(False)
plt.xticks([0, 1, 2])
plt.yticks([0, 1, 2])
plt.legend(loc='best')

# Judul Plot
plt.title('Visualisasi Vektor Ciri: Toko Mebel (2D)', fontsize=14)

# Grid
plt.grid(True, linestyle='--', alpha=0.3)

# hasil
plt.tight_layout()
plt.show()