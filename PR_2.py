import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. INISIALISASI DATA
# ==========================================
# Centroid Lama (Lemari, Buffet, Wardrobe)
c_lama = np.array([
    [0.24, 0.64], 
    [0.73, 0.09], 
    [0.78, 0.73]  
])

# Centroid Baru
c_baru = np.array([
    [0.10, 0.90], 
    [0.90, 0.10], 
    [0.90, 0.90]  
])

# Menghitung Vektor Pergeseran untuk masing-masing kelas
v_geser = c_baru - c_lama

# Data Poin Asli (Dari tabel)
data_lemari = np.array([
    [0.36, 0.47], [0.36, 0.57], [0.15, 0.57], [0.10, 0.78], [0.21, 0.83]
])
data_buffet = np.array([
    [0.41, 0.10], [0.62, 0.05], [0.67, 0.15], [0.93, 0.00],
    [0.93, 0.05], [0.99, 0.21], [0.57, 0.05]
])
data_wardrobe = np.array([
    [0.83, 0.83], [0.73, 0.93], [0.57, 0.57], [0.99, 0.57]
])

# ==========================================
# 2. PERGESERAN VEKTOR CIRI
# ==========================================
# Mengaplikasikan vektor pergeseran ke masing-masing data
baru_lemari = data_lemari + v_geser[0]
baru_buffet = data_buffet + v_geser[1]
baru_wardrobe = data_wardrobe + v_geser[2]

# Menggabungkan data untuk proses klasifikasi dan plotting
semua_data_baru = np.vstack((baru_lemari, baru_buffet, baru_wardrobe))
label_asli = ['Lemari']*len(baru_lemari) + ['Buffet']*len(baru_buffet) + ['Wardrobe']*len(baru_wardrobe)

# ==========================================
# 3. PLOT CIRI BARU DALAM 2D
# ==========================================
plt.figure(figsize=(10, 8))

# Scatter plot data yang sudah digeser
plt.scatter(baru_lemari[:,0], baru_lemari[:,1], c='pink', s=80, edgecolors='k', label='Lemari (Data Baru)')
plt.scatter(baru_buffet[:,0], baru_buffet[:,1], c='lightblue', s=80, edgecolors='k', label='Buffet (Data Baru)')
plt.scatter(baru_wardrobe[:,0], baru_wardrobe[:,1], c='lightgreen', s=80, edgecolors='k', label='Wardrobe (Data Baru)')

# Plot Centroid Baru sebagai referensi pusat
plt.scatter(c_baru[:,0], c_baru[:,1], c=['red', 'blue', 'green'], marker='X', s=200, label='Centroid Baru (Referensi)')

plt.title('Plot Vektor Ciri 2D Setelah Pergeseran', fontsize=14)
plt.xlabel('x1 Baru', fontsize=12)
plt.ylabel('x2 Baru', fontsize=12)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

# ==========================================
# 4. KLASIFIKASI DENGAN CITY BLOCK (MAHASISWA GENAP)
# ==========================================
def jarak_city_block(p1, p2):
    """Menghitung jarak Manhattan/City Block antara dua titik"""
    return np.sum(np.abs(p1 - p2))

kelas_target = ['Lemari', 'Buffet', 'Wardrobe']

print("\n" + "="*85)
print(f"{'HASIL KLASIFIKASI (METRIK: CITY BLOCK)'.center(85)}")
print("="*85)
print(f"{'x1_baru':<8} | {'x2_baru':<8} | {'Jrk Lemari':<10} | {'Jrk Buffet':<10} | {'Jrk Wdrobe':<10} | {'Prediksi':<10} | {'Asli':<10}")
print("-" * 85)

for i, pt in enumerate(semua_data_baru):
    # Hitung jarak ke masing-masing centroid baru
    jrk_l = jarak_city_block(pt, c_baru[0])
    jrk_b = jarak_city_block(pt, c_baru[1])
    jrk_w = jarak_city_block(pt, c_baru[2])
    
    jarak_semua = [jrk_l, jrk_b, jrk_w]
    
    # Cari indeks jarak terpendek untuk menentukan kelas prediksi
    kelas_prediksi = kelas_target[np.argmin(jarak_semua)]
    
    # Format output agar rapi seperti tabel
    print(f"{pt[0]:<8.2f} | {pt[1]:<8.2f} | {jrk_l:<10.2f} | {jrk_b:<10.2f} | {jrk_w:<10.2f} | {kelas_prediksi:<10} | {label_asli[i]:<10}")
print("="*85 + "\n")