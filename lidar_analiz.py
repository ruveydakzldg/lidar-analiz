# =============================================================================
# lidar_analiz.py
# =============================================================================
# Bu script üç temel kütüphaneyi aktif şekilde kullanır:
#   1. Pandas  → CSV okuma, temizleme, filtreleme, gruplama
#   2. NumPy   → Polar→Kartezyen dönüşümü, vektörel hesaplamalar
#   3. Matplotlib → 2D nokta bulutu haritası ve açı-mesafe profili
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # GUI olmadan grafik üretmek için
import matplotlib.pyplot as plt

print("=" * 65)
print("  TALOS - LiDAR Veri İşleme ve Engel Tespit Sistemi")
print("=" * 65)

# ╔═══════════════════════════════════════════════════════════════╗
# ║  BÖLÜM 1: PANDAS İLE VERİ OKUMA VE TEMİZLEME               ║
# ╚═══════════════════════════════════════════════════════════════╝

# ----- 1.1 CSV dosyasını oku -----
df = pd.read_csv('lidar_tarama_verisi.csv')
print(f"\n[1] CSV okundu: {len(df)} satır, {len(df.columns)} sütun")
print(f"    Sütunlar: {list(df.columns)}")

# ----- 1.2 Hatalı ölçümleri tespit et -----
# NaN değerler: Sensörden yansıma gelmemiş (cam, su vb.)
# Sıfır değerler: Sensör doyumu veya çok yakın nesne
nan_sayisi = df['mesafe_m'].isna().sum()
sifir_sayisi = (df['mesafe_m'] == 0).sum()
print(f"\n[2] Hatalı ölçümler tespit edildi:")
print(f"    • NaN (eksik) ölçüm  : {nan_sayisi} adet")
print(f"    • Sıfır ölçüm        : {sifir_sayisi} adet")

# ----- 1.3 Hatalı değerleri temizle -----
# Sıfır değerleri önce NaN'a çevir, sonra hepsini enterpolasyonla doldur.
# Enterpolasyon, komşu açılardaki mesafe değerlerinin ortalamasını kullanır.
# Bu, LiDAR verisinde yaygın bir temizleme yöntemidir.
df['mesafe_m'] = df['mesafe_m'].replace(0, np.nan)       # 0 → NaN
df['mesafe_m'] = df['mesafe_m'].interpolate(method='linear')  # Doğrusal enterpolasyon
df['mesafe_m'] = df['mesafe_m'].bfill()    # Baştaki NaN'lar için geri doldurma

# Yansıma yoğunluğundaki sıfırları da düzelt
df['yansima_yogunlugu'] = df['yansima_yogunlugu'].replace(0, np.nan)
df['yansima_yogunlugu'] = df['yansima_yogunlugu'].interpolate(method='linear').round(0)
df['yansima_yogunlugu'] = df['yansima_yogunlugu'].bfill()

print(f"\n[3] Veri temizlendi (enterpolasyon uygulandı)")
print(f"    Kalan NaN sayısı: {df['mesafe_m'].isna().sum()}")

# ----- 1.4 Kritik engelleri filtrele (Pandas loc kullanımı) -----
# Ön görüş konisi: -30° ile +30° arası
#   → Açı olarak: 0°-30° VE 330°-360° aralığı
# Kritik mesafe sınırı: 12 metre
KRITIK_MESAFE = 12.0  # metre

on_koni = df.loc[
    ((df['aci_derece'] >= 0) & (df['aci_derece'] <= 30)) |   # Sağ ön
    ((df['aci_derece'] >= 330) & (df['aci_derece'] <= 359)),  # Sol ön
    :
]

# 12 metreden yakın olan noktalar → potansiyel engel
engeller = on_koni.loc[on_koni['mesafe_m'] < KRITIK_MESAFE].copy()

# Engel dosyasını kaydet
engeller.to_csv('tespit_edilen_engeller.csv', index=False, encoding='utf-8-sig')
print(f"\n[4] Kritik engel tespiti (ön koni, <{KRITIK_MESAFE}m):")
print(f"    • Ön konideki toplam nokta  : {len(on_koni)}")
print(f"    • Tespit edilen engel sayısı: {len(engeller)}")
print(f"    • Dosyaya kaydedildi         : tespit_edilen_engeller.csv")

if len(engeller) > 0:
    print(f"\n    En yakın engel : {engeller['mesafe_m'].min():.2f} m "
          f"(açı: {engeller.loc[engeller['mesafe_m'].idxmin(), 'aci_derece']}°)")
    if len(engeller) > 1:
        print(f"    En uzak engel  : {engeller['mesafe_m'].max():.2f} m "
              f"(açı: {engeller.loc[engeller['mesafe_m'].idxmax(), 'aci_derece']}°)")

# ----- 1.5 Yansıma yoğunluğuna göre gruplama (groupby) -----
# Yansıma yoğunluğunu kategorilere ayır:
#   Düşük (0-80), Orta (81-160), Yüksek (161-255)
# Bu, farklı yüzey tiplerini (asfalt, metal, kumaş vb.) ayırt etmeye yarar.
df['yogunluk_kategori'] = pd.cut(
    df['yansima_yogunlugu'],
    bins=[0, 80, 160, 255],
    labels=['Düşük (0-80)', 'Orta (81-160)', 'Yüksek (161-255)'],
    include_lowest=True
)

# Gruplama ve ortalama mesafe özeti
gruplu_ozet = df.groupby('yogunluk_kategori', observed=True).agg(
    ortalama_mesafe=('mesafe_m', 'mean'),
    nokta_sayisi=('mesafe_m', 'count'),
    min_mesafe=('mesafe_m', 'min'),
    max_mesafe=('mesafe_m', 'max')
).round(2)

print(f"\n[5] Yansıma Yoğunluğuna Göre Nesne Gruplaması:")
print("-" * 60)
print(gruplu_ozet.to_string())
print("-" * 60)

# ╔═══════════════════════════════════════════════════════════════╗
# ║  BÖLÜM 2: NUMPY İLE KOORDİNAT DÖNÜŞÜMÜ VE SINIFLANDIRMA   ║
# ╚═══════════════════════════════════════════════════════════════╝

# ----- 2.1 Polar → Kartezyen Koordinat Dönüşümü -----
# LiDAR verisi polar koordinatlarda gelir: (açı, mesafe)
# Bunu 2D harita (X, Y) koordinatlarına çevirmemiz gerekir.
#
#   FORMÜLLER (trigonometri):
#   ┌─────────────────────────────────────────┐
#   │  X = mesafe × cos(açı)                  │
#   │  Y = mesafe × sin(açı)                  │
#   │                                         │
#   │  Açıyı radyana çevirmek için:           │
#   │  radyan = derece × (π / 180)            │
#   │  Kısaca: np.deg2rad(derece)             │
#   └─────────────────────────────────────────┘
#
# Bu dönüşüm sayesinde her LiDAR noktasını bir harita üzerinde
# (kuşbakışı görünüm) gösterebiliriz.

# NumPy dizilerine çevir (vektörel işlem için)
acilar_derece = df['aci_derece'].values        # NumPy array
mesafeler = df['mesafe_m'].values              # NumPy array

# Dereceyi radyana çevir (trigonometrik fonksiyonlar radyan ister)
acilar_radyan = np.deg2rad(acilar_derece)

# Kartezyen koordinatları hesapla (vektörel, hızlı!)
X = mesafeler * np.cos(acilar_radyan)   # Yatay eksen (metre)
Y = mesafeler * np.sin(acilar_radyan)   # Dikey eksen (metre)

# DataFrame'e ekle
df['X'] = np.round(X, 3)
df['Y'] = np.round(Y, 3)

print(f"\n[6] Polar → Kartezyen dönüşümü tamamlandı")
print(f"    X aralığı: [{df['X'].min():.2f}, {df['X'].max():.2f}] m")
print(f"    Y aralığı: [{df['Y'].min():.2f}, {df['Y'].max():.2f}] m")

# ----- 2.2 Öklid Mesafesi ile Doğrulama -----
# Her noktanın araca (orijin: 0,0) olan uzaklığını Öklid formülüyle doğrula:
#
#   uzaklık = √(X² + Y²)
#
# Bu değer, orijinal mesafe_m değeriyle eşleşmelidir.
oklid_mesafe = np.sqrt(X**2 + Y**2)

# Dönüşüm doğrulaması: fark çok küçük olmalı (yuvarlama hatası)
fark = np.abs(mesafeler - oklid_mesafe)
print(f"\n[7] Öklid mesafesi doğrulaması:")
print(f"    Maks. fark: {fark.max():.6f} m (≈0 olmalı)")
print(f"    Ort. fark : {fark.mean():.6f} m")

# ----- 2.3 Tehlike Bölgesi Sınıflandırması (np.where) -----
# Her noktayı araca olan uzaklığına göre üç bölgeye ayır:
#   • Tehlike Bölgesi  : 0 - 5 metre   (KIRMIZI - acil fren!)
#   • Dikkat Bölgesi   : 5 - 15 metre  (TURUNCU - yavaşla)
#   • Güvenli Bölge    : 15+ metre      (YEŞİL - serbest seyir)
TEHLIKE_SINIRI = 5.0    # metre
DIKKAT_SINIRI = 15.0    # metre

bolge = np.where(
    mesafeler < TEHLIKE_SINIRI,
    'Tehlike',                       # < 5m
    np.where(
        mesafeler < DIKKAT_SINIRI,
        'Dikkat',                    # 5-15m
        'Güvenli'                    # 15m+
    )
)
df['bolge'] = bolge

# İstatistikleri yazdır
print(f"\n[8] Bölge Sınıflandırması:")
for b in ['Tehlike', 'Dikkat', 'Güvenli']:
    sayi = (bolge == b).sum()
    yuzde = sayi / len(bolge) * 100
    print(f"    • {b:12s}: {sayi:3d} nokta ({yuzde:5.1f}%)")

# Genel istatistikler
print(f"\n[9] Genel İstatistikler:")
print(f"    Ortalama mesafe : {np.mean(mesafeler):.2f} m")
print(f"    Std. sapma      : {np.std(mesafeler):.2f} m")
print(f"    Medyan mesafe   : {np.median(mesafeler):.2f} m")

# ╔═══════════════════════════════════════════════════════════════╗
# ║  BÖLÜM 3: MATPLOTLIB İLE GÖRSELLEŞTİRME                   ║
# ╚═══════════════════════════════════════════════════════════════╝

# Renk haritası: her bölge için bir renk
renk_haritasi = {
    'Güvenli': '#2ecc71',    # Yeşil
    'Dikkat': '#f39c12',     # Turuncu
    'Tehlike': '#e74c3c'     # Kırmızı
}
renkler = [renk_haritasi[b] for b in df['bolge']]

# ----- 1x2 figür oluştur (yan yana iki grafik) -----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
fig.suptitle(
    'TALOS - Otonom Araç LiDAR Tarama Analizi',
    fontsize=16, fontweight='bold', y=0.98
)

# ═════════════════════════════════════════════════════════════════
# GRAFİK 1: Kuşbakışı 2D Nokta Bulutu Haritası (Scatter Plot)
# ═════════════════════════════════════════════════════════════════
# Her bir LiDAR noktasını X-Y düzleminde gösteriyoruz.
# Araç merkezde (0,0) konumunda.

# Bölgelere göre ayrı ayrı çiz (legend için)
for bolge_adi, renk in renk_haritasi.items():
    maske = df['bolge'] == bolge_adi
    ax1.scatter(
        df.loc[maske, 'X'],
        df.loc[maske, 'Y'],
        c=renk,
        s=20,              # Nokta boyutu
        alpha=0.8,
        label=f'{bolge_adi} ({maske.sum()} nokta)',
        edgecolors='none'
    )

# Araç konumu (merkez)
ax1.scatter(0, 0, c='blue', s=200, marker='D', zorder=5,
            label='Araç (0,0)', edgecolors='black', linewidths=1.5)

# Kritik mesafe çemberi (12m)
theta_cember = np.linspace(0, 2 * np.pi, 100)
ax1.plot(KRITIK_MESAFE * np.cos(theta_cember),
         KRITIK_MESAFE * np.sin(theta_cember),
         'r--', alpha=0.4, linewidth=1, label=f'Kritik sınır ({KRITIK_MESAFE}m)')

# Tehlike çemberi (5m)
ax1.plot(TEHLIKE_SINIRI * np.cos(theta_cember),
         TEHLIKE_SINIRI * np.sin(theta_cember),
         'r:', alpha=0.3, linewidth=1)

ax1.set_xlabel('X (metre)', fontsize=12)
ax1.set_ylabel('Y (metre)', fontsize=12)
ax1.set_title('Kuşbakışı 2D Nokta Bulutu Haritası', fontsize=13, fontweight='bold')
ax1.legend(loc='upper left', fontsize=9, framealpha=0.9)
ax1.grid(True, alpha=0.3)
ax1.set_aspect('equal')  # X ve Y ölçekleri eşit olsun
ax1.axhline(y=0, color='gray', linewidth=0.5)
ax1.axvline(x=0, color='gray', linewidth=0.5)

# ═════════════════════════════════════════════════════════════════
# GRAFİK 2: Açı - Mesafe Profili (Line Plot)
# ═════════════════════════════════════════════════════════════════
# 0°-360° boyunca ölçülen mesafe değişimini gösterir.
# Bu grafik, engellerin hangi açıda ve ne mesafede olduğunu
# tek bakışta anlamaya yarar.

ax2.plot(
    df['aci_derece'], df['mesafe_m'],
    color='#3498db', linewidth=1.2, alpha=0.9,
    label='LiDAR Mesafe Ölçümü'
)

# Kritik güvenlik sınırı (12 metre, kesikli kırmızı çizgi)
ax2.axhline(
    y=KRITIK_MESAFE, color='red', linestyle='--', linewidth=2,
    alpha=0.7, label=f'Kritik Sınır ({KRITIK_MESAFE}m)'
)

# Tehlike sınırı (5 metre)
ax2.axhline(
    y=TEHLIKE_SINIRI, color='orange', linestyle=':', linewidth=1.5,
    alpha=0.5, label=f'Tehlike Sınırı ({TEHLIKE_SINIRI}m)'
)

# Engel bölgelerini vurgula
ax2.fill_between(df['aci_derece'], 0, TEHLIKE_SINIRI,
                 alpha=0.08, color='red', label='Tehlike Bölgesi')
ax2.fill_between(df['aci_derece'], TEHLIKE_SINIRI, DIKKAT_SINIRI,
                 alpha=0.05, color='orange')

# Ön koni aralığını arka planla vurgula
ax2.axvspan(0, 30, alpha=0.06, color='blue', label='Ön Görüş Konisi')
ax2.axvspan(330, 360, alpha=0.06, color='blue')

ax2.set_xlabel('Açı (derece)', fontsize=12)
ax2.set_ylabel('Mesafe (metre)', fontsize=12)
ax2.set_title('Açı - Mesafe Profili (360° Tarama)', fontsize=13, fontweight='bold')
ax2.legend(loc='upper right', fontsize=9, framealpha=0.9)
ax2.grid(True, alpha=0.3)
ax2.set_xlim(0, 360)
ax2.set_ylim(0, 55)
ax2.set_xticks(range(0, 361, 30))

# ----- Kaydet ve göster -----
plt.tight_layout()
plt.savefig('lidar_haritasi.png', dpi=150, bbox_inches='tight',
            facecolor='white', edgecolor='none')
print(f"\n[10] Görselleştirme kaydedildi: lidar_haritasi.png")
print("=" * 65)
print("  ✔ Analiz tamamlandı! Tüm dosyalar çalışma dizininde.")
print("=" * 65)
