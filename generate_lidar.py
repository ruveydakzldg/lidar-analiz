# =============================================================================
# generate_lidar.py
# =============================================================================
# Bu script, 360 derecelik bir 2D LiDAR sensörünün tarama verisini simüle eder.
# Gerçekçi bir senaryo oluşturmak için:
#   - Yol sınırları (sağ ve sol bariyerler)
#   - İki farklı engel (yaya + öndeki araç)
#   - Ölçüm gürültüsü (noise)
#   - Hatalı/eksik sensör okumaları (NaN, 0)
# içerir ve sonucu CSV dosyasına kaydeder.
# =============================================================================

import numpy as np
import pandas as pd

# ----- Tekrarlanabilirlik için rastgele tohum (seed) -----
np.random.seed(42)

# ----- Temel parametreler -----
TOPLAM_ACI = 360          # 0° - 359° arası tarama
MAKSIMUM_MENZIL = 50.0    # LiDAR'ın maksimum algılama mesafesi (metre)

# Sonuçları saklayacağımız listeler
aci_listesi = []
mesafe_listesi = []
yogunluk_listesi = []

print("=" * 60)
print("  TALOS - Sentetik LiDAR Veri Üretici")
print("=" * 60)

for aci in range(TOPLAM_ACI):
    # ----- VARSAYILAN: Açık yol, uzak mesafe -----
    # Sensör etrafta engel yoksa maksimum menzile yakın bir değer döner.
    mesafe = MAKSIMUM_MENZIL - np.random.uniform(0, 3)  # 47-50 m arası
    yogunluk = np.random.randint(10, 40)  # Düşük yansıma (boş alan)

    # =========================================================================
    # 1) YOL SINIRI - SAĞ BARİYER (yaklaşık 60° - 120° arasında)
    # =========================================================================
    # Aracın sağ tarafında ~5-7 metre mesafede beton bariyer var.
    if 60 <= aci <= 120:
        mesafe = 5.0 + np.random.normal(0, 0.15)  # Ortalama 5m, az gürültü
        yogunluk = np.random.randint(180, 230)     # Beton → yüksek yansıma

    # =========================================================================
    # 2) YOL SINIRI - SOL BARİYER (yaklaşık 240° - 300° arasında)
    # =========================================================================
    # Aracın sol tarafında ~6-8 metre mesafede metal korkuluk.
    elif 240 <= aci <= 300:
        mesafe = 6.5 + np.random.normal(0, 0.2)   # Ortalama 6.5m
        yogunluk = np.random.randint(200, 255)     # Metal → çok yüksek yansıma

    # =========================================================================
    # 3) ENGEL 1 - YAYA (aracın sağ ön tarafında, ~20°-30° arası)
    # =========================================================================
    # Yaya aracın ön-sağ bölgesinde, ~4 metre mesafede duruyor.
    elif 20 <= aci <= 30:
        mesafe = 4.0 + np.random.normal(0, 0.1)   # ~4 metre, dar profil
        yogunluk = np.random.randint(60, 110)      # Kumaş/insan → orta yansıma

    # =========================================================================
    # 4) ENGEL 2 - ÖNDEKİ ARAÇ (tam ön, ~350°-10° arası)
    # =========================================================================
    # Araç tam önde, ~8 metre mesafede gidiyor.
    elif (350 <= aci <= 359) or (0 <= aci <= 10):
        mesafe = 8.0 + np.random.normal(0, 0.25)  # ~8 metre mesafe
        yogunluk = np.random.randint(150, 220)     # Metal araç → yüksek yansıma

    # =========================================================================
    # 5) ARKA BÖLGE (150° - 210° arası) → Açık alan, uzak mesafe
    # =========================================================================
    elif 150 <= aci <= 210:
        mesafe = 30.0 + np.random.uniform(0, 15)  # 30-45 m, açık alan
        yogunluk = np.random.randint(5, 25)        # Çok düşük yansıma

    # ----- Hafif Gaussian gürültü ekle (gerçek sensör simülasyonu) -----
    mesafe += np.random.normal(0, 0.05)

    # ----- Mesafenin fiziksel sınırlar içinde kalmasını sağla -----
    mesafe = max(0.1, min(mesafe, MAKSIMUM_MENZIL))

    # Listeye ekle
    aci_listesi.append(aci)
    mesafe_listesi.append(round(mesafe, 3))
    yogunluk_listesi.append(int(np.clip(yogunluk, 0, 255)))

# =========================================================================
# 6) HATALI / EKSİK ÖLÇÜMLER EKLENMESİ
# =========================================================================
# Gerçek LiDAR sensörlerinde bazı açılarda ölçüm yapılamaz:
#   - Cam/su yüzeyinden yansıma gelmez → NaN
#   - Çok yakın nesne sensörü doyurur → 0
#   - Toz, yağmur gibi çevresel faktörler → hatalı okumalar

# NaN okumaları (5 adet, rastgele konumlarda)
nan_indeksler = [45, 137, 198, 267, 312]
for idx in nan_indeksler:
    mesafe_listesi[idx] = float('nan')
    yogunluk_listesi[idx] = 0

# Sıfır okumaları (3 adet, sensör doyumu)
sifir_indeksler = [78, 155, 289]
for idx in sifir_indeksler:
    mesafe_listesi[idx] = 0.0
    yogunluk_listesi[idx] = 0

# =========================================================================
# 7) DATAFRAME OLUŞTURMA VE CSV'YE KAYDETME
# =========================================================================
df = pd.DataFrame({
    'aci_derece': aci_listesi,
    'mesafe_m': mesafe_listesi,
    'yansima_yogunlugu': yogunluk_listesi
})

dosya_adi = 'lidar_tarama_verisi.csv'
df.to_csv(dosya_adi, index=False, encoding='utf-8-sig')

# ----- Özet bilgileri yazdır -----
print(f"\n✔ Toplam tarama noktası : {len(df)}")
print(f"✔ Hatalı ölçüm (NaN)   : {df['mesafe_m'].isna().sum()} adet")
print(f"✔ Sıfır ölçüm          : {(df['mesafe_m'] == 0).sum()} adet")
print(f"✔ Mesafe aralığı        : {df['mesafe_m'].min():.2f} - {df['mesafe_m'].max():.2f} m")
print(f"✔ Dosya kaydedildi      : {dosya_adi}")
print("=" * 60)
