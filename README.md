# 🚗 Otonom Araçlarda LiDAR Sensörü ile Engel Tespiti

**Uludağ Üniversitesi Yapay Zeka Topluluğu (TALOS)**

---

## 📌 Projenin Amacı

Bu proje, otonom araçlarda kullanılan **LiDAR (Light Detection and Ranging)** sensörünün çalışma mantığını anlamak, sentetik LiDAR verisi üretmek, bu veriyi işlemek ve görselleştirmek amacıyla geliştirilmiştir.

Proje kapsamında:
- 360° tarama yapan bir 2D LiDAR sensörü simüle edilir
- Üretilen veri temizlenir ve analiz edilir
- Engel tespiti yapılır
- Sonuçlar görsel haritalar üzerinde sunulur

---

## 🔬 LiDAR Sensörü Nedir? Nasıl Çalışır?

LiDAR, **lazer ışınları** göndererek çevredeki nesnelere çarpıp geri dönen ışığın **uçuş süresini (Time of Flight)** ölçen bir sensördür.

### Temel Çalışma Prensibi

```
Mesafe = (Işık Hızı × Gidiş-Dönüş Süresi) / 2
```

Sensör 360° dönerek her açıda bir mesafe ölçümü yapar. Sonuç olarak elimizde **polar koordinat** verisi oluşur:

| Veri | Açıklama |
|------|----------|
| `açı (θ)` | Lazer ışınının yönü (0° - 359°) |
| `mesafe (r)` | Işının nesneye çarpıp dönme mesafesi (metre) |
| `yansıma yoğunluğu` | Yüzeyin yansıtıcılığı (0-255) |

---

## 📐 Polar → Kartezyen Koordinat Dönüşümü

LiDAR verisi **polar koordinatlarda** (açı, mesafe) gelir. Bunu bir harita üzerinde gösterebilmek için **Kartezyen koordinatlara** (X, Y) çevirmemiz gerekir.

### Matematik

Dönüşüm formülleri trigonometriye dayanır:

```
X = r × cos(θ)
Y = r × sin(θ)
```

Burada:
- `r` = mesafe (metre cinsinden)
- `θ` = açı (**radyan** cinsinden, derece × π/180)
- `X` = yatay konum (metre)
- `Y` = dikey konum (metre)

### Görsel Açıklama

```
            Y ↑
              |   • (X, Y) = LiDAR noktası
              |  /
              | / r (mesafe)
              |/θ (açı)
   ───────────●─────────→ X
            (0,0)
           = ARAÇ
```

> **Neden radyan?** Bilgisayar trigonometrik fonksiyonları (sin, cos) radyan cinsinden çalışır.  
> `1 radyan ≈ 57.3°` → `np.deg2rad(90)` = `π/2 ≈ 1.5708`

### Doğrulama: Öklid Mesafesi

Dönüşümün doğruluğunu Öklid formülüyle kontrol ederiz:

```
mesafe_doğrulama = √(X² + Y²)
```

Bu değer, orijinal mesafe ölçümüyle aynı olmalıdır (küçük yuvarlama hataları hariç).

---

## 📁 Proje Yapısı

```
📂 yzt cnmmm/
├── generate_lidar.py          # Sentetik LiDAR verisi üretir
├── lidar_analiz.py            # Veriyi işler, analiz eder, görselleştirir
├── README.md                  # Bu dosya
│
├── lidar_tarama_verisi.csv    # [Çıktı] Üretilen ham LiDAR verisi
├── tespit_edilen_engeller.csv # [Çıktı] Ön konideki kritik engeller
└── lidar_haritasi.png         # [Çıktı] Görselleştirme çıktısı
```

---

## ⚙️ Kurulum ve Çalıştırma

### Gereksinimler

- Python 3.8+
- NumPy
- Pandas
- Matplotlib

### Kurulum

```bash
pip install numpy pandas matplotlib
```

### Çalıştırma

```bash
# 1. Adım: Sentetik LiDAR verisini üret
python generate_lidar.py

# 2. Adım: Veriyi analiz et ve görselleştir
python lidar_analiz.py
```

---

## 📊 Çıktı Grafiklerinin Yorumu

### Grafik 1: Kuşbakışı 2D Nokta Bulutu Haritası

Bu grafik, aracın çevresindeki LiDAR noktalarını **kuşbakışı** gösterir:

| Renk | Bölge | Mesafe | Anlam |
|------|-------|--------|-------|
| 🟢 Yeşil | Güvenli | > 15m | Serbest seyir |
| 🟠 Turuncu | Dikkat | 5-15m | Yavaşla, izle |
| 🔴 Kırmızı | Tehlike | < 5m | Acil fren / manevra |
| 🔵 Mavi elmas | Araç | (0,0) | Bizim aracımız |

- Kesikli kırmızı çember → 12 metrelik kritik güvenlik sınırı
- Noktalar yoğunlaştığı yerler → bariyerler veya engeller

### Grafik 2: Açı - Mesafe Profili

0°-360° boyunca ölçülen mesafe değişimini gösterir:

- **Çukurlar** (düşük mesafe değerleri) → engel veya bariyer var
- **Kesikli kırmızı çizgi** → 12m kritik sınır
- **Mavi bölgeler** → ön görüş konisi (aracın baktığı yön)
- 0°-30° aralığındaki çukur → öndeki araç + yaya
- 60°-120° çukuru → sağ bariyer
- 240°-300° çukuru → sol bariyer

---

## 🧠 Kullanılan Algoritmalar ve Teknikler

| Teknik | Kütüphane | Açıklama |
|--------|-----------|----------|
| Veri enterpolasyonu | Pandas | Hatalı ölçümleri komşu değerlerle doldurma |
| `loc` filtreleme | Pandas | Belirli açı ve mesafe koşuluna göre veri seçme |
| `groupby` gruplama | Pandas | Yansıma yoğunluğuna göre nesne sınıflandırma |
| `deg2rad`, `cos`, `sin` | NumPy | Polar → Kartezyen koordinat dönüşümü |
| `np.where` | NumPy | Koşullu bölge sınıflandırması |
| Öklid mesafesi | NumPy | Dönüşüm doğrulaması |
| `scatter` plot | Matplotlib | 2D nokta bulutu haritası |
| `plot` + `axhline` | Matplotlib | Açı-mesafe profili ve güvenlik sınırları |

---

## 👩‍🎓 Hazırlayan

**Uludağ Üniversitesi - TALOS Yapay Zeka Topluluğu**

---

*Bu proje eğitim amaçlıdır. Gerçek otonom araç sistemlerinde çok daha karmaşık 3D LiDAR sensörleri, SLAM algoritmaları ve sensör füzyonu teknikleri kullanılmaktadır.*
