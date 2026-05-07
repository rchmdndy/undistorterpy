# Cara Kerja Algoritma Undistortion Fisheye

## 1. Model Distorsi Radial

Kamera fisheye memiliki lensa sudut lebar yang menyebabkan gambar "membengkak" —
semakin jauh dari pusat gambar, semakin kuat distorsinya. Efek ini disebut
**distorsi radial** dan dimodelkan dengan polynomial 4 koefisien: k1, k2, k3, k4.

Proses undistortion bekerja dalam beberapa langkah matematis:

### Langkah 1 — Normalisasi Koordinat

Setiap piksel $(x, y)$ pada gambar dikonversi ke **normalized camera coordinates**:

$$
x' = \frac{x - c_x}{f_x}, \quad y' = \frac{y - c_y}{f_y}
$$

- $(c_x, c_y)$ = **principal point** (pusat lensa dalam piksel)
- $f_x, f_y$ = **focal length** (dalam piksel)

### Langkah 2 — Hitung Radius

$$
r = \sqrt{x'^2 + y'^2}
$$

Nilai $r$ ini adalah jarak titik dari pusat gambar dalam **normalized space**.

### Langkah 3 — Koreksi Radial (theta)

Sudut datang cahaya $\theta = \arctan(r)$ dikoreksi dengan polynomial k1-k4:

$$
\theta_d = \theta \cdot (1 + k_1 \cdot \theta^2 + k_2 \cdot \theta^4 + k_3 \cdot \theta^6 + k_4 \cdot \theta^8)
$$

Inilah inti dari model fisheye — sudut asli $\theta$ "diregangkan" menjadi $\theta_d$.

### Langkah 4 — Scale & Remap

$$
\text{scale} = \frac{\theta_d}{r}
$$

Kemudian koordinat asli dipetakan ulang:

$$
\begin{aligned}
x_{\text{undistorted}} &= f_x \cdot (x' \cdot \text{scale}) + c_x \\
y_{\text{undistorted}} &= f_y \cdot (y' \cdot \text{scale}) + c_y
\end{aligned}
$$

---

## 2. Visualisasi

### Kurva Distorsi Radial

![Kurva Distorsi](images/distortion-curve.png)

Grafik ini membandingkan sudut ideal (pinhole/tanpa distorsi) vs sudut setelah
distorsi (fisheye). Garis putus-putus hitam adalah kamera pinhole ideal —
$\theta_d = \theta$.

Kurva biru adalah kamera fisheye Depan kita dengan koefisien k1−k4.
Semakin besar celah antara kedua garis, semakin kuat distorsi di sudut
tersebut. Di tepi gambar ($\theta$ mendekati 90°), deviasinya signifikan.

### Scale Factor vs Jarak dari Pusat

![Scale Factor](images/scale-factor.png)

Grafik ini menunjukkan **faktor skala** yang diterapkan pada setiap piksel
berdasarkan jaraknya dari pusat gambar:
- Di **pusat** (r ≈ 0): scale = 1 — piksel tidak bergerak
- Di **tepi** (r besar): scale > 1 — piksel digeser ke luar
- Makin ke tepi, makin besar pergeserannya

### Distorsi Grid

![Grid Distortion](images/grid-distortion.png)

Visualisasi paling intuitif: grid seragam di kamera pinhole (kiri) vs
bagaimana grid yang SAMA terlihat melalui lensa fisheye (kanan).

Di gambar kanan, garis-garis di tepi melengkung ke dalam — inilah distorsi
radial. Tugas algoritma undistortion adalah **membalikkan** transformasi ini:
mengambil gambar kanan dan mengembalikannya ke bentuk grid kiri.

### Pergeseran Piksel

![Pixel Displacement](images/pixel-displacement.png)

Grafik ini menunjukkan seberapa jauh (dalam piksel) setiap titik bergeser
selama proses undistortion:
- Pusat gambar: hampir tidak bergerak (0 px)
- Tepi gambar: bergeser hingga puluhan piksel ke arah luar

### Perbandingan Depan vs Belakang

![Perbandingan Depan vs Belakang](images/comparison-depan-belakang.png)

Kedua kamera (Depan/screen side dan Belakang/opposite side) memiliki profil
distorsi yang hampir identik — kurva mereka nyaris berhimpit. Ini masuk akal
karena keduanya menggunakan tipe lensa fisheye yang sama.

---

## 3. Implementasi di `photo_flatter`

Di kode kita, seluruh proses di atas dibungkus dalam satu baris OpenCV:

```python
cv2.fisheye.undistortImage(image, self._K, self._D, Knew=self._K, new_size=(w, h))
```

| Parameter | Fungsi |
|-----------|--------|
| `self._K` | Camera matrix — focal length & principal point dalam piksel |
| `self._D` | Distortion vector — [k1, k2, k3, k4] |
| `Knew=self._K` | Matrix output = matrix input (tanpa rescaling/scaling) |
| `new_size=(w, h)` | Ukuran output = ukuran input (5984×5984) |

Proses yang terjadi di dalam OpenCV:

1. **Inisialisasi mapping**: OpenCV membangun tabel lookup (map_x, map_y)
   yang memasangkan setiap piksel output ke posisi sampling di gambar input.
2. **Remapping**: Setiap piksel output $(x_o, y_o)$ dihitung dengan rumus di
   Section 1, menghasilkan koordinat sampling $(x_i, y_i)$ di gambar asli.
3. **Interpolasi**: Karena $(x_i, y_i)$ biasanya bukan bilangan bulat, OpenCV
   melakukan interpolasi (biasanya bilinear) untuk mendapatkan nilai piksel.

---

## 4. Keterbatasan Saat Ini (Phase 1)

Implementasi saat ini hanya menggunakan **distorsi radial (k1-k4)**. Parameter
lain yang ada di data kalibrasi belum dipakai:

| Parameter | Fungsi | Status |
|-----------|--------|--------|
| k1−k4 | Koreksi distorsi radial |  Digunakan |
| p1, p2 | Koreksi distorsi tangensial (lensa miring) |  Deferred (Phase 2) |
| b1, b2 | Koreksi affine/stretch (sensor tidak tegak lurus) |  Deferred (Phase 2) |

**Catatan**: OpenCV `cv2.fisheye` hanya mendukung vektor D dengan 4 elemen
(k1−k4). Parameter p1, p2, b1, b2 memerlukan pendekatan terpisah (misalnya
homography post-warp) untuk bisa diintegrasikan.
