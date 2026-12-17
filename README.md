# Analisis Kinerja VGG16 Berbasis CNN untuk Klasifikasi Penyakit Daun Padi dan Efisiensi Inferensi pada CPU dan GPU

Mata Kuliah: IF25-31020 Pembelajaran Mendalam RB
Semester Ganjil Tahun Akademik 2026/2027

Proyek ini mengevaluasi penggunaan **Convolutional Neural Network (CNN) berbasis VGG16** untuk mengklasifikasikan penyakit daun padi. Eksperimen membandingkan dua nilai *dropout* pada lapisan klasifikasi, yaitu **0,5 (baseline)** dan **0,3 (modifikasi)**, serta mengukur efisiensi inferensi model ketika dijalankan menggunakan CPU dan GPU.

| Nama | NIM |
|---|---:|
| Alliyah Salsabilla | 123140014 |
| Hildyah Maretasya Araffad | 123140151 |
| Raisya Syifa Saleh | 123140169 |
| Firman H Gultom | 123140171 |
| Atika Adelia | 123140172 |

## Tujuan Proyek

1. Mengembangkan model klasifikasi citra daun padi menggunakan VGG16 dengan pendekatan *transfer learning*.
2. Mengklasifikasikan citra ke dalam tiga kelas penyakit: **Bacterial Blight**, **Brown Spot**, dan **Leaf Smut**.
3. Membandingkan kinerja klasifikasi model dengan nilai *dropout* 0,5 dan 0,3.
4. Mengevaluasi waktu inferensi dan *throughput* model pada CPU dan GPU.

## Dataset

Dataset yang digunakan adalah **Rice Plant Diseases Dataset** dari Kaggle, yang terdiri atas 4.684 citra daun padi dalam tiga kelas.

| Kelas | Jumlah Citra |
|---|---:|
| Bacterial Blight | 1.604 |
| Brown Spot | 1.620 |
| Leaf Smut | 1.460 |
| **Total** | **4.684** |

Dataset dibagi menggunakan metode *stratified split* agar proporsi kelas tetap terjaga pada setiap subset.

| Subset | Proporsi | Jumlah Citra |
|---|---:|---:|
| Training | 80% | 3.747 |
| Validation | 10% | 468 |
| Testing | 10% | 469 |
| **Total** | **100%** | **4.684** |

## Alur Pengerjaan

Secara umum, tahapan proyek meliputi:

1. Pengumpulan dataset citra penyakit daun padi.
2. Pembagian dataset menjadi data training, validation, dan testing dengan *stratified split*.
3. Pra-pemrosesan dan augmentasi citra.
4. Perancangan arsitektur VGG16 dengan dua konfigurasi *dropout*.
5. Pelatihan dan pemantauan kinerja model.
6. Pengujian dan evaluasi hasil klasifikasi.
7. Pengukuran waktu inferensi pada CPU dan GPU.
8. Analisis perbandingan hasil klasifikasi dan efisiensi komputasi.

## Pra-pemrosesan dan Augmentasi Data

Sebelum digunakan oleh model, seluruh citra diproses dengan tahapan berikut:

- Mengubah ukuran citra menjadi **224 × 224 piksel** dengan tiga kanal warna RGB.
- Menggunakan fungsi `preprocess_input` dari VGG16 dengan pendekatan Caffe. Proses ini mengubah urutan kanal RGB menjadi BGR dan mengurangi nilai rata-rata (*mean*) setiap kanal sesuai bobot pralatih ImageNet.
- Menerapkan augmentasi hanya pada data training untuk menambah variasi citra.

Parameter augmentasi yang digunakan:

| Parameter | Konfigurasi |
|---|---:|
| Rotation range | ±15° |
| Width shift range | 0,2 |
| Height shift range | 0,2 |
| Shear range | 20° |
| Zoom range | ±20% |
| Horizontal flip | Aktif |
| Vertical flip | Aktif |
| Fill mode | Nearest |

Augmentasi dilakukan menggunakan `ImageDataGenerator` dengan transformasi geometris tersebut.

## Arsitektur Model

Model menggunakan **VGG16 pralatih ImageNet** sebagai *feature extractor*. Lapisan klasifikasi bawaan VGG16 dihilangkan dan seluruh lapisan konvolusi dibekukan (*frozen*). Lapisan klasifikasi tambahan terdiri atas:

1. `GlobalAveragePooling2D`.
2. Dense layer dengan **256 neuron** dan aktivasi ReLU.
3. Dropout layer.
4. Dense layer keluaran dengan **3 neuron** dan aktivasi Softmax.

Dua konfigurasi yang dibandingkan adalah:

| Konfigurasi | Nilai Dropout | Keterangan |
|---|---:|---|
| Baseline | 0,5 | Model pembanding |
| Modifikasi | 0,3 | Model dengan nilai dropout lebih rendah |

Parameter selain nilai *dropout* dipertahankan sama agar perbandingan berfokus pada pengaruh perubahan nilai *dropout*.

## Konfigurasi Pelatihan

| Parameter | Konfigurasi |
|---|---|
| Model dasar | VGG16, bobot pralatih ImageNet |
| Kondisi lapisan konvolusi | Frozen |
| Optimizer | Adam |
| Learning rate awal | 0,00001 |
| Loss function | Categorical Crossentropy |
| Batch size | 32 |
| Maksimum epoch | 70 |
| Kriteria pemilihan model terbaik | Validation loss terendah |

Pelatihan menggunakan callback berikut:

- **ModelCheckpoint** untuk menyimpan model dengan nilai *validation loss* terbaik.
- **ReduceLROnPlateau** dengan faktor penurunan 0,5 dan *patience* 3.
- **EarlyStopping** dengan *patience* 6 dan pemulihan bobot terbaik (*restore best weights*).

## Hasil Pelatihan dan Validasi

Kedua konfigurasi memperoleh *best epoch* pada epoch ke-69.

| Parameter | Baseline (Dropout 0,5) | Modifikasi (Dropout 0,3) |
|---|---:|---:|
| Jumlah epoch maksimum | 70 | 70 |
| Best epoch | 69 | 69 |
| Training accuracy | 88,15% | 92,74% |
| Validation accuracy | 91,24% | 94,87% |
| Validation loss | 0,2260 | 0,1507 |
| Waktu training | 70,2 menit | 67,7 menit |

## Hasil Pengujian Klasifikasi

Evaluasi dilakukan pada **469 citra testing** yang tidak digunakan selama pelatihan maupun validasi. Metrik yang digunakan adalah accuracy, macro precision, macro recall, dan macro F1-score.

### Perbandingan kinerja keseluruhan

| Metrik | Baseline (Dropout 0,5) | Modifikasi (Dropout 0,3) |
|---|---:|---:|
| Accuracy | 87,85% | **93,39%** |
| Macro precision | 88,82% | **93,73%** |
| Macro recall | 87,38% | **93,10%** |
| Macro F1-score | 87,47% | **93,21%** |

Model dengan *dropout* 0,3 menunjukkan hasil lebih baik pada seluruh metrik. Dibandingkan baseline, accuracy meningkat sebesar **5,54 poin persentase**, sedangkan macro F1-score meningkat sebesar **5,74 poin persentase**.

### Hasil per kelas pada model modifikasi

| Kelas | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Bacterial Blight | 89,14% | 96,89% | 92,86% |
| Brown Spot | 95,21% | 98,15% | **96,66%** |
| Leaf Smut | 96,85% | 84,25% | 90,11% |

Kelas **Brown Spot** memperoleh F1-score tertinggi, yaitu 96,66%. Sementara itu, **Leaf Smut** memiliki recall terendah sebesar 84,25%, sehingga masih terdapat citra Leaf Smut yang salah diklasifikasikan sebagai kelas penyakit lain.

## Hasil Pengukuran Waktu Inferensi CPU dan GPU

Pengujian efisiensi inferensi menggunakan **160 citra pertama dari data testing** dengan *batch size* 32. Sebelum pengukuran dilakukan tiga kali *warm-up*, kemudian pengukuran diulang tiga kali dan dirata-ratakan. Pengukuran mencakup proses *forward pass* model; waktu pra-pemrosesan citra dihitung secara terpisah.

| Model | Perangkat | Waktu Inferensi (ms/citra) | Throughput (citra/detik) |
|---|---|---:|---:|
| Baseline (0,5) | CPU | 335,480 | 2,981 |
| Baseline (0,5) | GPU | 3,596 | 278,075 |
| Modifikasi (0,3) | CPU | 340,999 | 2,933 |
| Modifikasi (0,3) | GPU | 3,574 | 279,766 |

Hasil pengukuran menunjukkan bahwa:

- GPU menghasilkan percepatan sekitar **93,29 kali** dibandingkan CPU pada model baseline.
- GPU menghasilkan percepatan sekitar **95,40 kali** dibandingkan CPU pada model modifikasi.
- Throughput tertinggi diperoleh model modifikasi pada GPU, yaitu **279,766 citra/detik**.
- Waktu pra-pemrosesan citra yang diukur secara terpisah memiliki rata-rata **1,907 ms/citra**.

Dengan demikian, GPU memberikan efisiensi inferensi yang jauh lebih tinggi dibandingkan CPU. Perubahan nilai *dropout* tidak menghasilkan perbedaan waktu inferensi yang berarti pada eksperimen ini.

## Kesimpulan

Berdasarkan eksperimen yang dilakukan, VGG16 dengan pendekatan *transfer learning* mampu mengklasifikasikan tiga jenis penyakit daun padi, yaitu Bacterial Blight, Brown Spot, dan Leaf Smut. Di antara dua konfigurasi yang diuji, model dengan **dropout 0,3** memberikan performa klasifikasi terbaik dengan accuracy **93,39%** dan macro F1-score **93,21%**. Untuk efisiensi komputasi, penggunaan GPU menghasilkan percepatan inferensi yang signifikan dibandingkan CPU.

Meskipun demikian, Leaf Smut masih menjadi kelas dengan recall terendah pada model modifikasi. Hasil eksperimen ini juga terbatas pada dataset dan konfigurasi yang digunakan, sehingga nilai *dropout* 0,3 tidak dapat langsung dianggap paling baik untuk seluruh permasalahan klasifikasi citra.

## Batasan Proyek

- Proyek berfokus pada pengembangan, pelatihan, dan evaluasi model klasifikasi.
- Proyek **tidak mencakup pengembangan atau implementasi model ke aplikasi perangkat bergerak**.
- Pengujian waktu inferensi menggunakan 160 citra pertama dari data testing, sedangkan evaluasi klasifikasi menggunakan keseluruhan 469 citra testing.
- Hasil dan kesimpulan berlaku untuk dataset serta konfigurasi eksperimen yang digunakan.

---
