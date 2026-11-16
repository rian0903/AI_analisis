### 3.9.7 Penerapan Eksekusi Lokal (Localhost Deployment)

Seluruh pengoperasian aplikasi moderasi konten visual ini dirancang berbasis eksekusi lokal (*localhost deployment*). Saat antarmuka Streamlit dijalankan, aplikasi diakses melalui alamat IP *loopback* lokal pada peramban web:

```text
http://localhost:8501  atau  http://127.0.0.1:8501
```

Penerapan konsep implementasi lokal ini didasari oleh tiga pertimbangan teknis utama:
1. **Jaminan Privasi dan Keamanan Data Citra (*Data Privacy & Security*)**: Proses analisis dan moderasi citra dilakukan sepenuhnya di dalam memori komputer lokal pengguna. Tidak ada berkas gambar yang diunggah atau ditransmisikan ke server pihak ketiga maupun platform komputasi awan (*cloud*), sehingga kerahasiaan dan privasi data pengguna tetap terjaga secara mutlak.
2. **Independensi terhadap Jaringan Internet (*Offline Operation*)**: Sistem tidak memerlukan koneksi jaringan internet untuk melakukan ekstraksi fitur dan klasifikasi citra. Seluruh dependensi perangkat lunak, pustaka Python, serta berkas bobot model (`models/final_model.keras`) telah tersimpan secara lokal pada media penyimpanan komputer.
3. **Efisiensi dan Penghematan Sumber Daya**: Eksekusi lokal menghilangkan *latency* pengiriman data melalui jaringan (*network delay*) dan menghindarkan biaya operasional sewa server publik atau API *third-party*. Proses klasifikasi memanfaatkan daya komputasi lokal (CPU/GPU) secara optimal dengan latensi inferensi dalam hitungan milidetik.

---

### 3.9.8 Narasi Penjelasan Gambar Rancangan Antarmuka

Berikut adalah narasi penjelasan akademik yang melengkapi dokumentasi rancangan visual antarmuka sistem:

Visualisasi rancangan halaman utama aplikasi Streamlit ditunjukkan pada **Gambar 3.4**.

![Gambar 3.4 Rancangan Antarmuka Halaman Utama Streamlit](assets/streamlit_home.png)  
**Gambar 3. 4 Rancangan Antarmuka Halaman Utama Streamlit**

Gambar 3.4 memperlihatkan struktur tata letak halaman utama aplikasi saat pertama kali diakses melalui peramban web pada alamat `http://localhost:8501`. Pada sisi kiri halaman terdapat *sidebar* yang menampilkan status kesiapan model MobileNetV2 dan rincian tiga cabang ekstraksi fitur. Bagian tengah halaman memuat area pengunggahan berkas gambar interaktif (*file uploader*) beserta komponen pratinjau citra yang siap dianalisis.

Tampilan hasil klasifikasi moderasi konten untuk masing-masing kelas luaran disajikan pada **Gambar 3.5**, **Gambar 3.6**, dan **Gambar 3.7**.

![Gambar 3.5 Tampilan Hasil NSFW Klasifikasi dan Distribusi Probabilitas](assets/streamlit_result_nsfw.png)  
**Gambar 3. 5 Tampilan Hasil NSFW Klasifikasi dan Distribusi Probabilitas**

![Gambar 3.6 Tampilan Hasil Safe Klasifikasi dan Distribusi Probabilitas](assets/streamlit_result_safe.png)  
**Gambar 3. 6 Tampilan Hasil Safe Klasifikasi dan Distribusi Probabilitas**

![Gambar 3.7 Tampilan Hasil Violence Klasifikasi dan Distribusi Probabilitas](assets/streamlit_result_violence.png)  
**Gambar 3. 7 Tampilan Hasil Violence Klasifikasi dan Distribusi Probabilitas**

Gambar 3.5 sampai Gambar 3.7 menggambarkan penayangan hasil analisis setelah citra selesai diproses oleh model *Multi-Feature Fusion*. Terlihat penyajian label prediksi utama (`Safe`, `Violence`, atau `NSFW`) yang dilengkapi dengan nilai *confidence score* persentase, durasi waktu inferensi dalam milidetik, grafik batang distribusi probabilitas ketiga kelas, serta rincian status pipeline komputasi (`global+human+pose`, `global+human`, atau `global_fallback`).

Visualisasi atensi spasial Grad-CAM untuk setiap kategori konten ditunjukkan pada **Gambar 3.8**, **Gambar 3.9**, dan **Gambar 3.10**.

![Gambar 3.8 Tampilan Visualisasi Grad-CAM NSFW](assets/gradcam_nsfw.png)  
**Gambar 3. 8 Tampilan Visualisasi Grad-CAM NSFW (Original, Heatmap, dan Overlay)**

![Gambar 3.9 Tampilan Visualisasi Grad-CAM Safe](assets/gradcam_safe.png)  
**Gambar 3. 9 Tampilan Visualisasi Grad-CAM Safe (Original, Heatmap, dan Overlay)**

![Gambar 3.10 Tampilan Visualisasi Grad-CAM Violence](assets/gradcam_violence.png)  
**Gambar 3. 10 Tampilan Visualisasi Grad-CAM Violence (Original, Heatmap, dan Overlay)**

Gambar 3.8 sampai Gambar 3.10 memperlihatkan wadah tab visualisasi Grad-CAM yang berfungsi sebagai instrumen *Explainable AI* (XAI). Tab *Overlay* menampilkan penumpukan peta panas transparan di atas citra asli. Wilayah bercak warna merah dan kuning mengindikasikan area piksel spesifik (seperti lokasi senjata, kontak fisik kekerasan, atau anatomi tubuh) yang menjadi fokus perhatian utama jaringan konvolusi dalam menetapkan keputusan label klasifikasi.

Tampilan alternatif antarmuka desktop berbasis skrip peluncur ditunjukkan pada **Gambar 3.11**.

![Gambar 3.11 Tampilan Antarmuka Aplikasi Desktop Lokal](assets/desktop_app_home.png)  
**Gambar 3. 11 Tampilan Antarmuka Aplikasi Desktop Lokal**

Gambar 3.11 menampilkan wujud antarmuka aplikasi desktop yang diluncurkan melalui eksekusi berkas `run_desktop_app.bat`. Antarmuka ini berjalan secara mandiri di dalam jendela kontainer desktop tanpa bergantung pada peramban web eksternal, dengan tetap memanfaatkan mesin inferensi dari berkas bobot lokal `models/final_model.keras`.
