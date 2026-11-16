"""
create_perancangan_word_doc.py
==============================
Membangun dokumen Word (.docx) lengkap untuk Bab 3 Perancangan Sistem Skripsi:
- 3.9 Rancangan Input, Output, dan Antarmuka Sistem (Tabel 3.4, 3.5, Gambar 3.4 s.d. 3.11)
- 3.10 Perancangan Alur Sistem, Pemodelan Perangkat Lunak, dan Arsitektur (DFD, UML, Flowchart, Arsitektur, BPMN - Tabel 3.6 s.d. 3.9, Gambar 3.12 s.d. 3.22)
Lengkap dengan teks narasi penjelasan akademik mendalam untuk setiap poin dan gambar.
"""

import os
from pathlib import Path
import docx
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

DOC_PATH = Path("D:/skripsi/BAB_3_PERANCANGAN_SISTEM_LENGKAP.docx")
ASSETS_DIR = Path("D:/skripsi/assets")

def set_cell_background(cell, fill_hex):
    """Memberikan warna latar belakang sel tabel."""
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)

def set_cell_margins(cell, top=120, bottom=120, left=150, right=150):
    """Mengatur padding internal sel tabel."""
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        f'</w:tcMar>'
    )
    tcPr.append(tcMar)

def set_table_borders(table, color="CCCCCC", sz="4", val="single"):
    """Mengatur border tabel rapi."""
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:insideH w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="none"/>'
        f'<w:right w:val="none"/>'
        f'<w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)

def add_paragraph_styled(doc, text="", style=None, space_after=6, space_before=0, line_spacing=1.5, align=WD_ALIGN_PARAGRAPH.JUSTIFY, bold=False, italic=False, font_size=12):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.line_spacing = line_spacing
    if text:
        run = p.add_run(text)
        run.font.name = "Times New Roman"
        run.font.size = Pt(font_size)
        run.font.color.rgb = RGBColor(0, 0, 0)
        run.bold = bold
        run.italic = italic
    return p

def add_heading_1(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run(text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(12)
    run.font.color.rgb = RGBColor(0, 51, 102)
    run.bold = True
    return p

def add_heading_2(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run(text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(12)
    run.font.color.rgb = RGBColor(0, 0, 0)
    run.bold = True
    return p

def add_heading_3(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run(text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(12)
    run.font.color.rgb = RGBColor(0, 0, 0)
    run.bold = True
    run.italic = True
    return p

def add_figure_with_caption(doc, image_name, caption_text, width_in_inches=5.8):
    img_path = ASSETS_DIR / image_name
    if img_path.exists():
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(10)
        p_img.paragraph_format.space_after = Pt(4)
        run_img = p_img.add_run()
        run_img.add_picture(str(img_path), width=Inches(width_in_inches))
        
        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.space_before = Pt(0)
        p_cap.paragraph_format.space_after = Pt(10)
        p_cap.paragraph_format.keep_with_next = True
        run_cap = p_cap.add_run(caption_text)
        run_cap.font.name = "Times New Roman"
        run_cap.font.size = Pt(10.5)
        run_cap.bold = True
    else:
        p_warn = doc.add_paragraph(f"[Gambar tidak ditemukan: {image_name}]")
        p_warn.alignment = WD_ALIGN_PARAGRAPH.CENTER

def build_document():
    doc = Document()

    # Margin Skripsi: Left 4 cm (1.57 in), Top 3 cm (1.18 in), Right 3 cm (1.18 in), Bottom 3 cm (1.18 in)
    sections = doc.sections
    for section in sections:
        section.top_margin = Inches(1.18)
        section.bottom_margin = Inches(1.18)
        section.left_margin = Inches(1.57)
        section.right_margin = Inches(1.18)
        section.page_width = Inches(8.27)   # A4
        section.page_height = Inches(11.69) # A4

    # =========================================================================
    # JUDUL DOKUMEN
    # =========================================================================
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_after = Pt(4)
    run_t1 = p_title.add_run("BAB III\nMETODOLOGI PENELITIAN DAN PERANCANGAN SISTEM\n")
    run_t1.bold = True
    run_t1.font.name = "Times New Roman"
    run_t1.font.size = Pt(14)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(18)
    run_s = p_sub.add_run("Dokumen Lengkap Perancangan Sistem Moderasi Konten Gambar Multi-Fitur\n(MobileNetV2, MediaPipe Pose, dan Grad-CAM Explainable AI)")
    run_s.italic = True
    run_s.font.name = "Times New Roman"
    run_s.font.size = Pt(11)
    run_s.font.color.rgb = RGBColor(80, 80, 80)

    # =========================================================================
    # 3.9 RANCANGAN INPUT, OUTPUT, DAN ANTARMUKA SISTEM
    # =========================================================================
    add_heading_1(doc, "3.9 Rancangan Input, Output, dan Antarmuka Sistem")
    
    add_paragraph_styled(doc, 
        "Rancangan input, output, dan antarmuka sistem merupakan tahapan krusial dalam perancangan aplikasi moderasi "
        "dan deteksi konten visual berbasis kecerdasan buatan. Tahapan ini menjembatani interaksi antara pengguna dengan "
        "arsitektur model Deep Learning MobileNetV2 yang menggunakan metode Multi-Feature Fusion. Antarmuka dirancang "
        "berorientasi pada kemudahan pengguna (user-centered design), transparansi hasil analisis melalui Explainable AI "
        "(Grad-CAM), serta keandalan pemrosesan data secara lokal tanpa bergantung pada infrastruktur komputasi awan eksternal."
    )

    # 3.9.1 Pengantar
    add_heading_2(doc, "3.9.1 Pengantar Rancangan Antarmuka Sistem")
    add_paragraph_styled(doc,
        "Antarmuka sistem dirancang secara modular untuk memfasilitasi moderasi gambar berbasis tiga kategori luaran, yaitu "
        "Safe, Violence, dan NSFW. Dalam operasinya, antarmuka bertugas menerima masukan berkas citra digital, menampilkan status "
        "pemrosesan ekstraksi fitur multi-cabang (konteks global, area manusia, titik pose, dan relasi spasial), serta menyajikan "
        "hasil klasifikasi secara komprehensif. Sistem dibangun menggunakan kerangka kerja Streamlit berbasis web lokal (streamlit_app.py) "
        "dan dilengkapi alternatif antarmuka desktop modern berbasis CustomTkinter (desktop_app.py) dengan skrip peluncur otomatis "
        "(run_desktop_app.bat). Desain antarmuka dibuat responsif dan intuitif agar pengguna dapat memahami tidak hanya label akhir "
        "prediksi, tetapi juga tingkat kepastian (confidence score), indikator jalur pipeline komputasi yang aktif, serta visualisasi daerah "
        "fokus atensi konvolusi model melalui peta panas Grad-CAM."
    )

    # 3.9.2 Rancangan Input Sistem
    add_heading_2(doc, "3.9.2 Rancangan Input Sistem")
    add_paragraph_styled(doc,
        "Rancangan input mendefinisikan seluruh struktur data masukan yang diterima oleh sistem untuk diproses lebih lanjut oleh "
        "arsitektur Multi-Feature Fusion. Rincian rancangan input sistem disajikan pada Tabel 3.4."
    )

    # TABEL 3.4
    p_tab4 = doc.add_paragraph()
    p_tab4.paragraph_format.space_before = Pt(8)
    p_tab4.paragraph_format.space_after = Pt(4)
    run_t4 = p_tab4.add_run("Tabel 3. 4 Rancangan Input Sistem")
    run_t4.bold = True
    run_t4.font.name = "Times New Roman"
    run_t4.font.size = Pt(11)

    table4 = doc.add_table(rows=1, cols=6)
    table4.alignment = WD_TABLE_ALIGNMENT.CENTER
    table4.autofit = False

    hdr_cells4 = table4.rows[0].cells
    hdr_titles4 = ["No", "Nama Input", "Bentuk / Format Data", "Sumber Input", "Proses Validasi", "Fungsi"]
    widths4 = [Inches(0.4), Inches(1.1), Inches(1.1), Inches(1.1), Inches(1.4), Inches(1.5)]
    
    for i, title in enumerate(hdr_titles4):
        hdr_cells4[i].width = widths4[i]
        set_cell_background(hdr_cells4[i], "1F4E79")
        set_cell_margins(hdr_cells4[i], top=100, bottom=100, left=100, right=100)
        p = hdr_cells4[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(title)
        run.bold = True
        run.font.name = "Times New Roman"
        run.font.size = Pt(9.5)
        run.font.color.rgb = RGBColor(255, 255, 255)

    data_input = [
        ("1", "Berkas Citra Digital", "Berkas biner (.jpg, .jpeg, .png, .bmp, .webp)", "Pengguna (Unggahan via Antarmuka)",
         "Memeriksa ketersediaan berkas, validasi ekstensi, pembacaan matriks piksel via OpenCV/PIL, serta penanganan file korup.",
         "Data masukan utama yang diekstraksi konteks global, crop manusia, pose, dan relasi spasialnya."),
        ("2", "Bobot Model Terlatih", "Berkas Keras (models/final_model.keras)", "Direktori Lokal Sistem",
         "Memeriksa integritas berkas bobot model lokal dan kesesuaian struktur arsitektur Multi-Feature Fusion.",
         "Memuat parameter konvolusi MobileNetV2 dan classification head terlatih untuk inferensi klasifikasi."),
        ("3", "Perintah Peluncuran", "Skrip shell / batch (streamlit run atau run_desktop_app.bat)", "Pengguna / Terminal Sistem",
         "Memeriksa lingkungan Python, dependensi (TensorFlow, MediaPipe, OpenCV), dan port komunikasi lokal.",
         "Memulai eksekusi server lokal dan membuka antarmuka pengguna pada peramban atau container desktop.")
    ]

    for row_idx, data in enumerate(data_input):
        row_cells = table4.add_row().cells
        bg_col = "F2F5F8" if row_idx % 2 == 1 else "FFFFFF"
        for col_idx, text in enumerate(data):
            row_cells[col_idx].width = widths4[col_idx]
            set_cell_background(row_cells[col_idx], bg_col)
            set_cell_margins(row_cells[col_idx], top=80, bottom=80, left=100, right=100)
            p = row_cells[col_idx].paragraphs[0]
            p.paragraph_format.line_spacing = 1.15
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if col_idx == 0 else WD_ALIGN_PARAGRAPH.LEFT
            run = p.add_run(text)
            run.font.name = "Times New Roman"
            run.font.size = Pt(9)

    set_table_borders(table4, color="B0C4DE")
    doc.add_paragraph().paragraph_format.space_after = Pt(6)

    # 3.9.3 Rancangan Output Sistem
    add_heading_2(doc, "3.9.3 Rancangan Output Sistem")
    add_paragraph_styled(doc,
        "Rancangan output menentukan bentuk sajian informasi hasil analisis moderasi konten yang ditampilkan kepada pengguna. "
        "Sajian dirancang transparan mencakup probabilitas kuantitatif, status jalur inferensi, waktu komputasi, dan interpretabilitas "
        "visual Explainable AI. Rincian rancangan output sistem disajikan pada Tabel 3.5."
    )

    # TABEL 3.5
    p_tab5 = doc.add_paragraph()
    p_tab5.paragraph_format.space_before = Pt(8)
    p_tab5.paragraph_format.space_after = Pt(4)
    run_t5 = p_tab5.add_run("Tabel 3. 5 Rancangan Output Sistem")
    run_t5.bold = True
    run_t5.font.name = "Times New Roman"
    run_t5.font.size = Pt(11)

    table5 = doc.add_table(rows=1, cols=5)
    table5.alignment = WD_TABLE_ALIGNMENT.CENTER
    table5.autofit = False

    hdr_cells5 = table5.rows[0].cells
    hdr_titles5 = ["No", "Nama Output", "Bentuk Output", "Keterangan Teknis", "Manfaat bagi Pengguna"]
    widths5 = [Inches(0.4), Inches(1.3), Inches(1.3), Inches(1.8), Inches(1.8)]

    for i, title in enumerate(hdr_titles5):
        hdr_cells5[i].width = widths5[i]
        set_cell_background(hdr_cells5[i], "1F4E79")
        set_cell_margins(hdr_cells5[i], top=100, bottom=100, left=100, right=100)
        p = hdr_cells5[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(title)
        run.bold = True
        run.font.name = "Times New Roman"
        run.font.size = Pt(9.5)
        run.font.color.rgb = RGBColor(255, 255, 255)

    data_output = [
        ("1", "Label Klasifikasi Utama", "Teks / Badge Warna (Safe, Violence, NSFW)",
         "Nama kelas dengan nilai probabilitas tertinggi hasil perhitungan Softmax.",
         "Memberikan keputusan akhir moderasi konten secara cepat, jelas, dan tegas."),
        ("2", "Confidence Score & Grafik", "Nilai persentase (%) & Grafik batang",
         "Distribusi nilai probabilitas untuk ketiga kelas (Safe, Violence, dan NSFW).",
         "Memberikan kepastian kuantitatif dan transparansi tingkat keyakinan model."),
        ("3", "Indikator Pipeline Aktif", "Tag Status (global+human+pose, global+human, global_fallback)",
         "Jalur komputasi yang aktif sesuai hasil deteksi MediaPipe subjek manusia dan sendi pose.",
         "Menjelaskan kelengkapan modalitas fitur yang digunakan dalam menghasilkan keputusan."),
        ("4", "Analisis Subjek Manusia", "Teks Informasi (Status deteksi, jumlah orang, landmark)",
         "Rincian deteksi bounding box manusia dan pelacakan 12 sendi utama.",
         "Memberikan konteks keberadaan manusia dan interaksi spasial yang mendasari inferensi."),
        ("5", "Penanda Low Confidence", "Alert Warning Box (Status REVIEW)",
         "Peringatan otomatis bila nilai confidence tertinggi di bawah ambang batas (threshold).",
         "Mengidentifikasi sampel ambigu yang memerlukan verifikasi manual tambahan oleh peninjau."),
        ("6", "Waktu Inferensi", "Nilai numerik milidetik (ms)",
         "Durasi waktu komputasi dari prapemrosesan hingga penetapan luaran klasifikasi.",
         "Menilai efisiensi komputasi dan kecepatan pemrosesan sistem secara real-time."),
        ("7", "Ringkasan Analisis AI", "Paragraf naratif deskriptif",
         "Penjelasan bahasa alami mengenai alasan logis penetapan label oleh model.",
         "Memudahkan pemahaman dasar pertimbangan analisis kecerdasan buatan bagi pengguna non-teknis."),
        ("8", "Visualisasi Grad-CAM", "Tab Visual (Original, Heatmap, Overlay)",
         "Peta panas atensi spasial gradien layer Conv_1 yang menumpuk di atas citra asli.",
         "Menyediakan interpretabilitas model (XAI), membuktikan fokus atensi relevan.")
    ]

    for row_idx, data in enumerate(data_output):
        row_cells = table5.add_row().cells
        bg_col = "F2F5F8" if row_idx % 2 == 1 else "FFFFFF"
        for col_idx, text in enumerate(data):
            row_cells[col_idx].width = widths5[col_idx]
            set_cell_background(row_cells[col_idx], bg_col)
            set_cell_margins(row_cells[col_idx], top=80, bottom=80, left=100, right=100)
            p = row_cells[col_idx].paragraphs[0]
            p.paragraph_format.line_spacing = 1.15
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if col_idx == 0 else WD_ALIGN_PARAGRAPH.LEFT
            run = p.add_run(text)
            run.font.name = "Times New Roman"
            run.font.size = Pt(9)

    set_table_borders(table5, color="B0C4DE")
    doc.add_paragraph().paragraph_format.space_after = Pt(6)

    # 3.9.4 Antarmuka Streamlit
    add_heading_2(doc, "3.9.4 Rancangan Antarmuka Streamlit (streamlit_app.py)")
    add_paragraph_styled(doc,
        "Antarmuka utama aplikasi dibangun menggunakan kerangka kerja Streamlit yang dieksekusi melalui berkas streamlit_app.py. "
        "Tata letak antarmuka dirancang bersih, intuitif, dan responsif dengan pembagian zona visual sebagai berikut:\n"
        "1. Halaman Utama (Main Header): Menampilkan judul resmi sistem moderasi konten visual, deskripsi singkat fungsi deteksi tiga kelas, serta instruksi panduan operasional bagi pengguna.\n"
        "2. Panel Samping (Sidebar): Menampilkan status kesiapan model (models/final_model.keras), parameter arsitektur MobileNetV2, dan indikator aktif tiga cabang ekstraktor (Global Image, Human Crop, Pose Landmark).\n"
        "3. Area Unggah dan Pratinjau Gambar: Menyediakan komponen drag-and-drop file uploader (JPG, JPEG, PNG, BMP, WEBP) serta menampilkan pratinjau citra masukan beserta nama berkas dan resolusinya.\n"
        "4. Area Hasil Klasifikasi: Menyajikan badge warna label keputusan (Hijau untuk Safe, Oranye untuk Violence, Merah untuk NSFW), persentase confidence score, durasi inferensi (ms), dan narasi ringkasan analisis AI.\n"
        "5. Grafik Distribusi Probabilitas: Menyajikan grafik batang horizontal/vertikal interaktif yang membandingkan persentase probabilitas untuk kelas Safe, Violence, dan NSFW.\n"
        "6. Informasi Analisis Manusia dan Pipeline: Menampilkan tag status pipeline yang aktif (global+human+pose, global+human, atau global_fallback), data jumlah subjek manusia terdeteksi, serta penanda Low Confidence bila keputusan ambigu.\n"
        "7. Visualisasi Tab Grad-CAM: Menyediakan wadah tab interaktif yang terdiri dari Tab Original (citra asli), Tab Heatmap (peta panas murni), dan Tab Overlay (penumpukan peta panas transparan di atas citra asli)."
    )

    # 3.9.5 Alur Interaksi Pengguna
    add_heading_2(doc, "3.9.5 Alur Interaksi Pengguna (User Interaction Flow)")
    add_paragraph_styled(doc,
        "Alur interaksi pengguna dalam mengoperasikan aplikasi moderasi konten dirancang sistematis melalui lima tahapan utama:\n"
        "1. Tahap 1 (Membuka Aplikasi): Pengguna mengeksekusi skrip streamlit run streamlit_app.py atau run_desktop_app.bat sehingga server lokal aktif dan jendela antarmuka terbuka pada alamat localhost.\n"
        "2. Tahap 2 (Mengunggah Gambar): Pengguna memilih atau menyeret berkas citra digital ke dalam kotak unggahan antarmuka. Sistem memvalidasi integritas berkas dan menampilkan pratinjau citra.\n"
        "3. Tahap 3 (Prapemrosesan dan Ekstraksi Multi-Cabang): Sistem melakukan standarisasi ukuran citra ke 224x224 piksel, normalisasi nilai piksel ke rentang [-1, 1], ekstraksi deteksi manusia serta 12 titik sendi pose via MediaPipe.\n"
        "4. Tahap 4 (Klasifikasi Inferensi Model): Model MobileNetV2 memadukan seluruh representasi fitur melalui Gated Feature Fusion dan menghasilkan probabilitas kelas melalui fungsi aktivasi Softmax.\n"
        "5. Tahap 5 (Penyajian Hasil dan Interpretabilitas): Antarmuka menampilkan label kelas, persentase keyakinan, status pipeline aktif, grafik probabilitas, serta peta panas Grad-CAM untuk transparansi keputusan."
    )

    # 3.9.6 Penanganan Kasus Ambigu
    add_heading_2(doc, "3.9.6 Penanganan Kasus Ambigu dan Low Confidence")
    add_paragraph_styled(doc,
        "Untuk memitigasi risiko kesalahan klasifikasi pada citra ambigu di dunia nyata, sistem dilengkapi modul evaluasi ambang batas "
        "(decision_utils.py). Apabila nilai probabilitas tertinggi berada di bawah ambang keyakinan minimum (default tau = 0.50) atau "
        "margin selisih probabilitas antara peringkat pertama dan kedua sangat tipis (Delta P < 0.15), sistem tidak memaksakan keputusan otomatis, "
        "melainkan mengaktifkan penanda status 'REVIEW'. Kondisi ini memberi peringatan kepada peninjau untuk melakukan inspeksi manual "
        "terhadap citra tersebut dengan panduan visual atensi Grad-CAM."
    )

    # 3.9.7 Penerapan Eksekusi Lokal
    add_heading_2(doc, "3.9.7 Penerapan Eksekusi Lokal (Localhost Deployment)")
    add_paragraph_styled(doc,
        "Seluruh pengoperasian aplikasi moderasi konten visual ini dirancang berbasis eksekusi lokal (localhost deployment). "
        "Saat antarmuka dijalankan, aplikasi diakses melalui alamat IP loopback lokal pada peramban web: http://localhost:8501 "
        "atau http://127.0.0.1:8501. Penerapan konsep implementasi lokal ini didasari oleh tiga pertimbangan teknis utama:\n"
        "1. Jaminan Privasi dan Keamanan Data Citra (Data Privacy & Security): Analisis dan inferensi berlangsung sepenuhnya di dalam memori komputer lokal pengguna. Tidak ada berkas gambar yang ditransmisikan ke server eksternal atau cloud, sehingga kerahasiaan data pengguna terlindungi secara mutlak.\n"
        "2. Independensi terhadap Jaringan Internet (Offline Operation): Sistem dapat beroperasi tanpa memerlukan koneksi internet aktif karena seluruh dependensi pustaka Python, arsitektur model, dan bobot terlatih (models/final_model.keras) tersimpan secara lokal di media penyimpanan.\n"
        "3. Efisiensi dan Penghematan Sumber Daya: Eksekusi lokal meniadakan latensi transfer data jaringan (network delay) serta mengeliminasi biaya sewa infrastruktur cloud server, dengan kecepatan inferensi mencapai skala puluhan milidetik per gambar."
    )

    # 3.9.8 Narasi Penjelasan Gambar Antarmuka
    add_heading_2(doc, "3.9.8 Narasi Penjelasan Gambar Rancangan Antarmuka")
    add_paragraph_styled(doc,
        "Berikut adalah dokumentasi visual rancangan antarmuka sistem yang mencakup tampilan beranda, pengujian klasifikasi pada ketiga "
        "kategori luaran (Safe, Violence, NSFW), visualisasi interpretabilitas Grad-CAM, serta tampilan alternatif desktop native:"
    )

    # Gambar 3.4
    add_figure_with_caption(doc, "streamlit_home.png", "Gambar 3. 4 Rancangan Antarmuka Halaman Utama Streamlit", width_in_inches=5.8)
    add_paragraph_styled(doc,
        "Narasi Gambar 3.4: Gambar memperlihatkan struktur tata letak halaman utama aplikasi saat pertama kali diakses melalui peramban "
        "web pada alamat http://localhost:8501. Pada sisi kiri halaman terdapat sidebar yang menampilkan status kesiapan model MobileNetV2 "
        "dan rincian tiga cabang ekstraksi fitur. Bagian tengah halaman memuat area pengunggahan berkas gambar interaktif (file uploader) "
        "beserta instruksi format ekstensi berkas yang didukung (.jpg, .jpeg, .png, .bmp, .webp)."
    )

    # Gambar 3.5, 3.6, 3.7
    add_figure_with_caption(doc, "streamlit_result_nsfw.png", "Gambar 3. 5 Tampilan Hasil NSFW Klasifikasi dan Distribusi Probabilitas", width_in_inches=5.8)
    add_figure_with_caption(doc, "streamlit_result_safe.png", "Gambar 3. 6 Tampilan Hasil Safe Klasifikasi dan Distribusi Probabilitas", width_in_inches=5.8)
    add_figure_with_caption(doc, "streamlit_result_violence.png", "Gambar 3. 7 Tampilan Hasil Violence Klasifikasi dan Distribusi Probabilitas", width_in_inches=5.8)
    add_paragraph_styled(doc,
        "Narasi Gambar 3.5 sampai Gambar 3.7: Gambar mendokumentasikan hasil pengujian inferensi klasifikasi untuk masing-masing kelas target. "
        "Pada Gambar 3.5, citra terdeteksi berkategori NSFW dengan penanda badge merah dan probabilitas dominan. Pada Gambar 3.6, citra aktivitas "
        "wajar terklasifikasi sebagai Safe dengan penanda hijau. Pada Gambar 3.7, citra perkelahian terdeteksi sebagai Violence dengan badge oranye. "
        "Masing-masing tampilan dilengkapi durasi inferensi dalam milidetik, grafik batang probabilitas komparatif, dan status pipeline komputasi."
    )

    # Gambar 3.8, 3.9, 3.10
    add_figure_with_caption(doc, "gradcam_nsfw.png", "Gambar 3. 8 Tampilan Visualisasi Grad-CAM NSFW (Original, Heatmap, dan Overlay)", width_in_inches=5.8)
    add_figure_with_caption(doc, "gradcam_safe.png", "Gambar 3. 9 Tampilan Visualisasi Grad-CAM Safe (Original, Heatmap, dan Overlay)", width_in_inches=5.8)
    add_figure_with_caption(doc, "gradcam_violence.png", "Gambar 3. 10 Tampilan Visualisasi Grad-CAM Violence (Original, Heatmap, dan Overlay)", width_in_inches=5.8)
    add_paragraph_styled(doc,
        "Narasi Gambar 3.8 sampai Gambar 3.10: Gambar menyajikan instrumen Explainable AI berbasis Grad-CAM. Tampilan dibagi menjadi tiga tab: "
        "Tab Original (gambar asli masukan), Tab Heatmap (peta aktivasi gradien murni), dan Tab Overlay (penumpukan peta panas di atas gambar asli). "
        "Bercak warna merah-kuning memperlihatkan wilayah piksel kunci yang menjadi atensi jaringan konvolusi layer Conv_1 MobileNetV2, seperti "
        "bagian anatomi tubuh pada kelas NSFW atau kontak fisik dan senjata pada kelas Violence, membuktikan bahwa prediksi model tidak didasarkan "
        "pada korelasi semu (spurious correlation) latar belakang gambar."
    )

    # Gambar 3.11
    add_figure_with_caption(doc, "desktop_app_home.png", "Gambar 3. 11 Tampilan Antarmuka Aplikasi Desktop Lokal", width_in_inches=5.8)
    add_paragraph_styled(doc,
        "Narasi Gambar 3.11: Gambar menampilkan wujud antarmuka aplikasi desktop native yang diluncurkan melalui eksekusi berkas run_desktop_app.bat "
        "(atau desktop_app.py berbasis CustomTkinter). Antarmuka ini berjalan secara mandiri di dalam jendela aplikasi desktop tanpa memerlukan peramban "
        "web eksternal, dengan tetap memanfaatkan modul inferensi terpadu models/final_model.keras."
    )

    # =========================================================================
    # 3.10 PERANCANGAN ALUR SISTEM, PEMODELAN PERANGKAT LUNAK, DAN ARSITEKTUR
    # =========================================================================
    add_heading_1(doc, "3.10 Perancangan Alur Sistem, Pemodelan Perangkat Lunak, dan Arsitektur")
    add_paragraph_styled(doc,
        "Perancangan alur sistem, pemodelan perangkat lunak, dan arsitektur merupakan tahapan formal dalam rekayasa perangkat lunak "
        "untuk memetakan transformasi data, interaksi fungsionalitas antar-komponen, alur kontrol logika, serta proses bisnis moderasi "
        "secara terstruktur. Pemodelan ini menggunakan instrumen standar industri dan akademik, meliputi Data Flow Diagram (DFD), "
        "Unified Modeling Language (UML), Flowchart (Diagram Alir), System Architecture Diagram, serta Business Process Model and Notation (BPMN 2.0). "
        "Seluruh perancangan diselaraskan dengan modul implementasi pada sistem deteksi konten berbasis Multi-Feature Fusion."
    )

    # 3.10.1 DFD
    add_heading_2(doc, "3.10.1 Perancangan Data Flow Diagram (DFD)")
    add_paragraph_styled(doc,
        "Data Flow Diagram (DFD) menggambarkan aliran data logis melalui sistem, transformasi data dari entitas eksternal, proses komputasi "
        "internal, hingga penyimpanan data (data store). DFD dimodelkan bertingkat mulai dari Diagram Konteks (Level 0), Dekomposisi Sistem (Level 1), "
        "hingga Rincian Ekstraksi dan Inferensi (Level 2)."
    )

    # DFD Level 0
    add_heading_3(doc, "1. DFD Level 0 (Diagram Konteks)")
    add_paragraph_styled(doc,
        "Diagram konteks memposisikan sistem moderasi konten sebagai satu proses tunggal (black-box) bernomor 0.0 yang berinteraksi "
        "dengan tiga entitas eksternal utama:\n"
        "a. Pengguna / Platform Uploader: Mengirimkan berkas citra digital postingan dan menerima hasil analisis berupa label kelas (Safe, Violence, NSFW), skor probabilitas, serta status verifikasi.\n"
        "b. Moderator Konten / Reviewer: Menerima kiriman sampel citra berstatus 'REVIEW' (sampel dengan tingkat keyakinan rendah atau margin selisih probabilitas tipis) beserta visualisasi atensi Grad-CAM untuk diverifikasi secara manual.\n"
        "c. Administrator / Pengembang Model: Memasok dataset latih, mengatur konfigurasi hiperparameter dan ambang batas (threshold), serta menerima laporan metrik evaluasi model (Confusion Matrix, kurva ROC, dan skor F1)."
    )
    add_figure_with_caption(doc, "dfd_level_0_diagram_konteks.png", "Gambar 3. 12 Data Flow Diagram (DFD) Level 0 — Diagram Konteks Sistem Moderasi", width_in_inches=5.8)
    add_paragraph_styled(doc,
        "Narasi Gambar 3.12: Gambar mengilustrasikan batas sistem dan aliran pertukaran data dua arah antara entitas eksternal dengan sistem inti. "
        "Sistem tidak hanya melayani permintaan pengunggahan reguler dari pengguna, melainkan juga mengintegrasikan jalur pengawasan moderator "
        "manusia (human-in-the-loop) dan jalur pemeliharaan model oleh administrator."
    )

    # DFD Level 1
    add_heading_3(doc, "2. DFD Level 1 (Dekomposisi Proses Sistem)")
    add_paragraph_styled(doc,
        "DFD Level 1 menguraikan sistem menjadi 5 proses fungsional inti yang terhubung dengan 5 repositori penyimpanan data (data store). "
        "Pemetaan fungsi setiap proses disajikan pada Tabel 3.6."
    )

    # TABEL 3.6
    p_tab6 = doc.add_paragraph()
    p_tab6.paragraph_format.space_before = Pt(8)
    p_tab6.paragraph_format.space_after = Pt(4)
    run_t6 = p_tab6.add_run("Tabel 3. 6 Dekomposisi Proses pada DFD Level 1")
    run_t6.bold = True
    run_t6.font.name = "Times New Roman"
    run_t6.font.size = Pt(11)

    table6 = doc.add_table(rows=1, cols=4)
    table6.alignment = WD_TABLE_ALIGNMENT.CENTER
    table6.autofit = False

    hdr_cells6 = table6.rows[0].cells
    hdr_titles6 = ["Nomor Proses", "Nama Proses", "Entitas / Data Store Terkait", "Fungsi dan Transformasi Data"]
    widths6 = [Inches(1.0), Inches(1.8), Inches(1.8), Inches(2.1)]

    for i, title in enumerate(hdr_titles6):
        hdr_cells6[i].width = widths6[i]
        set_cell_background(hdr_cells6[i], "1F4E79")
        set_cell_margins(hdr_cells6[i], top=100, bottom=100, left=100, right=100)
        p = hdr_cells6[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(title)
        run.bold = True
        run.font.name = "Times New Roman"
        run.font.size = Pt(9.5)
        run.font.color.rgb = RGBColor(255, 255, 255)

    data_dfd1 = [
        ("1.0", "Penerimaan & Validasi Citra", "Pengguna, D1: File Buffer",
         "Menerima berkas biner, memvalidasi integritas dan format, serta mengonversi piksel ke tensor matriks RGB (224, 224, 3)."),
        ("2.0", "Ekstraksi Multi-Fitur", "D1: File Buffer, D2: Cache (.npz)",
         "Menjalankan MediaPipe Pose untuk mendeteksi bounding box manusia (crop padding 15%), 12 titik landmark pose tubuh, dan geometri spasial."),
        ("3.0", "Inferensi Fusion Network", "D3: Bobot Model (.keras)",
         "Melakukan propagasi maju pada backbone MobileNetV2 dan dense head untuk menghasilkan distribusi probabilitas tiga kelas."),
        ("4.0", "Analisis Keputusan & Grad-CAM", "Moderator, Pengguna, D4: Log Prediksi",
         "Mengevaluasi ambang batas keyakinan (threshold), menetapkan status keputusan, serta menghitung peta panas Grad-CAM layer Conv_1."),
        ("5.0", "Pelatihan & Evaluasi Model", "Admin, D5: Dataset Large, D3: Bobot Model",
         "Mengeksekusi pelatihan dua fase (Two-Phase Training), audit kualitas dataset, dan mengekspor laporan evaluasi metrik.")
    ]

    for row_idx, data in enumerate(data_dfd1):
        row_cells = table6.add_row().cells
        bg_col = "F2F5F8" if row_idx % 2 == 1 else "FFFFFF"
        for col_idx, text in enumerate(data):
            row_cells[col_idx].width = widths6[col_idx]
            set_cell_background(row_cells[col_idx], bg_col)
            set_cell_margins(row_cells[col_idx], top=80, bottom=80, left=100, right=100)
            p = row_cells[col_idx].paragraphs[0]
            p.paragraph_format.line_spacing = 1.15
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if col_idx == 0 else WD_ALIGN_PARAGRAPH.LEFT
            run = p.add_run(text)
            run.font.name = "Times New Roman"
            run.font.size = Pt(9)

    set_table_borders(table6, color="B0C4DE")
    doc.add_paragraph().paragraph_format.space_after = Pt(6)

    add_figure_with_caption(doc, "dfd_level_1_dekomposisi_sistem.png", "Gambar 3. 13 Data Flow Diagram (DFD) Level 1 — Dekomposisi Proses Utama Sistem", width_in_inches=5.8)
    add_paragraph_styled(doc,
        "Narasi Gambar 3.13: Gambar memperlihatkan relasi terstruktur antar-proses dengan lima basis penyimpanan data: D1 (Buffer Citra), "
        "D2 (Cache Fitur .npz), D3 (Bobot Model .keras), D4 (Log Audit Prediksi), dan D5 (Dataset Terstruktur dataset_large). Alur ini menjamin "
        "pemrosesan inferensi dan pemeliharaan model berjalan selaras tanpa tumpang tindih data."
    )

    # DFD Level 2
    add_heading_3(doc, "3. DFD Level 2 (Dekomposisi Proses Ekstraksi dan Inferensi)")
    add_paragraph_styled(doc,
        "DFD Level 2 merinci alur transformasi internal pada Proses 2.0 (Ekstraksi) dan Proses 3.0 (Inferensi). Citra masukan dialirkan ke dalam "
        "empat cabang pemrosesan paralel:\n"
        "a. Sub-proses 2.1 & 3.1 (Global Context): Citra dinormalisasi ke [-1, 1] dan diekstraksi fitur globalnya melalui MobileNetV2 Global Average Pooling (GAP) menghasilkan vektor 1.280 dimensi.\n"
        "b. Sub-proses 2.3 & 3.2 (Human Appearance): Area subjek manusia dipotong dengan padding 15% dan diekstraksi representasinya melalui GAP MobileNetV2 menghasilkan vektor 1.280 dimensi.\n"
        "c. Sub-proses 2.4 & 3.3 (Pose Landmarks): Koordinat (x, y, z) dari 12 sendi tubuh utama dinormalisasi menghasilkan vektor 36 dimensi, diproyeksikan melalui lapisan Dense 64 unit.\n"
        "d. Sub-proses 2.5 & 3.4 (Spatial Geometry): Pengukuran jarak relatif, rasio overlap IoU, dan orientasi posisi horizontal antar-orang menghasilkan vektor 18 dimensi.\n"
        "e. Sub-proses 3.5 & 3.6 (Fusion & Classification): Seluruh vektor dipadukan melalui Gated Feature Fusion (2.626 dimensi) dengan Modality Dropout (rate=0.15) menuju Classification Head (Dense 512 + Dense 256 + Dense 3 Softmax) menghasilkan probabilitas kelas akhir."
    )
    add_figure_with_caption(doc, "dfd_level_2_ekstraksi_inferensi.png", "Gambar 3. 14 Data Flow Diagram (DFD) Level 2 — Dekomposisi Ekstraksi Multi-Fitur dan Klasifikasi", width_in_inches=5.8)
    add_paragraph_styled(doc,
        "Narasi Gambar 3.14: Gambar mendemonstrasikan secara rinci arsitektur multi-cabang dari tingkat aliran data tensor. Terlihat bagaimana "
        "informasi konteks global dipadukan secara harmonis dengan petunjuk semantik manusia dan orientasi geometris sebelum memasuki tahap klasifikasi."
    )

    # 3.10.2 UML
    add_heading_2(doc, "3.10.2 Perancangan Unified Modeling Language (UML)")
    add_paragraph_styled(doc,
        "Unified Modeling Language (UML) dirancang untuk memodelkan fungsionalitas sistem, dinamika alur aktivitas, interaksi kronologis objek, "
        "serta struktur kelas perangkat lunak."
    )

    # Use Case
    add_heading_3(doc, "1. Use Case Diagram")
    add_paragraph_styled(doc,
        "Use Case Diagram mendefinisikan batas sistem dan relasi hak akses fungsional dari tiga aktor pengguna (Pengguna, Moderator, Administrator). "
        "Rincian skenario 10 use case sistem dipaparkan pada Tabel 3.7."
    )

    # TABEL 3.7
    p_tab7 = doc.add_paragraph()
    p_tab7.paragraph_format.space_before = Pt(8)
    p_tab7.paragraph_format.space_after = Pt(4)
    run_t7 = p_tab7.add_run("Tabel 3. 7 Deskripsi Skenario Use Case Sistem Moderasi")
    run_t7.bold = True
    run_t7.font.name = "Times New Roman"
    run_t7.font.size = Pt(11)

    table7 = doc.add_table(rows=1, cols=5)
    table7.alignment = WD_TABLE_ALIGNMENT.CENTER
    table7.autofit = False

    hdr_cells7 = table7.rows[0].cells
    hdr_titles7 = ["ID Use Case", "Nama Use Case", "Aktor Terlibat", "Prekondisi", "Deskripsi Fungsional"]
    widths7 = [Inches(0.9), Inches(1.5), Inches(1.3), Inches(1.2), Inches(1.8)]

    for i, title in enumerate(hdr_titles7):
        hdr_cells7[i].width = widths7[i]
        set_cell_background(hdr_cells7[i], "1F4E79")
        set_cell_margins(hdr_cells7[i], top=100, bottom=100, left=100, right=100)
        p = hdr_cells7[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(title)
        run.bold = True
        run.font.name = "Times New Roman"
        run.font.size = Pt(9.5)
        run.font.color.rgb = RGBColor(255, 255, 255)

    data_uc = [
        ("UC-01", "Unggah Gambar Tunggal", "Pengguna, Moderator", "Aplikasi aktif",
         "Pengguna memilih berkas citra melalui GUI/Web; sistem memvalidasi dan menampilkan pratinjau."),
        ("UC-02", "Unggah Batch / Folder", "Pengguna, Admin", "Direktori lokal siap",
         "Memproses seluruh gambar dalam folder secara otomatis dan merekap hasil ke CSV/JSON."),
        ("UC-03", "Lihat Hasil Prediksi", "Pengguna, Moderator", "Inferensi selesai",
         "Menampilkan label keputusan akhir beserta nilai persentase distribusi probabilitas ketiga kelas."),
        ("UC-04", "Lihat Visualisasi Grad-CAM", "Pengguna, Moderator", "Klasifikasi sukses",
         "Menghasilkan peta panas atensi spasial pada layer Conv_1 untuk transparansi analisis AI."),
        ("UC-05", "Verifikasi Status REVIEW", "Moderator Konten", "Status REVIEW aktif",
         "Moderator meninjau gambar berkepastian rendah atau margin tipis sebelum keputusan final ditetapkan."),
        ("UC-06", "Mengatur Ambang Batas", "Moderator, Admin", "Panel konfigurasi aktif",
         "Menyesuaikan nilai ambang batas keyakinan untuk optimasi keseimbangan Precision vs Recall."),
        ("UC-07", "Ekstraksi Cache .npz", "Administrator", "Dataset tersedia",
         "Mengekstrak fitur MediaPipe offline ke disk guna mempercepat komputasi training hingga 10-20x."),
        ("UC-08", "Two-Phase Training", "Administrator", "Lingkungan GPU siap",
         "Melatih model melalui Fase 1 (Frozen Backbone) dan Fase 2 (Fine-tuning konvolusi atas)."),
        ("UC-09", "Evaluasi Model & Metrik", "Administrator", "Model final tersedia",
         "Menghasilkan laporan metrik lengkap (Akurasi, Presisi, Recall, F1, Confusion Matrix, ROC-AUC)."),
        ("UC-10", "Akses REST API", "Klien Eksternal / API", "Server Flask aktif",
         "Menyediakan endpoint HTTP (POST /predict, GET /health) untuk integrasi dengan sistem pihak ketiga.")
    ]

    for row_idx, data in enumerate(data_uc):
        row_cells = table7.add_row().cells
        bg_col = "F2F5F8" if row_idx % 2 == 1 else "FFFFFF"
        for col_idx, text in enumerate(data):
            row_cells[col_idx].width = widths7[col_idx]
            set_cell_background(row_cells[col_idx], bg_col)
            set_cell_margins(row_cells[col_idx], top=80, bottom=80, left=100, right=100)
            p = row_cells[col_idx].paragraphs[0]
            p.paragraph_format.line_spacing = 1.15
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if col_idx == 0 else WD_ALIGN_PARAGRAPH.LEFT
            run = p.add_run(text)
            run.font.name = "Times New Roman"
            run.font.size = Pt(9)

    set_table_borders(table7, color="B0C4DE")
    doc.add_paragraph().paragraph_format.space_after = Pt(6)

    add_figure_with_caption(doc, "uml_use_case_diagram.png", "Gambar 3. 15 Unified Modeling Language (UML) Use Case Diagram", width_in_inches=5.8)
    add_paragraph_styled(doc,
        "Narasi Gambar 3.15: Diagram use case memperlihatkan pemisahan hak akses fungsional yang tegas antar-aktor. "
        "Pengguna reguler difasilitasi untuk pengujian inferensi dan visualisasi Explainable AI, moderator bertugas meninjau status ambigu, "
        "dan administrator mengendalikan siklus pelatihan serta evaluasi model secara menyeluruh."
    )

    # Activity Diagram
    add_heading_3(doc, "2. Activity Diagram (Aktivitas Inferensi Citra)")
    add_paragraph_styled(doc,
        "Activity Diagram memodelkan alur eksekusi komputasi sistem saat pengguna mengunggah gambar hingga penyajian hasil. "
        "Sistem secara dinamis mengevaluasi kondisi visual citra dan mengarahkan ke salah satu dari tiga pipeline komputasi:\n"
        "a. Pipeline 'global+human+pose': Diaktifkan bila manusia dan 12 titik landmark tubuh terdeteksi secara valid.\n"
        "b. Pipeline 'global+human': Diaktifkan bila manusia terdeteksi namun pose tubuh tidak teridentifikasi lengkap (vektor pose dan spasial diisi nilai nol).\n"
        "c. Pipeline 'global_fallback': Diaktifkan bila tidak ditemukan manusia (lanskap atau benda mati), di mana seluruh cabang manusia diisi vektor nol."
    )
    add_figure_with_caption(doc, "uml_activity_diagram.png", "Gambar 3. 16 Unified Modeling Language (UML) Activity Diagram — Alur Inferensi Citra", width_in_inches=3.6)
    add_paragraph_styled(doc,
        "Narasi Gambar 3.16: Diagram memperlihatkan ketahanan logika sistem melalui mekanisme pipeline fallback dan pemeriksaan ambang keyakinan. "
        "Bila confidence atau margin probabilitas tidak mencukupi, sistem secara otomatis menerbitkan status 'REVIEW' untuk inspeksi manual lanjutan."
    )

    # Sequence Diagram
    add_heading_3(doc, "3. Sequence Diagram (Interaksi Antar-Objek saat Inferensi)")
    add_paragraph_styled(doc,
        "Sequence Diagram mendokumentasikan kronologi pengiriman pesan sinkron antar-komponen kode sumber perangkat lunak "
        "selama eksekusi fungsi predict_image(). Objek yang terlibat mencakup UI, ImagePredictor (predict.py), HumanAnalyzer (human_analyzer.py), "
        "MultiFeatureModel (model.py), DecisionEngine (decision_utils.py), dan GradCAMExplainer (utils.py)."
    )
    add_figure_with_caption(doc, "uml_sequence_diagram.png", "Gambar 3. 17 Unified Modeling Language (UML) Sequence Diagram — Interaksi Komponen Inferensi", width_in_inches=5.8)
    add_paragraph_styled(doc,
        "Narasi Gambar 3.17: Diagram memperlihatkan alur komunikasi teratur mulai dari pembacaan citra oleh ImagePredictor, pemanggilan detektor "
        "MediaPipe, propagasi tensor ke MultiFeatureModel, perhitungan margin keputusan oleh DecisionEngine, hingga kalkulasi gradien konvolusi "
        "oleh GradCAMExplainer untuk menghasilkan payload respons visual yang lengkap."
    )

    # Class Diagram
    add_heading_3(doc, "4. Class Diagram (Struktur Objek Sistem)")
    add_paragraph_styled(doc,
        "Class Diagram memetakan struktur rancangan berorientasi objek sistem, meliputi pendefinisian atribut privat, metode publik, "
        "tipe data kembalian, serta relasi ketergantungan antar-kelas implementasi."
    )
    add_figure_with_caption(doc, "uml_class_diagram.png", "Gambar 3. 18 Unified Modeling Language (UML) Class Diagram — Struktur Kelas Kode Sistem", width_in_inches=5.8)
    add_paragraph_styled(doc,
        "Narasi Gambar 3.18: Diagram memperlihatkan struktur modular kode program di mana ImagePredictor bertindak sebagai kontroler sentral "
        "yang menghubungkan HumanAnalyzer, arsitektur MultiFeatureModel, mesin keputusan DecisionEngine, dan visualisator GradCAMExplainer. "
        "Struktur ini menjamin pemisahan tanggung jawab kode (separation of concerns) yang solid."
    )

    # 3.10.3 Flowchart
    add_heading_2(doc, "3.10.3 Perancangan Flowchart (Diagram Alir)")
    add_paragraph_styled(doc,
        "Flowchart merinci instruksi algoritma prosedural dan percabangan keputusan komputasi pada dua fase operasional utama: "
        "pelatihan model dan inferensi prediksi."
    )

    # Flowchart Pelatihan
    add_heading_3(doc, "1. Flowchart Alur Pelatihan Model (Two-Phase Training Pipeline)")
    add_paragraph_styled(doc,
        "Alur pelatihan model mengadopsi strategi dua fase (Two-Phase Training) guna mempertahankan representasi fitur umum ImageNet "
        "sekaligus mengadaptasikan konvolusi tingkat tinggi pada karakteristik visual spesifik tiga kelas target. Alur mencakup audit integritas "
        "dataset, ekstraksi cache MediaPipe (.npz), pelatihan Fase 1 (Frozen Backbone, lr=1e-4), pelatihan Fase 2 (Fine-tuning 30 layer konvolusi, lr=1e-5), "
        "serta komparasi otomatis untuk menyimpan checkpoint terbaik ke models/final_model.keras."
    )
    add_figure_with_caption(doc, "flowchart_pelatihan_model.png", "Gambar 3. 19 Flowchart Alur Pelatihan Dua Fase (Two-Phase Training Pipeline)", width_in_inches=3.4)
    add_paragraph_styled(doc,
        "Narasi Gambar 3.19: Diagram alir memperlihatkan prosedur pengamanan pelatihan model. Pemanfaatan cache offline menghilangkan beban komputasi "
        "ekstraksi CPU berulang, sedangkan pembagian dua fase menjamin konvergensi loss yang stabil tanpa merusak bobot transfer learning pra-latih."
    )

    # Flowchart Inferensi
    add_heading_3(doc, "2. Flowchart Alur Prediksi dan Keputusan Inferensi (Pipeline Fallback)")
    add_paragraph_styled(doc,
        "Flowchart inferensi memodelkan langkah komputasi penentuan kelas citra di waktu nyata. Alur mencakup validasi berkas, ekstraksi MediaPipe, "
        "imputasi vektor nol secara adaptif bila manusia tidak ditemukan, inferensi forward pass model Keras, perhitungan margin probabilitas "
        "(Delta P = Top 1 - Top 2), evaluasi status keputusan (AUTO-DECISION vs REVIEW), serta pembangkitan peta panas Grad-CAM."
    )
    add_figure_with_caption(doc, "flowchart_inferensi_prediksi.png", "Gambar 3. 20 Flowchart Alur Prediksi Inferensi Citra dan Decision Review", width_in_inches=3.4)
    add_paragraph_styled(doc,
        "Narasi Gambar 3.20: Diagram alir mendemonstrasikan transparansi dan keandalan sistem dalam menangani variasi konten internet. Mekanisme "
        "evaluasi margin memastikan citra dengan ketidakpastian tinggi tidak langsung diloloskan secara keliru, melainkan dialihkan untuk peninjauan manual."
    )

    # 3.10.4 Arsitektur Sistem
    add_heading_2(doc, "3.10.4 Perancangan Arsitektur Sistem (System Architecture Diagram)")
    add_paragraph_styled(doc,
        "Arsitektur perangkat lunak dibangun dengan pola modular berlapis (5-tier layered architecture) untuk memastikan independensi "
        "antar-komponen, skalabilitas integrasi, serta kemudahan pemeliharaan sistem. Rincian lima lapisan arsitektur dirangkum pada Tabel 3.8."
    )

    # TABEL 3.8
    p_tab8 = doc.add_paragraph()
    p_tab8.paragraph_format.space_before = Pt(8)
    p_tab8.paragraph_format.space_after = Pt(4)
    run_t8 = p_tab8.add_run("Tabel 3. 8 Rincian Lapisan Arsitektur Sistem Moderasi Citra")
    run_t8.bold = True
    run_t8.font.name = "Times New Roman"
    run_t8.font.size = Pt(11)

    table8 = doc.add_table(rows=1, cols=3)
    table8.alignment = WD_TABLE_ALIGNMENT.CENTER
    table8.autofit = False

    hdr_cells8 = table8.rows[0].cells
    hdr_titles8 = ["Lapisan Arsitektur", "Komponen Utama Perangkat Lunak", "Peran dan Tanggung Jawab Komputasi"]
    widths8 = [Inches(1.8), Inches(2.2), Inches(2.7)]

    for i, title in enumerate(hdr_titles8):
        hdr_cells8[i].width = widths8[i]
        set_cell_background(hdr_cells8[i], "1F4E79")
        set_cell_margins(hdr_cells8[i], top=100, bottom=100, left=100, right=100)
        p = hdr_cells8[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(title)
        run.bold = True
        run.font.name = "Times New Roman"
        run.font.size = Pt(9.5)
        run.font.color.rgb = RGBColor(255, 255, 255)

    data_arch = [
        ("1. Presentation Layer", "Streamlit Web App, CustomTkinter Desktop, REST API Client",
         "Menyajikan antarmuka visual pengguna, menerima masukan gambar, serta merender badge status, grafik probabilitas, dan tab Grad-CAM."),
        ("2. Service & API Layer", "Flask REST API (api/app.py), Application Controller (app_container.py)",
         "Mengelola siklus hidup permintaan HTTP, validasi muatan (payload), serta mengorkestrasi pemanggilan modul inferensi tunggal."),
        ("3. Core Deep Learning Layer", "MobileNetV2 Backbone, MediaPipe Pose, Gated Fusion, Classification Head",
         "Melakukan normalisasi tensor [-1, 1], ekstraksi fitur multi-cabang (2.626 dimensi), Modality Dropout, dan perhitungan probabilitas kelas."),
        ("4. Decision & Explainability", "Grad-CAM Explainer (utils.py), Threshold Evaluator (decision_utils.py)",
         "Menghitung gradien aktivasi spasial layer konvolusi Conv_1, mengukur entropi ketidakpastian, dan menetapkan status 'REVIEW'."),
        ("5. Data & Persistence Layer", "Storage Bobot (.keras), Cache Fitur (.npz), Log Audit Prediksi, Dataset dataset_large",
         "Menyimpan parameter bobot model terlatih, data latih/uji terstruktur, berkas cache fitur prapemrosesan, dan catatan riwayat inferensi.")
    ]

    for row_idx, data in enumerate(data_arch):
        row_cells = table8.add_row().cells
        bg_col = "F2F5F8" if row_idx % 2 == 1 else "FFFFFF"
        for col_idx, text in enumerate(data):
            row_cells[col_idx].width = widths8[col_idx]
            set_cell_background(row_cells[col_idx], bg_col)
            set_cell_margins(row_cells[col_idx], top=80, bottom=80, left=100, right=100)
            p = row_cells[col_idx].paragraphs[0]
            p.paragraph_format.line_spacing = 1.15
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            run = p.add_run(text)
            run.font.name = "Times New Roman"
            run.font.size = Pt(9)

    set_table_borders(table8, color="B0C4DE")
    doc.add_paragraph().paragraph_format.space_after = Pt(6)

    add_figure_with_caption(doc, "arsitektur_sistem_multi_fitur.png", "Gambar 3. 21 System Architecture Diagram — Arsitektur Sistem Modular 5 Lapisan", width_in_inches=5.8)
    add_paragraph_styled(doc,
        "Narasi Gambar 3.21: Diagram mendokumentasikan interkoneksi antarlapisan arsitektur sistem. Pemisahan antarmuka (Presentasi) dari "
        "layanan komputasi (Core AI) dan persistensi memastikan aplikasi dapat dijalankan secara fleksibel baik sebagai dashboard web analitik, "
        "aplikasi desktop mandiri, maupun service REST API tanpa redundansi alokasi memori bobot model."
    )

    # 3.10.5 BPMN
    add_heading_2(doc, "3.10.5 Perancangan Business Process Model and Notation (BPMN)")
    add_paragraph_styled(doc,
        "Business Process Model and Notation (BPMN 2.0) digunakan untuk memodelkan proses bisnis moderasi konten postingan internet "
        "secara end-to-end dengan paradigma Human-in-the-Loop (HITL). Proses melibatkan tiga kolam kerja (pools/swimlanes):\n"
        "1. Pool Pengguna (Content Creator): Mengunggah citra postingan ke platform, menunggu proses penapisan, dan menerima konfirmasi publikasi atau penolakan konten.\n"
        "2. Pool Sistem AI Otomatis: Menyaring citra secara otomatis. Citra dengan kepastian tinggi otomatis disetujui (Safe) atau otomatis diblokir (Violence/NSFW). Citra ambigu ditandai berstatus 'REVIEW' dan dilengkapi visualisasi atensi Grad-CAM.\n"
        "3. Pool Tim Moderator Manusia: Memeriksa antrean tiket moderasi ambigu, menganalisis daerah fokus peta panas Grad-CAM, menetapkan keputusan final, serta merekam verifikasi label untuk dataset penyesuaian model berkelanjutan."
    )

    # TABEL 3.9
    p_tab9 = doc.add_paragraph()
    p_tab9.paragraph_format.space_before = Pt(8)
    p_tab9.paragraph_format.space_after = Pt(4)
    run_t9 = p_tab9.add_run("Tabel 3. 9 Matriks Tanggung Jawab Proses Moderasi BPMN 2.0")
    run_t9.bold = True
    run_t9.font.name = "Times New Roman"
    run_t9.font.size = Pt(11)

    table9 = doc.add_table(rows=1, cols=4)
    table9.alignment = WD_TABLE_ALIGNMENT.CENTER
    table9.autofit = False

    hdr_cells9 = table9.rows[0].cells
    hdr_titles9 = ["Entitas / Pool", "Aktivitas Utama", "Keluaran / Output", "Kriteria Keputusan"]
    widths9 = [Inches(1.5), Inches(2.0), Inches(1.6), Inches(1.6)]

    for i, title in enumerate(hdr_titles9):
        hdr_cells9[i].width = widths9[i]
        set_cell_background(hdr_cells9[i], "1F4E79")
        set_cell_margins(hdr_cells9[i], top=100, bottom=100, left=100, right=100)
        p = hdr_cells9[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(title)
        run.bold = True
        run.font.name = "Times New Roman"
        run.font.size = Pt(9.5)
        run.font.color.rgb = RGBColor(255, 255, 255)

    data_bpmn = [
        ("Pengguna / Content Creator", "Unggah citra postingan & menerima umpan balik moderasi.",
         "Berkas citra digital & status publikasi.", "Mengikuti aturan kebijakan platform."),
        ("Sistem AI Moderasi Otomatis", "Ekstraksi multi-fitur, klasifikasi Softmax, dan evaluasi ambang batas.",
         "Auto-Approve, Auto-Reject, atau Tiket REVIEW + Heatmap Grad-CAM.",
         "Confidence >= Ambang & Margin >= 0.15 untuk keputusan otomatis."),
        ("Moderator Konten Manusia", "Analisis visual citra ambigu dipandu peta panas Explainable AI.",
         "Keputusan manual (Setujui / Tolak) & log audit label verifikasi.",
         "Verifikasi kontekstual etika dan regulasi konten visual.")
    ]

    for row_idx, data in enumerate(data_bpmn):
        row_cells = table9.add_row().cells
        bg_col = "F2F5F8" if row_idx % 2 == 1 else "FFFFFF"
        for col_idx, text in enumerate(data):
            row_cells[col_idx].width = widths9[col_idx]
            set_cell_background(row_cells[col_idx], bg_col)
            set_cell_margins(row_cells[col_idx], top=80, bottom=80, left=100, right=100)
            p = row_cells[col_idx].paragraphs[0]
            p.paragraph_format.line_spacing = 1.15
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            run = p.add_run(text)
            run.font.name = "Times New Roman"
            run.font.size = Pt(9)

    set_table_borders(table9, color="B0C4DE")
    doc.add_paragraph().paragraph_format.space_after = Pt(6)

    add_figure_with_caption(doc, "bpmn_proses_moderasi_konten.png", "Gambar 3. 22 Business Process Model and Notation (BPMN 2.0) — Alur Moderasi Konten Human-in-the-Loop", width_in_inches=3.4)
    add_paragraph_styled(doc,
        "Narasi Gambar 3.22: Diagram BPMN 2.0 mengilustrasikan pembagian beban kerja optimal antara mesin AI dan moderator manusia. "
        "Sistem AI bertindak sebagai garda terdepan penapisan berskala besar secara instan, sedangkan manusia memegang kendali penentu "
        "pada sampel-sampel batas yang berpotensi menimbulkan bias atau keraguan etis."
    )

    # 3.10.6 Narasi Integrasi
    add_heading_2(doc, "3.10.6 Narasi Integrasi Rancangan dengan Implementasi Sistem")
    add_paragraph_styled(doc,
        "Seluruh perancangan diagram yang dibahas pada sub-bab ini memiliki keterikatan langsung satu-ke-satu (one-to-one mapping) "
        "dengan implementasi teknis pada repositori kode program:\n"
        "1. Keselarasan DFD dengan Modul Ekstraksi: DFD Level 1 dan 2 merefleksikan fungsi extract_features() di src/human_analyzer.py serta penyatuan empat cabang fitur pada fungsi build_model() di src/model.py.\n"
        "2. Keselarasan UML dengan Arsitektur OOP: Class Diagram dan Sequence Diagram mencerminkan struktur kelas ImagePredictor (src/predict.py), DecisionEngine (src/decision_utils.py), dan GradCAMExplainer (src/utils.py).\n"
        "3. Keselarasan Flowchart dengan Pipeline Nyata: Diagram alir pelatihan dua fase diwujudkan pada skrip src/train.py, sedangkan alur inferensi adaptif diwujudkan pada fungsi predict_image() di src/predict.py.\n"
        "4. Keselarasan Arsitektur dengan Antarmuka Modular: Diagram 5 lapisan merefleksikan kemandirian antarmuka Streamlit (streamlit_app.py), aplikasi desktop (desktop_app.py), dan REST API (api/app.py) yang mengakses mesin inferensi bobot tunggal (models/final_model.keras).\n"
        "5. Keselarasan BPMN dengan Moderasi Nyata: Alur moderasi Human-in-the-Loop pada BPMN 2.0 menjawab kebutuhan mitigasi risiko salah klasifikasi di dunia nyata dengan bantuan transparansi visual Explainable AI (XAI)."
    )

    doc.save(str(DOC_PATH))
    print(f"Berhasil membangun dan menyimpan dokumen: {DOC_PATH}")

if __name__ == "__main__":
    build_document()
