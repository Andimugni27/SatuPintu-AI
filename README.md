# SatuPintu AI — Sistem Helpdesk & Klasifikasi Tiket WhatsApp Mahasiswa

**SatuPintu AI** adalah sistem layanan informasi akademik, administrasi, dan pencatatan tiket bantuan otomatis berbasis **WhatsApp Business** untuk mahasiswa **Jurusan Teknik Informatika UIN Sunan Gunung Djati Bandung**.

Sistem ini memadukan model klasifikasi teks **Fine-Tuned IndoBERT** yang berjalan ringan di CPU, **Grounded Retrieval-Augmented Generation (RAG)** menggunakan **Google Gemini API** di atas basis pengetahuan resmi jurusan (`.md`), mekanisme **WhatsApp-Native Human Handover (`#selesai`)**, serta **Admin Dashboard *real-time***.

---

## Ringkasan Fitur Utama

- **Arsitektur NLP Filter 3 Lapis**: Menyaring pesan sampah/*gibberish* tanpa membebani model, menangani sapaan & topik di luar cakupan tanpa membuat tiket palsu, serta merutekan pertanyaan valid ke basis pengetahuan atau eskalasi admin manusia.
- **Grounded RAG Anti-Halusinasi (Termasuk Verifikasi Zona Ragu `45%–70%`)**: Membaca dokumen Markdown resmi di `knowledge_base/` secara langsung dari *disk* dan memverifikasi ketersediaan fakta eksplisit sebelum menjawab (`AUTO_RESOLVED`), atau mengalihkan ke manusia (`[ESKALASI_DATA_TIDAK_ADA]` → `ESKALASI_ADMIN`) jika jawaban tidak tercantum di dokumen.
- **WhatsApp-Native Human Handover (`Auto-Pause AI`)**: Menjeda bot secara otomatis pada chat yang mengalami eskalasi, menandai chat **Belum Dibaca (titik hijau)** di aplikasi WA Business, mengirim ringkasan tiket ke WA Admin, mendeteksi balasan manual admin (`RESOLVED_BY_ADMIN`), dan mengaktifkan AI kembali saat admin mengetik `#selesai` (atau otomatis setelah 15 menit tanpa aktivitas).
- **Live Web Admin Dashboard**: Antarmuka web di `http://localhost:8000` dengan statistik otomasi, simulator *Test Chat*, tabel log tiket *auto-refresh* (5 detik), *Toast Notification*, dan nada peringatan berbasis **Web Audio API**.

---

## Cakupan 8 Kategori Klasifikasi & Routing Layanan

| No | Label Kategori | Cakupan Topik | Basis Pengetahuan | Unit Tujuan | Estimasi SLA |
| :-: | :--- | :--- | :--- | :--- | :---: |
| 1 | `akademik_kurikulum` | Kalender Akademik, KRS/PKRS, Kurikulum OBE 147 SKS, MBKM, Pedoman GenAI | `akademik_kurikulum.md` | Bagian Akademik & Prodi Teknik Informatika | 1 x 24 Jam Kerja |
| 2 | `kp_tugas_akhir` | Juknis Kerja Praktik (KP), Sempro, TA Skripsi, TA Artikel Ilmiah, Peta Jalan Riset | `kp_tugas_akhir.md` | Koordinator KP, Tugas Akhir & Kelompok Keahlian | 2 x 24 Jam Kerja |
| 3 | `fasilitas_lab` | SOP 4 Lab Komputer IF, Praktikum (`SIRARU`), Peminjaman Lab Riset & PC (`ASET`) | `fasilitas_lab.md` | Koordinator & Laboran Laboratorium Informatika | Maks. 4 Jam Kerja |
| 4 | `informasi_jurusan` | Profil & Email Dosen, Kelompok Keahlian (AI & DC), Struktur Organisasi, SK S2 IF | `informasi_jurusan.md` | Sekretariat Jurusan Teknik Informatika | 1 x 24 Jam Kerja |
| 5 | `layanan_administrasi` | Portal `@muinnusa`, Form IbTiTah, Cek Similarity, Berkas Sidang & Ijazah | `layanan_administrasi.md` | Staf Administrasi Jurusan & Fakultas Sains dan Teknologi | 1 x 24 Jam Kerja |
| 6 | `dukungan_it_sakti` | Kendala teknis akun/login SAKTI, SSO, sinkronisasi UKT/KRS, Digilib, PTIPD | `dukungan_it_sakti.md` | Helpdesk TI Jurusan & PTIPD UIN SGD Bandung | Maks. 4 Jam Kerja |
| 7 | `sapaan` | Salam pembuka, pengecekan keaktifan bot, ucapan terima kasih *(tanpa tiket)* | — | Dijawab langsung di Lapis 2 | — |
| 8 | `di_luar_cakupan` | Topik non-akademik / di luar tupoksi Jurusan Informatika *(tanpa tiket)* | — | Dijawab langsung di Lapis 2 | — |

---

## Arsitektur Filter 3 Lapis (`app/nlp_engine.py`)

```mermaid
flowchart TD
    A["Pesan Masuk WhatsApp Mahasiswa"] --> B{"Lapis 1: Filter Anti-Ngawur<br/>(< 3 huruf, simbol/angka, gibberish)"}
    B -- "Tidak Valid" --> B1["Balas Sopan Minta Pertanyaan Jelas<br/>(Tanpa Tiket)"]
    B -- "Valid" --> C["Lapis 2: Klasifikasi Fine-Tuned IndoBERT (CPU)<br/>8 Kategori + Skor Confidence"]
    C --> D{"Kategori sapaan / di_luar_cakupan<br/>dengan Confidence >= 70%?"}
    D -- "Ya (sapaan)" --> D1["Perkenalkan SatuPintu AI & 6 Layanan<br/>(Tanpa Tiket)"]
    D -- "Ya (di_luar_cakupan)" --> D2["Penolakan Sopan di Luar Cakupan<br/>(Tanpa Tiket)"]
    D -- "Tidak (Kategori Layanan / Zona Ragu)" --> E{"Lapis 3: Cek Ambang Confidence"}
    E -- "Confidence < 45%" --> F["Catat Tiket ESKALASI_ADMIN<br/>& Alihkan ke Admin Manusia"]
    E -- "Confidence >= 45%<br/>(Termasuk Zona Ragu 45%-70%)" --> G["Baca File .md Langsung dari Disk<br/>& Verifikasi Fakta via Gemini RAG"]
    G --> H{"Apakah Data Faktual<br/>Tersedia di Dokumen?"}
    H -- "Tidak ([ESKALASI_DATA_TIDAK_ADA])" --> F
    H -- "Ya (Data Eksplisit Ditemukan)" --> I["Kirim Jawaban Terverifikasi ke WA<br/>& Catat Tiket AUTO_RESOLVED"]
```

1. **Lapis 1 — Anti-Ngawur (*Rule-Based*)**: Mendeteksi pesan terlalu pendek (`< 3` huruf), hanya berisi angka/simbol, ekspresi tawa/gumaman (`wkwkwk`, `p`), maupun ketikan acak (*keyboard smash* seperti `asdfghjkl`) dengan waktu respons `~0 ms` tanpa membuat tiket.
2. **Lapis 2 — Klasifikasi IndoBERT & Filter Non-Layanan**: Menjalankan inferensi model `indobenchmark/indobert-base-p1` hasil *fine-tuning* pada CPU. Pesan `sapaan` dan `di_luar_cakupan` berkeyakinan tinggi (`>= 70%`) langsung dijawab sopan tanpa dicatat sebagai tiket layanan.
3. **Lapis 3 — Routing Unit, Grounded RAG Gemini, & Eskalasi**:
   - **`confidence < 0.45`**: Pesan terlalu ambigu sehingga langsung dicatat sebagai `ESKALASI_ADMIN` di `data/tickets.csv` dan diteruskan ke admin manusia.
   - **`confidence >= 0.45` (termasuk Zona Ragu-Ragu `0.45 – 0.70` & Override Pertanyaan Berawalan Sapaan)**: Sistem membaca file `.md` kategori teratas langsung dari *disk* (*tanpa cache lama*) dan menjalankan evaluasi berjenjang di Gemini:
     1. **Guardrail Anti-Troll / Etika (`[TOLAK_TIDAK_RELEVAN]`)**: Pesan iseng, absurd, tidak sopan, atau melanggar etika akademik langsung ditolak secara sopan **tanpa membuat tiket** dan **tanpa eskalasi ke admin**.
     2. **Verifikasi Ketersediaan Data (`[ESKALASI_DATA_TIDAK_ADA]`)**: Jika pertanyaan serius namun datanya tidak tercantum eksplisit di dokumen, sistem otomatis mengalihkannya sebagai tiket `ESKALASI_ADMIN`.
     3. **Jawaban Terverifikasi (`AUTO_RESOLVED`)**: Jika fakta tersedia di dokumen, jawaban diformat khusus WhatsApp *native* (`*bold*` satu bintang) dan dicatat sebagai `AUTO_RESOLVED`.

---

## Evaluasi Model Klasifikasi

Model dilatih menggunakan dataset **1.440 pesan chat WhatsApp unik** bergaya bahasa mahasiswa Indonesia (`180` kalimat per kategori; campuran bahasa formal, santai, singkatan WA seperti `min`, `kak`, `yg`, `gak`, `blm`, `kpn`, serta *typo* ringan) yang dibagi secara terstratifikasi **85% Data Latih (`1.224` baris)** dan **15% Data Uji (`216` baris)**.

| Model Klasifikasi | Konfigurasi Utama | Accuracy (Test Set) | Macro F1-Score | Weighted F1-Score |
| :--- | :--- | :---: | :---: | :---: |
| **Baseline: TF-IDF + Linear SVM** | `ngram_range=(1, 2)`, `sublinear_tf=True`, `C=1.0` | 98,15% | 98,15% | 98,15% |
| **Model Utama: Fine-Tuned IndoBERT** | `indobenchmark/indobert-base-p1`, `epochs=5`, `lr=2e-5`, `batch_size=16`, `max_length=128` | **99,07%** | **99,07%** | **99,07%** |

> Notebook pelatihan dan evaluasi lengkap tersedia di `notebooks/train_indobert_satupintu.ipynb`.

---

## Alur WhatsApp-Native Human Handover (`#selesai`)

Ketika sebuah pesan menghasilkan status **`ESKALASI_ADMIN`**, jembatan WhatsApp (`wa_bridge/index.js`) menjalankan mekanisme *Human Handover* langsung di aplikasi **WhatsApp Business** tanpa memerlukan panel balas terpisah:

1. **Auto-Pause AI & Tanda Belum Dibaca**: `remoteJid` mahasiswa dimasukkan ke memori `pausedChats`, lalu `sock.chatModify({ markRead: false, ... })` dipanggil agar chat mahasiswa otomatis bertanda **Belum Dibaca (titik hijau)** di daftar chat WhatsApp Business Admin.
2. **Notifikasi Eskalasi Instan**:
   - **Di WhatsApp**: Bot mengirimkan ringkasan eskalasi (Nomor Tiket, Pengirim, Unit Tujuan, SLA, dan Isi Pertanyaan) ke `ADMIN_NOTIFY_JID` (jika diatur di `.env`) atau otomatis ke *chat diri sendiri* (`sock.user.id`).
   - **Di Web Dashboard**: *Auto-refresh* memunculkan *Toast Notification* di pojok kanan atas layar disertai bunyi nada notifikasi ringan (**Web Audio API**).
3. **Percakapan Bebas Gangguan Bot**: Selama `remoteJid` berada di `pausedChats`, pesan susulan mahasiswa tidak dikirim ke backend AI sehingga Admin dan mahasiswa dapat berdiskusi secara leluasa.
4. **Auto-Resolve saat Admin Membalas**: Sistem melacak seluruh ID pesan bot di `botSentIds`. Saat terdeteksi pesan keluar manual dari Admin di WA Business (`fromMe === true` dan ID tidak ada di `botSentIds`), bridge otomatis memanggil `POST /api/tickets/{ticket_id}/resolve-by-admin` untuk memperbarui status tiket menjadi **`RESOLVED_BY_ADMIN`** beserta catatan ringkasan balasan Admin.
5. **Aktivasi Ulang Mode AI (`#selesai` / Timeout 15 Menit)**:
   - Jika Admin menyertakan tag **`#selesai`** (tidak sensitif huruf besar/kecil) pada pesan balasannya, `remoteJid` langsung dihapus dari `pausedChats` dan bot AI aktif kembali untuk pertanyaan mahasiswa berikutnya.
   - Jika percakapan hening selama **15 menit tanpa aktivitas**, sesi `pausedChats` otomatis kedaluwarsa sehingga mode AI pulih kembali dengan sendirinya.

---

## Struktur Folder Proyek

```text
SatuPintu-AI/
├── app/
│   ├── __init__.py
│   ├── main.py                        # Server FastAPI (/api/chat, /api/tickets, & Web Admin Dashboard)
│   ├── nlp_engine.py                  # Engine NLP Filter 3 Lapis (Rule-Based + IndoBERT CPU + Gemini RAG)
│   └── ticket_manager.py              # Pencatat tiket otomatis (TKT-YYYYMMDD-001) ke data/tickets.csv
├── data/
│   ├── dataset_tiket.csv              # Dataset utuh 1.440 kalimat chat WA (8 kategori)
│   ├── train_dataset.csv              # Data latih terstratifikasi 85% (1.224 baris)
│   ├── test_eval.csv                  # Data uji terstratifikasi 15% (216 baris)
│   └── tickets.csv                    # Log tiket layanan real-time
├── knowledge_base/
│   ├── akademik_kurikulum.md          # Kalender Akademik, Kurikulum OBE, MBKM, Pedoman GenAI
│   ├── kp_tugas_akhir.md              # Juknis KP, Sempro, TA Skripsi, TA Artikel Ilmiah, Peta Jalan Riset
│   ├── fasilitas_lab.md               # SOP Laboratorium Informatika
│   ├── informasi_jurusan.md           # Direktori Dosen, Kelompok Keahlian, Struktur Organisasi, SK S2 IF
│   ├── layanan_administrasi.md        # Portal layanan administrasi jurusan (@muinnusa)
│   └── dukungan_it_sakti.md           # Basis pengetahuan dukungan IT & SAKTI
├── models/
│   └── model_indobert_satupintu/      # Folder bobot model fine-tuned IndoBERT (diunduh dari Google Drive)
├── notebooks/
│   └── train_indobert_satupintu.ipynb # Notebook Google Colab pelatihan SVM vs IndoBERT
├── scripts/
│   ├── extract_kb.py                  # Skrip ekstraksi multimodal PDF/gambar ke Markdown knowledge_base/
│   └── generate_dataset.py            # Skrip pembuat dataset chat WA & pembagian stratified 85%/15%
├── wa_bridge/
│   ├── index.js                       # Jembatan WhatsApp Business (@whiskeysockets/baileys + Human Handover)
│   └── package.json                   # Konfigurasi paket Node.js jembatan WhatsApp
├── .env.example                       # Contoh konfigurasi variabel lingkungan (tanpa kredensial asli)
├── .gitignore                         # Daftar pengecualian file sensitif, cache, & bobot model besar
└── README.md                          # Dokumentasi proyek SatuPintu AI
```

---

## Unduh Model IndoBERT Fine-Tuned

Karena ukuran bobot model `model.safetensors` (~498 MB) melebihi batas ukuran file standar GitHub, folder `models/model_indobert_satupintu/` dikecualikan dari repositori Git.

1. Unduh arsip model melalui tautan Google Drive berikut:
   - **Tautan Model IndoBERT**: https://drive.google.com/file/d/1HlXacssOHBXotIz07jtjZkyJc8d6vI5h/view?usp=sharing
2. Ekstrak isi `model_indobert_satupintu.zip` ke dalam folder `models/` sehingga strukturnya menjadi:
   ```text
   models/model_indobert_satupintu/
   ├── config.json
   ├── model.safetensors
   ├── tokenizer.json
   ├── tokenizer_config.json
   └── training_summary.json
   ```

---

## Panduan Instalasi & Menjalankan Sistem

### Prasyarat
- **Python 3.10+**
- **Node.js 20+ & npm**
- Akun **Google AI Studio** (`GEMINI_API_KEY`) dan aplikasi **WhatsApp Business** di ponsel.

### 1. Persiapan Lingkungan & Konfigurasi
Jalankan perintah berikut dari folder root proyek (`SatuPintu-AI/`):

```powershell
# 1. Buat virtual environment Python dan instal dependensi backend
python -m venv .venv
.\.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\pip install fastapi uvicorn transformers safetensors pandas google-genai python-dotenv

# 2. Salin template .env.example menjadi .env lalu isi GEMINI_API_KEY Anda
Copy-Item .env.example .env

# 3. Instal dependensi Node.js untuk jembatan WhatsApp
npm --prefix wa_bridge install
```

### 2. Menjalankan Kedua Server Sekaligus

Buka **2 terminal terpisah** dari direktori root proyek:

#### Terminal 1 — Backend Python FastAPI & Web Admin Dashboard
```powershell
.\.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
- **Admin Dashboard & Test Chat**: Buka `http://localhost:8000` di *browser*.
- **Dokumentasi Swagger API**: Buka `http://localhost:8000/docs`.

#### Terminal 2 — WhatsApp Business Bridge (Scan QR)
```powershell
cd wa_bridge
npm start
```
- Saat kode QR tampil di **Terminal 2**, buka aplikasi **WhatsApp Business di HP → Menu (⋮) → Perangkat Tertaut → Tautkan Perangkat**, lalu arahkan kamera ke kode QR di terminal.
- Jika ingin mengganti akun/nomor WhatsApp Business yang tertaut, jalankan `npm run reset-auth` di dalam folder `wa_bridge/`.
