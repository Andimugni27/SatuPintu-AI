import argparse
import csv
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

BASE_DIR = Path(__file__).resolve().parent.parent
KB_DIR = BASE_DIR / "knowledge_base"
DATA_DIR = BASE_DIR / "data"
CACHE_DIR = BASE_DIR / "scripts" / ".dataset_cache"

# Prioritas model sesuai instruksi (model yang dipakai/direkomendasikan untuk proyek ini)
CANDIDATE_MODELS = [
    "gemini-3.5-flash",
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
]
ACTIVE_MODEL = CANDIDATE_MODELS[0]

TARGET_PER_CATEGORY = 180  # 180 x 8 kategori = 1.440 baris unik (153 train / 27 test per kategori = tepat 85% / 15%)
BATCH_REQUEST_SIZE = 70
DELAY_SECONDS = 3
RANDOM_SEED = 42

CATEGORIES_CONFIG = [
    {
        "label": "akademik_kurikulum",
        "kb_file": "akademik_kurikulum.md",
        "scope": (
            "Pertanyaan/keluhan/konfirmasi mahasiswa seputar Kalender Akademik T.A. 2026/2027, jadwal pembayaran UKT/herregistrasi, "
            "cuti kuliah, jadwal kontrak KRS & PKRS, PBAK, jadwal kuliah Semester Ganjil/Genap/Semester Pendek (Antara), jadwal UTS & UAS, KKN, "
            "PMB Mandiri (Tahfidz, Prestasi, CBT, Pascasarjana), Kurikulum OBE 2022 (Tinjauan 2024) total 147 SKS, daftar mata kuliah tiap semester 1-8, "
            "prasyarat & bobot SKS, Mata Kuliah Pilihan Kelompok Keahlian Kecerdasan Artifisial & Distributed Computing (Deep Learning, Sains Data, "
            "Pemrosesan Bahasa Alami/NLP, Keamanan Komputer & Jaringan, Forensika Digital, Ubiquitous Computing), CPL/CPMK, sistem penilaian huruf mutu A-E "
            "& batas lulus CPMK >50%, program MBKM (Pertukaran Mahasiswa Merpati Kemenag, Magang 20 SKS, Studi Independen, Riset, Asistensi Mengajar, "
            "Proyek Kemanusiaan, Wirausaha, KKNT/Membangun Desa, Moderasi Beragama, konversi hingga 37 SKS Jalur 1/2/3), serta Pedoman Penggunaan "
            "Generative AI 2026 (aturan pakai ChatGPT/Gemini/Claude untuk tugas/kode/riset, kewajiban disclosure prompt, larangan AI ghostwriting & "
            "halusinasi sitasi, larangan unggah data sensitif NIK/nilai, posisi AI detector, dan sanksi pelanggaran etika AI)."
        ),
        "exclude_boundary": (
            "JANGAN masukkan pertanyaan teknis prosedur KP/Sempro/Skripsi/Artikel Ilmiah (itu masuk kp_tugas_akhir), "
            "JANGAN masukkan error teknis login/bug aplikasi SAKTI (itu masuk dukungan_it_sakti), "
            "dan JANGAN masukkan permintaan link pengumpulan berkas Linktree @muinnusa (itu masuk layanan_administrasi)."
        ),
        "sub_focuses": [
            "Fokus pada Kalender Akademik 2026/2027 (tanggal KRS, PKRS, bayar UKT, cuti, PBAK, UTS, UAS, Semester Antara/Pendek, KKN, PMB) dan struktur mata kuliah wajib/pilihan Kurikulum OBE 147 SKS.",
            "Fokus pada program MBKM (syarat semester 5 / 84 SKS, 8-9 skema MBKM, Merpati Kemenag, konversi SKS bentuk bebas/terstruktur/hibrid hingga 37 SKS, dokumen syarat MBKM) serta aturan CPL/CPMK dan penilaian OBE.",
            "Fokus pada Pedoman Generative AI 2026 (boleh tidaknya pakai ChatGPT/Gemini/Copilot/QuillBot, cara tulis pernyataan disclosure AI, aturan AI detector, larangan input data pribadi, plagiarisme AI, sanksi) dan detail mata kuliah KK AI vs Distributed Computing.",
        ],
    },
    {
        "label": "kp_tugas_akhir",
        "kb_file": "kp_tugas_akhir.md",
        "scope": (
            "Pertanyaan mahasiswa seputar Petunjuk Teknis Kerja Praktik (KP) (syarat IPK >= 2.75, mulai semester 5, beda KP 1-2 bulan vs Magang 1-6 bulan, "
            "syarat instansi berbadan hukum, minimal 4x bimbingan dosen & supervisor instansi, logbook harian, seminar KP, batas unggah laporan ke digilib "
            "14 hari kerja agar nilai tidak turun 1 tingkat, hard cover biru, sitasi IEEE), Seminar Proposal / Sempro (syarat lulus KP, 1 dosen penelaah "
            "maks 60 menit, bobot nilai Presentasi 25% + Diskusi 35% + Naskah 40%, lulus minimal 60, batas revisi 14 hari kerja, dresscode hitam putih + "
            "almamater, struktur Bab 1-3 proposal), Tugas Akhir Skripsi (bobot 4 SKS, 2 dosen pembimbing minimal 8x bimbingan, batas waktu 2 semester + "
            "perpanjangan 1 semester, syarat Kolokium minimal 140 SKS & bukti hadir kolokium 5x, syarat Sidang Munaqosyah cek similaritas maks 25% Bab 1-5, "
            "lulus komprehensif, sertifikat OPA, map kuning, soft cover kuning emas, minimal 20 referensi 70% jurnal 5 tahun terakhir), TA jalur Artikel Ilmiah "
            "(pengganti skripsi, minimal jurnal nasional Sinta 4 atau internasional Scopus Q4, syarat LoA, similaritas maks 20%, format IMRaD, 80% referensi jurnal, "
            "bantuan biaya/reimburse publikasi jurusan), serta topik/payung riset Peta Jalan Penelitian & PKM (KK AI, KK Distributed Computing, Smart Village)."
        ),
        "exclude_boundary": (
            "Fokus pada syarat akademik, aturan juknis, format penulisan, pembimbingan, topik riset, dan prosedur KP/Sempro/Kolokium/Munaqosyah/TA Artikel Sinta-Scopus. "
            "Jangan hanya minta link form umum tanpa konteks KP/TA, dan jangan membahas error teknis server down."
        ),
        "sub_focuses": [
            "Fokus pada Kerja Praktik (KP) vs Magang (syarat IPK 2,75, semester 5, surat pengantar/penerimaan instansi berbadan hukum, logbook, minimal 4x bimbingan, struktur laporan Bab I-IV, jilid hard cover biru, denda telat 14 hari pasca seminar KP) dan Seminar Proposal (Sempro).",
            "Fokus pada Tugas Akhir jalur Skripsi (kriteria Pembimbing 1 & 2, kartu bimbingan min 8x, syarat 140 SKS & nonton kolokium 5x untuk daftar Kolokium, syarat Munaqosyah max similarity 25%, lulus kompre, OPA, map kuning, cover kuning emas, jumlah referensi IEEE/Mendeley).",
            "Fokus pada Tugas Akhir jalur Artikel Ilmiah / non-skripsi (syarat jurnal Sinta 4 atau Scopus Q4, Letter of Acceptance / LoA, max similarity 20%, struktur IMRaD, bantuan reimburse publikasi jurusan) dan pemilihan topik payung penelitian dosen AI / Distributed Computing / Smart Village.",
        ],
    },
    {
        "label": "fasilitas_lab",
        "kb_file": "fasilitas_lab.md",
        "scope": (
            "Pertanyaan/permohonan informasi mahasiswa terkait fasilitas dan SOP Laboratorium Komputer Jurusan Teknik Informatika: "
            "4 lab jurusan (Lab Distributed Computing 1 Pendidikan, Lab Distributed Computing 2 Riset, Lab Artificial Intelligence 1 Pendidikan, "
            "Lab Artificial Intelligence 2 Riset), tata tertib lab (hadir 10 menit sebelum mulai, berpakaian sopan, larangan makan/minum/merokok, "
            "larangan instal/hapus/ubah konfigurasi software & hardware tanpa izin, kewajiban merapikan meja/kursi & mematikan PC), "
            "prosedur praktikum (reservasi jadwal lab pendidikan via aplikasi SIRARU maksimal H-1, pembagian modul praktikum H-3, izin meninggalkan ruang lab), "
            "prosedur peminjaman Lab Riset / penggunaan server & GPU untuk penelitian tugas akhir (isi Form Peminjaman Lab Riset, persetujuan Koordinator Lab, "
            "koordinasi teknisi/laboran), peminjaman PC/inventaris melalui aplikasi ASET, jam operasional hari kerja, pelaporan perangkat rusak/mouse/keyboard/monitor "
            "bermasalah/bau hangus/percikan listrik ke laboran atau asisten lab, serta sanksi pelanggaran tata tertib lab."
        ),
        "exclude_boundary": (
            "Fokus pada fisik/fasilitas/tata tertib/praktikum/peminjaman ruang & perangkat Laboratorium Komputer IF (termasuk aplikasi SIRARU & ASET milik lab). "
            "Jangan bahas error login akun SAKTI universitas."
        ),
        "sub_focuses": [
            "Fokus pada 4 ruang Laboratorium IF (Lab AI 1 & 2, Lab Distributed Computing 1 & 2), fungsi Lab Pendidikan vs Lab Riset, serta prosedur peminjaman Lab Riset, server, atau GPU untuk riset mahasiswa/dosen.",
            "Fokus pada pelaksanaan praktikum di lab (aturan hadir 10 menit sebelumnya, jadwal/reservasi via SIRARU H-1, pembagian modul H-3, peran asisten lab & laboran, izin keluar saat praktikum, dan peminjaman PC via aplikasi ASET).",
            "Fokus pada tata tertib, larangan, keamanan, dan pelaporan kendala perangkat di dalam lab (larangan bawa minum/makan, larangan install software sendiri, lupa logout akun di PC lab, lapor mouse/keyboard/komputer lab mati atau konslet, jam operasional lab di luar hari kerja, dan sanksi).",
        ],
    },
    {
        "label": "informasi_jurusan",
        "kb_file": "informasi_jurusan.md",
        "scope": (
            "Pertanyaan mahasiswa seputar profil, pejabat, dosen, struktur organisasi, akreditasi, dan program studi di Jurusan Teknik Informatika "
            "Fakultas Sains dan Teknologi UIN Sunan Gunung Djati Bandung: siapa Ketua Jurusan (Dian Sa'adillah Maylawati, S.Kom., M.T., Ph.D.), "
            "Sekretaris Jurusan (Agung Wahana, M.T.), Koordinator Laboratorium Informatika (Wildan Budiawan Zulfikar, S.T., M.Kom.), "
            "Redaktur Website (Jumadi, S.T., M.Sc.), Ketua & anggota Kelompok Keahlian Kecerdasan Artifisial (Ketua: Aldy Rialdy Atmadja, S.T., M.T.) "
            "dan Kelompok Keahlian Distributed Computing (Ketua: Dr. Wisnu Uriawan, S.T., M.Kom.), pencarian alamat email resmi `@uinsgd.ac.id`, gelar lengkap, "
            "atau bidang keahlian (research interest) dari 26 dosen Informatika (seperti Prof. Muhammad Ali Ramdhani, Cepy Slamet Ph.D, Mohamad Irfan Ph.D, "
            "Gitarja Sandi, Diena Rauda Ramdania, Dr. Yana Aditia Gerhana, Nur Lukman, Ichsan Taufik, Undang Syaripudin, Ichsan Budiman, Muhammad Insan Al-Amin, "
            "Muhammad Deden Firdaus, Eva Nurlatifah, Cecep Nurul Alam, Rifqi Syamsul Fuadi, Gita Cahyani Lestari, Zalid Qomalita Hijriana, Yogi Saputra, "
            "Widya Puteri Aulia, Lina Alfaridah ZH, Hasnatul Hidayah), status Akreditasi Unggul LAM INFOKOM (2023-2028) & gelar lulusan S.T., "
            "serta informasi resmi pembukaan Program Studi Magister (S2) Informatika UIN SGD Bandung berdasarkan SK Menteri Kemdiktisaintek Nomor 843/B/O/2025."
        ),
        "exclude_boundary": (
            "Fokus pada informasi orang/pejabat/email dosen/bidang keahlian dosen/struktur organisasi/kelompok keahlian/akreditasi prodi/SK S2 Magister Informatika. "
            "Jangan membahas teknis cara daftar Sempro atau error aplikasi SAKTI."
        ),
        "sub_focuses": [
            "Fokus pada struktur organisasi jurusan (siapa Kajur, Sekjur, Kalab/Koordinator Lab, Redaktur Web, Ketua KK AI, Ketua KK Distributed Computing, serta anggota masing-masing Kelompok Keahlian).",
            "Fokus pada pencarian kontak email `@uinsgd.ac.id`, gelar akademik lengkap, dan rekomendasi dosen sesuai bidang keahlian / research interest (NLP, Machine Learning, Blockchain, Networking, Digital Forensics, VR/AR/Game, Software Engineering, Data Science, Sistem Informasi, dll.) dari daftar 26 dosen IF.",
            "Fokus pada profil & identitas Prodi Teknik Informatika (status & masa berlaku Akreditasi Unggul LAM INFOKOM, visi misi prodi, gelar S.T., tenaga kependidikan jurusan) serta informasi SK Izin Pembukaan Prodi S2 / Magister Informatika UIN SGD Bandung (SK No. 843/B/O/2025).",
        ],
    },
    {
        "label": "layanan_administrasi",
        "kb_file": "layanan_administrasi.md",
        "scope": (
            "Pertanyaan/permintaan mahasiswa terkait layanan administrasi surat-menyurat, pengumpulan berkas, pengunduhan formulir baku, dan portal layanan web "
            "administrasi Jurusan Teknik Informatika (`@muinnusa` / Linktree layanan jurusan) maupun Layanan Akademik Fakultas Sains dan Teknologi: "
            "link Pengumpulan Laporan Sementara, akses portal Layanan Akademik Fakultas (surat aktif kuliah, surat pengantar instansi, legalisir, administrasi fakultas), "
            "link Pengumpulan Bimbingan Bersama (Kolokium), tempat Pengumpulan Form Penilaian IbTiTah (Ibadah dan Tilawah), link Pengumpulan Berkas Persyaratan Ijazah, "
            "halaman Persyaratan Seminar dan Sidang secara administratif, pengajuan layanan Cek Similarity Kolo dan Muna (Turnitin jurusan), "
            "link download template Form Ibtitah, Seminar, dan Sidang, unduh Manual bagi Mahasiswa IF, serta jam/prosedur pelayanan admin staf jurusan."
        ),
        "exclude_boundary": (
            "Fokus pada urusan administrasi, permintaan tautan/link portal `@muinnusa`, tempat unggah/kumpul berkas, unduh template form administrasi, "
            "pengajuan cek Turnitin/similarity ke admin, pemberkasan ijazah, form IbTiTah, dan pengurusan surat administrasi jurusan/fakultas. "
            "Jangan membahas bug teknis server/password akun SAKTI."
        ),
        "sub_focuses": [
            "Fokus pada portal Linktree `@muinnusa` dan menu pengumpulan berkas: Pengumpulan Laporan Sementara, Pengumpulan Bimbingan Bersama (Kolokium), Pengumpulan Form Penilaian IbTiTah, dan Pengumpulan Berkas Persyaratan Ijazah.",
            "Fokus pada layanan Cek Similarity Kolo dan Muna (cara ajukan cek Turnitin lewat portal admin, berapa lama hasil cek similarity keluar), link unduh Form Ibtitah/Seminar/Sidang, Persyaratan Seminar dan Sidang, serta Manual bagi Mahasiswa IF.",
            "Fokus pada Layanan Akademik Fakultas & administrasi surat-menyurat staf jurusan (minta surat keterangan aktif kuliah, surat pengantar fakultas, legalisir transkrip/ijazah, tanda tangan/stempel basah admin jurusan, validasi berkas yudisium/wisuda).",
        ],
    },
    {
        "label": "dukungan_it_sakti",
        "kb_file": "dukungan_it_sakti.md",
        "extra_context": (
            "Konteks sistem TI akademik UIN Sunan Gunung Djati Bandung: Mahasiswa menggunakan portal akademik SAKTI / SALAM untuk login SSO, "
            "pengisian KRS & PKRS, cek jadwal kuliah, presensi perkuliahan, lihat KHS/transkrip nilai, cek status pembayaran UKT, dan pendaftaran online KP/Sempro/Sidang. "
            "Selain itu terdapat LMS pembelajaran daring (e-Knows / LMS kampus), repositori perpustakaan `digilib.uinsgd.ac.id`, sistem mutu jurusan `informatika.digital`, "
            "akun email institusi mahasiswa (`@student.uinsgd.ac.id` / `@uinsgd.ac.id`), jaringan WiFi kampus, serta unit pengelola TI universitas (PTIPD). "
            "Kategori `dukungan_it_sakti` mencakup seluruh laporan gangguan teknis IT, gagal login, lupa password/reset akun SAKTI/SALAM/SSO/email kampus, "
            "OTP/2FA tidak masuk, status bayar UKT sudah lunas di bank tapi belum terupdate/masih terkunci di SAKTI, tombol simpan KRS error/blank/500 internal server error, "
            "data SKS atau nilai tidak muncul karena bug sistem, gagal upload PDF ke digilib/LMS/portal karena error ukuran/format sistem, dan permohonan kontak helpdesk PTIPD."
        ),
        "scope": (
            "Keluhan dan permintaan bantuan teknis IT terkait sistem informasi akademik SAKTI (maupun integrasi SALAM, SSO UIN SGD, LMS/e-Knows, "
            "`informatika.digital`, `digilib.uinsgd.ac.id`, email institusi kampus, WiFi kampus, dan helpdesk PTIPD): lupa password SAKTI, akun SSO terkunci, "
            "gagal login padahal NIM & sandi benar, kode OTP/verifikasi email kampus tidak masuk, sudah bayar UKT via bank/VA tapi status di SAKTI belum aktif/belum bisa isi KRS, "
            "halaman SAKTI error 500/502/timeout/putih blank saat war KRS, mata kuliah atau jadwal kelas tiba-tiba hilang di dashboard SAKTI, "
            "gagal klik tombol ajukan/approve KRS di sistem, bug tampilan nilai/IPK belum sinkron di SAKTI, gagal unggah dokumen ke digilib atau LMS karena error server, "
            "dan cara lapor tiket kendala teknis ke PTIPD."
        ),
        "exclude_boundary": (
            "Fokus MURNI pada kendala teknis IT, akun, password, bug aplikasi, sinkronisasi pembayaran/data di sistem SAKTI/SALAM/SSO/LMS/digilib/PTIPD. "
            "Jangan tanyakan tanggal kalender akademik umum (itu akademik_kurikulum) dan jangan tanyakan tata tertib ruang lab fisik (itu fasilitas_lab)."
        ),
        "sub_focuses": [
            "Fokus pada masalah akses akun & autentikasi: lupa password SAKTI/SALAM, reset sandi SSO UIN SGD, akun mahasiswa terkunci/suspend, gagal login email `@student.uinsgd.ac.id`, kode OTP/email reset password tidak masuk.",
            "Fokus pada bug & gangguan sistem SAKTI saat masa akademik: sudah bayar UKT di bank tapi status tagihan di SAKTI belum lunas/KRS masih gembok, website SAKTI down/error 500/loading muter terus pas war KRS, tombol simpan/cetak KRS tidak berfungsi, data PA atau nilai KHS error di sistem.",
            "Fokus pada kendala teknis platform kampus lainnya & helpdesk PTIPD: gagal upload file laporan PDF ke `digilib.uinsgd.ac.id`, akun LMS/e-Knows tidak bisa enroll kelas, sistem `informatika.digital` error, WiFi kampus tidak bisa connect SSO, dan cara hubungi helpdesk TI / PTIPD.",
        ],
    },
    {
        "label": "sapaan",
        "kb_file": None,
        "scope": (
            "Pesan chat WhatsApp pembuka/sapaan murni, pengecekan apakah admin/bot aktif, ucapan terima kasih, atau penutup percakapan singkat "
            "TANPA menyebutkan topik pertanyaan spesifik tentang kurikulum, KP/TA, lab, dosen, surat administrasi, maupun error SAKTI. "
            "Contoh nuansa: salam pembuka ('Assalamualaikum min', 'Selamat pagi kak admin IF', 'Halo SatuPintu', 'Punten kang/teh admin'), "
            "cek ketersediaan ('Min masih online kah?', 'Permisi kak mau tanya sebentar boleh?', 'Halo bot, aktif gak ya jam segini?'), "
            "serta ucapan terima kasih/penutup ('Makasih banyak ya min infonya!', 'Oke siap kak udah jelas, hatur nuhun', 'Baik pak/bu terima kasih bantuannya')."
        ),
        "exclude_boundary": (
            "PENTING: JANGAN menyertakan kata kunci topik seperti KRS, UKT, KP, skripsi, sempro, lab, dosen, surat, Turnitin, atau SAKTI di dalam kalimat! "
            "Kalimat harus 100% murni sapaan, pembuka obrolan umum, tes chat, atau ucapan terima kasih/penutup agar tidak ambigu dengan 6 kategori layanan."
        ),
        "sub_focuses": [
            "Variasi sapaan pembuka bernuansa Islami & sopan khas mahasiswa UIN Bandung (kombinasi Assalamualaikum/Aslmkm/Punten + pagi/siang/sore/malam + panggilan min/kak/pak/bu/admin jurusan/SatuPintu + izin bertanya secara umum tanpa menyebut topik).",
            "Variasi sapaan kasual WA mahasiswa & cek keaktifan admin/chatbot (Halo/Hai/Pagi/Siang/Sore/Malam min, tes bot aktif ga, admin masih jam kerja kah, mau nanya2 dikit boleh kak, permisi admin Teknik Informatika, dll. — buat kalimat unik & beragam panjangnya).",
            "Variasi respons penutup, konfirmasi paham, & ucapan terima kasih khas chat WA mahasiswa (Makasih banyak min penjelasannya, Oke siap kak paham hatur nuhun pisan, Waalaikumsalam baik min terima kasih infonya, Sip mantap makasih bantuannya bot SatuPintu, Maaf mengganggu waktunya terima kasih kak, dll.).",
        ],
    },
    {
        "label": "di_luar_cakupan",
        "kb_file": None,
        "scope": (
            "Pesan chat WhatsApp mahasiswa yang SAMA SEKALI DI LUAR CAKUPAN layanan informasi & administrasi Jurusan Teknik Informatika maupun IT kampus UIN SGD Bandung. "
            "Misalnya: tanya rekomendasi kosan/kontrakan murah di Cibiru/Cipadung/Manisi, kuliner/seblak/warkop sekitar kampus, bengkel motor, cuaca Bandung, jadwal Whoosh/KRL/angkot, "
            "promo Shopee/GoFood/tiket konser, minta dibikinkan full source code tugas koding/debug PR pribadi/joki tugas, bahas skor sepak bola/Timnas/Mobile Legends/Valorant, "
            "rekomendasi beli laptop gaming/HP/rakit PC pribadi, resep masakan anak kos, curhat percintaan/galau, investasi kripto/saham/pinjol, "
            "atau urusan instansi pemerintah umum seperti bikin SIM C, perpanjang STNK, paspor imigrasi, daftar CPNS, atau info pendaftaran kampus lain (ITB/Unpad/UPI)."
        ),
        "exclude_boundary": (
            "JANGAN menyentuh urusan akademik UIN SGD, dosen IF, lab kampus, KP/skripsi, surat fakultas, atau aplikasi SAKTI. "
            "Buat pesan tetap bergaya chat WA mahasiswa ke bot/admin ('Min tau kosan putra deket bunderan Cibiru ga?', 'Kak tolong buatin codingan CRUD Laravel dong', dll.) namun topiknya jelas di luar cakupan layanan jurusan."
        ),
        "sub_focuses": [
            "Fokus pada kehidupan sehari-hari anak kos/mahasiswa sekitar Bandung Timur (cari kosan Cibiru/Cipadung/Cipacing, tempat makan/nongkrong murah, laundry, bengkel motor, cuaca macet Cibiru, jadwal kereta/travel/DAMRI, kehilangan barang di jalan luar kampus).",
            "Fokus pada permintaan di luar tupoksi bot seperti minta dibuatkan/dijokiin kode program penuh (Python, Java, React, Laravel, SQL), tanya spek/harga beli laptop atau HP baru, rekomendasi film/anime/game Mobile Legends, skor bola semalam, atau tebak-tebakan/candaan random.",
            "Fokus pada urusan birokrasi eksternal & topik umum non-kampus (cara bikin SIM/SKCK/paspor/KTP hilang di disdukcapil, pajak motor STNK, info lowongan CPNS/BUMN umum, jadwal masuk kampus lain seperti ITB/Unpad/Telkom, komplain paket kurir ekspedisi, tips saham/kripto).",
        ],
    },
]

STYLE_BATCH_INSTRUCTIONS = [
    (
        "Gaya Bahasa Batch 1 (Santai & Natural Chat WA Mahasiswa): Gunakan gaya chat WhatsApp mahasiswa Indonesia sehari-hari "
        "yang sopan namun akrab (sapaan seperti 'min', 'kak', 'halo min', 'punten kak', campur kata santai seperti 'mau nanya', "
        "'gimana ya', 'udah', 'belum', 'gak', 'kalo', 'bisa gak'). Hindari pola awalan kalimat yang seragam!"
    ),
    (
        "Gaya Bahasa Batch 2 (Sopan / Semi-Formal Mahasiswa ke Admin): Gunakan variasi gaya chat WA yang lebih rapi/semi-formal "
        "dan bervariasi (misalnya 'Assalamualaikum min, izin bertanya...', 'Selamat pagi Kak/Admin, mohon infonya...', "
        "'Permisi Pak/Bu admin, saya mahasiswa semester...', atau langsung kalimat tanya sopan tanpa salam pembuka agar struktur awal kalimat sangat beragam)."
    ),
    (
        "Gaya Bahasa Batch 3 (Singkatan WA Cepat, Slang & Sesekali Typo Ringan Realistis): Gunakan gaya ketikan cepat mahasiswa di WA "
        "dengan singkatan alami ('yg', 'gak', 'ga', 'blm', 'kpn', 'dmn', 'gmn', 'sy', 'mhs', 'smt', 'mk', 'sks', 'bgt', 'udh', 'krn', 'utk', 'jdwl') "
        "serta pada sekitar 25-30% kalimat sisipkan 1 typo ketikan jari yang wajar (misal 'pendaftarn', 'kurikulm', 'munaqosah', 'prasyart', 'similarty', 'passwrd'). "
        "Variasikan panjang pesan dari yang pendek to-the-point (5-9 kata) hingga yang menceritakan konteks singkat (15-28 kata)."
    ),
]


def normalize_text(text: str) -> str:
    """Normalisasi untuk pengecekan duplikasi ketat lintas seluruh dataset."""
    cleaned = re.sub(r"\s+", " ", text.strip().lower())
    cleaned = re.sub(r"[^\w\s]", "", cleaned)
    return cleaned.strip()


def clean_single_line(text: str) -> str:
    """Memastikan teks bersih dalam 1 baris tanpa bullet/penomoran di awal."""
    line = " ".join(text.strip().splitlines()).strip()
    line = re.sub(r"^(?:\d+[\.\)\-:]|\-|\*|•)\s*", "", line).strip()
    if len(line) >= 2 and ((line[0] == '"' and line[-1] == '"') or (line[0] == "'" and line[-1] == "'")):
        line = line[1:-1].strip()
    return line


def load_kb_snippet(kb_filename: str | None, max_chars: int = 24000) -> str:
    if not kb_filename:
        return ""
    path = KB_DIR / kb_filename
    if not path.exists():
        return ""
    content = path.read_text(encoding="utf-8").strip()
    if len(content) <= max_chars:
        return content
    # Ambil bagian awal, tengah, dan akhir agar seluruh dokumen besar terwakili
    third = max_chars // 3
    mid_start = max(0, (len(content) // 2) - (third // 2))
    return (
        content[:third]
        + "\n\n...[ringkasan bagian tengah]...\n\n"
        + content[mid_start : mid_start + third]
        + "\n\n...[ringkasan bagian akhir]...\n\n"
        + content[-third:]
    )


def select_working_model(client: genai.Client) -> str:
    global ACTIVE_MODEL
    print("Memeriksa ketersediaan model Gemini...")
    for model_id in CANDIDATE_MODELS:
        try:
            resp = client.models.generate_content(
                model=model_id,
                contents="Balas dengan satu kata: OK",
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=16,
                ),
            )
            if resp and (resp.text or "").strip():
                ACTIVE_MODEL = model_id
                print(f"--> Menggunakan model aktif: `{ACTIVE_MODEL}`\n")
                return ACTIVE_MODEL
        except Exception as exc:
            print(f"  [INFO] Model `{model_id}` belum dapat dipakai saat tes awal ({str(exc)[:110]}). Mencoba kandidat berikutnya...")
    raise RuntimeError("Tidak ada model kandidat yang berhasil dihubungi.")


def parse_json_string_list(raw_text: str) -> list[str]:
    cleaned = raw_text.strip()
    fence_match = re.match(r"^```(?:json)?\s*\n(.*?)\n```\s*$", cleaned, re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, list):
            return [str(item) for item in parsed if isinstance(item, (str, int, float))]
        if isinstance(parsed, dict):
            for val in parsed.values():
                if isinstance(val, list):
                    return [str(item) for item in val if isinstance(item, (str, int, float))]
    except json.JSONDecodeError:
        pass

    # Fallback ekstraksi array JSON jika output terpotong ringan
    bracket_start = cleaned.find("[")
    bracket_end = cleaned.rfind("]")
    if bracket_start != -1 and bracket_end > bracket_start:
        try:
            parsed = json.loads(cleaned[bracket_start : bracket_end + 1])
            if isinstance(parsed, list):
                return [str(item) for item in parsed if isinstance(item, (str, int, float))]
        except json.JSONDecodeError:
            pass

    # Fallback regex string JSON aman UTF-8
    results: list[str] = []
    for m in re.finditer(r'"(?:[^"\\]|\\.)+"', cleaned):
        try:
            val = json.loads(m.group(0))
            if isinstance(val, str):
                results.append(val)
        except json.JSONDecodeError:
            continue
    return results


def generate_batch_sentences(
    client: genai.Client,
    cat_cfg: dict,
    batch_num: int,
    count_needed: int,
    style_instruction: str,
    sub_focus: str,
    kb_context: str,
    existing_examples: list[str],
) -> list[str]:
    global ACTIVE_MODEL

    avoid_sample = existing_examples[-140:] if existing_examples else []
    avoid_block = ""
    if avoid_sample:
        sample_lines = "\n".join(f"- {s}" for s in avoid_sample)
        avoid_block = (
            "\nCONTOH KALIMAT YANG SUDAH ADA (JANGAN DIULANG ATAU MIRIP PERSIS DENGAN INI):\n"
            f"{sample_lines}\n"
        )

    kb_block = ""
    if kb_context:
        kb_block = (
            "\nREFERENSI FAKTA & ISTILAH NYATA DARI KNOWLEDGE BASE JURUSAN INFORMATIKA UIN SGD BANDUNG:\n"
            "---\n"
            f"{kb_context}\n"
            "---\n"
        )

    prompt = f"""Anda adalah pembuat dataset pelatihan NLP berkualitas tinggi untuk klasifikasi tiket chat WhatsApp layanan mahasiswa Jurusan Teknik Informatika UIN Sunan Gunung Djati Bandung ("SatuPintu-AI").

Buat TEPAT {count_needed} kalimat pesan chat WhatsApp yang UNIK, realistis, dan beragam untuk kategori: `{cat_cfg['label']}`.

CAKUPAN KATEGORI `{cat_cfg['label']}`:
{cat_cfg['scope']}

BATASAN KETAT AGAR TIDAK TUMPANG TINDIH DENGAN KATEGORI LAIN:
{cat_cfg['exclude_boundary']}

FOKUS SUB-TOPIK BATCH {batch_num} INI:
{sub_focus}

INSTRUKSI GAYA BAHASA BATCH {batch_num} INI:
{style_instruction}

ATURAN WAJIB:
1. Gunakan istilah nyata dari referensi knowledge base (seperti nama mata kuliah, aturan SKS/IPK, aplikasi SAKTI/SALAM/SIRARU/ASET/digilib, Linktree @muinnusa, nama dosen/jabatan/KK AI & Distributed Computing, Juknis KP/Sempro/Kolokium/Munaqosyah/Sinta 4/Scopus Q4, Pedoman GenAI 2026, dll.) bila relevan dengan kategori `{cat_cfg['label']}`.
2. Setiap kalimat HARUS berdiri sendiri sebagai 1 pesan chat WA utuh (1 baris, tanpa newline) dan memiliki struktur pembuka serta susunan kata yang bervariasi (jangan memulai >3 kalimat dengan frasa awal yang sama!).
3. Jangan menyertakan label kategori atau nomor urut di dalam teks kalimat.
4. Kembalikan HANYA JSON Array berisi string (`["kalimat 1", "kalimat 2", ...]`).
{avoid_block}{kb_block}"""

    models_order = [ACTIVE_MODEL] + [m for m in CANDIDATE_MODELS if m != ACTIVE_MODEL]

    for model_id in models_order:
        for attempt in range(1, 3):
            try:
                config = types.GenerateContentConfig(
                    temperature=0.85,
                    max_output_tokens=16384,
                    response_mime_type="application/json",
                )
                chunks: list[str] = []
                stream = client.models.generate_content_stream(
                    model=model_id,
                    contents=prompt,
                    config=config,
                )
                for chunk in stream:
                    if ACTIVE_MODEL != model_id:
                        print(f"    [MODEL] Beralih ke model: `{model_id}`")
                        ACTIVE_MODEL = model_id
                    piece = getattr(chunk, "text", None) or ""
                    if piece:
                        chunks.append(piece)

                raw_output = "".join(chunks)
                items = parse_json_string_list(raw_output)
                cleaned_items = [clean_single_line(x) for x in items if clean_single_line(x)]
                if len(cleaned_items) >= max(10, count_needed // 3):
                    return cleaned_items
                print(f"    [RETRY] Output JSON terlalu sedikit ({len(cleaned_items)} item), mengulangi...")
            except Exception as exc:
                err_msg = str(exc)
                if "404" in err_msg.upper() or "NOT_FOUND" in err_msg.upper():
                    print(f"    [PERINGATAN] Model `{model_id}` tidak tersedia (404), mencoba model berikutnya...")
                    break
                wait_s = 8 * attempt
                print(f"    [RETRY {attempt}/3] Kendala pada `{model_id}` ({err_msg[:110]}). Menunggu {wait_s} detik...")
                time.sleep(wait_s)

    raise RuntimeError(f"Gagal menghasilkan batch untuk kategori {cat_cfg['label']}")


def stratified_split(
    rows_by_category: dict[str, list[str]],
    test_ratio: float = 0.15,
    seed: int = RANDOM_SEED,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]]]:
    rng = random.Random(seed)
    all_rows: list[tuple[str, str]] = []
    train_rows: list[tuple[str, str]] = []
    test_rows: list[tuple[str, str]] = []

    for label, texts in rows_by_category.items():
        shuffled = list(texts)
        rng.shuffle(shuffled)
        n_total = len(shuffled)
        n_test = int(round(n_total * test_ratio))
        n_train = n_total - n_test

        cat_train = [(t, label) for t in shuffled[:n_train]]
        cat_test = [(t, label) for t in shuffled[n_train:]]

        train_rows.extend(cat_train)
        test_rows.extend(cat_test)
        all_rows.extend(cat_train + cat_test)

    rng.shuffle(all_rows)
    rng.shuffle(train_rows)
    rng.shuffle(test_rows)
    return all_rows, train_rows, test_rows


def save_csv(file_path: Path, rows: list[tuple[str, str]]) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["teks", "kategori"])
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Generate WhatsApp student ticket classification dataset")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Abaikan cache per kategori dan generate ulang seluruh kalimat dari awal.",
    )
    parser.add_argument(
        "--per-category",
        type=int,
        default=TARGET_PER_CATEGORY,
        help=f"Target jumlah kalimat unik per kategori (default: {TARGET_PER_CATEGORY}).",
    )
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

    load_dotenv(BASE_DIR / ".env")
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("ERROR: GEMINI_API_KEY tidak ditemukan di file .env", file=sys.stderr)
        sys.exit(1)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            client_args={"timeout": 75.0},
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
    select_working_model(client)

    target_count = args.per_category
    global_seen_norm: set[str] = set()
    rows_by_category: dict[str, list[str]] = {}

    for idx, cat_cfg in enumerate(CATEGORIES_CONFIG, start=1):
        label = cat_cfg["label"]
        cache_file = CACHE_DIR / f"{label}.json"
        print(f"=== [{idx}/{len(CATEGORIES_CONFIG)}] Kategori: `{label}` (Target: {target_count} kalimat unik) ===")

        cat_sentences: list[str] = []

        if not args.force and cache_file.exists():
            cached_data = json.loads(cache_file.read_text(encoding="utf-8"))
            for text in cached_data.get("sentences", []):
                cleaned = clean_single_line(text)
                norm = normalize_text(cleaned)
                if cleaned and len(norm) >= 4 and norm not in global_seen_norm:
                    global_seen_norm.add(norm)
                    cat_sentences.append(cleaned)
                    if len(cat_sentences) >= target_count:
                        break
            if len(cat_sentences) >= target_count:
                print(f"  [CACHE] Memuat {len(cat_sentences)} kalimat unik dari cache.\n")
                rows_by_category[label] = cat_sentences[:target_count]
                continue
            elif cat_sentences:
                print(f"  [CACHE PARSIAL] Memuat {len(cat_sentences)} kalimat unik, menambahkan kekurangannya...")

        kb_context = load_kb_snippet(cat_cfg.get("kb_file"))
        if cat_cfg.get("extra_context"):
            kb_context = (kb_context + "\n\n" + cat_cfg["extra_context"]).strip()

        sub_focuses = cat_cfg["sub_focuses"]
        batch_idx = 0
        max_rounds = 6

        while len(cat_sentences) < target_count and batch_idx < max_rounds:
            style_instr = STYLE_BATCH_INSTRUCTIONS[batch_idx % len(STYLE_BATCH_INSTRUCTIONS)]
            sub_focus = sub_focuses[batch_idx % len(sub_focuses)]
            remaining = target_count - len(cat_sentences)
            req_count = min(BATCH_REQUEST_SIZE, max(remaining + 15, 35))

            batch_idx += 1
            print(
                f"  [BATCH {batch_idx}] Meminta ~{req_count} variasi kalimat menggunakan `{ACTIVE_MODEL}` "
                f"(terkumpul: {len(cat_sentences)}/{target_count})..."
            )
            generated = generate_batch_sentences(
                client=client,
                cat_cfg=cat_cfg,
                batch_num=batch_idx,
                count_needed=req_count,
                style_instruction=style_instr,
                sub_focus=sub_focus,
                kb_context=kb_context,
                existing_examples=cat_sentences,
            )

            added = 0
            for raw_item in generated:
                cleaned = clean_single_line(raw_item)
                norm = normalize_text(cleaned)
                if not cleaned or len(norm) < 4:
                    continue
                if norm in global_seen_norm:
                    continue
                global_seen_norm.add(norm)
                cat_sentences.append(cleaned)
                added += 1
                if len(cat_sentences) >= target_count:
                    break

            print(f"    -> +{added} kalimat unik baru diterima (total kategori `{label}`: {len(cat_sentences)}/{target_count}).")

            # Simpan progres per batch ke cache
            cache_file.write_text(
                json.dumps(
                    {
                        "kategori": label,
                        "model": ACTIVE_MODEL,
                        "count": len(cat_sentences),
                        "sentences": cat_sentences,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

            if len(cat_sentences) < target_count or idx < len(CATEGORIES_CONFIG):
                time.sleep(DELAY_SECONDS)

        if len(cat_sentences) < 150:
            raise RuntimeError(
                f"Kategori `{label}` baru mencapai {len(cat_sentences)} kalimat unik (< 150 minimum)."
            )

        rows_by_category[label] = cat_sentences[:target_count]
        print(f"  [SELESAI] Kategori `{label}` siap dengan {len(rows_by_category[label])} kalimat unik.\n")

    # Pembagian terstratifikasi 85% train / 15% test
    all_rows, train_rows, test_rows = stratified_split(rows_by_category, test_ratio=0.15, seed=RANDOM_SEED)

    full_csv_path = DATA_DIR / "dataset_tiket.csv"
    train_csv_path = DATA_DIR / "train_dataset.csv"
    test_csv_path = DATA_DIR / "test_eval.csv"

    save_csv(full_csv_path, all_rows)
    save_csv(train_csv_path, train_rows)
    save_csv(test_csv_path, test_rows)

    print("==========================================")
    print("RINGKASAN DATASET KLASIFIKASI CHAT WA")
    print("==========================================")
    print(f"Total dataset utuh (`data/dataset_tiket.csv`) : {len(all_rows):,} baris")
    print(f"Train dataset 85%  (`data/train_dataset.csv`) : {len(train_rows):,} baris ({len(train_rows)/len(all_rows)*100:.1f}%)")
    print(f"Test dataset 15%   (`data/test_eval.csv`)     : {len(test_rows):,} baris ({len(test_rows)/len(all_rows)*100:.1f}%)")
    print("\nDistribusi per kategori (Total | Train | Test):")
    full_counts = Counter(cat for _, cat in all_rows)
    train_counts = Counter(cat for _, cat in train_rows)
    test_counts = Counter(cat for _, cat in test_rows)
    for cat_cfg in CATEGORIES_CONFIG:
        lbl = cat_cfg["label"]
        print(f"  - {lbl:<22}: {full_counts[lbl]:>4} | {train_counts[lbl]:>4} | {test_counts[lbl]:>4}")


if __name__ == "__main__":
    main()
