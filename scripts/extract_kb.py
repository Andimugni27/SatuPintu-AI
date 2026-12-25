import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

BASE_DIR = Path(__file__).resolve().parent.parent
BAHAN_MENTAH_DIR = BASE_DIR / "bahan_mentah"
KB_DIR = BASE_DIR / "knowledge_base"
CACHE_DIR = BASE_DIR / "scripts" / ".extract_cache"

MODEL_NAME = "gemini-2.5-flash"
FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.5-flash", "gemini-2.5-flash-lite"]
ACTIVE_MODEL = MODEL_NAME
DELAY_SECONDS = 5

MIME_TYPES = {
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

BASE_EXTRACTION_PROMPT = """Anda adalah asisten penyusun basis pengetahuan (knowledge base) akademik Jurusan Teknik Informatika UIN Sunan Gunung Djati Bandung.

Tugas Anda adalah mengekstrak SELURUH isi dokumen/gambar terlampir menjadi format Markdown (.md) berbahasa Indonesia yang sangat rapi, lengkap, akurat, dan siap dijadikan knowledge base AI.

Ikuti aturan ekstraksi berikut secara ketat:
1. **Kelengkapan Substansi**: Ekstrak seluruh informasi penting secara utuh (ketentuan, persyaratan, tanggal/jadwal, kurikulum, mata kuliah, SKS, CPL/CPMK, SOP, nomor SK, tautan/menu layanan, kontak, dll.). Jangan meringkas secara berlebihan hingga menghilangkan detail faktual.
2. **Tabel -> Tabel Markdown**: Ubah seluruh tabel di dalam dokumen menjadi tabel GitHub-Flavored Markdown yang valid dan rapi (`| Kolom 1 | Kolom 2 |`). Pastikan tidak ada baris data yang terlewat.
3. **Diagram / Bagan Alir / Struktur Organisasi -> Langkah Bernomor atau Hierarki Terstruktur**:
   - Ubah setiap diagram alur (flowchart), prosedur, atau mekanisme kerja menjadi daftar **langkah bernomor** (`1.`, `2.`, `3.`, dst.) yang jelas urutannya beserta aktor/pihak yang terlibat.
   - Untuk bagan struktur organisasi, jabarkan urutan hierarki kepemimpinan secara bernomor/terstruktur lengkap dengan nama pejabat, gelar lengkap, jabatan, serta daftar anggota kelompok keahlian/unit.
4. **Gambar Daftar Dosen**: Ekstrak SETIAP profil dosen pada gambar secara lengkap tanpa ada yang terlewat, mencakup:
   - Nama lengkap beserta seluruh gelar akademik
   - Jabatan / posisi
   - Alamat email (jika tertera)
   - Bidang keahlian / *Research Interest* (jika tertera)
   Sajikan dalam tabel Markdown yang rapi sekaligus detail poin bila diperlukan.
5. **Kebersihan Format**:
   - Gunakan heading Markdown mulai dari level `###` untuk bab/subbagian di dalam dokumen (karena level `#` dan `##` akan digunakan oleh penggabung dokumen induk).
   - Hilangkan noise tata letak seperti nomor halaman berulang, header/footer halaman yang sama berulang-ulang, atau titik-titik daftar isi (`....... 12`).
   - JANGAN membungkus seluruh jawaban dengan blok kode ```markdown ... ``` dan JANGAN menambahkan kalimat pembuka/penutup percakapan (seperti "Berikut adalah hasil ekstraksi..."). Langsung tuliskan isi Markdown-nya.
"""

CONTINUATION_PROMPT_TEMPLATE = """Ekstraksi dokumen sebelumnya terhenti karena batas panjang token output tepat pada bagian akhir berikut:

---
{tail}
---

Lanjutkan ekstraksi dokumen yang sama ke format Markdown yang rapi TEPAT DARI kalimat/baris/tabel setelah bagian terakhir di atas sampai akhir dokumen selesai seluruhnya.
Aturan tetap sama:
- Tabel diubah menjadi tabel Markdown yang valid.
- Diagram/alur diubah menjadi langkah bernomor.
- Gunakan heading mulai dari `###`.
- JANGAN mengulang bagian yang sudah diekstrak di atas dan JANGAN menambahkan kalimat pengantar/penutup atau pembungkus ```markdown."""


# Definisi pemetaan sumber dokumen ke 6 file Markdown target di knowledge_base/
KB_TARGETS = [
    {
        "output_file": "akademik_kurikulum.md",
        "title": "Basis Pengetahuan Akademik dan Kurikulum",
        "description": (
            "Dokumen ini memuat informasi Kalender Akademik, Kurikulum Berbasis Outcome-Based Education (OBE), "
            "Petunjuk Teknis Merdeka Belajar Kampus Merdeka (MBKM), Pedoman Penggunaan Generative AI, "
            "serta catatan akademik dan kurikulum."
        ),
        "sources": [
            {
                "section_title": "Kalender Akademik Tahun Akademik 2026/2027",
                "path": BAHAN_MENTAH_DIR / "53693_SK_Kalender_Akademik_T_A__2026-2027_OK (2).pdf",
                "type": "multimodal",
                "extra_hint": (
                    "Pastikan seluruh jadwal, tanggal penting semester ganjil dan genap, masa pembayaran UKT/KRS, "
                    "perkuliahan, UTS, UAS, wisuda, serta ketetapan SK Rektor terekstrak lengkap dalam tabel Markdown."
                ),
            },
            {
                "section_title": "Kurikulum OBE 2022 (Tinjauan 2024)",
                "path": BAHAN_MENTAH_DIR / "Kurikulum OBE 2022 (Tinjauan 2024) Lengkap.pdf",
                "type": "multimodal",
                "extra_hint": (
                    "Ekstrak secara terstruktur identitas prodi, visi-misi, profil lulusan, CPL, Bahan Kajian, "
                    "struktur dan daftar lengkap mata kuliah per semester beserta kode MK, SKS, prasyarat, "
                    "mata kuliah pilihan kelompok keahlian (Kecerdasan Artifisial & Distributed Computing), "
                    "pemetaan CPL-MK, mekanisme asesmen/penilaian, konversi MBKM, dan manajemen pelaksanaan kurikulum. "
                    "Untuk tabel matriks pemetaan yang sangat panjang/berulang, sajikan secara ringkas namun tetap memuat "
                    "seluruh kode/nama MK, SKS, CPL/CPMK utama, dan bobot penilaian tanpa menghilangkan informasi inti."
                ),
            },
            {
                "section_title": "Petunjuk Teknis Merdeka Belajar Kampus Merdeka (MBKM)",
                "path": BAHAN_MENTAH_DIR / "PETUNJUK TEKNIS MERDEKA BELAJAR KAMPUS MERDEKA (MBKM).pdf",
                "type": "multimodal",
                "extra_hint": (
                    "Pastikan seluruh skema bentuk kegiatan pembelajaran MBKM, persyaratan mahasiswa, mekanisme pendaftaran, "
                    "konversi SKS/mata kuliah dalam tabel Markdown, serta alur pelaksanaan dalam langkah bernomor terekstrak utuh."
                ),
            },
            {
                "section_title": "Pedoman Penggunaan Generative AI (2026)",
                "path": BAHAN_MENTAH_DIR / "Pedoman_GenerativeAI_2026.pdf",
                "type": "multimodal",
                "extra_hint": (
                    "Ekstrak prinsip etika, batasan penggunaan Generative AI dalam perkuliahan/penelitian/tugas akhir, "
                    "aturan sitasi/deklarasi penggunaan AI, pelanggaran akademik, tabel panduan, serta alur kebijakan dalam langkah bernomor."
                ),
            },
            {
                "section_title": "Informasi Tambahan Akademik dan Kurikulum",
                "path": KB_DIR / "akademik_kurikulum.txt",
                "type": "text",
            },
        ],
    },
    {
        "output_file": "kp_tugas_akhir.md",
        "title": "Basis Pengetahuan Kerja Praktik (KP), Seminar Proposal, Tugas Akhir, dan Penelitian",
        "description": (
            "Dokumen ini memuat Petunjuk Teknis Kerja Praktik (KP), Seminar Proposal (Sempro), "
            "Tugas Akhir Skripsi, Tugas Akhir Artikel Ilmiah, serta Peta Jalan Penelitian dan PKM "
            "Program Studi Teknik Informatika."
        ),
        "sources": [
            {
                "section_title": "Petunjuk Teknis Kerja Praktik (KP)",
                "path": BAHAN_MENTAH_DIR / "PETUNJUK TEKNIS KERJA PRAKTIK (KP).pdf",
                "type": "multimodal",
                "extra_hint": (
                    "Ekstrak lengkap syarat KP, prosedur pengajuan tempat KP, pembimbingan, pelaksanaan, "
                    "sistematika laporan KP, seminar/penilaian KP (tabel komponen nilai), dan ubah seluruh diagram alur menjadi langkah bernomor."
                ),
            },
            {
                "section_title": "Petunjuk Teknis Seminar Proposal (Sempro)",
                "path": BAHAN_MENTAH_DIR / "PETUNJUK TEKNIS SEMINAR PROPOSAL (SEMPRO).pdf",
                "type": "multimodal",
                "extra_hint": (
                    "Ekstrak syarat pendaftaran Sempro, alur pengajuan dan pelaksanaan Sempro dalam langkah bernomor, "
                    "sistematika penulisan proposal, ketentuan pembimbing/penguji, dan tabel penilaian."
                ),
            },
            {
                "section_title": "Petunjuk Teknis Tugas Akhir Skripsi (TA Skripsi)",
                "path": BAHAN_MENTAH_DIR / "PETUNJUK TEKNIS TUGAS AKHIR SKRIPSI (TA SKRIPSI).pdf",
                "type": "multimodal",
                "extra_hint": (
                    "Ekstrak lengkap ketentuan Tugas Akhir jalur Skripsi, persyaratan akademik & administratif, "
                    "prosedur bimbingan, kolokium/munaqosyah dalam langkah bernomor, sistematika bab skripsi, aturan penulisan, dan rubrik/tabel penilaian."
                ),
            },
            {
                "section_title": "Petunjuk Teknis Tugas Akhir Artikel Ilmiah (TA Artikel Ilmiah)",
                "path": BAHAN_MENTAH_DIR / "PETUNJUK TEKNIS TUGAS AKHIR ARTIKEL ILMIAH (TA ARTIKEL ILMIAH).pdf",
                "type": "multimodal",
                "extra_hint": (
                    "Ekstrak lengkap ketentuan Tugas Akhir jalur Artikel Ilmiah/publikasi jurnal, kriteria akreditasi/indeksasi jurnal "
                    "(SINTA/Scopus), syarat pengajuan, alur verifikasi & sidang dalam langkah bernomor, serta tabel konversi/penilaian."
                ),
            },
            {
                "section_title": "Peta Jalan Penelitian dan Pengabdian kepada Masyarakat (PKM) PS Teknik Informatika",
                "path": BAHAN_MENTAH_DIR / "Peta Jalan Penelitian dan PKM PS TI V2.pdf",
                "type": "multimodal",
                "extra_hint": (
                    "Ekstrak fokus riset kelompok keahlian (Kecerdasan Artifisial & Distributed Computing), topik penelitian dan PKM per periode/tahap, "
                    "tabel roadmap/indikator capaian, serta diagram peta jalan menjadi tahapan bernomor yang terstruktur."
                ),
            },
        ],
    },
    {
        "output_file": "fasilitas_lab.md",
        "title": "Basis Pengetahuan Fasilitas dan SOP Laboratorium Informatika",
        "description": (
            "Dokumen ini memuat Standar Operasional Prosedur (SOP) penggunaan, peminjaman, praktikum, "
            "dan tata tertib Laboratorium Jurusan Teknik Informatika."
        ),
        "sources": [
            {
                "section_title": "Standar Operasional Prosedur (SOP) Laboratorium Informatika",
                "path": BAHAN_MENTAH_DIR / "SOP Lab IF V002.pdf",
                "type": "multimodal",
                "extra_hint": (
                    "Ekstrak seluruh daftar SOP laboratorium, tata tertib, prosedur peminjaman ruang/alat, pelaksanaan praktikum, "
                    "penanganan insiden/kerusakan, pihak penanggung jawab, tabel dokumen SOP, serta ubah semua flowchart SOP menjadi langkah bernomor."
                ),
            },
        ],
    },
    {
        "output_file": "informasi_jurusan.md",
        "title": "Basis Pengetahuan Informasi Jurusan Teknik Informatika",
        "description": (
            "Dokumen ini memuat daftar lengkap Dosen Jurusan Teknik Informatika, Struktur Organisasi Jurusan, "
            "Surat Keputusan Pembukaan Program Studi Magister Informatika, serta informasi tambahan jurusan."
        ),
        "sources": [
            {
                "section_title": "Daftar Dosen Jurusan Teknik Informatika (Bagian 1)",
                "path": BAHAN_MENTAH_DIR / "Dosen Informatika 1.png",
                "type": "multimodal",
                "extra_hint": (
                    "Ini adalah gambar direktori dosen bagian 1. Ekstrak SETIAP dosen yang tampil secara lengkap: "
                    "Nama Lengkap beserta Gelar, Jabatan, Email, dan seluruh tag Bidang Keahlian / Research Interest ke dalam tabel Markdown."
                ),
            },
            {
                "section_title": "Daftar Dosen Jurusan Teknik Informatika (Bagian 2)",
                "path": BAHAN_MENTAH_DIR / "Dosen Informatika 2.png",
                "type": "multimodal",
                "extra_hint": (
                    "Ini adalah gambar direktori dosen bagian 2. Ekstrak SETIAP dosen yang tampil secara lengkap: "
                    "Nama Lengkap beserta Gelar, Jabatan, Email, dan seluruh tag Bidang Keahlian / Research Interest ke dalam tabel Markdown."
                ),
            },
            {
                "section_title": "Daftar Dosen Jurusan Teknik Informatika (Bagian 3)",
                "path": BAHAN_MENTAH_DIR / "Dosen Informatika 3.png",
                "type": "multimodal",
                "extra_hint": (
                    "Ini adalah gambar direktori dosen bagian 3. Ekstrak SETIAP dosen yang tampil secara lengkap: "
                    "Nama Lengkap beserta Gelar, Jabatan, Email, dan seluruh tag Bidang Keahlian / Research Interest ke dalam tabel Markdown."
                ),
            },
            {
                "section_title": "Daftar Dosen Jurusan Teknik Informatika (Bagian 4)",
                "path": BAHAN_MENTAH_DIR / "Dosen Informatika 4.png",
                "type": "multimodal",
                "extra_hint": (
                    "Ini adalah gambar direktori dosen bagian 4. Ekstrak SETIAP dosen yang tampil secara lengkap: "
                    "Nama Lengkap beserta Gelar, Jabatan, Email, dan seluruh tag Bidang Keahlian / Research Interest ke dalam tabel Markdown."
                ),
            },
            {
                "section_title": "Daftar Dosen Jurusan Teknik Informatika (Bagian 5)",
                "path": BAHAN_MENTAH_DIR / "Dosen Informatika 5.png",
                "type": "multimodal",
                "extra_hint": (
                    "Ini adalah gambar direktori dosen bagian 5. Ekstrak SETIAP dosen yang tampil secara lengkap: "
                    "Nama Lengkap beserta Gelar, Jabatan, Email, dan seluruh tag Bidang Keahlian / Research Interest ke dalam tabel Markdown."
                ),
            },
            {
                "section_title": "Struktur Organisasi Jurusan Teknik Informatika",
                "path": BAHAN_MENTAH_DIR / "Struktur Organisasi Jurusan Informatika UIN Sunan Gunung Djati Bandung.png",
                "type": "multimodal",
                "extra_hint": (
                    "Ini adalah bagan Struktur Organisasi Jurusan Teknik Informatika UIN Sunan Gunung Djati Bandung. "
                    "Ubah bagan menjadi urutan hierarki bernomor yang jelas (mulai dari Ketua Jurusan, Sekretaris Jurusan, "
                    "Redaktur Website, Koordinator Laboratorium, hingga masing-masing Kelompok Keahlian beserta Ketua KK dan seluruh daftar anggotanya) "
                    "serta ringkas juga dalam tabel pejabat & keanggotaan kelompok keahlian dengan ejaan nama dan gelar yang sangat teliti."
                ),
            },
            {
                "section_title": "Surat Keputusan Izin Pembukaan Program Studi Magister Informatika",
                "path": BAHAN_MENTAH_DIR / "Surat-keputusan-magister-informatika.webp",
                "type": "multimodal",
                "extra_hint": (
                    "Ekstrak seluruh teks dan informasi resmi dari surat ini secara lengkap: instansi penerbit, nomor surat, lampiran, "
                    "hal, tanggal surat, tujuan surat, nomor Keputusan Menteri tentang izin pembukaan Program Studi Informatika Program Magister, "
                    "ketentuan pemenuhan standar/akreditasi, serta pejabat penandatangan."
                ),
            },
            {
                "section_title": "Informasi Tambahan (Bahan Mentah)",
                "path": BAHAN_MENTAH_DIR / "Informasi tambahan.txt",
                "type": "text",
            },
            {
                "section_title": "Informasi Tambahan Jurusan",
                "path": KB_DIR / "informasi_jurusan.txt",
                "type": "text",
            },
        ],
    },
    {
        "output_file": "layanan_administrasi.md",
        "title": "Basis Pengetahuan Layanan Administrasi",
        "description": (
            "Dokumen ini memuat daftar portal layanan web administrasi akademik Jurusan Teknik Informatika "
            "beserta panduan dan informasi layanan administrasi."
        ),
        "sources": [
            {
                "section_title": "Portal Layanan Web Administrasi Jurusan Informatika",
                "path": BAHAN_MENTAH_DIR / "layanan_web.png",
                "type": "multimodal",
                "extra_hint": (
                    "Ini adalah tangkapan layar halaman portal tautan layanan web jurusan (Linktree). "
                    "Ekstrak nama akun/identitas portal beserta seluruh daftar tombol/menu layanan administrasi secara berurutan "
                    "(langkah/daftar bernomor dan tabel deskripsi fungsi tiap menu layanan seperti pengumpulan laporan sementara, "
                    "layanan akademik fakultas, kolokium, penilaian IbTiTah, berkas persyaratan ijazah, persyaratan seminar & sidang, "
                    "cek similarity, form IbTiTah/seminar/sidang, dan manual mahasiswa IF)."
                ),
            },
            {
                "section_title": "Informasi Layanan Administrasi",
                "path": KB_DIR / "layanan_administrasi.txt",
                "type": "text",
            },
        ],
    },
    {
        "output_file": "dukungan_it_sakti.md",
        "title": "Basis Pengetahuan Dukungan IT dan Sistem Akademik (SAKTI)",
        "description": (
            "Dokumen ini memuat panduan dan informasi terkait layanan dukungan TI serta sistem informasi akademik (SAKTI)."
        ),
        "sources": [
            {
                "section_title": "Panduan dan Dukungan IT / SAKTI",
                "path": KB_DIR / "dukungan_it_sakti.txt",
                "type": "text",
            },
        ],
    },
]


def strip_outer_markdown_fence(text: str) -> str:
    """Membersihkan blok ```markdown terluar jika model tetap menyertakannya."""
    cleaned = text.strip()
    fence_pattern = re.compile(r"^```(?:markdown|md)?\s*\n(.*?)\n```\s*$", re.DOTALL | re.IGNORECASE)
    match = fence_pattern.match(cleaned)
    if match:
        cleaned = match.group(1).strip()
    return cleaned


def get_cache_path(file_path: Path) -> Path:
    stat = file_path.stat()
    fingerprint = f"{file_path.name}|{stat.st_size}|{int(stat.st_mtime)}"
    digest = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()[:12]
    safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", file_path.stem)[:60]
    return CACHE_DIR / f"{safe_stem}_{digest}.json"


def read_text_file(file_path: Path) -> str:
    if not file_path.exists():
        print(f"  [PERINGATAN] File teks tidak ditemukan: {file_path}")
        return ""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return file_path.read_text(encoding=encoding).strip()
        except UnicodeDecodeError:
            continue
    return file_path.read_bytes().decode("utf-8", errors="replace").strip()


def wait_until_file_active(client: genai.Client, uploaded_file):
    while getattr(uploaded_file, "state", None) and getattr(uploaded_file.state, "name", "") == "PROCESSING":
        print("    File masih diproses di server Gemini (PROCESSING), menunggu 3 detik...")
        time.sleep(3)
        uploaded_file = client.files.get(name=uploaded_file.name)

    state_name = getattr(getattr(uploaded_file, "state", None), "name", "")
    if state_name == "FAILED":
        raise RuntimeError(f"Pemrosesan file di Gemini API gagal (state=FAILED): {uploaded_file.name}")
    return uploaded_file


USE_THINKING_BUDGET = True


def generate_with_retry(client: genai.Client, contents: list, max_retries: int = 2) -> tuple[str, str]:
    """
    Memanggil generate_content_stream secara streaming agar tidak terkena HTTP read timeout
    pada dokumen besar (100+ halaman) serta menampilkan progres karakter secara real-time.
    Mengembalikan tuple (full_text, finish_reason).
    """
    global ACTIVE_MODEL, USE_THINKING_BUDGET
    candidate_models = [ACTIVE_MODEL] + [m for m in FALLBACK_MODELS if m != ACTIVE_MODEL]

    for model_id in candidate_models:
        for attempt in range(1, max_retries + 1):
            chunks_text: list[str] = []
            total_chars = 0
            next_milestone = 8000
            last_finish_reason = ""

            config_kwargs = {
                "temperature": 0.1,
                "max_output_tokens": 65536,
            }
            if USE_THINKING_BUDGET:
                config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=1024)
            config = types.GenerateContentConfig(**config_kwargs)

            try:
                stream = client.models.generate_content_stream(
                    model=model_id,
                    contents=contents,
                    config=config,
                )
                for chunk in stream:
                    if ACTIVE_MODEL != model_id:
                        print(f"    [MODEL] Beralih menggunakan model aktif: `{model_id}`")
                        ACTIVE_MODEL = model_id
                    piece = getattr(chunk, "text", None) or ""
                    if piece:
                        chunks_text.append(piece)
                        total_chars += len(piece)
                        if total_chars >= next_milestone:
                            print(f"    ... streaming ({total_chars:,} karakter diterima)")
                            next_milestone += 8000
                    if getattr(chunk, "candidates", None):
                        fr = getattr(chunk.candidates[0], "finish_reason", None)
                        if fr:
                            last_finish_reason = str(fr)

                return "".join(chunks_text), last_finish_reason

            except Exception as exc:
                err_msg = str(exc)
                err_upper = err_msg.upper()

                # Jika stream terputus di tengah jalan setelah menerima cukup banyak teks, lanjutkan lewat mekanisme continuation
                if total_chars >= 5000:
                    print(
                        f"    [INFO STREAM] Koneksi stream terputus setelah {total_chars:,} karakter "
                        f"({err_msg[:100]}). Melanjutkan sisa dokumen..."
                    )
                    return "".join(chunks_text), "MAX_TOKENS"

                # Jika model menolak parameter thinking_budget (400 INVALID_ARGUMENT), matikan thinking_budget dan ulangi segera
                if USE_THINKING_BUDGET and ("400" in err_upper or "INVALID_ARGUMENT" in err_upper) and "THINKING" in err_upper:
                    print(f"    [INFO CONFIG] Model `{model_id}` tidak menerima thinking_budget, mengulangi tanpa thinking_budget...")
                    USE_THINKING_BUDGET = False
                    continue

                # Jika model tidak tersedia untuk akun baru (404 NOT_FOUND), fallback ke model generasi terbaru
                if "404" in err_upper or "NOT_FOUND" in err_upper or "NO LONGER AVAILABLE" in err_upper:
                    print(
                        f"    [PERINGATAN MODEL] Model `{model_id}` mengembalikan 404/tidak tersedia untuk API key ini "
                        f"({err_msg[:140]}). Mencoba model fallback berikutnya..."
                    )
                    break

                is_retryable = any(
                    code in err_upper
                    for code in (
                        "429",
                        "RESOURCE_EXHAUSTED",
                        "500",
                        "502",
                        "503",
                        "504",
                        "UNAVAILABLE",
                        "DEADLINE",
                        "TIMEOUT",
                        "CONNECTION",
                    )
                )
                if not is_retryable:
                    raise
                if attempt == max_retries or "PERDAY" in err_upper.replace("_", "").replace(" ", ""):
                    if model_id != candidate_models[-1]:
                        print(
                            f"    [PERINGATAN KUOTA] Kuota/retry pada `{model_id}` tercapai ({err_msg[:120]}). "
                            f"Mencoba model fallback berikutnya..."
                        )
                        break
                    raise
                wait_time = 12 * attempt
                print(
                    f"    [RETRY {attempt}/{max_retries}] Kendala sementara pada `{model_id}` "
                    f"({err_msg[:120]}). Menunggu {wait_time} detik..."
                )
                time.sleep(wait_time)

    raise RuntimeError("Seluruh kandidat model Gemini gagal dipanggil.")


def extract_multimodal_file(
    client: genai.Client,
    file_path: Path,
    extra_hint: str = "",
    use_cache: bool = True,
) -> tuple[str, bool]:
    """
    Mengunggah PDF/gambar via client.files.upload dan mengekstraknya menggunakan gemini-2.5-flash.
    Mengembalikan tuple (markdown_text, used_api_call).
    """
    if not file_path.exists():
        raise FileNotFoundError(f"File sumber tidak ditemukan: {file_path}")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = get_cache_path(file_path)
    if use_cache and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("markdown", "").strip():
            print(f"  [CACHE] Menggunakan hasil ekstraksi tersimpan untuk: {file_path.name}")
            return cached["markdown"], False

    ext = file_path.suffix.lower()
    mime_type = MIME_TYPES.get(ext)
    if not mime_type:
        raise ValueError(f"Ekstensi file belum didukung untuk upload multimodal: {file_path.name}")

    print(f"  [UPLOAD] Mengunggah ke Gemini Files API: {file_path.name} ({mime_type})...")
    with open(file_path, "rb") as f:
        uploaded_file = client.files.upload(
            file=f,
            config=types.UploadFileConfig(
                mime_type=mime_type,
                display_name=file_path.name,
            ),
        )

    try:
        uploaded_file = wait_until_file_active(client, uploaded_file)

        prompt = BASE_EXTRACTION_PROMPT
        if extra_hint:
            prompt += f"\nInstruksi khusus untuk dokumen `{file_path.name}`:\n{extra_hint}\n"

        print(f"  [EXTRACT] Mengekstrak konten dengan {ACTIVE_MODEL}: {file_path.name}...")
        text_part, finish_reason = generate_with_retry(client, [uploaded_file, prompt])
        collected_parts = [strip_outer_markdown_fence(text_part)]

        # Antisipasi dokumen sangat panjang yang menyentuh MAX_TOKENS
        max_continuations = 3
        continuation_idx = 0
        while continuation_idx < max_continuations:
            if "MAX_TOKENS" not in (finish_reason or "").upper():
                break

            continuation_idx += 1
            tail_snippet = collected_parts[-1][-1500:]
            print(
                f"    [LANJUTAN {continuation_idx}/{max_continuations}] Output menyentuh MAX_TOKENS, "
                f"menunggu {DELAY_SECONDS} detik lalu melanjutkan ekstraksi..."
            )
            time.sleep(DELAY_SECONDS)
            cont_prompt = CONTINUATION_PROMPT_TEMPLATE.format(tail=tail_snippet)
            next_raw, finish_reason = generate_with_retry(client, [uploaded_file, cont_prompt])
            next_part = strip_outer_markdown_fence(next_raw)
            if not next_part:
                break
            collected_parts.append(next_part)

        full_markdown = "\n\n".join(part for part in collected_parts if part).strip()
        if not full_markdown:
            raise RuntimeError(f"Hasil ekstraksi kosong untuk file: {file_path.name}")

        cache_path.write_text(
            json.dumps(
                {
                    "source_file": file_path.name,
                    "model": ACTIVE_MODEL,
                    "markdown": full_markdown,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"  [SELESAI] {file_path.name} ({len(full_markdown):,} karakter diekstrak).")
        return full_markdown, True

    finally:
        try:
            client.files.delete(name=uploaded_file.name)
        except Exception:
            pass


def check_unmapped_raw_files():
    mapped_paths = {
        src["path"].resolve()
        for target in KB_TARGETS
        for src in target["sources"]
        if src["path"].exists()
    }
    if not BAHAN_MENTAH_DIR.exists():
        return
    unmapped = [
        p for p in sorted(BAHAN_MENTAH_DIR.iterdir())
        if p.is_file() and p.resolve() not in mapped_paths
    ]
    if unmapped:
        print("[PERINGATAN] Ada file di bahan_mentah/ yang belum dipetakan:")
        for p in unmapped:
            print(f"  - {p.name}")


def main():
    parser = argparse.ArgumentParser(description="Ekstraksi multimodal bahan_mentah/ ke knowledge_base/*.md")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Abaikan cache dan ekstrak ulang seluruh dokumen PDF/gambar melalui Gemini API.",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="Tampilkan daftar model Gemini yang tersedia untuk GEMINI_API_KEY saat ini.",
    )
    args = parser.parse_args()

    # Konfigurasi stdout UTF-8 dan line_buffering di Windows agar log real-time dan karakter khusus tidak error
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

    load_dotenv(BASE_DIR / ".env")
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("ERROR: GEMINI_API_KEY tidak ditemukan atau kosong di file .env", file=sys.stderr)
        sys.exit(1)

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            client_args={"timeout": 90.0},
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )

    if args.list_models:
        for m in client.models.list():
            actions = getattr(m, "supported_actions", None) or []
            if not actions or "generateContent" in actions:
                print(f"{m.name} | {getattr(m, 'display_name', '')} | {actions}")
        return

    KB_DIR.mkdir(parents=True, exist_ok=True)
    check_unmapped_raw_files()

    # Hitung total file multimodal untuk penjadwalan jeda 5 detik antar-file
    all_multimodal_sources = [
        src
        for target in KB_TARGETS
        for src in target["sources"]
        if src["type"] == "multimodal"
    ]
    total_multimodal = len(all_multimodal_sources)
    processed_multimodal = 0

    print(f"Memulai proses ekstraksi basis pengetahuan menggunakan model `{MODEL_NAME}`...")
    print(f"Total file multimodal (PDF/Gambar): {total_multimodal} file.\n")

    for target in KB_TARGETS:
        output_path = KB_DIR / target["output_file"]
        print(f"=== Menyusun {target['output_file']} ===")

        doc_lines = [
            f"# {target['title']}",
            "",
            target["description"],
            "",
        ]

        included_sections = 0

        for src in target["sources"]:
            src_path: Path = src["path"]
            section_title: str = src["section_title"]
            src_type: str = src["type"]

            if src_type == "multimodal":
                processed_multimodal += 1
                print(f"[{processed_multimodal}/{total_multimodal}] Memproses: {src_path.name}")
                extracted_md, used_api = extract_multimodal_file(
                    client=client,
                    file_path=src_path,
                    extra_hint=src.get("extra_hint", ""),
                    use_cache=not args.force,
                )
                doc_lines.extend(
                    [
                        "---",
                        "",
                        f"## {section_title}",
                        "",
                        f"*Sumber dokumen: `{src_path.name}`*",
                        "",
                        extracted_md,
                        "",
                    ]
                )
                included_sections += 1

                # Jeda 5 detik antar-file setelah pemanggilan API agar tidak terkena limit API
                if used_api and processed_multimodal < total_multimodal:
                    print(f"  [JEDA] Menunggu {DELAY_SECONDS} detik sebelum memproses file berikutnya...\n")
                    time.sleep(DELAY_SECONDS)

            elif src_type == "text":
                text_content = read_text_file(src_path)
                if text_content:
                    print(f"  [TEKS] Menggabungkan isi `{src_path.name}` ({len(text_content):,} karakter).")
                    doc_lines.extend(
                        [
                            "---",
                            "",
                            f"## {section_title}",
                            "",
                            f"*Sumber catatan: `{src_path.name}`*",
                            "",
                            text_content,
                            "",
                        ]
                    )
                    included_sections += 1
                else:
                    print(f"  [INFO] File teks `{src_path.name}` saat ini kosong (0 byte), dilewati tanpa menghapus file aslinya.")

        if included_sections == 0:
            doc_lines.extend(
                [
                    "---",
                    "",
                    "*Catatan: File sumber (`dukungan_it_sakti.txt`) saat ini belum memiliki isi (0 byte). "
                    "Silakan isi file sumber tersebut dan jalankan kembali `scripts/extract_kb.py` untuk memperbarui bagian ini.*",
                    "",
                ]
            )

        final_content = "\n".join(doc_lines).strip() + "\n"
        output_path.write_text(final_content, encoding="utf-8")
        print(f"--> Berhasil menyimpan `{output_path.relative_to(BASE_DIR)}` ({len(final_content):,} karakter).\n")

    print("Seluruh proses ekstraksi dan penggabungan 6 file basis pengetahuan selesai!")


if __name__ == "__main__":
    main()
