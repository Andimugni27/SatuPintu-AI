import os
import re
import time
from pathlib import Path
from typing import Any

import torch
from dotenv import load_dotenv
from google import genai
from google.genai import types
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.ticket_manager import TicketManager, ticket_manager

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models" / "model_indobert_satupintu"
KB_DIR = BASE_DIR / "knowledge_base"

load_dotenv(BASE_DIR / ".env")

HIGH_CONFIDENCE_THRESHOLD = 0.70
MIN_RAG_CONFIDENCE_THRESHOLD = 0.45
ESCALATION_SENTINEL = "[ESKALASI_DATA_TIDAK_ADA]"
SOFTMAX_TEMPERATURE = 1.2
MAX_SEQ_LENGTH = 128

# Prioritas model Gemini untuk RAG (gemini-3.5-flash utama, dengan fast-failover ke flash-lite & hydrogen)
RAG_CANDIDATE_MODELS = [
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
]

# Pemetaan 6 Kategori Layanan -> Unit Tujuan, SLA, dan File Knowledge Base (.md)
SERVICE_ROUTING: dict[str, dict[str, str]] = {
    "akademik_kurikulum": {
        "display_name": "Akademik & Kurikulum",
        "unit_tujuan": "Bagian Akademik & Prodi Teknik Informatika",
        "sla": "1 x 24 Jam Kerja",
        "kb_file": "akademik_kurikulum.md",
    },
    "kp_tugas_akhir": {
        "display_name": "Kerja Praktik & Tugas Akhir",
        "unit_tujuan": "Koordinator KP, Tugas Akhir & Kelompok Keahlian",
        "sla": "2 x 24 Jam Kerja",
        "kb_file": "kp_tugas_akhir.md",
    },
    "fasilitas_lab": {
        "display_name": "Fasilitas & SOP Laboratorium",
        "unit_tujuan": "Koordinator & Laboran Laboratorium Informatika",
        "sla": "Maks. 4 Jam Kerja",
        "kb_file": "fasilitas_lab.md",
    },
    "informasi_jurusan": {
        "display_name": "Informasi Jurusan & Dosen",
        "unit_tujuan": "Sekretariat Jurusan Teknik Informatika",
        "sla": "1 x 24 Jam Kerja",
        "kb_file": "informasi_jurusan.md",
    },
    "layanan_administrasi": {
        "display_name": "Layanan Administrasi Akademik",
        "unit_tujuan": "Staf Administrasi Jurusan & Fakultas Sains dan Teknologi",
        "sla": "1 x 24 Jam Kerja",
        "kb_file": "layanan_administrasi.md",
    },
    "dukungan_it_sakti": {
        "display_name": "Dukungan IT & Sistem SAKTI",
        "unit_tujuan": "Helpdesk TI Jurusan & PTIPD UIN SGD Bandung",
        "sla": "Maks. 4 Jam Kerja",
        "kb_file": "dukungan_it_sakti.md",
    },
}

# Daftar singkatan umum kampus & chat WA Indonesia agar tidak salah terdeteksi sebagai gibberish
KNOWN_ABBREVIATIONS = {
    "krs", "pkrs", "sks", "ipk", "ips", "ukt", "khs", "kk", "kp", "ta", "if",
    "fst", "uin", "sgd", "mbkm", "cpl", "cpmk", "rps", "sop", "llm", "nlp",
    "gpu", "cpu", "pc", "it", "ti", "ai", "dc", "vr", "ar", "s1", "s2", "s3",
    "yg", "gk", "ga", "blm", "kpn", "dmn", "gmn", "sy", "mhs", "smt", "mk",
    "bgt", "udh", "sdh", "krn", "utk", "jdwl", "dr", "sm", "tp", "kl", "lg",
    "bs", "jg", "trs", "bwt", "dgn", "pd", "stlh", "blh", "msh", "tdk", "jgn",
    "plg", "brp", "spt", "tsb", "dll", "dsb", "dst", "wr", "wb", "asslmkm",
    "aslmkm", "ptipd", "skpi", "skck", "stnk", "cpns", "snbp", "snbt", "cbt",
    "npm", "nim", "nip", "nik", "ktp", "ktm", "loa", "imrad", "ieee", "rgb",
    "pdf", "csv", "html", "css", "sql", "php", "sso", "otp", "lms", "kkn",
    "kknt", "pbak", "uts", "uas", "pmb", "opa", "phd", "mt", "st", "mkom",
}

KEYBOARD_SMASH_PATTERNS = (
    "asdf", "sdfg", "dfgh", "fghj", "ghjk", "hjkl",
    "qwer", "werty", "ertyu", "rtyui", "tyuio", "yuiop",
    "zxcv", "xcvb", "cvbn", "vbnm",
    "lkjh", "kjhg", "jhgf", "hgfd", "gfds", "fdsa",
    "poiu", "oiuy", "iuyt", "uytr", "ytre", "trew", "rewq",
    "mnbv", "nbvc", "bvcx", "vcxz",
)

LAUGH_OR_FILLER_RE = re.compile(
    r"^(?:w+k+|k+w+|h+[aiueo]+|x+i+|c+k+|h+m+|z+|p+|a+|i+|u+|e+|o+|l+o+l+|b+r+u+h+|n+y+a+)+$",
    re.IGNORECASE,
)


def detect_gibberish_layer1(message: str) -> tuple[bool, str]:
    """
    Lapis 1 (Anti-Ngawur / Rule-Based):
    Mendeteksi pesan terlalu pendek (< 3 huruf), hanya simbol/angka, tawa/filler saja (wkwkwk, p),
    atau ketikan acak keyboard smash (asdfghjkl).
    """
    cleaned = " ".join((message or "").strip().split())
    letters = re.findall(r"[A-Za-z]", cleaned)

    # 1. Terlalu pendek (< 3 huruf) atau hanya simbol/angka
    if len(letters) < 3:
        return True, "Pesan terlalu pendek (< 3 huruf) atau hanya berisi angka/simbol."

    # 2. Hanya 1 huruf berulang (misal: "pppppp", "aaaaaaa")
    if len(set(ch.lower() for ch in letters)) == 1:
        return True, "Pesan hanya berisi pengulangan satu huruf."

    alpha_words = re.findall(r"[A-Za-z]+", cleaned.lower())
    if not alpha_words:
        return True, "Tidak ditemukan kata bermakna."

    # 3. Seluruh kata hanya berisi tawa / ping / gumaman (misal: "wkwkwk", "hahaha", "wkwk p")
    if all(LAUGH_OR_FILLER_RE.match(w) for w in alpha_words):
        return True, "Pesan hanya berisi ekspresi tawa atau filler tanpa pertanyaan."

    # 4. Deteksi keyboard smash & ketikan konsonan acak
    gibberish_word_count = 0
    for w in alpha_words:
        if w in KNOWN_ABBREVIATIONS:
            continue
        if LAUGH_OR_FILLER_RE.match(w):
            gibberish_word_count += 1
            continue
        if any(pat in w for pat in KEYBOARD_SMASH_PATTERNS):
            gibberish_word_count += 1
            continue
        # Kata panjang tanpa huruf vokal sama sekali atau >= 5 konsonan beruntun
        has_vowel = bool(re.search(r"[aiueo]", w))
        if (len(w) >= 4 and not has_vowel) or bool(re.search(r"[bcdfghjklmnpqrstvwxyz]{5,}", w)):
            gibberish_word_count += 1
            continue
        # Pengulangan karakter berlebih di kata acak (misal: "jjjjkkkk")
        if len(w) >= 6 and len(set(w)) <= 2:
            gibberish_word_count += 1

    if gibberish_word_count / len(alpha_words) >= 0.5:
        return True, "Terdeteksi ketikan acak (gibberish / keyboard smash)."

    return False, ""


class SatuPintuNLPEngine:
    """Engine NLP Filter 3 Lapis: Rule-Based -> IndoBERT (CPU) -> Routing, Gemini RAG & Eskalasi."""

    def __init__(
        self,
        model_dir: Path = MODEL_DIR,
        kb_dir: Path = KB_DIR,
        tickets: TicketManager = ticket_manager,
    ) -> None:
        self.model_dir = model_dir
        self.kb_dir = kb_dir
        self.tickets = tickets
        self.device = torch.device("cpu")

        if not self.model_dir.exists():
            raise FileNotFoundError(f"Direktori model IndoBERT tidak ditemukan: {self.model_dir}")

        print(f"[NLP Engine] Memuat model IndoBERT dari `{self.model_dir}` pada device `{self.device}`...")
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir))
        self.model.to(self.device)
        self.model.eval()

        raw_id2label = getattr(self.model.config, "id2label", {}) or {}
        self.id2label: dict[int, str] = {int(k): str(v) for k, v in raw_id2label.items()}
        print(f"[NLP Engine] Model siap! Kategori terdaftar ({len(self.id2label)}): {list(self.id2label.values())}")

        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.gemini_client = (
            genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(
                    client_args={"timeout": 14.0},
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
            if api_key
            else None
        )
        self.active_rag_model = RAG_CANDIDATE_MODELS[0]

    def _read_kb_markdown(self, kb_filename: str) -> str:
        """Membaca file .md basis pengetahuan secara langsung dari disk (tanpa cache memori lama)."""
        path = self.kb_dir / kb_filename
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8").strip()

    def classify_indobert(self, text: str) -> dict[str, Any]:
        """Menjalankan inferensi IndoBERT pada CPU dan mengembalikan distribusi probabilitas 8 kelas."""
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=MAX_SEQ_LENGTH,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits / SOFTMAX_TEMPERATURE, dim=-1).squeeze(0).cpu().tolist()

        ranked = sorted(enumerate(probs), key=lambda x: x[1], reverse=True)
        best_idx, best_prob = ranked[0]
        best_label = self.id2label.get(best_idx, str(best_idx))

        all_scores = [
            {
                "kategori": self.id2label.get(idx, str(idx)),
                "confidence": round(float(prob), 4),
                "confidence_pct": round(float(prob) * 100.0, 2),
            }
            for idx, prob in ranked
        ]

        return {
            "kategori": best_label,
            "confidence": float(best_prob),
            "confidence_pct": round(float(best_prob) * 100.0, 2),
            "top_predictions": all_scores[:3],
            "all_scores": all_scores,
        }

    def _build_greeting_reply(self) -> str:
        return (
            "Wa'alaikumussalam / Halo Kak! 👋 Selamat datang di *SatuPintu AI*, asisten layanan terpadu "
            "*Jurusan Teknik Informatika UIN Sunan Gunung Djati Bandung*.\n\n"
            "Saya siap membantu menjawab pertanyaan Kakak seputar *6 layanan utama* berikut:\n"
            "1. 📚 *Akademik & Kurikulum* (Kalender Akademik, KRS, Kurikulum OBE 147 SKS, MBKM, Pedoman GenAI)\n"
            "2. 🎓 *Kerja Praktik & Tugas Akhir* (Juknis KP, Sempro, Skripsi, TA Artikel Ilmiah, Peta Jalan Riset)\n"
            "3. 💻 *Fasilitas & Laboratorium* (SOP Lab, Reservasi Praktikum SIRARU, Peminjaman Lab Riset & ASET)\n"
            "4. 🏛️ *Informasi Jurusan* (Profil & Email Dosen, Kelompok Keahlian, Struktur Organisasi, Prodi S2)\n"
            "5. 📄 *Layanan Administrasi* (Portal `@muinnusa`, Form IbTiTah, Cek Similarity, Syarat Sidang & Ijazah)\n"
            "6. 🛠️ *Dukungan IT & SAKTI* (Kendala Login SAKTI/SSO, Sinkronisasi UKT/KRS, Digilib, Helpdesk PTIPD)\n\n"
            "Silakan tuliskan pertanyaan atau kendala yang ingin ditanyakan ya Kak! 😊"
        )

    def _build_out_of_scope_reply(self) -> str:
        return (
            "Mohon maaf Kak 🙏, layanan *SatuPintu AI* khusus melayani informasi dan bantuan tiket terkait "
            "*akademik, kurikulum, KP/Tugas Akhir, laboratorium, administrasi, serta kendala sistem akademik (SAKTI)* "
            "di lingkungan *Jurusan Teknik Informatika UIN Sunan Gunung Djati Bandung*.\n\n"
            "Apabila Kakak memiliki pertanyaan terkait 6 layanan jurusan tersebut, silakan sampaikan kembali ya! 😊"
        )

    def _build_gibberish_reply(self) -> str:
        return (
            "Halo Kak! Mohon maaf, pesan yang Kakak kirimkan terlalu singkat atau belum dapat kami pahami. 🙏\n\n"
            "Silakan ketikkan pertanyaan atau kendala Kakak dengan kalimat yang jelas "
            "(contoh: *\"Min kapan jadwal UTS semester ganjil?\"* atau *\"Apa saja syarat daftar Sempro?\"*) "
            "agar *SatuPintu AI* dapat membantu dengan tepat."
        )

    def _build_escalation_reply(
        self,
        ticket: dict[str, Any],
    ) -> str:
        return (
            "Terima kasih telah menghubungi *SatuPintu AI* 🙏.\n\n"
            "Agar informasi yang diberikan benar-benar akurat, pesan Kakak memerlukan peninjauan lebih lanjut "
            "dan telah kami teruskan langsung ke *Admin Manusia / Unit Terkait*.\n\n"
            f"🎫 *Nomor Tiket*: `{ticket['ticket_id']}`\n"
            f"🏢 *Unit Tujuan*: {ticket['unit_tujuan']}\n"
            f"⏱️ *Estimasi SLA*: {ticket['sla']}\n"
            f"📌 *Status*: `{ticket['status']}`\n\n"
            "Mohon menunggu tindak lanjut dari petugas kami sesuai estimasi SLA di atas ya Kak. Terima kasih!"
        )

    def _generate_rag_answer(
        self,
        user_message: str,
        category: str,
        routing_info: dict[str, str],
        kb_markdown: str,
    ) -> tuple[str, str]:
        """
        Menyusun jawaban WhatsApp ramah & ringkas hanya berdasarkan isi file .md knowledge_base/
        menggunakan Gemini API. Mengembalikan (jawaban_wa, model_yang_dipakai).
        """
        if not self.gemini_client:
            raise RuntimeError("GEMINI_API_KEY belum dikonfigurasi di .env")

        prompt = f"""Anda adalah *SatuPintu AI*, asisten WhatsApp resmi layanan mahasiswa Jurusan Teknik Informatika UIN Sunan Gunung Djati Bandung.

TUGAS ANDA:
Periksa secara teliti apakah jawaban faktual yang diminta pada **PERTANYAAN MAHASISWA** tersedia secara eksplisit di dalam **DOKUMEN BASIS PENGETAHUAN** di bawah ini.

ATURAN VERIFIKASI KETERSEDIAAN DATA & GROUNDED RAG (SANGAT KETAT):
1. **Jika jawabannya TIDAK ADA secara eksplisit di dalam dokumen** — misalnya mahasiswa meminta kisi-kisi/bocoran pertanyaan dosen/seminar/sidang, jadwal pribadi dosen, status berkas personal yang tidak tertulis di dokumen, atau topik/detail yang tidak dimuat dalam dokumen (JANGAN mengarang, JANGAN menebak, dan JANGAN menyusun tips/kisi-kisi sendiri dari kalimat umum!) — maka Anda **WAJIB** membalas **PERSIS HANYA DENGAN KODE BERIKUT** tanpa tambahan kata apa pun:
{ESCALATION_SENTINEL}
2. **Jika jawaban faktualnya TERSEDIA secara eksplisit di dalam dokumen** (misalnya daftar nama dosen & Ketua/Anggota Kelompok Keahlian, struktur organisasi, syarat SKS/IPK, prosedur pendaftaran, komponen bobot penilaian, tanggal kalender akademik, daftar menu layanan, SOP lab, dsb.):
   - Tulis jawaban dalam gaya pesan WhatsApp Bahasa Indonesia yang ramah, sopan, ringkas, dan akurat 100% sesuai isi dokumen.
   - Gunakan format tebal satu bintang `*teks*` khas WhatsApp (bukan dua bintang `**`) serta poin/penomoran rapi bila menyebutkan daftar.
   - DILARANG menyertakan kode `{ESCALATION_SENTINEL}` dan DILARANG menulis nomor tiket di isi jawaban (nomor tiket akan ditambahkan otomatis oleh sistem).

KATEGORI TERDETEKSI: `{category}` ({routing_info['display_name']})
UNIT LAYANAN: {routing_info['unit_tujuan']}

PERTANYAAN MAHASISWA:
"{user_message}"

DOKUMEN BASIS PENGETAHUAN (`{routing_info['kb_file']}`):
=== MULAI DOKUMEN ===
{kb_markdown}
=== AKHIR DOKUMEN ===
"""

        models_order = [self.active_rag_model] + [
            m for m in RAG_CANDIDATE_MODELS if m != self.active_rag_model
        ]

        last_err: Exception | None = None
        for model_id in models_order:
            use_thinking_cfg = "3.5-flash" in model_id
            for _ in range(2):
                try:
                    cfg_kwargs: dict[str, Any] = {
                        "temperature": 0.15,
                        "max_output_tokens": 4096,
                    }
                    if use_thinking_cfg:
                        cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=256)

                    response = self.gemini_client.models.generate_content(
                        model=model_id,
                        contents=prompt,
                        config=types.GenerateContentConfig(**cfg_kwargs),
                    )
                    answer_text = (response.text or "").strip()
                    if answer_text:
                        self.active_rag_model = model_id
                        return answer_text, model_id
                    break
                except Exception as exc:
                    last_err = exc
                    err_upper = str(exc).upper()
                    if use_thinking_cfg and ("400" in err_upper or "INVALID_ARGUMENT" in err_upper):
                        use_thinking_cfg = False
                        continue
                    # Langsung fast-failover ke model kandidat berikutnya agar chat responsif
                    break

        raise RuntimeError(f"Gagal memanggil Gemini RAG API: {last_err}")

    def process_message(self, sender: str, message: str) -> dict[str, Any]:
        """Memproses pesan masuk melalui arsitektur Filter 3 Lapis SatuPintu AI."""
        t_start = time.perf_counter()
        raw_msg = (message or "").strip()
        clean_sender = (sender or "Mahasiswa").strip() or "Mahasiswa"

        # =====================================================================
        # LAPIS 1: Filter Anti-Ngawur (Rule-Based) — Tanpa Tiket
        # =====================================================================
        is_gibberish, reason = detect_gibberish_layer1(raw_msg)
        if is_gibberish:
            latency_ms = round((time.perf_counter() - t_start) * 1000, 1)
            return {
                "reply": self._build_gibberish_reply(),
                "layer": 1,
                "layer_name": "Lapis 1 - Filter Anti-Ngawur (Rule-Based)",
                "filter_reason": reason,
                "category": "tidak_valid",
                "confidence": 0.0,
                "confidence_pct": 0.0,
                "top_predictions": [],
                "ticket_created": False,
                "ticket": None,
                "rag_model": None,
                "latency_ms": latency_ms,
            }

        # =====================================================================
        # LAPIS 2: Klasifikasi IndoBERT (CPU) + Filter Sapaan & Di Luar Cakupan
        # =====================================================================
        clf = self.classify_indobert(raw_msg)
        category: str = clf["kategori"]
        confidence: float = clf["confidence"]
        confidence_pct: float = clf["confidence_pct"]
        top_preds = clf["top_predictions"]

        if confidence >= HIGH_CONFIDENCE_THRESHOLD and category == "sapaan":
            latency_ms = round((time.perf_counter() - t_start) * 1000, 1)
            return {
                "reply": self._build_greeting_reply(),
                "layer": 2,
                "layer_name": "Lapis 2 - Klasifikasi IndoBERT (Sapaan)",
                "category": category,
                "confidence": round(confidence, 4),
                "confidence_pct": confidence_pct,
                "top_predictions": top_preds,
                "ticket_created": False,
                "ticket": None,
                "rag_model": None,
                "latency_ms": latency_ms,
            }

        if confidence >= HIGH_CONFIDENCE_THRESHOLD and category == "di_luar_cakupan":
            latency_ms = round((time.perf_counter() - t_start) * 1000, 1)
            return {
                "reply": self._build_out_of_scope_reply(),
                "layer": 2,
                "layer_name": "Lapis 2 - Klasifikasi IndoBERT (Di Luar Cakupan)",
                "category": category,
                "confidence": round(confidence, 4),
                "confidence_pct": confidence_pct,
                "top_predictions": top_preds,
                "ticket_created": False,
                "ticket": None,
                "rag_model": None,
                "latency_ms": latency_ms,
            }

        # =====================================================================
        # LAPIS 3: Routing Unit, Verifikasi RAG (Zona Ragu 0.45-0.70 & >= 0.70), & Eskalasi
        # =====================================================================
        # Tentukan urutan kandidat kategori layanan (6 kategori yang memiliki file .md)
        service_candidates = [
            item for item in clf["all_scores"] if item["kategori"] in SERVICE_ROUTING
        ]
        primary_service_cat = (
            category
            if category in SERVICE_ROUTING
            else (service_candidates[0]["kategori"] if service_candidates else None)
        )

        if primary_service_cat and primary_service_cat in SERVICE_ROUTING:
            default_unit = SERVICE_ROUTING[primary_service_cat]["unit_tujuan"]
            default_sla = SERVICE_ROUTING[primary_service_cat]["sla"]
        else:
            default_unit = "Admin Layanan Terpadu Jurusan Informatika"
            default_sla = "1 x 24 Jam Kerja"

        # 3A. Jika confidence < 0.45 (di bawah 45%), langsung alihkan ke ESKALASI_ADMIN
        if confidence < MIN_RAG_CONFIDENCE_THRESHOLD or not primary_service_cat:
            ticket_category = primary_service_cat or category
            ticket = self.tickets.create_ticket(
                pengirim=clean_sender,
                pesan=raw_msg,
                kategori=ticket_category,
                confidence=confidence,
                unit_tujuan=default_unit,
                sla=default_sla,
                status="ESKALASI_ADMIN",
            )
            latency_ms = round((time.perf_counter() - t_start) * 1000, 1)
            return {
                "reply": self._build_escalation_reply(ticket),
                "layer": 3,
                "layer_name": "Lapis 3 - Eskalasi Admin Manusia (Confidence < 45%)",
                "category": ticket_category,
                "confidence": round(confidence, 4),
                "confidence_pct": confidence_pct,
                "top_predictions": top_preds,
                "ticket_created": True,
                "ticket": ticket,
                "rag_model": None,
                "latency_ms": latency_ms,
            }

        # 3B. Confidence >= 0.45 (termasuk zona ragu-ragu 0.45 - 0.70):
        # Baca file .md langsung dari disk dan minta Gemini memeriksa ketersediaan jawaban eksplisit.
        cats_to_check = [primary_service_cat]
        if confidence < HIGH_CONFIDENCE_THRESHOLD and len(service_candidates) >= 2:
            runner_up = service_candidates[1]
            if runner_up["kategori"] != primary_service_cat and runner_up["confidence"] >= 0.20:
                cats_to_check.append(runner_up["kategori"])

        try:
            used_rag_model: str | None = None
            for candidate_cat in cats_to_check:
                routing_info = SERVICE_ROUTING[candidate_cat]
                kb_markdown = self._read_kb_markdown(routing_info["kb_file"])
                if not kb_markdown:
                    continue

                rag_answer, used_rag_model = self._generate_rag_answer(
                    user_message=raw_msg,
                    category=candidate_cat,
                    routing_info=routing_info,
                    kb_markdown=kb_markdown,
                )

                # Jika Gemini menyatakan data tidak ada di dokumen ([ESKALASI_DATA_TIDAK_ADA]), coba kandidat runner-up (jika ada) atau eskalasi
                if "ESKALASI_DATA_TIDAK_ADA" in rag_answer.upper():
                    continue

                # Jawaban faktual ditemukan secara eksplisit di dokumen -> AUTO_RESOLVED
                ticket = self.tickets.create_ticket(
                    pengirim=clean_sender,
                    pesan=raw_msg,
                    kategori=candidate_cat,
                    confidence=confidence,
                    unit_tujuan=routing_info["unit_tujuan"],
                    sla=routing_info["sla"],
                    status="AUTO_RESOLVED",
                )
                zone_label = (
                    "Zona Ragu 45%-70% Terverifikasi KB"
                    if confidence < HIGH_CONFIDENCE_THRESHOLD
                    else "Confidence >= 70%"
                )
                final_reply = (
                    f"{rag_answer}\n\n"
                    f"────────────────────\n"
                    f"🎫 *Tiket*: `{ticket['ticket_id']}` | *Status*: `AUTO_RESOLVED`\n"
                    f"🏢 *Unit*: {ticket['unit_tujuan']}"
                )
                latency_ms = round((time.perf_counter() - t_start) * 1000, 1)
                return {
                    "reply": final_reply,
                    "layer": 3,
                    "layer_name": f"Lapis 3 - RAG Gemini AUTO_RESOLVED ({zone_label})",
                    "category": candidate_cat,
                    "confidence": round(confidence, 4),
                    "confidence_pct": confidence_pct,
                    "top_predictions": top_preds,
                    "ticket_created": True,
                    "ticket": ticket,
                    "kb_source": routing_info["kb_file"],
                    "rag_model": used_rag_model,
                    "latency_ms": latency_ms,
                }

            # Jika respons Gemini mengandung [ESKALASI_DATA_TIDAK_ADA] -> catat ESKALASI_ADMIN
            ticket = self.tickets.create_ticket(
                pengirim=clean_sender,
                pesan=raw_msg,
                kategori=primary_service_cat,
                confidence=confidence,
                unit_tujuan=default_unit,
                sla=default_sla,
                status="ESKALASI_ADMIN",
            )
            latency_ms = round((time.perf_counter() - t_start) * 1000, 1)
            return {
                "reply": self._build_escalation_reply(ticket),
                "layer": 3,
                "layer_name": "Lapis 3 - Eskalasi Admin ([ESKALASI_DATA_TIDAK_ADA] di Knowledge Base)",
                "category": primary_service_cat,
                "confidence": round(confidence, 4),
                "confidence_pct": confidence_pct,
                "top_predictions": top_preds,
                "ticket_created": True,
                "ticket": ticket,
                "rag_model": used_rag_model,
                "latency_ms": latency_ms,
            }

        except Exception as exc:
            # Fallback aman jika koneksi Gemini API bermasalah: tetap catat tiket & eskalasi ke admin
            ticket = self.tickets.create_ticket(
                pengirim=clean_sender,
                pesan=raw_msg,
                kategori=primary_service_cat,
                confidence=confidence,
                unit_tujuan=default_unit,
                sla=default_sla,
                status="ESKALASI_ADMIN",
            )
            latency_ms = round((time.perf_counter() - t_start) * 1000, 1)
            return {
                "reply": self._build_escalation_reply(ticket),
                "layer": 3,
                "layer_name": f"Lapis 3 - Fallback Eskalasi Admin ({str(exc)[:80]})",
                "category": primary_service_cat,
                "confidence": round(confidence, 4),
                "confidence_pct": confidence_pct,
                "top_predictions": top_preds,
                "ticket_created": True,
                "ticket": ticket,
                "rag_model": None,
                "latency_ms": latency_ms,
            }
