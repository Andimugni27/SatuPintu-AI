import csv
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
TICKETS_CSV_PATH = BASE_DIR / "data" / "tickets.csv"

TICKET_COLUMNS = [
    "ticket_id",
    "waktu",
    "pengirim",
    "pesan",
    "kategori",
    "confidence",
    "unit_tujuan",
    "sla",
    "status",
    "catatan_admin",
]


class TicketManager:
    """Pencatat tiket layanan otomatis berbasis CSV (thread-safe)."""

    def __init__(self, csv_path: Path = TICKETS_CSV_PATH) -> None:
        self.csv_path = csv_path
        self._lock = threading.Lock()
        self._ensure_csv_initialized()

    def _ensure_csv_initialized(self) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            with open(self.csv_path, "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(TICKET_COLUMNS)
            return

        # Migrasi ringan jika file CSV lama belum memiliki kolom opsional `catatan_admin`
        with open(self.csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, [])
        if header and "catatan_admin" not in header:
            df = pd.read_csv(self.csv_path, dtype=str).fillna("")
            for col in TICKET_COLUMNS:
                if col not in df.columns:
                    df[col] = ""
            df = df[TICKET_COLUMNS]
            df.to_csv(self.csv_path, index=False, encoding="utf-8")

    def _generate_next_ticket_id(self, now: datetime) -> str:
        date_str = now.strftime("%Y%m%d")
        prefix = f"TKT-{date_str}-"
        max_seq = 0

        if self.csv_path.exists() and self.csv_path.stat().st_size > 0:
            with open(self.csv_path, "r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    tid = (row.get("ticket_id") or "").strip()
                    if tid.startswith(prefix):
                        suffix = tid[len(prefix) :]
                        if suffix.isdigit():
                            max_seq = max(max_seq, int(suffix))

        return f"{prefix}{max_seq + 1:03d}"

    def create_ticket(
        self,
        pengirim: str,
        pesan: str,
        kategori: str,
        confidence: float,
        unit_tujuan: str,
        sla: str,
        status: str,
    ) -> dict[str, Any]:
        """
        Menyimpan tiket baru ke data/tickets.csv dan mengembalikan dict tiket.
        Parameter confidence diterima dalam skala 0.0 - 1.0 (atau persen jika > 1.0).
        """
        conf_pct = confidence * 100.0 if confidence <= 1.0 else confidence
        clean_sender = " ".join((pengirim or "Anonim").strip().splitlines()).strip() or "Anonim"
        clean_message = " ".join((pesan or "").strip().splitlines()).strip()

        with self._lock:
            self._ensure_csv_initialized()
            now = datetime.now()
            ticket_id = self._generate_next_ticket_id(now)
            waktu_str = now.strftime("%Y-%m-%d %H:%M:%S")

            record = {
                "ticket_id": ticket_id,
                "waktu": waktu_str,
                "pengirim": clean_sender,
                "pesan": clean_message,
                "kategori": kategori,
                "confidence": f"{conf_pct:.2f}%",
                "unit_tujuan": unit_tujuan,
                "sla": sla,
                "status": status,
                "catatan_admin": "",
            }

            with open(self.csv_path, "a", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=TICKET_COLUMNS)
                writer.writerow(record)

        return record

    def get_tickets(self, limit: int = 100) -> list[dict[str, Any]]:
        """Mengambil daftar tiket terbaru (urutan waktu terbaru di atas)."""
        with self._lock:
            self._ensure_csv_initialized()
            try:
                df = pd.read_csv(self.csv_path, dtype=str).fillna("")
            except pd.errors.EmptyDataError:
                return []

        if df.empty:
            return []

        records = df.to_dict(orient="records")
        records.reverse()
        return records[:limit] if limit > 0 else records

    def resolve_by_admin(
        self,
        ticket_id: str,
        admin_reply: str | None = None,
    ) -> dict[str, Any] | None:
        """
        Mengubah status tiket menjadi RESOLVED_BY_ADMIN dan menyimpan ringkasan balasan admin (opsional).
        Mengembalikan dict tiket terbaru, atau None jika ticket_id tidak ditemukan.
        """
        clean_tid = (ticket_id or "").strip()
        if not clean_tid:
            return None

        clean_summary = " ".join((admin_reply or "").strip().splitlines()).strip()
        if len(clean_summary) > 240:
            clean_summary = clean_summary[:237] + "..."

        with self._lock:
            self._ensure_csv_initialized()
            try:
                df = pd.read_csv(self.csv_path, dtype=str).fillna("")
            except pd.errors.EmptyDataError:
                return None

            if df.empty or "ticket_id" not in df.columns:
                return None

            for col in TICKET_COLUMNS:
                if col not in df.columns:
                    df[col] = ""

            mask = df["ticket_id"].str.strip() == clean_tid
            if not mask.any():
                return None

            idx = df.index[mask][-1]
            df.at[idx, "status"] = "RESOLVED_BY_ADMIN"
            if clean_summary:
                now_hm = datetime.now().strftime("%H:%M")
                entry_note = f"[{now_hm}] {clean_summary}"
                prev_note = str(df.at[idx, "catatan_admin"] or "").strip()
                combined = f"{prev_note} | {entry_note}" if prev_note else entry_note
                if len(combined) > 280:
                    combined = combined[:277] + "..."
                df.at[idx, "catatan_admin"] = combined

            df = df[TICKET_COLUMNS]
            df.to_csv(self.csv_path, index=False, encoding="utf-8")
            updated_row = df.loc[idx].to_dict()

        return updated_row

    def get_stats(self) -> dict[str, Any]:
        tickets = self.get_tickets(limit=0)
        total = len(tickets)
        auto_resolved = sum(1 for t in tickets if t.get("status") == "AUTO_RESOLVED")
        escalated = sum(1 for t in tickets if t.get("status") == "ESKALASI_ADMIN")
        resolved_by_admin = sum(1 for t in tickets if t.get("status") == "RESOLVED_BY_ADMIN")
        auto_rate = round((auto_resolved / total) * 100.0, 1) if total > 0 else 0.0
        return {
            "total_tickets": total,
            "auto_resolved": auto_resolved,
            "eskalasi_admin": escalated,
            "resolved_by_admin": resolved_by_admin,
            "automation_rate_pct": auto_rate,
        }


ticket_manager = TicketManager()
