from contextlib import asynccontextmanager
from typing import Any

from fastapi import Body, FastAPI, HTTPException, Path as FastAPIPath, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app.nlp_engine import SatuPintuNLPEngine
from app.ticket_manager import ticket_manager

nlp_engine: SatuPintuNLPEngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global nlp_engine
    nlp_engine = SatuPintuNLPEngine(tickets=ticket_manager)
    yield


app = FastAPI(
    title="SatuPintu AI — Backend Layanan Mahasiswa Teknik Informatika UIN SGD",
    description=(
        "Sistem Klasifikasi Tiket WhatsApp & RAG Berbasis IndoBERT (Filter 3 Lapis) + Gemini API "
        "untuk Jurusan Teknik Informatika UIN Sunan Gunung Djati Bandung."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    sender: str = Field(default="6281234567890", description="Nomor WA atau nama pengirim")
    message: str = Field(..., description="Isi pesan chat WhatsApp mahasiswa")


class ResolveByAdminRequest(BaseModel):
    admin_reply: str | None = Field(
        default=None,
        description="Ringkasan balasan manual admin dari aplikasi WhatsApp Business (opsional)",
    )


@app.post("/api/chat")
def handle_chat(payload: ChatRequest) -> dict[str, Any]:
    global nlp_engine
    if nlp_engine is None:
        nlp_engine = SatuPintuNLPEngine(tickets=ticket_manager)

    if payload.message is None:
        raise HTTPException(status_code=400, detail="Field `message` tidak boleh kosong.")

    result = nlp_engine.process_message(sender=payload.sender, message=payload.message)
    return result


@app.get("/api/tickets")
def list_tickets(limit: int = Query(default=100, ge=1, le=1000)) -> dict[str, Any]:
    tickets = ticket_manager.get_tickets(limit=limit)
    stats = ticket_manager.get_stats()
    return {
        "stats": stats,
        "count": len(tickets),
        "tickets": tickets,
    }


@app.post("/api/tickets/{ticket_id}/resolve-by-admin")
def resolve_ticket_by_admin(
    ticket_id: str = FastAPIPath(..., description="ID Tiket (contoh: TKT-20261225-002)"),
    payload: ResolveByAdminRequest | None = Body(default=None),
) -> dict[str, Any]:
    admin_summary = payload.admin_reply if payload else None
    updated = ticket_manager.resolve_by_admin(ticket_id=ticket_id, admin_reply=admin_summary)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Tiket `{ticket_id}` tidak ditemukan.")
    return {
        "ok": True,
        "message": f"Status tiket `{ticket_id}` diperbarui menjadi RESOLVED_BY_ADMIN.",
        "ticket": updated,
    }


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>SatuPintu AI — Demo Admin Dashboard</title>
  <style>
    :root {
      --bg: #f1f5f9;
      --surface: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #64748b;
      --primary: #0f766e;
      --primary-dark: #115e59;
      --wa-bg: #efeae2;
      --wa-user: #d9fdd3;
      --wa-bot: #ffffff;
      --green-bg: #dcfce7;
      --green-text: #166534;
      --teal-bg: #ccfbf1;
      --teal-text: #0f766e;
      --cyan-bg: #e0f2fe;
      --cyan-text: #0369a1;
      --amber-bg: #fef3c7;
      --amber-text: #92400e;
      --blue-bg: #dbeafe;
      --blue-text: #1e40af;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    header {
      background: linear-gradient(135deg, #0f766e 0%, #0d9488 100%);
      color: #fff;
      padding: 16px 24px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
      box-shadow: 0 2px 8px rgba(15, 23, 42, 0.12);
    }
    header h1 { font-size: 1.25rem; font-weight: 700; letter-spacing: -0.01em; }
    header p { font-size: 0.84rem; opacity: 0.9; }
    .status-pill {
      background: rgba(255, 255, 255, 0.18);
      border: 1px solid rgba(255, 255, 255, 0.3);
      padding: 6px 12px;
      border-radius: 999px;
      font-size: 0.8rem;
      font-weight: 600;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .dot {
      width: 8px; height: 8px; border-radius: 50%;
      background: #4ade80;
      box-shadow: 0 0 0 3px rgba(74, 222, 128, 0.3);
    }
    .container {
      max-width: 1400px;
      margin: 20px auto;
      padding: 0 20px;
    }
    .stats-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 14px;
      margin-bottom: 18px;
    }
    .stat-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px 18px;
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .stat-label { font-size: 0.78rem; color: var(--muted); font-weight: 600; text-transform: uppercase; }
    .stat-value { font-size: 1.6rem; font-weight: 700; margin-top: 4px; }
    .main-grid {
      display: grid;
      grid-template-columns: 430px 1fr;
      gap: 18px;
      align-items: start;
    }
    @media (max-width: 1060px) {
      .main-grid { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      overflow: hidden;
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    .card-header {
      padding: 13px 16px;
      border-bottom: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
      align-items: center;
      background: #f8fafc;
    }
    .card-header h2 { font-size: 0.96rem; font-weight: 700; }
    .chat-meta-bar {
      padding: 10px 14px;
      background: #f8fafc;
      border-bottom: 1px solid var(--border);
      display: flex;
      gap: 8px;
      align-items: center;
    }
    .chat-meta-bar label { font-size: 0.78rem; color: var(--muted); font-weight: 600; white-space: nowrap; }
    .chat-meta-bar input {
      flex: 1;
      padding: 6px 10px;
      border: 1px solid var(--border);
      border-radius: 8px;
      font-size: 0.83rem;
    }
    .presets {
      padding: 8px 12px;
      background: #fff;
      border-bottom: 1px solid var(--border);
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
    }
    .preset-btn {
      font-size: 0.73rem;
      background: #f1f5f9;
      border: 1px solid #cbd5e1;
      color: #334155;
      padding: 4px 9px;
      border-radius: 999px;
      cursor: pointer;
      transition: all 0.15s;
    }
    .preset-btn:hover { background: #e2e8f0; border-color: #94a3b8; }
    .chat-box {
      height: 440px;
      overflow-y: auto;
      padding: 14px;
      background: var(--wa-bg);
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .bubble {
      max-width: 88%;
      padding: 9px 12px;
      border-radius: 10px;
      font-size: 0.86rem;
      box-shadow: 0 1px 2px rgba(0,0,0,0.08);
      white-space: pre-wrap;
      word-wrap: break-word;
    }
    .bubble.user {
      align-self: flex-end;
      background: var(--wa-user);
      border-top-right-radius: 2px;
    }
    .bubble.bot {
      align-self: flex-start;
      background: var(--wa-bot);
      border-top-left-radius: 2px;
    }
    .diag-tag {
      margin-top: 7px;
      padding-top: 6px;
      border-top: 1px dashed #cbd5e1;
      font-size: 0.73rem;
      color: #475569;
      display: flex;
      flex-wrap: wrap;
      gap: 5px;
    }
    .pill {
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.72rem;
      font-weight: 600;
    }
    .pill.auto { background: var(--green-bg); color: var(--green-text); }
    .pill.admin { background: var(--cyan-bg); color: var(--cyan-text); border: 1px solid #bae6fd; }
    .pill.esc { background: var(--amber-bg); color: var(--amber-text); }
    .pill.info { background: var(--blue-bg); color: var(--blue-text); }
    .chat-input-area {
      padding: 10px 12px;
      background: #f8fafc;
      border-top: 1px solid var(--border);
      display: flex;
      gap: 8px;
    }
    .chat-input-area input {
      flex: 1;
      padding: 9px 12px;
      border: 1px solid #cbd5e1;
      border-radius: 9px;
      font-size: 0.88rem;
      outline: none;
    }
    .chat-input-area input:focus { border-color: var(--primary); }
    .btn-send {
      background: var(--primary);
      color: #fff;
      border: none;
      padding: 0 16px;
      border-radius: 9px;
      font-weight: 600;
      font-size: 0.86rem;
      cursor: pointer;
    }
    .btn-send:hover { background: var(--primary-dark); }
    .btn-send:disabled { opacity: 0.6; cursor: not-allowed; }
    .table-wrap { overflow-x: auto; max-height: 560px; overflow-y: auto; }
    table { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
    th, td {
      padding: 10px 12px;
      text-align: left;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
    }
    th {
      background: #f8fafc;
      color: #475569;
      font-weight: 700;
      font-size: 0.76rem;
      text-transform: uppercase;
      position: sticky;
      top: 0;
      z-index: 1;
    }
    tr:hover td { background: #f8fafc; }
    .msg-cell { max-width: 260px; color: #334155; }
    .empty-row { text-align: center; color: var(--muted); padding: 32px !important; }
    .refresh-note { font-size: 0.76rem; color: var(--muted); }
    .header-actions { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .audio-btn {
      background: rgba(255, 255, 255, 0.16);
      border: 1px solid rgba(255, 255, 255, 0.35);
      color: #fff;
      padding: 6px 12px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.15s;
    }
    .audio-btn:hover { background: rgba(255, 255, 255, 0.28); }
    .toast-container {
      position: fixed;
      top: 18px;
      right: 18px;
      z-index: 9999;
      display: flex;
      flex-direction: column;
      gap: 10px;
      max-width: 380px;
      width: calc(100vw - 36px);
      pointer-events: none;
    }
    .toast {
      pointer-events: auto;
      background: #ffffff;
      border-left: 5px solid #d97706;
      border-radius: 12px;
      padding: 12px 14px;
      box-shadow: 0 10px 25px rgba(15, 23, 42, 0.18), 0 2px 6px rgba(15, 23, 42, 0.08);
      animation: toastSlideIn 0.28s cubic-bezier(0.16, 1, 0.3, 1);
      transition: opacity 0.25s ease, transform 0.25s ease;
    }
    .toast.hiding { opacity: 0; transform: translateX(24px); }
    @keyframes toastSlideIn {
      from { opacity: 0; transform: translateX(32px); }
      to { opacity: 1; transform: translateX(0); }
    }
    .toast-top {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      margin-bottom: 5px;
    }
    .toast-title { font-size: 0.84rem; font-weight: 700; color: #92400e; }
    .toast-close {
      background: none;
      border: none;
      color: #64748b;
      font-size: 1.05rem;
      line-height: 1;
      cursor: pointer;
      padding: 0 4px;
    }
    .toast-body { font-size: 0.79rem; color: #334155; line-height: 1.42; }
    .toast-msg {
      margin-top: 5px;
      padding: 5px 8px;
      background: #fffbeb;
      border: 1px solid #fde68a;
      border-radius: 6px;
      font-size: 0.76rem;
      color: #78350f;
    }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>SatuPintu AI — Admin & WhatsApp Helpdesk Dashboard</h1>
      <p>Jurusan Teknik Informatika UIN Sunan Gunung Djati Bandung • Filter 3 Lapis (Rule-Based + IndoBERT CPU + Gemini RAG)</p>
    </div>
    <div class="header-actions">
      <button type="button" class="audio-btn" id="soundToggleBtn" onclick="toggleSoundAlert()" title="Klik untuk menguji / mengatur nada notifikasi eskalasi">
        🔔 Nada Eskalasi: ON
      </button>
      <div class="status-pill">
        <span class="dot"></span>
        <span>IndoBERT (99.07% Acc) + Gemini RAG Aktif</span>
      </div>
    </div>
  </header>

  <div class="toast-container" id="toastContainer"></div>

  <div class="container">
    <div class="stats-grid">
      <div class="stat-card">
        <div class="stat-label">Total Tiket Tercatat</div>
        <div class="stat-value" id="statTotal">0</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Auto-Resolved (RAG)</div>
        <div class="stat-value" style="color:#15803d" id="statAuto">0</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Eskalasi Menunggu</div>
        <div class="stat-value" style="color:#b45309" id="statEsc">0</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Resolved by Admin (WA)</div>
        <div class="stat-value" style="color:#0369a1" id="statAdmin">0</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Tingkat Otomasi AI</div>
        <div class="stat-value" style="color:#0f766e" id="statRate">0%</div>
      </div>
    </div>

    <div class="main-grid">
      <!-- Panel Kiri: Test Chat Simulator -->
      <div class="card">
        <div class="card-header">
          <h2>💬 Simulator Test Chat WhatsApp</h2>
          <span class="refresh-note">Live API `/api/chat`</span>
        </div>
        <div class="chat-meta-bar">
          <label for="senderInput">Pengirim:</label>
          <input id="senderInput" type="text" value="6281234567890 (Mahasiswa IF)" />
        </div>
        <div class="presets">
          <button class="preset-btn" onclick="fillPreset('Assalamualaikum selamat pagi min, layanan SatuPintu aktif kah?')">1. Sapaan</button>
          <button class="preset-btn" onclick="fillPreset('Min mau tanya syarat IPK minimal buat ambil Kerja Praktik berapa ya? Sama batas unggah laporan ke digilib berapa hari?')">2. Tanya KP</button>
          <button class="preset-btn" onclick="fillPreset('asdfghjkl wkwkwk')">3. Ketikan Ngawur</button>
          <button class="preset-btn" onclick="fillPreset('Kak urusan pengajuan saya semester ini yg kemarin sempat dibahas kira-kira harus menghadap ke siapa dulu ya?')">4. Kalimat Ambigu</button>
        </div>
        <div class="chat-box" id="chatBox">
          <div class="bubble bot">Halo! Silakan ketik pesan WhatsApp mahasiswa atau klik salah satu tombol contoh di atas untuk menguji Filter 3 Lapis SatuPintu AI.</div>
        </div>
        <form class="chat-input-area" onsubmit="sendChat(event)">
          <input id="msgInput" type="text" placeholder="Ketik pesan chat WhatsApp mahasiswa..." autocomplete="off" />
          <button class="btn-send" id="sendBtn" type="submit">Kirim</button>
        </form>
      </div>

      <!-- Panel Kanan: Tabel Log Tiket -->
      <div class="card">
        <div class="card-header">
          <h2>📋 Log Tiket Layanan (`data/tickets.csv`)</h2>
          <span class="refresh-note" id="lastSync">Auto-refresh tiap 5 detik</span>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>ID Tiket</th>
                <th>Waktu</th>
                <th>Pengirim</th>
                <th>Pesan</th>
                <th>Kategori &amp; Conf</th>
                <th>Unit Tujuan &amp; SLA</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody id="ticketsBody">
              <tr><td colspan="7" class="empty-row">Memuat data tiket...</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  </div>

  <script>
    function escapeHtml(str) {
      return String(str || '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;');
    }

    function formatWaText(text) {
      let safe = escapeHtml(text);
      safe = safe.replace(/\\*([^\\*\\n]+)\\*/g, '<strong>$1</strong>');
      safe = safe.replace(/`([^`\\n]+)`/g, '<code>$1</code>');
      return safe;
    }

    let soundEnabled = true;
    let audioCtx = null;
    let isInitialFetch = true;
    const knownEscalationIds = new Set();

    function ensureAudioContext() {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) return null;
      if (!audioCtx) {
        audioCtx = new AudioCtx();
      }
      if (audioCtx.state === 'suspended') {
        audioCtx.resume().catch(() => {});
      }
      return audioCtx;
    }

    // Buka kunci AudioContext otomatis saat interaksi pertama pengguna di halaman
    document.addEventListener('click', () => ensureAudioContext(), { once: true });
    document.addEventListener('keydown', () => ensureAudioContext(), { once: true });

    function playEscalationTone() {
      if (!soundEnabled) return;
      try {
        const ctx = ensureAudioContext();
        if (!ctx) return;

        const now = ctx.currentTime;
        // Nada 2-tingkat lembut (D5 -> A5) menggunakan Web Audio API tanpa file eksternal
        const notes = [
          { freq: 587.33, start: now, duration: 0.14 },
          { freq: 880.0, start: now + 0.15, duration: 0.28 },
        ];

        for (const n of notes) {
          const osc = ctx.createOscillator();
          const gain = ctx.createGain();
          osc.type = 'sine';
          osc.frequency.setValueAtTime(n.freq, n.start);

          gain.gain.setValueAtTime(0.0001, n.start);
          gain.gain.exponentialRampToValueAtTime(0.16, n.start + 0.02);
          gain.gain.exponentialRampToValueAtTime(0.0001, n.start + n.duration);

          osc.connect(gain);
          gain.connect(ctx.destination);
          osc.start(n.start);
          osc.stop(n.start + n.duration + 0.02);
        }
      } catch (err) {
        console.warn('Web Audio tidak dapat diputar:', err);
      }
    }

    function toggleSoundAlert() {
      ensureAudioContext();
      soundEnabled = !soundEnabled;
      const btn = document.getElementById('soundToggleBtn');
      btn.textContent = soundEnabled ? '🔔 Nada Eskalasi: ON' : '🔕 Nada Eskalasi: OFF';
      if (soundEnabled) {
        playEscalationTone();
      }
    }

    function showEscalationToast(ticket) {
      const container = document.getElementById('toastContainer');
      if (!container) return;

      const toast = document.createElement('div');
      toast.className = 'toast';
      const rawMsg = String(ticket.pesan || '');
      const snippet = rawMsg.length > 110 ? rawMsg.slice(0, 107) + '...' : rawMsg;

      toast.innerHTML = `
        <div class="toast-top">
          <span class="toast-title">⚠️ Eskalasi Admin Baru • ${escapeHtml(ticket.ticket_id)}</span>
          <button class="toast-close" aria-label="Tutup">&times;</button>
        </div>
        <div class="toast-body">
          <div><strong>Pengirim:</strong> ${escapeHtml(ticket.pengirim)}</div>
          <div><strong>Unit:</strong> ${escapeHtml(ticket.unit_tujuan)}</div>
          <div class="toast-msg">"${escapeHtml(snippet)}"</div>
        </div>
      `;

      const removeToast = () => {
        if (!toast.parentElement) return;
        toast.classList.add('hiding');
        setTimeout(() => toast.remove(), 260);
      };

      toast.querySelector('.toast-close').addEventListener('click', removeToast);
      container.appendChild(toast);
      setTimeout(removeToast, 7500);
    }

    function fillPreset(text) {
      const input = document.getElementById('msgInput');
      input.value = text;
      input.focus();
    }

    async function fetchTickets() {
      try {
        const res = await fetch('/api/tickets?limit=100');
        const data = await res.json();
        const stats = data.stats || {};
        document.getElementById('statTotal').textContent = stats.total_tickets ?? 0;
        document.getElementById('statAuto').textContent = stats.auto_resolved ?? 0;
        document.getElementById('statEsc').textContent = stats.eskalasi_admin ?? 0;
        document.getElementById('statAdmin').textContent = stats.resolved_by_admin ?? 0;
        document.getElementById('statRate').textContent = (stats.automation_rate_pct ?? 0) + '%';

        const tbody = document.getElementById('ticketsBody');
        const tickets = data.tickets || [];

        // Deteksi tiket ESKALASI_ADMIN baru pada auto-refresh
        if (isInitialFetch) {
          for (const t of tickets) {
            if (t.status === 'ESKALASI_ADMIN' && t.ticket_id) {
              knownEscalationIds.add(t.ticket_id);
            }
          }
          isInitialFetch = false;
        } else {
          const newEscalations = [];
          for (const t of tickets) {
            if (t.status === 'ESKALASI_ADMIN' && t.ticket_id && !knownEscalationIds.has(t.ticket_id)) {
              knownEscalationIds.add(t.ticket_id);
              newEscalations.push(t);
            }
          }
          if (newEscalations.length > 0) {
            playEscalationTone();
            // Tampilkan dari yang lebih awal agar urutan toast konsisten
            for (const escTicket of newEscalations.slice().reverse()) {
              showEscalationToast(escTicket);
            }
          }
        }
        if (tickets.length === 0) {
          tbody.innerHTML = '<tr><td colspan="7" class="empty-row">Belum ada tiket tercatat. Pesan Sapaan, Di Luar Cakupan, dan Ketikan Ngawur tidak membuat tiket.</td></tr>';
        } else {
          tbody.innerHTML = tickets.map(t => {
            let badgeClass = 'esc';
            if (t.status === 'AUTO_RESOLVED') badgeClass = 'auto';
            else if (t.status === 'RESOLVED_BY_ADMIN') badgeClass = 'admin';
            const adminNoteHtml = t.catatan_admin
              ? `<div style="margin-top:5px;font-size:0.75rem;color:#0369a1;background:#f0f9ff;padding:4px 7px;border-radius:6px;border:1px solid #bae6fd"><strong>Admin WA:</strong> ${escapeHtml(t.catatan_admin)}</div>`
              : '';
            return `<tr>
              <td><strong>${escapeHtml(t.ticket_id)}</strong></td>
              <td style="white-space:nowrap;color:#64748b">${escapeHtml(t.waktu)}</td>
              <td>${escapeHtml(t.pengirim)}</td>
              <td class="msg-cell">${escapeHtml(t.pesan)}${adminNoteHtml}</td>
              <td>
                <span class="pill info">${escapeHtml(t.kategori)}</span><br/>
                <small style="color:#64748b">Conf: ${escapeHtml(t.confidence)}</small>
              </td>
              <td>
                <div>${escapeHtml(t.unit_tujuan)}</div>
                <small style="color:#64748b">SLA: ${escapeHtml(t.sla)}</small>
              </td>
              <td><span class="pill ${badgeClass}">${escapeHtml(t.status)}</span></td>
            </tr>`;
          }).join('');
        }
        const now = new Date().toLocaleTimeString('id-ID');
        document.getElementById('lastSync').textContent = 'Update: ' + now + ' (Auto-refresh 5s)';
      } catch (err) {
        console.error('Gagal memuat tiket:', err);
      }
    }

    async function sendChat(e) {
      e.preventDefault();
      const msgInput = document.getElementById('msgInput');
      const senderInput = document.getElementById('senderInput');
      const sendBtn = document.getElementById('sendBtn');
      const chatBox = document.getElementById('chatBox');

      const message = msgInput.value.trim();
      if (!message) return;
      const sender = senderInput.value.trim() || 'Mahasiswa';

      const userDiv = document.createElement('div');
      userDiv.className = 'bubble user';
      userDiv.textContent = message;
      chatBox.appendChild(userDiv);
      msgInput.value = '';

      const loadingDiv = document.createElement('div');
      loadingDiv.className = 'bubble bot';
      loadingDiv.textContent = 'SatuPintu AI sedang memproses...';
      chatBox.appendChild(loadingDiv);
      chatBox.scrollTop = chatBox.scrollHeight;
      sendBtn.disabled = true;

      try {
        const res = await fetch('/api/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ sender, message })
        });
        const data = await res.json();
        const ticketBadge = data.ticket
          ? `<span class="pill ${data.ticket.status === 'AUTO_RESOLVED' ? 'auto' : 'esc'}">${escapeHtml(data.ticket.ticket_id)} • ${escapeHtml(data.ticket.status)}</span>`
          : `<span class="pill info">Tanpa Tiket</span>`;

        loadingDiv.innerHTML = `${formatWaText(data.reply)}
          <div class="diag-tag">
            <span class="pill info">Lapis ${escapeHtml(data.layer)}</span>
            <span class="pill info">${escapeHtml(data.category)} (${escapeHtml(data.confidence_pct)}%)</span>
            ${ticketBadge}
            <span>${escapeHtml(data.latency_ms)} ms</span>
          </div>`;
        await fetchTickets();
      } catch (err) {
        loadingDiv.textContent = 'Terjadi kesalahan koneksi ke server: ' + err;
      } finally {
        sendBtn.disabled = false;
        chatBox.scrollTop = chatBox.scrollHeight;
      }
    }

    fetchTickets();
    setInterval(fetchTickets, 5000);
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def admin_dashboard() -> HTMLResponse:
    return HTMLResponse(content=DASHBOARD_HTML)
