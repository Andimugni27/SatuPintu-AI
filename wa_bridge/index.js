import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import makeWASocket, {
  Browsers,
  DisconnectReason,
  fetchLatestBaileysVersion,
  generateMessageIDV2,
  jidNormalizedUser,
  useMultiFileAuthState,
} from '@whiskeysockets/baileys';
import pino from 'pino';
import qrcode from 'qrcode-terminal';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

/**
 * Memuat variabel dari file .env di root proyek (`../.env`) maupun `wa_bridge/.env`
 * tanpa menimpa environment variable yang sudah diset di sistem.
 */
function loadDotEnvFiles() {
  const envPaths = [path.resolve(__dirname, '..', '.env'), path.resolve(__dirname, '.env')];
  for (const envPath of envPaths) {
    if (!fs.existsSync(envPath)) continue;
    const lines = fs.readFileSync(envPath, 'utf-8').split(/\r?\n/);
    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line || line.startsWith('#')) continue;
      const eqIdx = line.indexOf('=');
      if (eqIdx <= 0) continue;
      const key = line.slice(0, eqIdx).trim();
      let val = line.slice(eqIdx + 1).trim();
      if (
        (val.startsWith('"') && val.endsWith('"')) ||
        (val.startsWith("'") && val.endsWith("'"))
      ) {
        val = val.slice(1, -1).trim();
      }
      if (key && process.env[key] === undefined) {
        process.env[key] = val;
      }
    }
  }
}

loadDotEnvFiles();

const BACKEND_BASE_URL = (process.env.BACKEND_BASE_URL || 'http://localhost:8000').replace(/\/+$/, '');
const BACKEND_CHAT_URL = process.env.BACKEND_CHAT_URL || `${BACKEND_BASE_URL}/api/chat`;
const BACKEND_HEALTH_URL = process.env.BACKEND_HEALTH_URL || `${BACKEND_BASE_URL}/api/tickets?limit=1`;
const AUTH_DIR = path.join(__dirname, 'auth_info_baileys');

const MIN_TYPING_DELAY_MS = 1500; // 1.5 detik
const MAX_TYPING_DELAY_MS = 2000; // 2.0 detik
const PAUSE_TIMEOUT_MS = 15 * 60 * 1000; // 15 menit tanpa aktivitas -> AI aktif kembali

// Cache ID pesan masuk yang sudah diproses untuk mencegah duplikasi event Baileys
const processedMessageIds = new Set();
const MAX_CACHE_IDS = 1000;

// Daftar ID pesan yang dikirim oleh bot (agar bisa dibedakan dari balasan manual Admin di WA Business)
export const botSentIds = new Set();
const MAX_BOT_SENT_IDS = 2000;

// Penyimpanan sementara sesi Human Handover (key: normalized remoteJid -> { remoteJid, ticketId, pausedAt })
export const pausedChats = new Map();
// Pemetaan alias JID (misal @lid <-> @s.whatsapp.net untuk kontak WA Business yang sama)
const jidAliases = new Map();

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function randomTypingDelay() {
  return Math.floor(
    MIN_TYPING_DELAY_MS + Math.random() * (MAX_TYPING_DELAY_MS - MIN_TYPING_DELAY_MS + 1)
  );
}

export function normalizeJid(jid) {
  if (!jid) return '';
  try {
    return jidNormalizedUser(jid);
  } catch {
    return String(jid).split(':')[0].trim();
  }
}

/**
 * Menentukan JID tujuan notifikasi eskalasi:
 * 1. Jika `ADMIN_NOTIFY_JID` diset di `.env` (nomor telepon atau JID penuh), gunakan itu.
 * 2. Jika tidak ada, gunakan chat diri sendiri (`sock.user.id`) di WhatsApp Business.
 */
export function resolveAdminNotifyJid(sock) {
  const rawEnvJid = (process.env.ADMIN_NOTIFY_JID || '').trim();
  if (rawEnvJid) {
    if (rawEnvJid.includes('@')) {
      return rawEnvJid.endsWith('@g.us') ? rawEnvJid : normalizeJid(rawEnvJid);
    }
    let digits = rawEnvJid.replace(/\D+/g, '');
    if (digits.startsWith('08')) {
      digits = '62' + digits.slice(1);
    }
    if (digits) {
      return `${digits}@s.whatsapp.net`;
    }
  }
  return normalizeJid(sock?.user?.id || '');
}

export function rememberBotSentId(id) {
  if (!id) return;
  botSentIds.add(id);
  if (botSentIds.size > MAX_BOT_SENT_IDS) {
    const oldest = botSentIds.values().next().value;
    botSentIds.delete(oldest);
  }
}

function rememberMessageId(id) {
  if (!id) return false;
  if (processedMessageIds.has(id)) return true;
  processedMessageIds.add(id);
  if (processedMessageIds.size > MAX_CACHE_IDS) {
    const oldest = processedMessageIds.values().next().value;
    processedMessageIds.delete(oldest);
  }
  return false;
}

/**
 * Mengirim pesan dari bot sekaligus mendaftarkan ID pesannya ke `botSentIds` SEBELUM dikirim,
 * sehingga event `messages.upsert` (fromMe: true) milik bot tidak pernah salah dikenali sebagai balasan manual Admin.
 */
export async function sendBotMessage(sock, remoteJid, content) {
  const preGeneratedId = generateMessageIDV2(sock.user?.id);
  rememberBotSentId(preGeneratedId);

  const sentMsg = await sock.sendMessage(remoteJid, content, { messageId: preGeneratedId });
  if (sentMsg?.key?.id) {
    rememberBotSentId(sentMsg.key.id);
  }
  return sentMsg;
}

/**
 * Memasukkan chat mahasiswa ke daftar `pausedChats` saat status tiket ESKALASI_ADMIN.
 */
export function pauseChatForHandover(remoteJid, ticketId, msgKey = null) {
  const canonicalJid = normalizeJid(remoteJid);
  if (!canonicalJid) return null;

  const entry = {
    remoteJid: canonicalJid,
    ticketId,
    pausedAt: Date.now(),
  };
  pausedChats.set(canonicalJid, entry);

  // Simpan alias JID (@lid / nomor telepon) bila tersedia pada key pesan
  const altCandidates = [msgKey?.senderPn, msgKey?.remoteJidAlt].map(normalizeJid).filter(Boolean);
  for (const alt of altCandidates) {
    if (alt !== canonicalJid) {
      jidAliases.set(alt, canonicalJid);
    }
  }
  return entry;
}

export function resumePausedChat(remoteJid, reasonLog = '') {
  const norm = normalizeJid(remoteJid);
  const canonicalJid = pausedChats.has(norm) ? norm : jidAliases.get(norm) || norm;
  const existing = pausedChats.get(canonicalJid);
  if (!existing) return false;

  pausedChats.delete(canonicalJid);
  for (const [alias, target] of jidAliases.entries()) {
    if (target === canonicalJid) {
      jidAliases.delete(alias);
    }
  }
  if (reasonLog) {
    console.log(reasonLog);
  }
  return true;
}

/**
 * Mencari sesi `pausedChats` untuk JID terkait dan otomatis menghapusnya jika sudah >= 15 menit tanpa aktivitas.
 */
export function getActivePausedChat(remoteJid, msgKey = null, nowMs = Date.now()) {
  const candidates = [remoteJid, msgKey?.senderPn, msgKey?.remoteJidAlt]
    .map(normalizeJid)
    .filter(Boolean);

  let canonicalJid = null;
  for (const cand of candidates) {
    if (pausedChats.has(cand)) {
      canonicalJid = cand;
      break;
    }
    const aliased = jidAliases.get(cand);
    if (aliased && pausedChats.has(aliased)) {
      canonicalJid = aliased;
      break;
    }
  }

  if (!canonicalJid) return null;
  const session = pausedChats.get(canonicalJid);
  if (!session) return null;

  if (nowMs - session.pausedAt >= PAUSE_TIMEOUT_MS) {
    resumePausedChat(
      canonicalJid,
      `\n⏰ [AUTO-RESUME 15 MENIT] Sesi handover ${session.remoteJid} (Tiket: ${session.ticketId}) ` +
        `melewati 15 menit tanpa aktivitas. Mode AI telah aktif kembali!`
    );
    return null;
  }

  return session;
}

export function cleanupExpiredPausedChats(nowMs = Date.now()) {
  for (const [jid, session] of pausedChats.entries()) {
    if (nowMs - session.pausedAt >= PAUSE_TIMEOUT_MS) {
      resumePausedChat(
        jid,
        `\n⏰ [AUTO-RESUME 15 MENIT] Sesi handover ${session.remoteJid} (Tiket: ${session.ticketId}) ` +
          `melewati 15 menit tanpa aktivitas. Mode AI telah aktif kembali!`
      );
    }
  }
}

function unwrapMessageContent(messageObj) {
  if (!messageObj) return null;
  let content = messageObj;
  if (content.ephemeralMessage?.message) content = content.ephemeralMessage.message;
  if (content.viewOnceMessage?.message) content = content.viewOnceMessage.message;
  if (content.viewOnceMessageV2?.message) content = content.viewOnceMessageV2.message;
  if (content.documentWithCaptionMessage?.message) content = content.documentWithCaptionMessage.message;
  if (content.editedMessage?.message?.protocolMessage?.editedMessage) {
    content = content.editedMessage.message.protocolMessage.editedMessage;
  }
  return content;
}

/**
 * Mengecek apakah objek pesan merupakan pesan percakapan nyata (bukan event protokol/sync/reaksi).
 */
function isRealConversationMessage(messageObj) {
  const content = unwrapMessageContent(messageObj);
  if (!content) return false;
  if (
    content.protocolMessage ||
    content.reactionMessage ||
    content.pollUpdateMessage ||
    content.keepInChatMessage ||
    content.pinInChatMessage
  ) {
    return false;
  }
  return Boolean(
    content.conversation ||
      content.extendedTextMessage ||
      content.imageMessage ||
      content.documentMessage ||
      content.videoMessage ||
      content.audioMessage
  );
}

/**
 * Mengambil teks murni dari pesan WhatsApp.
 */
export function extractIncomingText(messageObj) {
  const content = unwrapMessageContent(messageObj);
  if (!content) return '';
  if (content.protocolMessage || content.reactionMessage || content.pollUpdateMessage) {
    return '';
  }

  const rawText =
    content.conversation ||
    content.extendedTextMessage?.text ||
    content.imageMessage?.caption ||
    content.documentMessage?.caption ||
    content.videoMessage?.caption ||
    '';

  return String(rawText).trim();
}

function formatSenderIdentity(msg) {
  const rawJid = msg.key?.senderPn || msg.key?.remoteJid || '';
  const cleanNumber = rawJid
    .replace(/@s\.whatsapp\.net$/i, '')
    .replace(/@lid$/i, '')
    .split(':')[0]
    .trim();

  const pushName = (msg.pushName || '').trim();
  if (pushName && cleanNumber) {
    return `${cleanNumber} (${pushName})`;
  }
  return cleanNumber || pushName || 'Mahasiswa WA';
}

function getMessageTimestampMs(msg) {
  const ts = msg?.messageTimestamp;
  if (!ts) return Date.now();
  const num = typeof ts === 'object' && typeof ts.toNumber === 'function' ? ts.toNumber() : Number(ts);
  if (!Number.isFinite(num) || num <= 0) return Date.now();
  return num < 1e12 ? num * 1000 : num;
}

async function checkBackendHealth() {
  try {
    const res = await fetch(BACKEND_HEALTH_URL, { signal: AbortSignal.timeout(5000) });
    if (res.ok) {
      console.log(`[Backend] Terhubung ke FastAPI SatuPintu AI (${BACKEND_CHAT_URL})`);
      return true;
    }
    console.warn(`[Backend] FastAPI merespons HTTP ${res.status}. Pastikan server Python aktif.`);
    return false;
  } catch (err) {
    console.warn(
      `[PERINGATAN] Backend FastAPI belum terdeteksi di ${BACKEND_CHAT_URL} (${err.message}).\n` +
        `Pastikan Terminal 1 menjalankan server FastAPI terlebih dahulu!`
    );
    return false;
  }
}

async function forwardToSatuPintuBackend(sender, messageText) {
  const response = await fetch(BACKEND_CHAT_URL, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      sender,
      message: messageText,
    }),
    signal: AbortSignal.timeout(45000),
  });

  if (!response.ok) {
    const errBody = await response.text().catch(() => '');
    throw new Error(`HTTP ${response.status}: ${errBody.slice(0, 160)}`);
  }

  return response.json();
}

/**
 * Memanggil POST /api/tickets/{ticketId}/resolve-by-admin di latar belakang saat Admin membalas manual di WA Business.
 */
export function resolveTicketByAdminInBackground(ticketId, adminReplyText = '') {
  if (!ticketId) return Promise.resolve(null);
  const url = `${BACKEND_BASE_URL}/api/tickets/${encodeURIComponent(ticketId)}/resolve-by-admin`;
  const summary = adminReplyText || '[Balasan media/lampiran dari Admin di WhatsApp Business]';

  return fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ admin_reply: summary }),
    signal: AbortSignal.timeout(10000),
  })
    .then(async (res) => {
      if (!res.ok) {
        const txt = await res.text().catch(() => '');
        console.warn(`   [Resolve-Admin] Gagal update tiket ${ticketId} (HTTP ${res.status}: ${txt.slice(0, 100)})`);
        return null;
      }
      const data = await res.json();
      console.log(`   📋 [TIKET UPDATE] Tiket ${ticketId} otomatis diubah menjadi RESOLVED_BY_ADMIN.`);
      return data;
    })
    .catch((err) => {
      console.warn(`   [Resolve-Admin] Gagal menghubungi backend untuk tiket ${ticketId}: ${err.message}`);
      return null;
    });
}

// Antrean per pengirim agar balasan berurutan dan natural
const senderQueues = new Map();

function enqueueForSender(remoteJid, taskFn) {
  const prev = senderQueues.get(remoteJid) || Promise.resolve();
  const next = prev
    .then(taskFn)
    .catch((err) => {
      console.error(`[Error Antrean ${remoteJid}]:`, err.message);
    })
    .finally(() => {
      if (senderQueues.get(remoteJid) === next) {
        senderQueues.delete(remoteJid);
      }
    });
  senderQueues.set(remoteJid, next);
}

/**
 * Handler inti `messages.upsert` (diekspor agar juga dapat diuji secara otomatis).
 */
export async function handleMessagesUpsert(sock, upsert) {
  const upsertType = upsert?.type;
  if (upsertType !== 'notify' && upsertType !== 'append') return;

  for (const msg of upsert.messages || []) {
    if (!msg?.key || !msg.message) continue;

    const remoteJid = msg.key.remoteJid || '';
    const msgId = msg.key.id || '';

    // 0. Abaikan semua pantulan/echo pesan yang dikirim oleh bot sendiri (termasuk notifikasi ke diri sendiri)
    if (msgId && botSentIds.has(msgId)) {
      continue;
    }

    // 1. Abaikan status/story WhatsApp (status@broadcast), grup (@g.us), dan saluran (@newsletter)
    if (!remoteJid || remoteJid === 'status@broadcast' || remoteJid.endsWith('@broadcast')) {
      continue;
    }
    if (remoteJid.endsWith('@g.us') || remoteJid.endsWith('@newsletter')) {
      continue;
    }
    // Pastikan hanya memproses chat pribadi (@s.whatsapp.net atau @lid WA Business)
    if (!remoteJid.endsWith('@s.whatsapp.net') && !remoteJid.endsWith('@lid')) {
      continue;
    }

    // =========================================================================
    // A. DETEKSI PESAN KELUAR (fromMe === true): Bedakan Bot vs Balasan Manual Admin
    // =========================================================================
    if (msg.key.fromMe === true) {
      // Abaikan jika pesan ini dikirim oleh bot sendiri
      if (botSentIds.has(msgId)) {
        continue;
      }
      if (!isRealConversationMessage(msg.message)) {
        continue;
      }

      const pausedSession = getActivePausedChat(remoteJid, msg.key);
      if (!pausedSession) {
        // Bukan chat yang sedang dalam sesi eskalasi/pausedChats -> abaikan pesan fromMe biasa
        continue;
      }

      // Jika event bertipe 'append' (sinkronisasi offline), pastikan pesan dikirim SETELAH sesi pause dimulai
      if (upsertType === 'append') {
        const msgTs = getMessageTimestampMs(msg);
        if (msgTs < pausedSession.pausedAt - 5000) {
          continue;
        }
      }

      if (rememberMessageId(`admin:${msgId}`)) continue;

      const adminText = extractIncomingText(msg.message);
      pausedSession.pausedAt = Date.now(); // Perbarui waktu aktivitas handover

      console.log(`\n👨‍💼 [ADMIN MANUAL REPLY] Terdeteksi balasan Admin di WA Business ke ${pausedSession.remoteJid}`);
      if (adminText) {
        console.log(`   Isi Balasan : "${adminText}"`);
      }

      // Panggil POST /api/tickets/{ticketId}/resolve-by-admin di latar belakang tanpa memblokir
      resolveTicketByAdminInBackground(pausedSession.ticketId, adminText);

      // Jika balasan manual admin mengandung `#selesai` (case-insensitive), aktifkan kembali AI segera!
      if (/#selesai(?:\b|$)/i.test(adminText) || adminText.toLowerCase().includes('#selesai')) {
        resumePausedChat(
          pausedSession.remoteJid,
          `🟢 [MODE AI AKTIF KEMBALI] Admin mengirim "#selesai" pada chat ${pausedSession.remoteJid} ` +
            `(Tiket: ${pausedSession.ticketId}). Bot SatuPintu AI siap melayani pesan berikutnya!`
        );
      }
      continue;
    }

    // =========================================================================
    // B. PESAN MASUK DARI MAHASISWA (fromMe === false)
    // =========================================================================
    // Untuk pesan mahasiswa, hanya proses pesan real-time ('notify'), abaikan sinkronisasi riwayat lama
    if (upsertType !== 'notify') continue;

    if (rememberMessageId(msgId)) continue;

    const text = extractIncomingText(msg.message);
    if (!text) continue;

    const senderIdentity = formatSenderIdentity(msg);

    // Cek apakah mahasiswa ini sedang dalam sesi Human Handover (`pausedChats`)
    const activePause = getActivePausedChat(remoteJid, msg.key);
    if (activePause) {
      // Perbarui timestamp aktivitas agar obrolan aktif admin-mahasiswa tidak terputus di tengah jalan,
      // namun akan otomatis pulih ke AI bila hening 15 menit tanpa aktivitas
      activePause.pausedAt = Date.now();
      console.log(
        `\n🤫 [AI DIJEDA / HUMAN HANDOVER] Pesan dari ${senderIdentity} tidak dikirim ke AI ` +
          `(sedang ditangani Admin di WA Business — Tiket: ${activePause.ticketId}).`
      );
      continue;
    }

    enqueueForSender(remoteJid, async () => {
      // Cek ulang kalau-kalau status berubah saat menunggu antrean
      const pauseCheck = getActivePausedChat(remoteJid, msg.key);
      if (pauseCheck) {
        pauseCheck.pausedAt = Date.now();
        return;
      }

      console.log(`\n📩 [CHAT MASUK] Dari: ${senderIdentity}`);
      console.log(`   Pesan : "${text}"`);

      try {
        await sock.readMessages([msg.key]).catch(() => {});
        await sock.sendPresenceUpdate('composing', remoteJid).catch(() => {});

        const result = await forwardToSatuPintuBackend(senderIdentity, text);
        const replyText = (result?.reply || '').trim();

        if (!replyText) {
          console.warn('   [Peringatan] Balasan dari backend kosong, pesan tidak dikirim.');
          await sock.sendPresenceUpdate('paused', remoteJid).catch(() => {});
          return;
        }

        // Jika respons FastAPI berstatus ESKALASI_ADMIN, aktifkan Auto-Pause AI untuk remoteJid ini
        const ticketStatus = result?.ticket?.status;
        const ticketId = result?.ticket?.ticket_id;
        const isEscalated = ticketStatus === 'ESKALASI_ADMIN' && Boolean(ticketId);
        if (isEscalated) {
          pauseChatForHandover(remoteJid, ticketId, msg.key);
          console.log(
            `   ⏸️  [HUMAN HANDOVER AKTIF] Chat ${normalizeJid(remoteJid)} dimasukkan ke pausedChats ` +
              `(Tiket: ${ticketId}). AI dijeda hingga Admin mengetik "#selesai" atau 15 menit tanpa aktivitas.`
          );
        }

        // Jeda balas natural 1,5 - 2,0 detik (simulasi mengetik) sebelum mengirim jawaban
        const typingDelay = randomTypingDelay();
        await sock.sendPresenceUpdate('composing', remoteJid).catch(() => {});
        console.log(
          `   🤖 [NLP] Lapis ${result.layer} | Kategori: ${result.category} (${result.confidence_pct}%)` +
            (result.ticket ? ` | Tiket: ${result.ticket.ticket_id} (${result.ticket.status})` : ' | Tanpa Tiket')
        );
        console.log(`   ⌨️  Simulasi mengetik selama ${(typingDelay / 1000).toFixed(2)} detik...`);
        await sleep(typingDelay);

        await sock.sendPresenceUpdate('paused', remoteJid).catch(() => {});
        await sendBotMessage(sock, remoteJid, { text: replyText });
        console.log(`   ✅ [TERKIRIM] Balasan terkirim ke ${senderIdentity}`);

        // Tindak lanjut khusus ESKALASI_ADMIN tepat setelah balasan eskalasi terkirim ke mahasiswa:
        // 1) Tandai chat mahasiswa sebagai Belum Dibaca (titik hijau) di WA Business
        // 2) Kirim pesan ringkasan notifikasi eskalasi ke ADMIN_NOTIFY_JID atau chat diri sendiri (sock.user.id)
        if (isEscalated) {
          if (typeof sock.chatModify === 'function') {
            const msgForUnread = msg.messageTimestamp
              ? msg
              : { ...msg, messageTimestamp: Math.floor(Date.now() / 1000) };
            await sock
              .chatModify({ markRead: false, lastMessages: [msgForUnread] }, remoteJid)
              .then(() => {
                console.log(`   🟢 [UNREAD BADGE] Chat ${senderIdentity} ditandai Belum Dibaca di WA Business.`);
              })
              .catch((err) => {
                console.warn(`   [Unread Warning] Gagal menandai unread pada ${remoteJid}: ${err.message}`);
              });
          }

          const notifyJid = resolveAdminNotifyJid(sock);
          if (notifyJid) {
            const escalationSummary =
              `🔔 *NOTIFIKASI ESKALASI ADMIN — SATUPINTU AI*\n\n` +
              `🎫 *Nomor Tiket* : \`${ticketId}\`\n` +
              `👤 *Pengirim* : ${senderIdentity}\n` +
              `🏢 *Unit Tujuan* : ${result.ticket?.unit_tujuan || '-'}\n` +
              `⏱️ *Estimasi SLA* : ${result.ticket?.sla || '-'}\n` +
              `📊 *Prediksi Awal* : ${result.category} (${result.confidence_pct}%)\n\n` +
              `💬 *Isi Pertanyaan* :\n"${text}"\n\n` +
              `👉 _Chat mahasiswa telah ditandai *Belum Dibaca* & AI dijeda otomatis. Silakan balas langsung di chat mahasiswa (akhiri dengan *#selesai* jika percakapan tuntas agar AI aktif kembali)._`;

            await sendBotMessage(sock, notifyJid, { text: escalationSummary })
              .then(() => {
                console.log(`   📣 [ADMIN NOTIFY] Ringkasan eskalasi ${ticketId} dikirim ke ${notifyJid}`);
              })
              .catch((err) => {
                console.warn(`   [Notify Warning] Gagal mengirim notifikasi eskalasi ke ${notifyJid}: ${err.message}`);
              });
          }
        }
      } catch (err) {
        console.error(`   ❌ [GAGAL] Kendala saat memproses pesan dari ${senderIdentity}:`, err.message);
        await sock.sendPresenceUpdate('paused', remoteJid).catch(() => {});

        const fallbackDelay = randomTypingDelay();
        await sleep(fallbackDelay);
        await sendBotMessage(sock, remoteJid, {
          text:
            'Mohon maaf Kak 🙏, sistem pusat *SatuPintu AI* sedang dalam pemeliharaan sesaat. ' +
            'Silakan kirim ulang pertanyaan Kakak beberapa saat lagi ya. Terima kasih!',
        }).catch(() => {});
      }
    });
  }
}

async function startWhatsAppBridge() {
  const args = process.argv.slice(2);

  if (args.includes('--reset-auth')) {
    if (fs.existsSync(AUTH_DIR)) {
      fs.rmSync(AUTH_DIR, { recursive: true, force: true });
      console.log('[Auth] Sesi login lama berhasil dihapus (`auth_info_baileys/`).');
    }
  }

  await checkBackendHealth();

  if (args.includes('--dry-run')) {
    console.log('[Dry-Run] Modul WA Bridge (dengan Human Handover) siap dijalankan.');
    process.exit(0);
  }

  // Pembersihan berkala sesi pausedChats yang sudah melewati 15 menit tanpa aktivitas
  const cleanupTimer = setInterval(() => cleanupExpiredPausedChats(), 30 * 1000);
  if (typeof cleanupTimer.unref === 'function') {
    cleanupTimer.unref();
  }

  const { state, saveCreds } = await useMultiFileAuthState(AUTH_DIR);

  let version = [2, 3000, 1017531287];
  try {
    const latest = await fetchLatestBaileysVersion();
    if (latest?.version) {
      version = latest.version;
      console.log(`[Baileys] Menggunakan protokol WhatsApp Web v${version.join('.')}`);
    }
  } catch {
    console.log(`[Baileys] Menggunakan versi protokol fallback v${version.join('.')}`);
  }

  const createSocket = typeof makeWASocket === 'function' ? makeWASocket : makeWASocket.default;

  const sock = createSocket({
    version,
    auth: state,
    logger: pino({ level: 'silent' }),
    printQRInTerminal: false,
    browser: Browsers.windows('SatuPintu AI - Jurusan Informatika'),
    syncFullHistory: false,
    markOnlineOnConnect: false,
    generateHighQualityLinkPreview: false,
  });

  sock.ev.on('creds.update', saveCreds);

  sock.ev.on('connection.update', async (update) => {
    const { connection, lastDisconnect, qr } = update;

    if (qr) {
      console.log('\n============================================================');
      console.log('📱 SCAN KODE QR WHATSAPP BUSINESS — SATUPINTU AI');
      console.log('1. Buka aplikasi WhatsApp Business di HP Anda');
      console.log('2. Ketuk Menu (⋮) / Pengaturan -> Perangkat Tertaut');
      console.log('3. Pilih "Tautkan Perangkat" lalu arahkan kamera ke QR berikut:');
      console.log('============================================================\n');
      qrcode.generate(qr, { small: true });
      console.log('\nMenunggu pemindaian QR dari WhatsApp Business...\n');

      if (args.includes('--verify-qr')) {
        console.log('[Verify-QR] Kode QR berhasil dibangkitkan dan ditampilkan di terminal!');
        try {
          sock.end(undefined);
        } catch {}
        if (fs.existsSync(AUTH_DIR)) {
          fs.rmSync(AUTH_DIR, { recursive: true, force: true });
        }
        process.exit(0);
      }
    }

    if (connection === 'open') {
      const meId = sock.user?.id ? sock.user.id.split(':')[0] : 'Akun Tertaut';
      const meName = sock.user?.name || 'WhatsApp Business';
      console.log('\n============================================================');
      console.log(`✅ TERHUBUNG KE WHATSAPP BUSINESS: ${meName} (${meId})`);
      console.log(`🔗 Endpoint Backend : ${BACKEND_CHAT_URL}`);
      console.log('🛡️ Filter Aktif     : Hanya Chat Pribadi Masuk (abaikan grup, status, & fromMe bot)');
      console.log('🤝 Human Handover   : Auto-Pause AI saat ESKALASI_ADMIN (15m timeout / tag #selesai)');
      console.log('⌨️ Jeda Anti-Spam   : Simulasi mengetik 1,5 - 2,0 detik sebelum kirim');
      console.log('============================================================\n');
    }

    if (connection === 'close') {
      clearInterval(cleanupTimer);
      const statusCode = lastDisconnect?.error?.output?.statusCode;
      const isLoggedOut = statusCode === DisconnectReason.loggedOut;

      console.warn(
        `[Koneksi Terputus] Kode status: ${statusCode ?? 'unknown'} | LoggedOut: ${isLoggedOut}`
      );

      if (isLoggedOut) {
        console.warn(
          '[Auth] Perangkat dikeluarkan dari WhatsApp di HP. Menghapus sesi lama dan menyiapkan QR baru dalam 3 detik...'
        );
        if (fs.existsSync(AUTH_DIR)) {
          fs.rmSync(AUTH_DIR, { recursive: true, force: true });
        }
        await sleep(3000);
        startWhatsAppBridge();
      } else {
        console.log('[Reconnect] Menyambungkan ulang ke WhatsApp dalam 3 detik...');
        await sleep(3000);
        startWhatsAppBridge();
      }
    }
  });

  sock.ev.on('messages.upsert', async (upsert) => {
    await handleMessagesUpsert(sock, upsert);
  });
}

// Jalankan bridge hanya ketika file ini dieksekusi langsung (`node index.js`), bukan ketika di-import untuk unit test
const invokedPath = process.argv[1] ? path.resolve(process.argv[1]) : '';
if (invokedPath === __filename) {
  startWhatsAppBridge().catch((err) => {
    console.error('[Fatal Error WA Bridge]:', err);
    process.exit(1);
  });
}
