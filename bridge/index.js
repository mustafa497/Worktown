/**
 * Multi-Tenant Baileys WhatsApp Transport Gateway.
 *
 * Strictly handles:
 * 1. Multi-session WhatsApp sockets keyed by `agent_id` (`Map<agent_id, WhatsAppSession>`)
 * 2. PostgreSQL auth persistence + per-agent advisory lock (`pg_auth_state.js`)
 * 3. Human typing/reading pacing realism (`realism.js`) + per-chat abort & debounce
 * 4. Forwarding inbound/fromMe/session/recovery events to Python FastAPI (`/internal/wa/*`)
 * 5. Authenticated internal HTTP control API on :3001 (`/sessions/{agent_id}/*`)
 *
 * ZERO SQLite files, ZERO disk auth JSON, ZERO Workhall rules, ZERO wildcard CORS.
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import makeWASocket, {
    DisconnectReason,
    downloadMediaMessage,
    fetchLatestBaileysVersion,
    makeCacheableSignalKeyStore,
} from '@whiskeysockets/baileys';
import pg from 'pg';
import pino from 'pino';

import {
    acquireAgentAdvisoryLock,
    clearPostgresAuthState,
    savedFileAgents,
    USE_FILES,
    usePostgresAuthState,
} from './auth_store.js';
import {
    calculateCongestionMetrics,
    calculateReadingDelay,
    calculateStaggerGap,
    calculateTypingBudget,
} from './realism.js';

const { Pool } = pg;
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..');

function loadRootEnvIfPresent() {
    const envPath = path.join(REPO_ROOT, '.env');
    if (!fs.existsSync(envPath)) return;
    try {
        for (const rawLine of fs.readFileSync(envPath, 'utf8').split(/\r?\n/)) {
            const line = rawLine.trim();
            if (!line || line.startsWith('#') || !line.includes('=')) continue;
            const eqIdx = line.indexOf('=');
            const k = line.slice(0, eqIdx).trim();
            let v = line.slice(eqIdx + 1).trim();
            if ((v.startsWith('"') && v.endsWith('"')) || (v.startsWith("'") && v.endsWith("'"))) {
                v = v.slice(1, -1);
            }
            if (!(k in process.env)) {
                process.env[k] = v;
            }
        }
    } catch (_) {
        // Non-fatal in containerized environments
    }
}
loadRootEnvIfPresent();

const ENV = (process.env.ENV || 'dev').toLowerCase();
const BRIDGE_PORT = Number(process.env.BRIDGE_PORT || 3001);
const BACKEND_URL = (process.env.BACKEND_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '');
const BRIDGE_API_KEY = (process.env.BRIDGE_API_KEY || '').trim();
const DATABASE_URL = process.env.DATABASE_URL || 'postgresql://workhall:workhall@localhost:5432/workhall';
const DEBOUNCE_MS = Number(process.env.INBOUND_DEBOUNCE_MS || 1200);
const SUSTAINED_DISCONNECT_ALERT_MS = Number(process.env.SUSTAINED_DISCONNECT_ALERT_MS || 45000);
const LOCAL_OPEN_ENVS = new Set(['dev', 'test', 'local']);

function maskPhoneOrJid(val) {
    const s = String(val || '');
    const d = s.replace(/\D/g, '');
    if (d.length < 6) return s;
    return `***${d.slice(-4)}`;
}

function logEvent(level, event, fields = {}) {
    const clean = { ts: new Date().toISOString(), level, event };
    for (const [k, v] of Object.entries(fields)) {
        const lk = k.toLowerCase();
        if (lk.includes('secret') || lk.includes('key') || lk.includes('pairing_code')) {
            clean[k] = '[REDACTED]';
        } else if (lk.includes('phone') || lk.includes('jid') || lk === 'to' || lk === 'wa_id') {
            clean[k] = maskPhoneOrJid(v);
        } else {
            clean[k] = v;
        }
    }
    const line = JSON.stringify(clean);
    if (level === 'error') console.error(line);
    else if (level === 'warn') console.warn(line);
    else console.log(line);
}

const logger = pino({ level: process.env.BAILEYS_LOG_LEVEL || 'silent' });
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

export function constantTimeEqual(a, b) {
    if (!a || !b) return false;
    const bufA = Buffer.from(String(a), 'utf8');
    const bufB = Buffer.from(String(b), 'utf8');
    if (bufA.length !== bufB.length) return false;
    return crypto.timingSafeEqual(bufA, bufB);
}

export function checkBridgeAuth(req) {
    if (!BRIDGE_API_KEY) {
        if (LOCAL_OPEN_ENVS.has(ENV)) return { ok: true };
        return { ok: false, status: 503, error: 'BRIDGE_API_KEY not configured' };
    }
    const provided = req.headers['x-bridge-key'];
    if (!constantTimeEqual(provided, BRIDGE_API_KEY)) {
        return { ok: false, status: 401, error: 'Unauthorized: invalid X-Bridge-Key' };
    }
    return { ok: true };
}

function sendJson(res, statusCode, payload) {
    res.statusCode = statusCode;
    res.setHeader('Content-Type', 'application/json');
    res.end(JSON.stringify(payload));
}

function readJsonBody(req, maxBytes = 2 * 1024 * 1024) {
    return new Promise((resolve, reject) => {
        let size = 0;
        const chunks = [];
        req.on('data', (chunk) => {
            size += chunk.length;
            if (size > maxBytes) {
                reject(new Error('Request body too large'));
                req.destroy();
                return;
            }
            chunks.push(chunk);
        });
        req.on('end', () => {
            try {
                const raw = Buffer.concat(chunks).toString('utf8');
                resolve(raw ? JSON.parse(raw) : {});
            } catch (err) {
                reject(new Error('Invalid JSON payload'));
            }
        });
        req.on('error', reject);
    });
}

async function backendPost(routePath, bodyObj, traceId = '', timeoutMs = 35000) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    const headers = { 'Content-Type': 'application/json' };
    if (BRIDGE_API_KEY) headers['X-Bridge-Key'] = BRIDGE_API_KEY;
    if (traceId) headers['X-Trace-Id'] = traceId;
    try {
        const resp = await fetch(`${BACKEND_URL}${routePath}`, {
            method: 'POST',
            headers,
            body: JSON.stringify(bodyObj),
            signal: controller.signal,
        });
        const text = await resp.text();
        let data = {};
        try {
            data = text ? JSON.parse(text) : {};
        } catch (_) {
            data = { raw: text };
        }
        return { status: resp.status, data };
    } finally {
        clearTimeout(timer);
    }
}

function naturalizeHumanText(text) {
    return String(text || '').replace(/!+/g, '.').trim();
}

function generateVoiceWaveform(numBars = 64) {
    const bars = [];
    for (let i = 0; i < numBars; i++) {
        bars.push(Math.min(100, Math.max(15, Math.round(35 + 45 * Math.abs(Math.sin(i * 0.25))))));
    }
    return Buffer.from(bars);
}

class GlobalPresenceLock {
    constructor() {
        this.currentHolder = null;
        this.waiters = [];
    }

    async acquire(chatId) {
        if (!this.currentHolder) {
            this.currentHolder = chatId;
            return;
        }
        await new Promise((resolve) => this.waiters.push({ chatId, resolve }));
        this.currentHolder = chatId;
    }

    release(chatId) {
        if (this.currentHolder !== chatId) return;
        if (this.waiters.length > 0) {
            const next = this.waiters.shift();
            this.currentHolder = next.chatId;
            next.resolve();
        } else {
            this.currentHolder = null;
        }
    }
}

class ActiveDeskController {
    constructor(maxConcurrent = 3) {
        this.maxConcurrent = maxConcurrent;
        this.activeSlots = new Set();
        this.waitingQueue = [];
    }

    getCongestionMetrics() {
        return calculateCongestionMetrics(this.activeSlots.size, this.waitingQueue.length);
    }

    async acquireSlot(remoteJid) {
        if (this.activeSlots.has(remoteJid)) return;
        if (this.activeSlots.size < this.maxConcurrent) {
            this.activeSlots.add(remoteJid);
            return;
        }
        await new Promise((resolve) => this.waitingQueue.push({ remoteJid, resolve }));
    }

    releaseSlot(remoteJid) {
        if (!this.activeSlots.delete(remoteJid)) return;
        if (this.waitingQueue.length > 0) {
            const next = this.waitingQueue.shift();
            this.activeSlots.add(next.remoteJid);
            next.resolve();
        }
    }
}

class StaggeredReadController {
    constructor() {
        this.lastReadTime = 0;
        this.chain = Promise.resolve();
    }

    async scheduleRead(sock, keys, wordCount, congestion, signal = null) {
        if (!keys || keys.length === 0) return;
        const { compressionMultiplier } = congestion;
        return new Promise((resolve) => {
            this.chain = this.chain.then(async () => {
                if (signal?.aborted || !sock) {
                    resolve(false);
                    return;
                }
                const readDelay = calculateReadingDelay(wordCount, compressionMultiplier);
                const staggerGap = calculateStaggerGap(compressionMultiplier);
                const waitMs = Math.max(readDelay, this.lastReadTime + staggerGap - Date.now());
                if (waitMs > 0) {
                    await sleep(waitMs);
                }
                if (signal?.aborted || !sock) {
                    resolve(false);
                    return;
                }
                try {
                    await sock.readMessages(keys);
                    this.lastReadTime = Date.now();
                    resolve(true);
                } catch (_) {
                    resolve(false);
                }
            }).catch(() => resolve(false));
        });
    }
}

function normalizeTargetJid(raw) {
    const str = String(raw || '').trim();
    if (!str) return '';
    if (str.includes('@')) return str;
    const digits = str.replace(/\D/g, '');
    return digits ? `${digits}@s.whatsapp.net` : '';
}

export class WhatsAppSession {
    constructor(agentId, manager, activeDeskConcurrency = 3) {
        this.agentId = agentId;
        this.manager = manager;
        this.sock = null;
        this.authState = null;
        this.saveCreds = null;
        this.advisoryLock = null;
        this.connectionStatus = 'unpaired';
        this.latestPairingCode = null;
        this.disconnectReason = null;
        this.pairingAttempted = false;
        this.stopping = false;
        this.botSentIds = new Set();
        this.globalPresence = new GlobalPresenceLock();
        const cap = Math.max(1, Math.min(10, Number(activeDeskConcurrency || 3)));
        this.activeDesk = new ActiveDeskController(cap);
        this.staggeredRead = new StaggeredReadController();
        this.conversationQueues = new Map();
        this.activeTypingControllers = new Map();
        this.reconnectTimer = null;
        this.reconnectAttempts = 0;
        this.badSessionCount = 0;
        this.sustainedDisconnectTimer = null;
        this._resolveQrReady = null;
        this._qrReadyPromise = null;
    }

    setDeskConcurrency(cap) {
        const clean = Math.max(1, Math.min(10, Number(cap || 3)));
        this.activeDesk.maxConcurrent = clean;
    }

    trackBotSentId(waMessageId) {
        if (!waMessageId) return;
        this.botSentIds.add(waMessageId);
        if (this.botSentIds.size > 1000) {
            const first = this.botSentIds.values().next().value;
            this.botSentIds.delete(first);
        }
    }

    abortChat(remoteJid) {
        const ctrl = this.activeTypingControllers.get(remoteJid);
        if (ctrl) {
            ctrl.abort('interrupted');
            this.activeTypingControllers.delete(remoteJid);
        }
        const q = this.conversationQueues.get(remoteJid);
        if (q?.timer) {
            clearTimeout(q.timer);
            q.timer = null;
        }
    }

    async ensureLock() {
        if (this.advisoryLock) return true;
        this.advisoryLock = await acquireAgentAdvisoryLock(this.manager.pool, this.agentId);
        return Boolean(this.advisoryLock);
    }

    async releaseLock() {
        if (this.advisoryLock) {
            await this.advisoryLock.release().catch(() => {});
            this.advisoryLock = null;
        }
    }

    async reportSessionEvent(event, waStatus, extra = {}) {
        try {
            await backendPost('/internal/wa/session-event', {
                agent_id: this.agentId,
                event,
                wa_status: waStatus,
                bot_jid: this.sock?.user?.id || null,
                ...extra,
            });
        } catch (err) {
            console.warn(`[${this.agentId}] Failed to report session event (${event}):`, err.message);
        }
    }

    async start({ clearUnconfirmedCreds = false } = {}) {
        if (this.stopping || this.sock) return;

        const locked = await this.ensureLock();
        if (!locked) {
            this.connectionStatus = 'error';
            throw new Error(`Agent ${this.agentId} advisory lock held by another bridge process`);
        }

        if (clearUnconfirmedCreds) {
            const loaded = await usePostgresAuthState(this.manager.pool, this.agentId);
            if (!loaded.state.creds?.registered) {
                await clearPostgresAuthState(this.manager.pool, this.agentId);
            }
        }

        const { state, saveCreds } = await usePostgresAuthState(this.manager.pool, this.agentId);
        this.authState = state;
        this.saveCreds = saveCreds;

        const version = await this.manager.getBaileysVersion();
        this.connectionStatus = 'connecting';
        this._qrReadyPromise = new Promise((resolve) => {
            this._resolveQrReady = resolve;
        });

        const sock = makeWASocket({
            version,
            logger,
            printQRInTerminal: false,
            auth: {
                creds: state.creds,
                keys: makeCacheableSignalKeyStore(state.keys, logger),
            },
            generateHighQualityLinkPreview: false,
            syncFullHistory: false,
            fireInitQueries: false,
            shouldSyncHistoryMessage: () => false,
            connectTimeoutMs: 60000,
            defaultQueryTimeoutMs: 60000,
            keepAliveIntervalMs: 30000,
            markOnlineOnConnect: true,
        });
        this.sock = sock;

        sock.ev.on('creds.update', async () => {
            try {
                await saveCreds();
            } catch (err) {
                console.error(`[${this.agentId}] Failed saving PG creds:`, err.message);
            }
        });

        sock.ev.on('connection.update', async (update) => {
            const { connection, lastDisconnect, qr } = update;
            if (connection) {
                this.connectionStatus = connection;
            }
            if (qr && this._resolveQrReady) {
                this._resolveQrReady();
                this._resolveQrReady = null;
            }

            if (connection === 'open') {
                this.reconnectAttempts = 0;
                this.badSessionCount = 0;
                this.disconnectReason = null;
                this.latestPairingCode = null;
                this.pairingAttempted = false;
                if (this.reconnectTimer) {
                    clearTimeout(this.reconnectTimer);
                    this.reconnectTimer = null;
                }
                if (this.sustainedDisconnectTimer) {
                    clearTimeout(this.sustainedDisconnectTimer);
                    this.sustainedDisconnectTimer = null;
                }
                const botJid = sock.user?.id || '';
                const whatsappPhone = botJid ? botJid.split(':')[0].replace(/\D/g, '') : null;
                logEvent('info', 'wa_connected', { agent_id: this.agentId, bot_jid: botJid });
                await this.reportSessionEvent('connected', 'connected', {
                    bot_jid: botJid || null,
                    whatsapp_phone: whatsappPhone,
                });
                this.runPendingRecovery().catch((e) =>
                    logEvent('warn', 'wa_recovery_error', { agent_id: this.agentId, error: e.message })
                );
                return;
            }

            if (connection === 'close') {
                const statusCode = lastDisconnect?.error?.output?.statusCode;
                this.disconnectReason = String(statusCode || 'closed');
                try {
                    sock.ev.removeAllListeners();
                    sock.ws?.close();
                } catch (_) {}
                if (this.sock === sock) {
                    this.sock = null;
                }

                if (this.stopping) {
                    await this.releaseLock();
                    return;
                }

                if (!this.authState?.creds?.registered && this.pairingAttempted && [401, 408, 428, 515].includes(statusCode)) {
                    logEvent('warn', 'wa_pairing_expired', { agent_id: this.agentId, status_code: statusCode });
                    this.connectionStatus = 'pairing_expired';
                    this.pairingAttempted = false;
                    await clearPostgresAuthState(this.manager.pool, this.agentId).catch(() => {});
                    await this.releaseLock();
                    await this.reportSessionEvent('pairing_expired', 'pairing_expired', {
                        disconnect_reason: 'pairing_expired',
                        detail: 'WhatsApp pairing code expired before device confirmation.',
                    });
                    return;
                }

                if (statusCode === DisconnectReason.loggedOut) {
                    logEvent('warn', 'wa_logged_out', { agent_id: this.agentId });
                    this.connectionStatus = 'logged_out';
                    await clearPostgresAuthState(this.manager.pool, this.agentId).catch(() => {});
                    await this.releaseLock();
                    await this.reportSessionEvent('logged_out', 'logged_out', {
                        disconnect_reason: 'logged_out',
                        detail: 'Phone unlinked or logged out from WhatsApp.',
                    });
                    return;
                }

                if (statusCode === DisconnectReason.connectionReplaced) {
                    logEvent('warn', 'wa_connection_replaced', { agent_id: this.agentId });
                    this.connectionStatus = 'error';
                    await this.releaseLock();
                    await this.reportSessionEvent('connection_replaced', 'error', {
                        disconnect_reason: 'connection_replaced',
                        detail: 'Another WhatsApp Web session replaced this connection.',
                    });
                    return;
                }

                if (statusCode === DisconnectReason.badSession) {
                    this.badSessionCount += 1;
                    if (this.badSessionCount >= 3) {
                        console.error(`[${this.agentId}] Repeated badSession (500). Stopping session.`);
                        this.connectionStatus = 'error';
                        await this.releaseLock();
                        await this.reportSessionEvent('bad_session', 'error', {
                            disconnect_reason: 'bad_session',
                            detail: 'Corrupted Signal session; re-pairing required.',
                        });
                        return;
                    }
                }

                // Transient close -> schedule debounced sustained disconnect check + exponential backoff
                if (!this.sustainedDisconnectTimer) {
                    this.sustainedDisconnectTimer = setTimeout(() => {
                        this.sustainedDisconnectTimer = null;
                        if (this.connectionStatus !== 'open' && !this.stopping) {
                            this.reportSessionEvent('disconnected_sustained', 'disconnected_retrying', {
                                disconnect_reason: this.disconnectReason || 'network_timeout',
                                detail: 'WhatsApp remained disconnected past sustained grace window.',
                            });
                        }
                    }, SUSTAINED_DISCONNECT_ALERT_MS);
                }

                this.reconnectAttempts += 1;
                const backoffMs =
                    Math.min(60000, 3000 * Math.pow(2, Math.min(this.reconnectAttempts - 1, 5))) +
                    Math.floor(Math.random() * 1000);
                this.connectionStatus = 'connecting';
                console.log(`[${this.agentId}] Reconnecting in ${backoffMs}ms (code=${statusCode})`);
                this.reconnectTimer = setTimeout(() => {
                    this.reconnectTimer = null;
                    this.start().catch((err) => {
                        console.error(`[${this.agentId}] Reconnect failed:`, err.message);
                    });
                }, backoffMs);
            }
        });

        sock.ev.on('messages.upsert', async ({ messages, type }) => {
            if (type !== 'notify' || !Array.isArray(messages)) return;
            for (const m of messages) {
                this.onUpsertMessage(m).catch((err) =>
                    console.error(`[${this.agentId}] Inbound handler error:`, err.message)
                );
            }
        });
    }

    async onUpsertMessage(m) {
        const remoteJid = m?.key?.remoteJid;
        if (!remoteJid || remoteJid.includes('@broadcast') || remoteJid.includes('@newsletter') || remoteJid.endsWith('@g.us')) {
            return;
        }
        const messageContent = m.message;
        if (!messageContent) return;

        const waMessageId = m.key.id || `wa_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
        const isAudio = Boolean(messageContent.audioMessage);
        const textBody = (
            messageContent.conversation ||
            messageContent.extendedTextMessage?.text ||
            messageContent.imageMessage?.caption ||
            messageContent.videoMessage?.caption ||
            ''
        ).trim();

        const traceId = crypto.randomBytes(6).toString('hex');

        // Handle owner manual messages / #commands / bot echoes cleanly in Python
        if (m.key.fromMe) {
            if (this.botSentIds.has(waMessageId)) return;
            this.abortChat(remoteJid);
            const quotedId = messageContent.extendedTextMessage?.contextInfo?.stanzaId || null;
            const res = await backendPost(
                '/internal/wa/from-me',
                {
                    agent_id: this.agentId,
                    jid: remoteJid,
                    remote_jid_alt: m.key.remoteJidAlt || null,
                    sender_pn: m.key.senderPn || null,
                    wa_message_id: waMessageId,
                    text: textBody,
                    quoted_message_id: quotedId,
                    trace_id: traceId,
                },
                traceId
            );
            const data = res.data || {};
            if (data.status === 'handshake_forward' && data.target_wa_id && data.reply_text) {
                const targetJid = normalizeTargetJid(data.target_wa_id);
                if (targetJid) {
                    await this.sendTrackedMessage(targetJid, { text: data.reply_text }, undefined, true);
                }
            } else if (data.status === 'command_ack' && data.reply_text) {
                await this.sendTrackedMessage(remoteJid, { text: data.reply_text }, undefined, true);
            }
            return;
        }

        if (!textBody && !isAudio) return;

        // Immediately persist inbound receipt in Postgres BEFORE audio download / 1.2s debounce
        backendPost(
            '/internal/wa/receipt',
            {
                agent_id: this.agentId,
                jid: remoteJid,
                remote_jid_alt: m.key.remoteJidAlt || null,
                sender_pn: m.key.senderPn || null,
                push_name: m.pushName || null,
                wa_message_id: waMessageId,
                msg_type: isAudio ? 'audio' : 'text',
                text: textBody,
                trace_id: traceId,
            },
            traceId,
            5000
        ).catch((err) => logEvent('warn', 'wa_receipt_persist_failed', { agent_id: this.agentId, error: err.message }));

        let audioBase64 = null;
        let mimetype = null;
        if (isAudio) {
            try {
                const buf = await downloadMediaMessage(m, 'buffer', {}, { logger });
                audioBase64 = buf ? buf.toString('base64') : null;
                mimetype = messageContent.audioMessage?.mimetype || 'audio/ogg';
            } catch (err) {
                logEvent('warn', 'wa_audio_download_failed', { agent_id: this.agentId, error: err.message });
            }
        }

        // Interrupt any active bot typing for this customer immediately
        const prevCtrl = this.activeTypingControllers.get(remoteJid);
        if (prevCtrl) {
            prevCtrl.abort('customer_new_message');
            this.activeTypingControllers.delete(remoteJid);
        }

        // Audio turns dispatch immediately; short text messages coalesce across DEBOUNCE_MS
        if (isAudio) {
            await this.dispatchInboundToPython(remoteJid, [m], {
                waMessageId,
                waMessageIds: [waMessageId],
                msgType: 'audio',
                text: textBody,
                audioBase64,
                mimetype,
                senderPn: m.key.senderPn || null,
                remoteJidAlt: m.key.remoteJidAlt || null,
                pushName: m.pushName || null,
                traceId,
            });
            return;
        }

        let entry = this.conversationQueues.get(remoteJid);
        if (!entry) {
            entry = { messages: [], timer: null };
            this.conversationQueues.set(remoteJid, entry);
        }
        entry.messages.push({ m, waMessageId, textBody });
        if (entry.timer) clearTimeout(entry.timer);
        entry.timer = setTimeout(() => {
            const batch = entry.messages.splice(0, entry.messages.length);
            entry.timer = null;
            if (batch.length === 0) return;
            const last = batch[batch.length - 1];
            const combinedText = batch.map((x) => x.textBody).join('\n');
            this.dispatchInboundToPython(
                remoteJid,
                batch.map((x) => x.m),
                {
                    waMessageId: last.waMessageId,
                    waMessageIds: batch.map((x) => x.waMessageId),
                    msgType: 'text',
                    text: combinedText,
                    senderPn: last.m.key.senderPn || null,
                    remoteJidAlt: last.m.key.remoteJidAlt || null,
                    pushName: last.m.pushName || null,
                    traceId,
                }
            ).catch((err) => logEvent('error', 'wa_dispatch_error', { agent_id: this.agentId, error: err.message }));
        }, DEBOUNCE_MS);
    }

    async dispatchInboundToPython(remoteJid, rawMsgs, opts) {
        const res = await backendPost(
            '/internal/wa/inbound',
            {
                agent_id: this.agentId,
                jid: remoteJid,
                remote_jid_alt: opts.remoteJidAlt,
                sender_pn: opts.senderPn,
                push_name: opts.pushName,
                wa_message_id: opts.waMessageId,
                wa_message_ids: opts.waMessageIds || [opts.waMessageId],
                msg_type: opts.msgType,
                text: opts.text,
                audio_base64: opts.audioBase64 || null,
                mimetype: opts.mimetype || null,
                trace_id: opts.traceId,
            },
            opts.traceId
        );
        if (res.status >= 400 || res.data?.status !== 'reply') {
            return;
        }
        const wordCount = String(opts.text || '').split(/\s+/).filter(Boolean).length;
        const msgKeys = rawMsgs.map((x) => x.key).filter(Boolean);
        await this.deliverTurnReply(remoteJid, msgKeys, wordCount, res.data);
    }

    async deliverTurnReply(remoteJid, msgKeys, wordCount, replyPayload) {
        if (!this.sock) return;
        const bubbles = Array.isArray(replyPayload.bubbles) ? replyPayload.bubbles : [];
        if (bubbles.length === 0) return;

        const ctrl = new AbortController();
        this.activeTypingControllers.set(remoteJid, ctrl);

        try {
            await this.activeDesk.acquireSlot(remoteJid);
            const congestion = this.activeDesk.getCongestionMetrics();

            if (msgKeys.length > 0) {
                await this.staggeredRead.scheduleRead(
                    this.sock,
                    msgKeys,
                    wordCount,
                    congestion,
                    ctrl.signal
                );
            }
            if (ctrl.signal.aborted || !this.sock) return;

            if (replyPayload.reaction && msgKeys.length > 0) {
                try {
                    await this.sock.sendMessage(remoteJid, {
                        react: { text: replyPayload.reaction, key: msgKeys[msgKeys.length - 1] },
                    });
                } catch (_) {}
            }

            const meta = replyPayload.meta || {};
            for (let idx = 0; idx < bubbles.length; idx++) {
                if (ctrl.signal.aborted || !this.sock) break;
                const b = bubbles[idx];
                const isVoice = b.type === 'voice' && b.audio_base64;

                await this.globalPresence.acquire(remoteJid);
                try {
                    if (ctrl.signal.aborted || !this.sock) break;
                    if (isVoice) {
                        await this.sock.sendPresenceUpdate('recording', remoteJid).catch(() => {});
                        const recMs = Math.min(8000, Math.max(1800, Number(b.duration || 3) * 800));
                        await sleep(recMs);
                        if (ctrl.signal.aborted || !this.sock) break;
                        const audioBuf = Buffer.from(b.audio_base64, 'base64');
                        const waveBuf = b.waveform ? Buffer.from(b.waveform, 'base64') : generateVoiceWaveform();
                        const sent = await this.sendTrackedMessage(remoteJid, {
                            audio: audioBuf,
                            mimetype: 'audio/ogg; codecs=opus',
                            ptt: true,
                            seconds: Number(b.duration || 3),
                            waveform: waveBuf,
                        });
                        await this.sock.sendPresenceUpdate('paused', remoteJid).catch(() => {});
                        await this.reportDeliveredBubble(replyPayload, idx, b, sent?.key?.id || null, meta);
                    } else {
                        const cleanTxt = naturalizeHumanText(b.content);
                        if (!cleanTxt) continue;
                        const { lambda, compressionMultiplier } = this.activeDesk.getCongestionMetrics();
                        const budget = calculateTypingBudget(cleanTxt.length, lambda, compressionMultiplier);
                        await this.sock.sendPresenceUpdate('composing', remoteJid).catch(() => {});
                        await sleep(Math.min(budget.totalTypingTime, 7000));
                        await this.sock.sendPresenceUpdate('paused', remoteJid).catch(() => {});
                        if (ctrl.signal.aborted || !this.sock) break;
                        const sent = await this.sendTrackedMessage(remoteJid, { text: cleanTxt });
                        await this.reportDeliveredBubble(replyPayload, idx, { ...b, content: cleanTxt }, sent?.key?.id || null, meta);
                    }
                } finally {
                    this.globalPresence.release(remoteJid);
                }
            }
        } finally {
            this.activeDesk.releaseSlot(remoteJid);
            if (this.activeTypingControllers.get(remoteJid) === ctrl) {
                this.activeTypingControllers.delete(remoteJid);
            }
        }
    }

    async reportDeliveredBubble(replyPayload, idx, bubble, waMessageId, meta) {
        const plannedSummary = idx === 0
            ? (replyPayload.bubbles || []).map((b) => ({ type: b.type || 'text', chars: String(b.content || '').length }))
            : null;
        try {
            await backendPost(
                '/internal/wa/delivered',
                {
                    agent_id: this.agentId,
                    conversation_id: replyPayload.conversation_id,
                    wa_id: replyPayload.wa_id,
                    turn_id: replyPayload.turn_id,
                    bubble_index: idx,
                    wa_message_id: waMessageId,
                    msg_type: bubble.type === 'voice' ? 'audio' : 'text',
                    body: bubble.content || '',
                    planned_bubbles: plannedSummary,
                    model_served: meta.model_served || '',
                    prompt_tokens: idx === 0 ? Number(meta.prompt_tokens || 0) : 0,
                    completion_tokens: idx === 0 ? Number(meta.completion_tokens || 0) : 0,
                    llm_cost_usd: idx === 0 ? Number(meta.llm_cost_usd || 0) : 0,
                    tts_chars: Number(bubble.tts_chars || 0),
                    voice_cost_usd: Number(bubble.voice_cost_usd || 0),
                    voice_provider: bubble.voice_provider || null,
                    latency_ms: Number(meta.latency_ms || 0),
                    intent: meta.intent || null,
                    detected_language: meta.detected_language || null,
                    action: meta.action || null,
                    kb_version: meta.kb_version || null,
                    wa_message_ids_acked: idx === 0 ? replyPayload.wa_message_ids_acked || [] : [],
                    trace_id: replyPayload.trace_id || null,
                },
                replyPayload.trace_id || ''
            );
        } catch (err) {
            console.warn(`[${this.agentId}] Failed to report delivered bubble:`, err.message);
        }
    }

    async runPendingRecovery() {
        const res = await backendPost('/internal/wa/pending-recovery', { agent_id: this.agentId });
        const batches = res.data?.batches || [];
        for (const batch of batches) {
            if (!this.sock || this.connectionStatus !== 'open') break;
            const jid = normalizeTargetJid(batch.wa_id);
            if (!jid) continue;
            await this.deliverTurnReply(jid, [], 10, batch);
        }
    }

    async sendTrackedMessage(jid, content, options = undefined, persistEchoInPg = false) {
        if (!this.sock) throw new Error(`Session ${this.agentId} socket is not connected`);
        const sent = await this.sock.sendMessage(jid, content, options);
        if (sent?.key?.id) {
            this.trackBotSentId(sent.key.id);
            if (persistEchoInPg) {
                backendPost('/internal/wa/bot-sent', {
                    agent_id: this.agentId,
                    wa_message_id: sent.key.id,
                }).catch(() => {});
            }
        }
        return sent;
    }

    async requestPairingCode(phoneNumber) {
        const cleanNumber = String(phoneNumber || '').replace(/\D/g, '');
        if (cleanNumber.length < 10) {
            const err = new Error('Invalid phone number for pairing');
            err.statusCode = 400;
            throw err;
        }
        if (this.authState?.creds?.registered) {
            const err = new Error('WhatsApp session is already linked/registered; disconnect first to re-pair');
            err.statusCode = 409;
            throw err;
        }

        this.pairingAttempted = true;
        await this.start({ clearUnconfirmedCreds: true });

        // Wait for Baileys noise handshake / initial QR event before requesting pairing code
        await Promise.race([
            this._qrReadyPromise || Promise.resolve(),
            sleep(4000),
        ]);
        if (!this.sock) {
            const err = new Error('Timed out initializing WhatsApp socket');
            err.statusCode = 504;
            throw err;
        }
        const code = await this.sock.requestPairingCode(cleanNumber);
        this.latestPairingCode = code;
        return code;
    }

    async stop({ clearAuth = false } = {}) {
        this.stopping = true;
        if (this.reconnectTimer) {
            clearTimeout(this.reconnectTimer);
            this.reconnectTimer = null;
        }
        if (this.sustainedDisconnectTimer) {
            clearTimeout(this.sustainedDisconnectTimer);
            this.sustainedDisconnectTimer = null;
        }
        for (const jid of [...this.activeTypingControllers.keys()]) {
            this.abortChat(jid);
        }
        if (this.sock) {
            try {
                if (clearAuth) await this.sock.logout().catch(() => {});
                this.sock.ev.removeAllListeners();
                this.sock.ws?.close();
            } catch (_) {}
            this.sock = null;
        }
        await this.releaseLock();
        if (clearAuth) {
            await clearPostgresAuthState(this.manager.pool, this.agentId).catch(() => {});
            this.connectionStatus = 'logged_out';
        }
    }

    statusPayload() {
        return {
            ok: true,
            agent_id: this.agentId,
            connection: this.connectionStatus,
            registered: Boolean(this.authState?.creds?.registered),
            bot_jid: this.sock?.user?.id || null,
            latest_pairing_code: this.latestPairingCode,
            disconnect_reason: this.disconnectReason,
            active_chats: this.activeTypingControllers.size,
        };
    }
}

export class SessionManager {
    constructor(pool) {
        this.pool = pool;
        this.sessions = new Map();
        this._cachedVersion = null;
        this._versionFetchedAt = 0;
    }

    async getBaileysVersion() {
        const now = Date.now();
        if (this._cachedVersion && now - this._versionFetchedAt < 3600_000) {
            return this._cachedVersion;
        }
        const { version } = await fetchLatestBaileysVersion();
        this._cachedVersion = version;
        this._versionFetchedAt = now;
        return version;
    }

    getOrCreate(agentId, activeDeskConcurrency = 3) {
        let sess = this.sessions.get(agentId);
        if (!sess) {
            sess = new WhatsAppSession(agentId, this, activeDeskConcurrency);
            this.sessions.set(agentId, sess);
        } else if (activeDeskConcurrency) {
            sess.setDeskConcurrency(activeDeskConcurrency);
        }
        return sess;
    }

    async bootAllActiveSessions() {
        if (USE_FILES) {
            for (const agentId of savedFileAgents()) {
                this.getOrCreate(agentId).start().catch((err) =>
                    logEvent('warn', 'wa_boot_session_failed', { agent_id: agentId, error: err.message })
                );
                await sleep(250);
            }
            return;
        }
        const res = await this.pool.query(
            `SELECT a.agent_id, COALESCE(a.active_desk_concurrency, 3) AS active_desk_concurrency
             FROM agents a
             JOIN wa_auth_creds c ON c.agent_id = a.agent_id
             WHERE a.is_active = TRUE AND a.wa_status NOT IN ('logged_out', 'pairing_expired')`
        );
        for (const row of res.rows) {
            const sess = this.getOrCreate(row.agent_id, row.active_desk_concurrency);
            sess.start().catch((err) =>
                logEvent('warn', 'wa_boot_session_failed', { agent_id: row.agent_id, error: err.message })
            );
            await sleep(250);
        }
    }

    async removeSession(agentId, { clearAuth = true } = {}) {
        const sess = this.sessions.get(agentId);
        if (sess) {
            await sess.stop({ clearAuth });
            this.sessions.delete(agentId);
        } else if (clearAuth) {
            await clearPostgresAuthState(this.pool, agentId).catch(() => {});
        }
    }

    statusSummary() {
        const sessions = {};
        let connectedCount = 0;
        for (const [id, sess] of this.sessions.entries()) {
            const st = sess.statusPayload();
            sessions[id] = st;
            if (st.connection === 'open') connectedCount += 1;
        }
        return {
            ok: true,
            connected_count: connectedCount,
            sessions,
        };
    }

    async shutdown() {
        await Promise.all(
            [...this.sessions.values()].map((s) => s.stop({ clearAuth: false }).catch(() => {}))
        );
    }
}

export function createControlServer(manager) {
    return http.createServer(async (req, res) => {
        const auth = checkBridgeAuth(req);
        if (!auth.ok) {
            return sendJson(res, auth.status, { ok: false, error: auth.error });
        }

        const urlObj = new URL(req.url || '/', `http://${req.headers.host || 'localhost'}`);
        const pathname = urlObj.pathname;

        if (req.method === 'GET' && pathname === '/status') {
            return sendJson(res, 200, manager.statusSummary());
        }

        const sessionMatch = pathname.match(/^\/sessions\/([a-zA-Z0-9_-]+)(?:\/([a-zA-Z0-9_-]+))?$/);
        if (!sessionMatch) {
            return sendJson(res, 404, { ok: false, error: 'Route not found' });
        }
        const agentId = sessionMatch[1];
        const subAction = sessionMatch[2] || '';

        try {
            if (req.method === 'GET' && subAction === 'status') {
                const sess = manager.sessions.get(agentId);
                return sendJson(
                    res,
                    200,
                    sess ? sess.statusPayload() : { ok: true, agent_id: agentId, connection: 'unpaired', registered: false }
                );
            }

            if (req.method === 'POST' && subAction === 'pair') {
                const body = await readJsonBody(req);
                const sess = manager.getOrCreate(agentId, body.active_desk_concurrency || 3);
                sess.stopping = false;
                const code = await sess.requestPairingCode(body.phone_number);
                return sendJson(res, 200, {
                    ok: true,
                    agent_id: agentId,
                    pairing_code: code,
                    connection: sess.connectionStatus,
                });
            }

            if (req.method === 'POST' && subAction === 'send') {
                const body = await readJsonBody(req);
                const sess = manager.sessions.get(agentId);
                if (!sess || !sess.sock || sess.connectionStatus !== 'open') {
                    return sendJson(res, 409, { ok: false, error: 'WhatsApp session not connected' });
                }
                const targetJid = normalizeTargetJid(body.to);
                if (!targetJid) {
                    return sendJson(res, 400, { ok: false, error: 'Valid recipient `to` is required' });
                }
                let content;
                if (body.audio_base64) {
                    content = {
                        audio: Buffer.from(body.audio_base64, 'base64'),
                        mimetype: 'audio/ogg; codecs=opus',
                        ptt: true,
                        seconds: Number(body.duration || 3),
                        waveform: body.waveform ? Buffer.from(body.waveform, 'base64') : generateVoiceWaveform(),
                    };
                } else {
                    const txt = naturalizeHumanText(body.text);
                    if (!txt) {
                        return sendJson(res, 400, { ok: false, error: 'Non-empty text or audio_base64 required' });
                    }
                    content = { text: txt };
                }
                const sent = await sess.sendTrackedMessage(targetJid, content, undefined, true);
                return sendJson(res, 200, { ok: true, wa_message_id: sent?.key?.id || null });
            }

            if (req.method === 'DELETE' && !subAction) {
                await manager.removeSession(agentId, { clearAuth: true });
                return sendJson(res, 200, { ok: true, agent_id: agentId, logged_out: true });
            }

            return sendJson(res, 404, { ok: false, error: 'Unsupported session action' });
        } catch (err) {
            const status = Number(err.statusCode || 500);
            return sendJson(res, status, { ok: false, error: err.message });
        }
    });
}

async function main() {
    const pool = new Pool({ connectionString: DATABASE_URL });
    const manager = new SessionManager(pool);
    const server = createControlServer(manager);

    await new Promise((resolve) => server.listen(BRIDGE_PORT, '0.0.0.0', resolve));
    console.log(`Baileys Multi-Tenant Gateway listening on :${BRIDGE_PORT} -> Backend ${BACKEND_URL}`);

    await manager.bootAllActiveSessions();

    const handleSignal = async (sig) => {
        console.log(`Received ${sig}; shutting down Baileys gateway gracefully...`);
        server.close();
        await manager.shutdown();
        await pool.end();
        process.exit(0);
    };
    process.on('SIGTERM', () => handleSignal('SIGTERM'));
    process.on('SIGINT', () => handleSignal('SIGINT'));
}

const isMainEntry = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMainEntry) {
    main().catch((err) => {
        console.error('Fatal Baileys gateway error:', err);
        process.exit(1);
    });
}
