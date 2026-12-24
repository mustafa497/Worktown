/**
 * Where WhatsApp logins are kept, chosen by AUTH_STORE:
 * - "postgres" (default): pg_auth_state.js, with a per-agent advisory lock across processes.
 * - "file": Baileys' own multi-file store under AUTH_DIR (default ./auth_sessions/<agent_id>),
 *   for running without a database. The lock is per process: run one bridge per AUTH_DIR.
 * The functions keep pg_auth_state.js's signatures (the pool argument is ignored for files).
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { useMultiFileAuthState } from '@whiskeysockets/baileys';

import * as pgStore from './pg_auth_state.js';

const here = path.dirname(fileURLToPath(import.meta.url));
export const USE_FILES = (process.env.AUTH_STORE || 'postgres').toLowerCase() === 'file';
const AUTH_DIR = path.resolve(here, process.env.AUTH_DIR || 'auth_sessions');
const held = new Set();

function agentDir(agentId) {
    if (!/^[a-zA-Z0-9_-]+$/.test(agentId)) throw new Error(`invalid agent id: ${agentId}`);
    return path.join(AUTH_DIR, agentId);
}

async function fileLock(_pool, agentId) {
    if (held.has(agentId)) return null;
    held.add(agentId);
    return { release: async () => { held.delete(agentId); } };
}

async function fileClear(_pool, agentId) {
    fs.rmSync(agentDir(agentId), { recursive: true, force: true });
}

async function fileLoad(_pool, agentId) {
    return useMultiFileAuthState(agentDir(agentId));
}

/** Agents with a saved login, to reconnect at startup (file mode). */
export function savedFileAgents() {
    if (!fs.existsSync(AUTH_DIR)) return [];
    return fs.readdirSync(AUTH_DIR).filter((d) => fs.existsSync(path.join(AUTH_DIR, d, 'creds.json')));
}

export const acquireAgentAdvisoryLock = USE_FILES ? fileLock : pgStore.acquireAgentAdvisoryLock;
export const clearPostgresAuthState = USE_FILES ? fileClear : pgStore.clearPostgresAuthState;
export const usePostgresAuthState = USE_FILES ? fileLoad : pgStore.usePostgresAuthState;
