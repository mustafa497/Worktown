/**
 * PostgreSQL-backed Baileys Authentication State & Per-Agent Advisory Lock.
 *
 * Replaces ./auth_info_baileys disk JSON files so multiple agent sessions
 * survive stateless container redeploys and never split-brain Signal keys.
 */
import { initAuthCreds, BufferJSON, proto } from '@whiskeysockets/baileys';

/**
 * Deterministic 32-bit signed integer hash for pg_try_advisory_lock(classid, objid).
 */
export function hashAgentLockKeys(agentId) {
    let h1 = 0x811c9dc5;
    let h2 = 0x9e3779b1;
    for (let i = 0; i < agentId.length; i++) {
        const ch = agentId.charCodeAt(i);
        h1 ^= ch;
        h1 = Math.imul(h1, 0x01000193);
        h2 = Math.imul(h2 ^ ch, 0x85ebca6b);
    }
    return [h1 | 0, h2 | 0];
}

/**
 * Acquire a session-scoped PostgreSQL advisory lock for `agentId`.
 * Returns a release handle `{ release() }` or null if another replica owns the lock.
 */
export async function acquireAgentAdvisoryLock(pool, agentId) {
    const client = await pool.connect();
    const [k1, k2] = hashAgentLockKeys(agentId);
    try {
        const res = await client.query('SELECT pg_try_advisory_lock($1, $2) AS locked', [k1, k2]);
        const locked = Boolean(res.rows?.[0]?.locked);
        if (!locked) {
            client.release();
            return null;
        }
        let released = false;
        return {
            async release() {
                if (released) return;
                released = true;
                try {
                    await client.query('SELECT pg_advisory_unlock($1, $2)', [k1, k2]);
                } catch (_) {
                    // Connection closing releases session advisory locks automatically
                } finally {
                    client.release();
                }
            },
        };
    } catch (err) {
        client.release();
        throw err;
    }
}

/**
 * Remove stored WhatsApp creds and Signal keys for one agent only.
 */
export async function clearPostgresAuthState(pool, agentId) {
    const client = await pool.connect();
    try {
        await client.query('BEGIN');
        await client.query('DELETE FROM wa_auth_keys WHERE agent_id = $1', [agentId]);
        await client.query('DELETE FROM wa_auth_creds WHERE agent_id = $1', [agentId]);
        await client.query('COMMIT');
    } catch (err) {
        await client.query('ROLLBACK').catch(() => {});
        throw err;
    } finally {
        client.release();
    }
}

/**
 * Baileys-compatible `usePostgresAuthState(pool, agentId)` with batched UNNEST key writes
 * and serialized write ordering per agentId.
 */
export async function usePostgresAuthState(pool, agentId) {
    let writeChain = Promise.resolve();
    const enqueueWrite = (fn) => {
        const next = writeChain.then(fn, fn);
        writeChain = next.catch(() => {});
        return next;
    };

    const credsRes = await pool.query(
        'SELECT creds_json FROM wa_auth_creds WHERE agent_id = $1',
        [agentId]
    );
    let creds;
    if (credsRes.rows.length > 0 && credsRes.rows[0].creds_json) {
        creds = JSON.parse(credsRes.rows[0].creds_json, BufferJSON.reviver);
    } else {
        creds = initAuthCreds();
    }

    const saveCreds = () =>
        enqueueWrite(async () => {
            const payload = JSON.stringify(creds, BufferJSON.replacer);
            await pool.query(
                `INSERT INTO wa_auth_creds (agent_id, creds_json, updated_at)
                 VALUES ($1, $2, now())
                 ON CONFLICT (agent_id) DO UPDATE
                   SET creds_json = EXCLUDED.creds_json,
                       updated_at = now()`,
                [agentId, payload]
            );
        });

    const keys = {
        async get(type, ids) {
            const out = {};
            if (!ids || ids.length === 0) return out;
            const res = await pool.query(
                `SELECT key_id, value_json
                 FROM wa_auth_keys
                 WHERE agent_id = $1 AND category = $2 AND key_id = ANY($3::text[])`,
                [agentId, type, ids]
            );
            for (const row of res.rows) {
                let value = JSON.parse(row.value_json, BufferJSON.reviver);
                if (type === 'app-state-sync-key' && value) {
                    value = proto.Message.AppStateSyncKeyData.fromObject(value);
                }
                out[row.key_id] = value;
            }
            return out;
        },

        async set(data) {
            const upsertCats = [];
            const upsertIds = [];
            const upsertVals = [];
            const delCats = [];
            const delIds = [];

            for (const category of Object.keys(data || {})) {
                const entries = data[category] || {};
                for (const id of Object.keys(entries)) {
                    const value = entries[id];
                    if (value === null || value === undefined) {
                        delCats.push(category);
                        delIds.push(id);
                    } else {
                        upsertCats.push(category);
                        upsertIds.push(id);
                        upsertVals.push(JSON.stringify(value, BufferJSON.replacer));
                    }
                }
            }

            if (upsertCats.length === 0 && delCats.length === 0) return;

            await enqueueWrite(async () => {
                const client = await pool.connect();
                try {
                    await client.query('BEGIN');
                    if (delCats.length > 0) {
                        await client.query(
                            `DELETE FROM wa_auth_keys k
                             USING UNNEST($2::text[], $3::text[]) AS d(category, key_id)
                             WHERE k.agent_id = $1 AND k.category = d.category AND k.key_id = d.key_id`,
                            [agentId, delCats, delIds]
                        );
                    }
                    if (upsertCats.length > 0) {
                        await client.query(
                            `INSERT INTO wa_auth_keys (agent_id, category, key_id, value_json, updated_at)
                             SELECT $1, u.category, u.key_id, u.value_json, now()
                             FROM UNNEST($2::text[], $3::text[], $4::text[]) AS u(category, key_id, value_json)
                             ON CONFLICT (agent_id, category, key_id) DO UPDATE
                               SET value_json = EXCLUDED.value_json,
                                   updated_at = now()`,
                            [agentId, upsertCats, upsertIds, upsertVals]
                        );
                    }
                    await client.query('COMMIT');
                } catch (err) {
                    await client.query('ROLLBACK').catch(() => {});
                    throw err;
                } finally {
                    client.release();
                }
            });
        },
    };

    return {
        state: { creds, keys },
        saveCreds,
    };
}

