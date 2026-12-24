# Baileys bridge (WhatsApp Web, unofficial)

A second way to put a Worktown bot on WhatsApp, next to Twilio. The bridge links a normal
WhatsApp number as a "linked device" (like WhatsApp Web), passes each customer message to the
Worktown API, and sends back the reply with human-like read and typing delays.

Based on Umer Siddiqui's bridge (`UmerSidiqui/RAG-pipeline-with-hermes-for-workhall`,
`baileys_bridge/`). Changes here: logins can be kept in files (`auth_store.js`,
`AUTH_STORE=file`) so no Postgres is needed, and the backend is Worktown
(`src/worktown/channels/baileys_bridge.py`).

**Risks.** Baileys is not an official WhatsApp API and breaks WhatsApp's terms. The linked
number can be banned without warning. Use a spare number for tests and pilots; keep Twilio
(official) for clients who can't afford to lose their number.

## How it fits

```
customer ── WhatsApp ──> bridge (Node, :3001) ── POST /internal/wa/inbound ──> Worktown API
                                ^                                                   │ run_turn
                                └──────────── {"status":"reply","bubbles":[...]} ───┘
```

- The bridge session id (`agent_id`) is the Worktown `client_id`.
- Every call carries `X-Bridge-Key` = `BRIDGE_API_KEY`, set once in the repo's `.env`
  (the bridge reads `../.env`).
- Rapid messages are merged into one turn; replies go through the same guardrails and
  grounding check as Twilio.

## Settings

`.env` (repo root): `BRIDGE_API_KEY`, `BACKEND_URL` (the API, e.g. `http://127.0.0.1:8001`),
`AUTH_STORE=file`, optional `BRIDGE_PORT` (default 3001), `AUTH_DIR` (default
`bridge/auth_sessions`, gitignored: these files ARE the WhatsApp login).

`clients/<id>/client.yaml`:

```yaml
channels:
  baileys:
    enabled: true
    allow_from: ["03001234567"]   # only these numbers get replies; [] = everyone
    owner_pause_minutes: 30       # you typed in a chat from the phone: bot stays quiet there
```

## Run and link a number

```bash
cd bridge && npm install           # once
node index.js                      # API must be running too (uv run wt serve --port 8001)
```

Ask for a pairing code (replace the key, client id and the number being linked):

```bash
curl -X POST http://127.0.0.1:3001/sessions/acmefoods/pair \
  -H "X-Bridge-Key: $BRIDGE_API_KEY" -H "Content-Type: application/json" \
  -d '{"phone_number": "923001234567"}'
```

On that phone: WhatsApp > Linked devices > Link a device > **Link with phone number instead**,
then type the 8-character code within about a minute. Status: `GET /sessions/acmefoods/status`.
Unlink: `DELETE /sessions/acmefoods` (or remove the device from the phone).

The login is saved, so restarting the bridge reconnects without a new code.
