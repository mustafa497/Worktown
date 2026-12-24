/**
 * Deterministic install-time patches for @whiskeysockets/baileys.
 * Runs automatically via npm postinstall instead of mutating node_modules at runtime.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const bridgeRoot = path.resolve(scriptDir, '..');

function applyBaileysPatches() {
    const messagesPath = path.resolve(bridgeRoot, 'node_modules/@whiskeysockets/baileys/lib/Utils/messages.js');
    if (fs.existsSync(messagesPath)) {
        let content = fs.readFileSync(messagesPath, 'utf8');
        if (content.includes("mediaType === 'audio' && uploadData.ptt === true;") && !content.includes("!uploadData.waveform")) {
            content = content.replace(
                "mediaType === 'audio' && uploadData.ptt === true;",
                "mediaType === 'audio' && uploadData.ptt === true && !uploadData.waveform;"
            );
            fs.writeFileSync(messagesPath, content, 'utf8');
            console.log('Applied Baileys waveform preservation patch.');
        }
    }

    const messagesSendPath = path.resolve(bridgeRoot, 'node_modules/@whiskeysockets/baileys/lib/Socket/messages-send.js');
    if (fs.existsSync(messagesSendPath)) {
        let content = fs.readFileSync(messagesSendPath, 'utf8');
        if (content.includes("const isReadReceipt = type === 'read' || type === 'read-self';")) {
            content = content.replace(
                "const isReadReceipt = type === 'read' || type === 'read-self';",
                "const isReadReceipt = type === 'read' || type === 'read-self' || type === 'played' || type === 'played-self';"
            );
            fs.writeFileSync(messagesSendPath, content, 'utf8');
            console.log('Applied Baileys played receipt timestamp patch.');
        }
    }
}

applyBaileysPatches();

