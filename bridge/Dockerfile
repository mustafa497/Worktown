FROM node:20-slim

WORKDIR /app/bridge

COPY bridge/package.json bridge/package-lock.json* ./
COPY bridge/scripts ./scripts

RUN npm install --omit=dev --no-audit --no-fund && node scripts/patch-baileys.js

COPY bridge ./

ENV BRIDGE_PORT=3001
EXPOSE 3001

CMD ["node", "index.js"]

