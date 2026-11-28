#!/usr/bin/env node
// Configura el bot en Telegram después del deploy: setWebhook (con secret_token) y setMyCommands.
// Por defecto solo muestra lo que haría (sin red). Con --enviar llama de verdad a la Bot API.
//
//   NINA_WORKER_URL=https://nina-alerta.<cuenta>.workers.dev \
//   TELEGRAM_BOT_TOKEN=... TELEGRAM_WEBHOOK_SECRET=... node scripts/telegram-setup.mjs [--enviar]
//
// Los secretos se leen del entorno y nunca se imprimen. Deben ser los mismos que se cargaron con
// `npx wrangler secret put TELEGRAM_BOT_TOKEN` y `npx wrangler secret put TELEGRAM_WEBHOOK_SECRET`.

const COMANDOS = [
  { command: "start", description: "Elegir tu lugar y suscribirte" },
  { command: "hoy", description: "Boletín de hoy para tu lugar" },
  { command: "lugar", description: "Cambiar de lugar" },
  { command: "autoridad", description: "Boletín para municipalidades y defensa civil" },
  { command: "baja", description: "Dejar de recibir el boletín diario" },
  { command: "ayuda", description: "Ayuda" },
];

function salir(msg) {
  console.error(`error: ${msg}`);
  process.exit(1);
}

const enviar = process.argv.includes("--enviar");
const base = (process.env.NINA_WORKER_URL ?? "").trim().replace(/\/+$/, "");
const token = process.env.TELEGRAM_BOT_TOKEN ?? "";
const secreto = process.env.TELEGRAM_WEBHOOK_SECRET ?? "";

if (!/^https:\/\/[^/]+$/.test(base)) salir("NINA_WORKER_URL debe ser https://<host> (sin ruta)");
if (!/^[A-Za-z0-9_-]{1,256}$/.test(secreto)) salir("TELEGRAM_WEBHOOK_SECRET: 1–256 caracteres A-Z a-z 0-9 _ - (p. ej. `openssl rand -hex 32`)");
if (enviar && !/^\d+:[A-Za-z0-9_-]+$/.test(token)) salir("TELEGRAM_BOT_TOKEN no tiene la forma <número>:<texto> que da @BotFather");

const pasos = [
  ["setWebhook", { url: `${base}/telegram/webhook`, secret_token: secreto, allowed_updates: ["message", "callback_query"], drop_pending_updates: true }],
  ["setMyCommands", { commands: COMANDOS, language_code: "es" }],
  ["setMyCommands", { commands: COMANDOS }],
  ["getWebhookInfo", {}],
];

for (const [metodo, payload] of pasos) {
  const visible = { ...payload, ...(payload.secret_token ? { secret_token: "<TELEGRAM_WEBHOOK_SECRET>" } : {}) };
  if (!enviar) {
    console.log(`[simulación] POST https://api.telegram.org/bot<TOKEN>/${metodo} ${JSON.stringify(visible)}`);
    continue;
  }
  const r = await fetch(`https://api.telegram.org/bot${token}/${metodo}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const cuerpo = await r.json().catch(() => ({}));
  console.log(`${metodo}: HTTP ${r.status} ${JSON.stringify(cuerpo)}`);
  if (!r.ok || cuerpo.ok === false) process.exitCode = 1;
}
if (!enviar) console.log("Nada enviado. Repite con --enviar para configurar el bot.");
