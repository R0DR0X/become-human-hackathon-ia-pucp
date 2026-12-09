// /baja/: dejar de recibir los SMS (POST /api/baja). Responde igual exista o no la suscripción.
import { CONFIG } from "./config.js";
import { normalizarTelefono } from "./ubicacion.js";

const $ = (id) => document.getElementById(id);

function mensaje(texto, tipo) {
  const m = $("baja-msg");
  m.hidden = false;
  m.className = `mensaje ${tipo}`;
  m.textContent = texto;
}

$("form-baja").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const tel = normalizarTelefono($("telefono").value);
  if (!tel) { mensaje("Escribe un celular de 9 dígitos que empiece con 9.", "alerta"); $("telefono").focus(); return; }
  const btn = $("baja-enviar");
  btn.disabled = true;
  try {
    const r = await fetch(CONFIG.api.baja, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ telefono: tel }) });
    const d = await r.json().catch(() => ({}));
    if (r.ok && d.ok) {
      mensaje("Listo: ese número ya no recibirá avisos de Nina Alerta. Puedes volver a suscribirte cuando quieras.", "ok");
      $("form-baja").reset();
    } else {
      mensaje(d.error || "No pudimos darte de baja. Inténtalo de nuevo.", "alerta");
    }
  } catch {
    mensaje("Sin conexión: inténtalo cuando tengas señal.", "alerta");
  } finally {
    btn.disabled = false;
  }
});
