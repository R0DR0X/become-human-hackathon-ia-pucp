// Configuración de la web. Sin URLs externas: el bot de Telegram se activa poniendo su enlace aquí.
export const CONFIG = {
  // Servidas por el Worker de Cloudflare (mismo origen).
  api: { pronostico: "/api/pronostico", boletines: "/api/boletines" },
  // Respaldo estático para vista local o si la API falla (muestra guardada, puede estar vieja).
  respaldo: { pronostico: "/data/pronostico.json", boletines: "/data/boletines.json" },
  // Enlace del bot (formato t.me/<usuario_del_bot>). Vacío = bot aún no disponible: el botón lo dice.
  // La web agrega ?start=<id del lugar> para que el bot sepa qué lugar suscribir.
  telegramBotUrl: "",
  // Si el pronóstico tiene más horas que esto, se avisa que está desactualizado.
  horasDesactualizado: 9,
  // Clave de localStorage para el lugar elegido (compartida por las dos vistas).
  claveLugar: "nina-alerta:lugar",
};
