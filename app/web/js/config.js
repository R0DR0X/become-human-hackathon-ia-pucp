// Configuración de la web (mismo origen; sin URLs externas).
export const CONFIG = {
  // Servidas por el Worker de Cloudflare (mismo origen).
  api: { pronostico: "/api/pronostico", boletines: "/api/boletines", suscribir: "/api/suscribir", baja: "/api/baja" },
  // Respaldo estático para vista local o si la API falla (muestra guardada, puede estar vieja).
  respaldo: { pronostico: "/data/pronostico.json", boletines: "/data/boletines.json" },
  // Si el pronóstico tiene más horas que esto, se avisa que está desactualizado.
  horasDesactualizado: 9,
  // Clave de localStorage para el lugar elegido (compartida por las dos vistas).
  claveLugar: "nina-alerta:lugar",
};
