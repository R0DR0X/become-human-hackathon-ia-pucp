// Textos del bot en español (texto plano, sin parse_mode).

export const COMANDOS =
  "Comandos:\n" +
  "/hoy · boletín de hoy para tu lugar\n" +
  "/lugar · cambiar de lugar\n" +
  "/autoridad · boletín para municipalidades y defensa civil\n" +
  "/baja · dejar de recibir el boletín diario\n" +
  "/ayuda · esta ayuda";

export const BIENVENIDA =
  "Hola, soy Nina Alerta.\n" +
  "Cada mañana a las 06:00 (hora de Perú) te envío el boletín de tu lugar en Áncash: helada, riesgo de " +
  "incendio o quema, viento fuerte y aire muy seco para las próximas 72 h, con nuestro pronóstico a 3 km.\n\n" +
  "Elige tu lugar:";

export const SIN_PRONOSTICO =
  "Hola, soy Nina Alerta. Todavía no hay un pronóstico publicado, así que aún no puedo mostrarte los lugares. " +
  "Vuelve a escribir /start en unas horas.";

export const AYUDA =
  "Nina Alerta envía cada mañana a las 06:00 (hora de Perú) un boletín de peligros (helada, incendio o quema, " +
  "viento fuerte, aire muy seco) para tu lugar, con el pronóstico a 3 km de las próximas 72 h.\n" +
  "No pronostica lluvia: para lluvias y huaicos mira SENAMHI.\n\n" +
  "/start · elegir tu lugar y suscribirte\n" +
  COMANDOS;

export const NO_ENTENDI = "No entendí ese mensaje.\n\n" + COMANDOS;

export const ELIGE_LUGAR = "Elige tu lugar:";

export const SIN_SUSCRIPCION = "Aún no elegiste tu lugar. Elige uno y te envío su boletín:";

export const BAJA_OK = "Listo, ya no recibirás el boletín diario. Para volver a suscribirte escribe /start.";

export const BAJA_SIN_SUSCRIPCION = "No tenías una suscripción activa. Para suscribirte escribe /start.";

export const SIN_BOLETIN_AUTORIDADES = "Todavía no hay boletín para autoridades. Intenta más tarde.";

export const PIE_DIARIO = "\n\nPara dejar de recibirlo: /baja · cambiar de lugar: /lugar";

export function lugarDesconocido(id: string): string {
  return `No encontré el lugar «${id.slice(0, 40)}». Elige uno de la lista:`;
}

export function suscrito(nombre: string): string {
  return (
    `Listo: cada día a las 06:00 (hora de Perú) te enviaré el boletín de ${nombre}.\n` +
    "Aquí va el de hoy.\n\n" +
    COMANDOS
  );
}

export function lugarActual(nombre: string): string {
  return `Tu lugar ahora es ${nombre}. Elige otro si quieres cambiarlo:`;
}

export function sinBoletinLugar(nombre: string): string {
  return `Hoy no hay boletín para ${nombre}. Elige otro lugar con /lugar.`;
}

export function avisoDesactualizado(emitidoLocal: string): string {
  return `Aviso: no hay un pronóstico nuevo desde ${emitidoLocal} (hora de Perú); este boletín puede estar desactualizado.\n\n`;
}
