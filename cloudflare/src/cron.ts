// Envío diario (cron 11:00 UTC = 06:00 en Perú). Sin canal de envío por ahora (Telegram se retiró; los SMS
// llegan en N2): el cron solo deja constancia en el log.
import { log } from "./http.ts";

export interface DepsCron {
  dormir: (ms: number) => Promise<void>;
}

export async function enviarBoletinesDiarios(_env: Env, _deps: DepsCron, scheduledTime: number): Promise<{ estado: "sin_canal" }> {
  log("cron_sin_canal", { fecha: new Date(scheduledTime).toISOString().slice(0, 10) });
  return { estado: "sin_canal" };
}
