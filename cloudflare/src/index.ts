// Worker de Nina Alerta (ver README.md). Los assets de app/web se sirven directo; este código solo corre para
// /api/* y /telegram/* (run_worker_first) y para rutas que no son un asset.
import { manejarApi } from "./api.ts";
import { manejarWebhook } from "./bot.ts";
import { enviarBoletinesDiarios } from "./cron.ts";
import { error, logError } from "./http.ts";
import type { Fetch } from "./telegram.ts";

export interface Deps {
  fetch: Fetch;
  ahora: () => number;
  dormir: (ms: number) => Promise<void>;
}

const DEPS: Deps = {
  fetch: (input, init) => fetch(input, init),
  ahora: () => Date.now(),
  dormir: (ms) => new Promise((resolve) => setTimeout(resolve, ms)),
};

/** El handler con dependencias inyectables (los tests pasan fetch, reloj y pausas falsos). */
export function crearWorker(opciones: Partial<Deps> = {}) {
  const deps: Deps = { ...DEPS, ...opciones };
  return {
    async fetch(request, env, ctx): Promise<Response> {
      const url = new URL(request.url);
      try {
        if (url.pathname.startsWith("/api/") || url.pathname === "/api") return await manejarApi(request, env, url, deps);
        if (url.pathname === "/telegram/webhook") return await manejarWebhook(request, env, ctx, deps);
        if (url.pathname.startsWith("/telegram/")) return error(404, "Ruta desconocida");
        return new Response("No encontrado", { status: 404, headers: { "Content-Type": "text/plain; charset=utf-8" } });
      } catch (e) {
        logError("error_no_manejado", e, { metodo: request.method, ruta: url.pathname });
        return error(500, "Error interno del Worker");
      }
    },

    async scheduled(controller, env, ctx): Promise<void> {
      ctx.waitUntil(
        enviarBoletinesDiarios(env, deps, controller.scheduledTime).then(
          () => undefined,
          (e: unknown) => logError("cron_error", e, { cron: controller.cron }),
        ),
      );
    },
  } satisfies ExportedHandler<Env>;
}

export default crearWorker();
