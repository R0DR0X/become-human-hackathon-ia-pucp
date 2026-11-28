// Hook de carga para `node --test`: transpila los .ts de src/ con esbuild (el mismo que usa wrangler), porque el
// Node instalado no trae type stripping. Solo quita tipos; no empaqueta ni cambia la semántica.
import { readFile } from "node:fs/promises";
import { transform } from "esbuild";

export async function load(url, context, nextLoad) {
  if (!url.startsWith("file:") || !url.endsWith(".ts")) return nextLoad(url, context);
  const fuente = await readFile(new URL(url), "utf8");
  const r = await transform(fuente, { loader: "ts", format: "esm", target: "es2022", sourcemap: "inline", sourcefile: url });
  return { format: "module", source: r.code, shortCircuit: true };
}
