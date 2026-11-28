// `node --import ./test/registrar.mjs --test ...`: registra el hook que carga los .ts de src/.
import { register } from "node:module";

register("./ts-hooks.mjs", import.meta.url);
