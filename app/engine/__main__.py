"""CLI del motor de pronóstico.

  python -m app.engine pronostico                     # GFS en vivo (caché 3 h) → salidas/
  python -m app.engine pronostico --entrada-npz data/test.npz --desde 2024070500 --miembros 4   # offline
  python -m app.engine construir-fbn3                 # coeficientes de FBn3 → models/fbn3_full_coef.npz
  python -m app.engine verificar [--horas 168]        # reproduce las predicciones de test guardadas
  python -m app.engine brecha                         # brecha producto vs C15a en V1/VM → app/engine/brecha_c15a.json
"""
import argparse, json, sys

from . import config as K


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m app.engine", description="Motor de pronóstico de peligros a 3 km")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pronostico", help="corre el pronóstico y escribe el JSON y los boletines")
    p.add_argument("--horas", type=int, default=K.HORAS, help="horas de pronóstico (por defecto 72)")
    p.add_argument("--miembros", default="all", help="U-Nets: 'all' (20), un número n (las primeras n) o nombres")
    p.add_argument("--hilos", type=int, default=2, help="hilos de CPU para PyTorch")
    p.add_argument("--salida", default=str(K.SALIDAS), help="carpeta de salida (por defecto salidas/)")
    p.add_argument("--campos", action="store_true", help="incluir los campos T, HR, U, V por hora en el JSON")
    p.add_argument("--entrada-npz", help="npz con X y times (offline, p. ej. data/test.npz) en vez del GFS en vivo")
    p.add_argument("--desde", help="primera hora UTC YYYYMMDDHH (obligatoria con --entrada-npz)")
    p.add_argument("--max-edad-h", type=float, default=K.CACHE_MAX_EDAD_H, help="edad máxima de la caché del GFS")
    sub.add_parser("construir-fbn3", help="reajusta FBn3_full con la data oficial y guarda sus coeficientes")
    v = sub.add_parser("verificar", help="compara el motor con las predicciones de test guardadas")
    v.add_argument("--miembros", default="all")
    v.add_argument("--hilos", type=int, default=2)
    v.add_argument("--horas", type=int, default=0, help="comparar solo las primeras n horas del test (0 = todas, 792)")
    sub.add_parser("brecha", help="mide la brecha del modelo del producto contra C15a en V1/VM")
    a = ap.parse_args(argv)

    if a.cmd == "pronostico":
        from . import gfs, pipeline
        if a.entrada_npz:
            if not a.desde:
                ap.error("--desde es obligatoria con --entrada-npz")
            X, t, fuente = gfs.gfs_de_archivo(a.entrada_npz, a.desde, a.horas)
        else:
            X, t, fuente = gfs.gfs_en_vivo(a.horas, cache_dir=f"{a.salida}/cache", max_edad_h=a.max_edad_h)
        i0, i1 = gfs.ventana(t, a.desde, a.horas)
        res = pipeline.correr(X, t, i0, i1, fuente, a.salida, a.miembros, a.hilos, a.campos)
        print(json.dumps(res, indent=1, ensure_ascii=False))
    elif a.cmd == "construir-fbn3":
        from . import model
        model.build_fbn3()
    elif a.cmd == "verificar":
        from . import verify
        print(json.dumps(verify.verify(a.miembros, a.hilos, a.horas or None), indent=1))
    elif a.cmd == "brecha":
        from . import brecha
        print(json.dumps(brecha.evaluar()["resumen"], indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
