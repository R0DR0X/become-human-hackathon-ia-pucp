"""Publica la última corrida en el Worker de Nina Alerta: POST <url>/api/publicar.

  python -m app.engine publicar --url https://<worker>          # o la URL en NINA_WORKER_URL
  python -m app.engine publicar --dry-run                       # valida y mide, no envía nada

Contrato (T35): cuerpo JSON {"pronostico": <salidas/pronostico.json>, "boletines": <salidas/boletines.json>,
"generado": "<ISO 8601 UTC, p. ej. 2026-11-28T23:15:04Z>"}, cabeceras `Authorization: Bearer <NINA_PUBLISH_TOKEN>` y
`Content-Type: application/json; charset=utf-8`. Respuesta 2xx = publicado. Se reintenta 2 veces (esperas 5 s y 10 s)
solo ante 5xx, 429, error de red o tiempo agotado; 401/403 y otros 4xx fallan al tiro con un mensaje claro.
El token se lee del entorno y nunca se imprime. Solo stdlib (urllib).
"""
import json, os, socket, time, urllib.error, urllib.parse, urllib.request
from datetime import datetime, timezone

from . import config as K
from . import outputs as O

LOCALES = {"localhost", "127.0.0.1", "::1"}


class PublicarError(Exception):
    """Fallo de validación o de publicación, con un mensaje para la persona que mira el journal."""


def _leer(path, nombre):
    if not os.path.exists(path):
        raise PublicarError(f"no existe {nombre} ({path}): corre antes `python -m app.engine pronostico`")
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError) as e:
        raise PublicarError(f"{nombre} no es JSON válido ({path}): {e}") from None


def validar_boletines(b):
    assert isinstance(b, dict), "no es un objeto"
    assert isinstance(b.get("emitido_local"), str), "falta 'emitido_local'"
    tx = b.get("textos")
    assert isinstance(tx, dict) and tx, "falta 'textos' o está vacío"
    for k, v in tx.items():
        assert isinstance(v, str) and v.strip(), f"el boletín '{k}' no es texto"
    return len(tx)


def construir_cuerpo(salida=None, generado=None):
    """{"pronostico", "boletines", "generado"} from the engine outputs in `salida`, both files validated."""
    salida = str(salida or K.SALIDAS)
    pp, pb = os.path.join(salida, "pronostico.json"), os.path.join(salida, "boletines.json")
    doc = _leer(pp, "pronostico.json")
    try:
        O.validate(doc)
    except (AssertionError, KeyError, TypeError, ValueError) as e:
        raise PublicarError(f"pronostico.json no pasa la validación del esquema pronostico-3km v1: {e}") from None
    bol = _leer(pb, "boletines.json")
    try:
        validar_boletines(bol)
    except AssertionError as e:
        raise PublicarError(f"boletines.json no es válido: {e}") from None
    gen = generado or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {"pronostico": doc, "boletines": bol, "generado": gen}


def serializar(cuerpo):
    data = json.dumps(cuerpo, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(data) > K.PUBLICAR_MAX_BYTES:
        raise PublicarError(f"el cuerpo pesa {len(data) / 1e6:.1f} MB, más que el máximo de "
                            f"{K.PUBLICAR_MAX_BYTES / 1e6:.0f} MB (¿corriste con --campos?)")
    return data


def endpoint(url):
    """<url base>/api/publicar; https required except for local hosts (the token would travel in clear)."""
    if not url:
        raise PublicarError(f"falta la URL del Worker: usa --url o la variable {K.ENV_URL}")
    u = urllib.parse.urlparse(url.strip())
    if u.scheme not in ("http", "https") or not u.hostname:
        raise PublicarError(f"URL inválida {url!r}: debe ser https://<host>")
    if u.scheme == "http" and u.hostname not in LOCALES:
        raise PublicarError(f"usa https: con http el token viajaría en claro ({u.hostname})")
    return url.strip().rstrip("/") + K.PUBLICAR_RUTA


def _extracto(body, n=300):
    s = body.decode("utf-8", "replace") if isinstance(body, bytes) else str(body)
    return s.strip().replace("\n", " ")[:n]


def publicar(url, token, cuerpo, timeout=K.PUBLICAR_TIMEOUT_S, reintentos=K.PUBLICAR_REINTENTOS,
             espera=K.PUBLICAR_ESPERA_S, log=print, _sleep=time.sleep):
    """POST the body; retries `reintentos` times after waits espera·2^(k−1) on 5xx / 429 / network / timeout.
    Returns {"estado", "intentos", "bytes", "endpoint", "respuesta"}; raises PublicarError otherwise."""
    if not token:
        raise PublicarError(f"falta el token: define la variable de entorno {K.ENV_TOKEN} (EnvironmentFile del servicio)")
    ep = endpoint(url)
    data = serializar(cuerpo)
    headers = {"Content-Type": "application/json; charset=utf-8", "Authorization": f"Bearer {token}",
               "User-Agent": "nina-alerta-motor/1", "Accept": "application/json"}
    total = 1 + max(0, int(reintentos))
    ultimo = ""
    for k in range(1, total + 1):
        if k > 1:
            w = espera * 2 ** (k - 2)
            log(f"reintento {k - 1}/{total - 1} en {w:g} s ({ultimo})")
            _sleep(w)
        req = urllib.request.Request(ep, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body = r.read()
                try:
                    resp = json.loads(body.decode("utf-8")) if body else None
                except ValueError:
                    resp = _extracto(body)
                return {"estado": r.status, "intentos": k, "bytes": len(data), "endpoint": ep, "respuesta": resp}
        except urllib.error.HTTPError as e:
            txt = _extracto(e.read() or b"")
            if e.code in (401, 403):
                raise PublicarError(f"{e.code}: el Worker rechazó el token; revisa {K.ENV_TOKEN} (debe ser el mismo "
                                    f"secreto configurado en el Worker). Respuesta: {txt}") from None
            if e.code == 429 or e.code >= 500:
                ultimo = f"HTTP {e.code}: {txt}"
                continue
            raise PublicarError(f"{e.code}: el Worker rechazó el cuerpo (no se reintenta). Respuesta: {txt}") from None
        except (socket.timeout, TimeoutError) as e:
            ultimo = f"tiempo agotado tras {timeout:g} s ({e})"
        except urllib.error.URLError as e:
            r = e.reason
            ultimo = (f"tiempo agotado tras {timeout:g} s ({r})" if isinstance(r, (socket.timeout, TimeoutError))
                      else f"error de red: {r}")
        except (ConnectionError, OSError) as e:
            ultimo = f"error de red: {e}"
    raise PublicarError(f"no se pudo publicar en {ep} tras {total} intentos; último error: {ultimo}")


def dry_run(salida=None, url=None):
    """Validate and measure the body without sending it."""
    cuerpo = construir_cuerpo(salida)
    data = serializar(cuerpo)
    return {"dry_run": True, "endpoint": endpoint(url) if url else None, "bytes": len(data),
            "kb": round(len(data) / 1024, 1), "horas": len(cuerpo["pronostico"]["horas_utc"]),
            "lugares": len(cuerpo["pronostico"]["lugares"]), "boletines": len(cuerpo["boletines"]["textos"]),
            "generado": cuerpo["generado"], "generado_utc_pronostico": cuerpo["pronostico"]["generado_utc"],
            "token_presente": bool(os.environ.get(K.ENV_TOKEN))}
