"""`python -m app.engine publicar`: POST {pronostico, boletines, generado} a <url>/api/publicar con Bearer token,
contra un servidor HTTP local de prueba (stdlib, 127.0.0.1, puerto libre). Nunca toca una URL real."""
import contextlib, io, json, os, re, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from app.engine import outputs as O
from app.engine import publicar as Pb
from app.engine.__main__ import main
from app.engine.tests.test_outputs import fake_doc

TOKEN = "token-de-prueba-123"
ISO_UTC = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


class Stub:
    """Local HTTP server answering each POST with the next (status, body, delay_s) of `respuestas` (last repeats)."""

    def __init__(self, respuestas):
        self.respuestas, self.pedidos = list(respuestas), []
        stub = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                stub.pedidos.append({"path": self.path, "headers": dict(self.headers), "body": self.rfile.read(n)})
                st, body, delay = stub.respuestas[min(len(stub.pedidos), len(stub.respuestas)) - 1]
                if delay:
                    time.sleep(delay)
                data = json.dumps(body).encode() if not isinstance(body, bytes) else body
                try:
                    self.send_response(st)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):       # the client gave up (timeout test)
                    pass

            def log_message(self, *a):
                pass

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        self.th = threading.Thread(target=self.srv.serve_forever, daemon=True)

    def __enter__(self):
        self.th.start()
        return self

    def __exit__(self, *a):
        self.srv.shutdown()
        self.srv.server_close()


@contextlib.contextmanager
def salidas(pronostico=None, boletines=None):
    """Temp output dir with a valid pronostico.json (or the given dict) and boletines.json."""
    with tempfile.TemporaryDirectory() as d:
        doc = pronostico if pronostico is not None else fake_doc(H=6, con_campos=False)[0]
        with open(os.path.join(d, "pronostico.json"), "w", encoding="utf-8") as fh:
            json.dump(doc, fh, ensure_ascii=False)
        bol = boletines if boletines is not None else {"emitido_local": "2026-11-30T19:00",
                                                         "textos": {"huaraz": "Nina Alerta · Huaraz", "autoridades": "x"}}
        with open(os.path.join(d, "boletines.json"), "w", encoding="utf-8") as fh:
            json.dump(bol, fh, ensure_ascii=False)
        yield d, doc, bol


@contextlib.contextmanager
def env(**kw):
    old = {k: os.environ.get(k) for k in kw}
    try:
        for k, v in kw.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


def test_publica_el_contrato_con_bearer():
    with salidas() as (d, doc, bol), Stub([(200, {"ok": True}, 0)]) as s, env(NINA_PUBLISH_TOKEN=TOKEN):
        code, out, err = cli(["publicar", "--url", s.url + "/", "--salida", d])
    assert code == 0, err
    assert len(s.pedidos) == 1
    p = s.pedidos[0]
    assert p["path"] == "/api/publicar"
    assert p["headers"]["Authorization"] == f"Bearer {TOKEN}"
    assert p["headers"]["Content-Type"].startswith("application/json")
    body = json.loads(p["body"].decode("utf-8"))
    assert set(body) == {"pronostico", "boletines", "generado"}
    assert body["pronostico"] == json.loads(json.dumps(doc)) and body["boletines"] == bol
    assert ISO_UTC.match(body["generado"]), body["generado"]
    res = json.loads(out)
    assert res["estado"] == 200 and res["intentos"] == 1 and res["bytes"] == len(p["body"])
    assert TOKEN not in out and TOKEN not in err                          # the token is never printed


def test_401_no_reintenta_y_explica():
    with salidas() as (d, _, _b), Stub([(401, {"error": "unauthorized"}, 0)]) as s, env(NINA_PUBLISH_TOKEN="malo"):
        code, out, err = cli(["publicar", "--url", s.url, "--salida", d, "--espera", "0"])
    assert code == 1 and len(s.pedidos) == 1
    assert "401" in err and "NINA_PUBLISH_TOKEN" in err and out == ""


def test_400_no_reintenta_y_muestra_la_respuesta():
    with salidas() as (d, _, _b), Stub([(400, {"error": "falta pronostico.version"}, 0)]) as s, env(NINA_PUBLISH_TOKEN=TOKEN):
        code, _, err = cli(["publicar", "--url", s.url, "--salida", d, "--espera", "0"])
    assert code == 1 and len(s.pedidos) == 1
    assert "400" in err and "falta pronostico.version" in err


def test_5xx_reintenta_dos_veces_con_espera_creciente():
    esperas = []
    with salidas() as (d, _, _b), Stub([(503, {"e": 1}, 0), (502, {"e": 2}, 0), (200, {"ok": True}, 0)]) as s:
        cuerpo = Pb.construir_cuerpo(d)
        res = Pb.publicar(s.url, TOKEN, cuerpo, timeout=5, reintentos=2, espera=1.5, log=lambda *_: None,
                          _sleep=esperas.append)
    assert res["estado"] == 200 and res["intentos"] == 3 and len(s.pedidos) == 3
    assert esperas == [1.5, 3.0]


def test_5xx_persistente_falla_tras_3_intentos():
    with salidas() as (d, _, _b), Stub([(500, {"error": "kv caido"}, 0)]) as s, env(NINA_PUBLISH_TOKEN=TOKEN):
        code, _, err = cli(["publicar", "--url", s.url, "--salida", d, "--espera", "0"])
    assert code == 1 and len(s.pedidos) == 3
    assert "500" in err and "3 intentos" in err


def test_timeout_reintenta_y_falla_claro():
    with salidas() as (d, _, _b), Stub([(200, {"ok": True}, 1.0)]) as s:
        try:
            Pb.publicar(s.url, TOKEN, Pb.construir_cuerpo(d), timeout=0.2, reintentos=2, espera=0,
                        log=lambda *_: None, _sleep=lambda *_: None)
        except Pb.PublicarError as e:
            msg = str(e)
        else:
            raise AssertionError("el timeout no falló")
    assert len(s.pedidos) == 3 and "tiempo" in msg and "3 intentos" in msg


def test_dry_run_valida_mide_y_no_envia():
    with salidas() as (d, _, _b), Stub([(200, {}, 0)]) as s, env(NINA_PUBLISH_TOKEN=None):
        code, out, err = cli(["publicar", "--url", s.url, "--salida", d, "--dry-run"])
    assert code == 0, err
    assert s.pedidos == []
    res = json.loads(out)
    assert res["dry_run"] is True and res["endpoint"] == s.url + "/api/publicar"
    assert res["bytes"] > 1000 and res["horas"] == 6 and res["boletines"] == 2
    assert res["token_presente"] is False


def test_dry_run_rechaza_un_pronostico_invalido():
    doc = fake_doc(H=6, con_campos=False)[0]
    doc["version"] = 2
    with salidas(pronostico=doc) as (d, _, _b):
        code, out, err = cli(["publicar", "--salida", d, "--dry-run"])
    assert code == 1 and "pronostico.json" in err and out == ""


def test_boletines_invalidos_y_archivo_faltante():
    with salidas(boletines={"textos": {"huaraz": 3}}) as (d, _, _b):
        code, _, err = cli(["publicar", "--salida", d, "--dry-run"])
    assert code == 1 and "boletines.json" in err
    with tempfile.TemporaryDirectory() as d:
        code, _, err = cli(["publicar", "--salida", d, "--dry-run"])
    assert code == 1 and "pronostico.json" in err


def test_sin_token_o_sin_url_no_envia():
    with salidas() as (d, _, _b), Stub([(200, {}, 0)]) as s:
        with env(NINA_PUBLISH_TOKEN=None):
            code, _, err = cli(["publicar", "--url", s.url, "--salida", d])
        assert code == 1 and "NINA_PUBLISH_TOKEN" in err
        with env(NINA_PUBLISH_TOKEN=TOKEN, NINA_WORKER_URL=None):
            code, _, err = cli(["publicar", "--salida", d])
        assert code == 1 and "NINA_WORKER_URL" in err
        with env(NINA_PUBLISH_TOKEN=TOKEN, NINA_WORKER_URL=s.url):           # the URL can come from the env file
            code, _, err = cli(["publicar", "--salida", d])
        assert code == 0, err
    assert len(s.pedidos) == 1


def test_http_sin_tls_solo_en_local():
    with salidas() as (d, _, _b), env(NINA_PUBLISH_TOKEN=TOKEN):
        code, _, err = cli(["publicar", "--url", "http://nina.example.org", "--salida", d])
    assert code == 1 and "https" in err


def test_lee_lo_que_escribe_el_motor():
    """construir_cuerpo reads exactly the files the pipeline writes (validated with outputs.read_json)."""
    with salidas() as (d, doc, bol):
        c = Pb.construir_cuerpo(d, generado="2026-11-28T23:15:00Z")
        esperado = {"pronostico": O.read_json(os.path.join(d, "pronostico.json")), "boletines": bol,
                    "generado": "2026-11-28T23:15:00Z"}
    assert c == esperado
