"""Configuración del motor: rutas, modelo del producto, umbrales de peligro, ventana de quema y lugares.

Todos los umbrales viven aquí (una sola tabla). Cada umbral dice de dónde sale (`fuente`) y si está
verificado o es provisional (`estado`). Los provisionales hay que calibrarlos con SENAMHI y con la gente de la zona.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]                      # raíz del repositorio
MODELS = Path(os.environ.get("BH_MODELS", ROOT / "models"))
STATIC = Path(os.environ.get("BH_STATIC", ROOT / "data" / "static.npz"))
SALIDAS = Path(os.environ.get("BH_SALIDAS", ROOT / "salidas"))   # git-ignored
FBN3_COEF = MODELS / "fbn3_full_coef.npz"
GLTAU30_COEF = MODELS / "gltau30_full_coef.npz"
H00_FILE = MODELS / "h00_full.npz"
NORM_STATS = MODELS / "norm_stats.npz"
MANIFEST = MODELS / "manifest.json"

# Nombre del producto (S19): el texto de los boletines empieza con este título.
TITULO = os.environ.get("BH_TITULO", "Nina Alerta")

# ------------------------------------------------------------------ publicación al Worker (python -m app.engine publicar)
ENV_TOKEN = "NINA_PUBLISH_TOKEN"     # token Bearer de POST /api/publicar (nunca en el repositorio)
ENV_URL = "NINA_WORKER_URL"          # URL base del Worker, p. ej. https://nina-alerta.<cuenta>.workers.dev
PUBLICAR_RUTA = "/api/publicar"
PUBLICAR_TIMEOUT_S = 30.0
PUBLICAR_REINTENTOS = 2              # reintentos tras el primer intento (solo 5xx, 429, red o tiempo agotado)
PUBLICAR_ESPERA_S = 5.0              # espera antes del reintento k (k = 1, 2): ESPERA · 2^(k−1)
PUBLICAR_MAX_BYTES = 4_999_999       # el Worker (cloudflare/src/api.ts) responde 413 desde 5 000 000 bytes

# ------------------------------------------------------------------ GFS en vivo (Open-Meteo, app/gfs_forecast.py)
HORAS = 72                 # horas de pronóstico que entrega el motor
LAG_MAX = 4                # el miembro F48_e7_s0 usa lags −4..+4 h; se piden 4 h antes y 4 h después
CACHE_MAX_EDAD_H = 3.0     # se descarga como mucho cada 3 h (8 descargas/día × ~221 llamadas ≈ 1 800 < 10 000/día)
UTC_OFFSET_H = -5          # hora de Perú (sin horario de verano)

# ------------------------------------------------------------------ modelo del producto
# C15a (Kaggle 0.51077) = 0.60 ens20 + 0.40 zoo8 + modelo de 00 UTC. El zoo8 completo solo tiene coeficientes para
# las 8 horas evaluadas y pesaría ~424 MB, así que el producto usa UNA de sus ridges a todas las horas:
#   GLtau30 (por defecto): ridge por celda GFS con pendientes globales + armónicos de la hora y peso de los últimos
#            30 días, un solo ajuste para todas las horas (models/gltau30_full_coef.npz, 7 MB);
#   FBn3   : ridge por píxel (models/fbn3_full_coef.npz, 5 MB), la del motor T33.
# producto = 0.60 ens + 0.40 ridge, y a las 00 UTC el modelo de arranque en frío con los α de C15a.
# La brecha medida contra C15a en V1/VM está en app/engine/brecha_c15a.json.
RIDGES = ("GLtau30", "FBn3")
RIDGE = os.environ.get("BH_RIDGE", "GLtau30")
PESO_UNET = 0.60
PESO_RIDGE = 0.40
ALPHA00 = (0.561520130518012, 0.9739830364732989, 0.9718594292208196, 0.9602368633980283)   # RH, T, U, V (manifest c15a)
FBN3_LAMBDA = {"RH": 0.03, "T": 0.003, "U": 0.03, "V": 0.03}   # λ / n de FBn3_full (manifest c15a.fbn3)

# ------------------------------------------------------------------ niveles
NIVELES = {0: "Sin aviso", 1: "Moderado", 2: "Alto", 3: "Extremo"}
NIVEL_ACCION = {0: "", 1: "estar atento", 2: "prepararse", 3: "actuar ya"}   # estilo AFDRS (Australia)

# Campos que miran los umbrales (se calculan de la salida del modelo):
#   T_C = temperatura a 2 m en °C, HR = humedad relativa a 2 m en %, VIENTO = √(U² + V²) a 10 m en m/s (media horaria)
# Cada nivel es una lista de cláusulas (se cumple si alguna se cumple); cada cláusula es una lista de condiciones
# (todas deben cumplirse). El nivel de la celda y hora es el más alto que se cumple.
PELIGROS = {
    "helada": {
        "nombre": "Helada",
        "campo": "T_C", "unidad": "°C",
        "niveles": {1: [[("T_C", "<=", 2.0)]],
                    2: [[("T_C", "<=", 0.0)]],
                    3: [[("T_C", "<=", -3.0)]]},
        "fuente": {1: "provisional: helada agronómica (la planta y el suelo se enfrían más que el aire a 2 m)",
                   2: "SENAMHI: helada meteorológica = temperatura del aire ≤ 0 °C (Atlas de heladas del Perú; verificar cita)",
                   3: "provisional: daño fuerte en papa y maíz (calibrar con SENAMHI / agencias agrarias)"},
    },
    "incendio": {
        "nombre": "Incendio / quema de rastrojo",
        "campo": "HR", "unidad": "%",
        "niveles": {1: [[("HR", "<", 40.0), ("VIENTO", ">=", 3.0)], [("HR", "<", 30.0)]],
                    2: [[("HR", "<", 30.0), ("VIENTO", ">=", 6.0)]],
                    3: [[("HR", "<", 30.0), ("VIENTO", ">=", 8.3)]]},
        "fuente": {1: "provisional",
                   2: "provisional (umbral de la tarea: HR < 30 % y viento > 6 m/s)",
                   3: "regla 30-30-30 de manejo del fuego (HR < 30 %, viento > 30 km/h = 8,3 m/s); "
                      "sin la condición T > 30 °C, que en la sierra casi nunca se da"},
    },
    "viento": {
        "nombre": "Viento fuerte",
        "campo": "VIENTO", "unidad": "m/s",
        "niveles": {1: [[("VIENTO", ">=", 8.0)]],
                    2: [[("VIENTO", ">=", 10.8)]],
                    3: [[("VIENTO", ">=", 13.9)]]},
        "fuente": {1: "escala de Beaufort (OMM), fuerza 5 'fresco' ≥ 8,0 m/s",
                   2: "escala de Beaufort (OMM), fuerza 6 'fuerte' ≥ 10,8 m/s",
                   3: "escala de Beaufort (OMM), fuerza 7 'muy fuerte' ≥ 13,9 m/s"},
    },
    "aire_seco": {
        "nombre": "Aire muy seco",
        "campo": "HR", "unidad": "%",
        "niveles": {1: [[("HR", "<", 40.0)]],
                    2: [[("HR", "<", 30.0)]],
                    3: [[("HR", "<", 20.0)]]},
        "fuente": {1: "provisional",
                   2: "regla 30-30-30 (HR < 30 %)",
                   3: "provisional"},
    },
}
# Qué valor resume el día por peligro: el mínimo (helada, HR) o el máximo (viento).
EXTREMO_DIA = {"helada": ("T_C", "min"), "incendio": ("HR", "min"), "viento": ("VIENTO", "max"),
               "aire_seco": ("HR", "min")}

# ------------------------------------------------------------------ ventana de quema (provisional)
# Una hora es "más segura para quemar" si es de día con tiempo para vigilar y apagar (07:00–16:59 hora local),
# no hay aviso de incendio ni de viento, el viento es suave y el aire no está seco. Las horas sueltas no cuentan:
# la ventana debe durar al menos VENTANA_MIN_H horas seguidas.
VENTANA_QUEMA = {"hora_local_desde": 7, "hora_local_hasta": 16, "viento_max_ms": 4.0, "hr_min": 40.0,
                 "min_horas": 2, "fuente": "provisional (quemar de día, con viento suave y aire húmedo; calibrar)"}

# ------------------------------------------------------------------ acciones (texto llano para el boletín)
ACCIONES = {
    "helada": {1: "noche fría: abriga a niños y mayores",
               2: "cubre o riega tus cultivos en la tarde y guarda a las crías",
               3: "helada fuerte: protege cultivos y animales, abriga a la familia"},
    "incendio": {1: "no dejes fuego sin vigilar",
                 2: "no quemes rastrojo; ten agua a mano",
                 3: "no hagas ninguna quema; si ves humo llama al 116"},
    "viento": {1: "asegura techos livianos",
               2: "asegura techos y no hagas quemas",
               3: "evita las zonas altas y asegura techos"},
    "aire_seco": {1: "toma más agua",
                  2: "riega temprano y cuida a niños y mayores",
                  3: "aire muy seco: riega temprano y evita el fuego"},
}
ACCIONES_AUTORIDAD = {
    "helada": "alertar a agencias agrarias y postas en las zonas altas",
    "incendio": "suspender autorizaciones de quema y avisar a brigadas y guardaparques",
    "viento": "revisar techos de escuelas y postas; avisar a transporte",
    "aire_seco": "reforzar la prevención de quemas",
}

# ------------------------------------------------------------------ lugares (dentro de la grilla WRF)
# Coordenadas aproximadas de la plaza de armas (±0,01°, gazetteers públicos; verificar). La elevación NO se toma de
# aquí: es la del píxel de 3 km más cercano en data/static.npz (relieve de la competencia).
LUGARES = [
    ("huaraz", "Huaraz", -9.528, -77.528),
    ("recuay", "Recuay", -9.721, -77.456),
    ("catac", "Cátac", -9.801, -77.429),
    ("carhuaz", "Carhuaz", -9.282, -77.646),
    ("marcara", "Marcará", -9.322, -77.603),
    ("yungay", "Yungay", -9.139, -77.745),
    ("caraz", "Caraz", -9.048, -77.811),
    ("llanganuco", "Lagunas de Llanganuco", -9.075, -77.650),
    ("aija", "Aija", -9.781, -77.611),
    ("chiquian", "Chiquián", -10.150, -77.158),
    ("chavin", "Chavín de Huántar", -9.587, -77.178),
    ("san_marcos", "San Marcos", -9.522, -77.157),
    ("huari", "Huari", -9.348, -77.171),
    ("pomabamba", "Pomabamba", -8.820, -77.461),
    ("piscobamba", "Piscobamba", -8.864, -77.357),
    ("sihuas", "Sihuas", -8.554, -77.631),
    ("corongo", "Corongo", -8.570, -77.898),
]
