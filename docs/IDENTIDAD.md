# Identidad del producto: culturas peruanas como personalidad

Investigación del 27 de noviembre de 2026 (T18). El objetivo es darle a la app de alertas una personalidad propia, inspirada en culturas del Perú, sin copiar piezas reales y sin perder legibilidad. Los colores en hex son aproximaciones.

## Culturas y qué tomar de cada una

| Cultura | Rasgos visuales | Paleta (hex aprox.) | Qué tomar para la interfaz |
|---|---|---|---|
| **Chavín** (Chavín de Huántar, en la misma zona del producto) | Colmillos, ojo excéntrico, garras, serpientes y rapaces; simetría y curvas; piedra tallada ([Museo Chileno](https://museo.precolombino.cl/aprende/pueblos-culturas/culturas-precolombinas/andes-centrales/chav-n/)). Sus figuras se leen en dos sentidos a propósito, y eso es ilegible para dar información | #2B2B2B #7D8082 #D8D2C4 | Textura de relieve para el mapa, pocos íconos pesados, tarjetas como lajas de piedra |
| **Recuay** (Callejón de Huaylas) | Escultura en piedra, cerámica de pintura negativa, guerreros y felinos ([Wikipedia](https://en.wikipedia.org/wiki/Recuay_culture), [Met](https://www.metmuseum.org/art/collection/search/310601)) | Negro, rojo y blanco: #1E1B18 #A8452B #EDE6D6 | Sistema de tres colores, pictogramas en negativo, identidad local de Huaylas |
| **Moche** | Pintura de línea fina roja sobre crema, escenas narrativas ([Wikipedia](https://en.wikipedia.org/wiki/Moche_culture)) | #E8D5A8 #A5361F | Ilustraciones de trazo fino para las 72 h |
| **Chimú** | Frisos de adobe con olas, peces, aves y celosía en rombos en Chan Chan ([Museo Chileno](https://museo.precolombino.cl/aprende/pueblos-culturas/culturas-precolombinas/andes-centrales/chim/)) | #B58A5E #1A1A1C | Banda repetida como línea de tiempo, celosía como grilla del mapa |
| **Inca** | Tocapu (su significado está en debate, [es.wikipedia](https://es.wikipedia.org/wiki/Tocapu)); quipu, que guarda información en el color, el orden y los nudos ([Wikipedia](https://en.wikipedia.org/wiki/Quipu)); chasqui, el mensajero de postas que también avisaba con fogatas ([Wikipedia](https://en.wikipedia.org/wiki/Chasqui)) | Tintes andinos: cochinilla #9B2335, añil #2E4A7D, qolle #D9A21B, verde #5E7F3C | Quipu para las horas y los niveles (un cordón por amenaza, nudos por hora peligrosa) |
| **Cultura viva** | Tejidos de Áncash: chumpi, lliklla y chuspa con rombos, aves y animales ([Andina](https://andina.pe/agencia/noticia-promocionan-textiles-artesanas-del-callejon-conchucos-479984.aspx)). Afiches chicha: fucsia, amarillo, verde y naranja; Fortunato Urcuhuaranga y Elliot Túpac ([Infobae](https://www.infobae.com/peru/2023/10/15/afiches-chicha-la-historia-detras-de-los-colores-fosforescentes-que-iluminaron-al-peru-en-tiempos-de-crisis/)) | #E6007E #FFE500 #00B84A #FF7A00 #1B1B3A | Bordes de pallay; tipografía chicha para el bot y las campañas |

## Seis direcciones (imágenes en `design/nina-alerta-propuestas/`)

Todas comparten tres reglas: el texto va sobre un panel liso, cada nivel tiene forma y número además de color, y hay un botón de audio en quechua.

| # | Nombre | Raíz | Nivel 1–4 se muestra como |
|---|---|---|---|
| 1 | Lanzón | Chavín | 1 a 4 colmillos |
| 2 | Kaolin | Recuay | 1 a 4 bloques escalonados |
| 3 | Línea fina | Moche | 1 a 4 círculos |
| 4 | Muro de barro | Chimú | 1 a 4 filas de olas |
| 5 | Quipu | Inca | 1 a 4 nudos en un cordón |
| 6 | Pallay chicha | Tejido de Áncash + chicha | 1 a 4 barras |

## Nombre y palabras en quechua

| Concepto | Palabra | Estado |
|---|---|---|
| fuego | nina | Ancash en [SoyQuechua](https://soyquechua.org/diccionario/fuego); confianza media |
| helada | qaha (otras variantes: qasa) | Ancash en [SoyQuechua](https://soyquechua.org/diccionario/helada); falta confirmar con hablante |
| viento | wayra | Vocabulario de Ancash de 1905 ("Huayra") |
| frío, aviso, comunidad | chiri, willakuy, llaqta | Solo verificado en otras variantes |

"Nina" está bien como palabra, pero nombra solo uno de los cinco peligros. Alternativas: **Chaski** (el mensajero que pasa el aviso, recomendado), Willakuy (avisar) o Wayra. Todo lo que diga en quechua debe revisarlo un hablante de Huaylas (diccionarios de Parker y Chávez, y de Carranza Romero).

## Uso respetuoso

Fuentes: [Ley 28296](https://www2.congreso.gob.pe/sicr/cendocbib/con2_uibd.nsf/562A9CCF932F0F62052577E300711E65/$FILE/2Ley_28296.pdf) y [Ley 27811](https://www.wipo.int/wipolex/es/legislation/details/3420).

**Sí:**
- Hacer abstracciones originales y decir de qué cultura se inspiran.
- Diseñar con tejedoras de Áncash y pagarles.
- Hacer revisar el quechua con hablantes de Huaylas.
- Consultar a la Dirección de Cultura de Áncash antes de usar la imagen de una pieza real.

**No:**
- Registrar como marca un motivo ni reclamar exclusividad sobre él.
- Reproducir figuras sagradas o piezas concretas (Lanzón, estela Raimondi, Decapitador, Señor de Sipán).
- Usar los motivos como adorno en alertas de muertes o pérdidas.

## Accesibilidad

- El contraste del texto debe ser de 4.5:1 como mínimo ([W3C](https://www.w3.org/WAI/WCAG22/Understanding/contrast-minimum.html)). Con sol y celulares baratos, conviene apuntar a 7:1.
- El adorno va en el marco, nunca en la capa de información.
- Para quien lee con dificultad: ícono, número y audio en quechua, y nota de voz por WhatsApp.
