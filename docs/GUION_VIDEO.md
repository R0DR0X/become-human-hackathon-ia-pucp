# Guion del video pitch — Nina Alerta (≈ 3 min)

Equipo Become human: Rodrigo Pianto, Tania Usca.
Formato: voz en off + grabación de pantalla del celular y de la web. Si las bases fijan otra duración, recortar las escenas 4 y 6.

| # | Tiempo | En pantalla | Voz |
|---|---|---|---|
| 1 | 0:00–0:15 | Foto/video de una chacra de papa en el Callejón de Huaylas al amanecer; luego humo de un incendio en el Huascarán. | "En Áncash, una sola helada puede llevarse toda la campaña de papa de una familia. Y este año ya van 224 incendios forestales, un 24 % más que en todo 2025." |
| 2 | 0:15–0:35 | Captura del aviso de SENAMHI por macrorregión ("sierra norte"). | "Hoy el aviso llega por macrorregión y para un solo momento del día. Un productor de Marcará no sabe si esta noche hiela en su chacra a 3 300 metros o solo en la puna." |
| 3 | 0:35–0:55 | Animación simple: grilla GFS gruesa (17×13) → grilla de 3 km (70×35) sobre el mapa. | "Por eso entrenamos un modelo que baja el pronóstico global GFS a 3 km, hora por hora. Combina redes U-Net, redes de doble grilla y regresiones por hora. En la competencia sacamos 0.5158 en el tablero público." |
| 4 | 0:55–1:35 | Celular: abrir la web, tocar **"Usar mi ubicación"**, aparece el lugar y las tarjetas de peligro (helada, incendio, viento, aire seco) con color, ícono y acción. | "Así lo ve un productor. Abre Nina Alerta y toca 'Usar mi ubicación'. Le decimos cómo le va a ir esta noche, mañana y mañana en la noche: si va a helar, si es buen momento para quemar rastrojo o si viene viento fuerte. Y cada aviso dice qué hacer: cubrir o regar la papa, guardar a las crías, asegurar el techo." |
| 5 | 1:35–1:55 | Celular: llenar el formulario de SMS, marcar el consentimiento, enviar. Mostrar el SMS de ejemplo. | "El que no tiene datos todos los días recibe un SMS a las 6 de la mañana, solo cuando hay peligro. Se suscribe con su número y se da de baja con un link." |
| 6 | 1:55–2:30 | Escritorio: vista Autoridad. Mapa de OpenStreetMap con la grilla de colores, mover el deslizador de 72 horas, cambiar a "incendio", abrir el popup de un lugar, mostrar el ranking. | "Para la municipalidad y Defensa Civil, la vista de autoridad muestra el mapa real a 3 km. Mueven el deslizador y ven qué quebrada entra en peligro y a qué hora, con un ranking de los lugares más expuestos y un boletín listo para difundir." |
| 7 | 2:30–2:45 | Diagrama: GFS → motor Python (4 veces al día) → Cloudflare → web y SMS. | "Todo corre solo: el motor se actualiza cuatro veces al día en un CPU sin GPU, publica en Cloudflare y el envío de SMS sale del mismo servidor. El costo es casi cero." |
| 8 | 2:45–3:00 | Logo/nombre, URL de la web, nombres del equipo. | "Nina Alerta: el pronóstico a 3 km que le dice a cada familia qué hacer antes de que llegue la helada o el fuego. Somos Become human. Gracias." |

## Tomas que hay que grabar

1. **Celular (390 px):** pantalla de inicio → "Usar mi ubicación" → tarjetas → formulario de SMS. Si la ubicación real cae fuera de la cobertura, elegir "Marcará" o "Huaraz" en la lista.
2. **Escritorio:** `/autoridad/` con el deslizador y el cambio de peligro, un popup y el ranking.
3. **SMS:** captura del mensaje recibido (o del registro simulado si todavía no está activo el proveedor).

URL: https://nina-alerta.rodrigopianto2005.workers.dev
