# Aforo simple: cámara del PC + Cloud Run + Firestore

Lo esencial: **dashboard** (con foto de las alertas y edición de zona/capacidad), **notificación en Telegram con foto** al llegar al aforo, **bot** para registros y preguntas, y el **modelo de zona** (polígono + capacidad + umbral).

```mermaid
flowchart LR
  PC["PC + webcam<br/>pc_client/webcam_client.py"] -- "JPEG + X-API-Key" --> RUN
  subgraph GCP
    RUN["Cloud Run (min 0, max 1)<br/>FastAPI · YOLO11n ONNX · ByteTrack<br/>dashboard + bot"]
    FS[("Firestore<br/>zona · estado · fotos · alertas · historial")]
    GEM["Gemini (Vertex AI)"]
  end
  RUN <--> FS
  RUN -- "foto + aviso" --> TG["Telegram"]
  TG -- "comandos / preguntas" --> RUN
  RUN <--> GEM
  USER["Navegador"] -- "clave del dashboard" --> RUN
```

Solo 3 servicios de GCP (Cloud Run, Firestore, Vertex AI). Sin BigQuery, Looker Studio ni Cloud Storage: las fotos de alerta (~50 KB) viven en Firestore con borrado automático a los 30 días.

## Qué hace
- **Aforo por zona con IDs:** YOLO11n (ONNX, solo `person`) + ByteTrack + polígono. Rostros difuminados (35 % superior de cada persona) antes de generar cualquier imagen.
- **Alerta con foto:** al llegar al umbral (80 % por defecto, editable) se envía la foto anonimizada a Telegram y queda guardada para el dashboard. Histéresis: avisa de normalización 5 puntos por debajo del umbral (sin spam).
- **Dashboard (`/`):** estado en vivo, última captura, KPIs y gráfico de hoy, galería de alertas con foto, y **editor de zona**: arrastra vértices sobre la imagen de la cámara, cambia nombre, capacidad máxima y umbral, y guarda. Se aplica en el siguiente fotograma, sin redesplegar.
- **Bot (solo lectura):** `/estado` `/foto` `/alertas` `/ultima_alerta` `/resumen` `/historial` `/zona` y preguntas libres (Gemini responde con un resumen de tus datos; no genera SQL ni escribe nada). Solo responden los chats autorizados.

## Despliegue
Requisitos: proyecto GCP con facturación, `gcloud` autenticado, bot de @BotFather y el ID del chat que recibirá las alertas.
```bash
export PROJECT_ID=mi-proyecto TELEGRAM_BOT_TOKEN=123456:ABC TELEGRAM_CHAT_ID=123456789
export DATABASE_ID=db0jorge MODEL_ID=gemini-3.5-flash VERTEX_LOCATION=global
./deploy.sh
```
`DATABASE_ID` debe existir en Firestore Native; el script se detiene si no la encuentra (se puede crear con `FIRESTORE_CREATE_IF_MISSING=1 FIRESTORE_LOCATION=<región>`). `MODEL_ID` usa Gemini 3.5 Flash, que requiere el endpoint global (o multi-región `us`/`eu`). Al final imprime la URL del dashboard, su clave y los datos para la cámara. El primer build tarda varios minutos (exporta el modelo con PyTorch en una etapa que no llega a la imagen final).

## Cámara del PC
```bash
pip install -r pc_client/requirements.txt
export AFORO_URL=https://TU-SERVICIO.run.app AFORO_API_KEY=TU_API_KEY
python pc_client/webcam_client.py --camera 0 --preview
```
Filtro de movimiento 8x8 (MAD), envío cada 1.5 s con movimiento y latido cada 60 s sin movimiento. `--dry-run` prueba sin enviar; `--active-hours 6-22` limita el horario. El PC debe estar encendido y sin suspensión.

## Primer uso
1. Abre el dashboard, ingresa la clave y espera la primera imagen (hasta ~1 min).
2. En **Zona y capacidad** ajusta el polígono, la capacidad máxima y el umbral → *Guardar*.
3. En Telegram escribe `/start`.

## Pruebas
`pip install -r backend/requirements.txt -r pc_client/requirements.txt pytest && pytest` (46 pruebas: histéresis, alertas con foto, edición de zona desde la API, historial, privacidad, bot de preguntas, cliente de webcam).

## Límites y costos (importante)
- **Capa gratuita ≠ cero garantizado.** Firestore da 20 k escrituras y 50 k lecturas/día; Vertex AI (Gemini), Secret Manager y Cloud Build/Artifact Registry pueden costar centavos. Crea un **presupuesto con alertas**.
- **Escrituras acotadas por diseño:** estado cada 15 s si cambia, historial ~1/min, imágenes recientes 1/min. Un dashboard abierto consulta cada 10 s, pero el historial y las alertas se cachean 60 s en el servidor (≈36 lecturas/min); no lo dejes abierto 24/7.
- **Seguridad del dashboard:** clave compartida enviada por HTTPS (cabecera `X-Dashboard-Key`), guardada en el navegador (localStorage). Quien la tenga puede cambiar la zona y ver las fotos; rótala creando una nueva versión del secreto `aforo-dashboard-token`. Para usuarios individuales considera Identity-Aware Proxy.
- **`max-instances=1`:** el tracker vive en RAM; si la instancia se recicla los IDs reinician (la histéresis y el historial no, están en Firestore). Con `min-instances=0` el primer acceso tras inactividad tarda unos segundos (arranque en frío).
- **Promedios aproximados:** las lecturas se registran al haber movimiento o cada ~60 s, así que el promedio de ocupación pondera por lecturas, no por tiempo.
- **Privacidad:** el desenfoque no garantiza anonimato total (personas sentadas, parciales o con la cabeza fuera del tercio superior). Aplica Habeas Data (Ley 1581 de 2012): aviso de videovigilancia y política de tratamiento. No es asesoría legal.
- **Gemini:** `GEMINI_MODEL` por defecto `gemini-3.5-flash` en el endpoint global de Vertex AI; `gemini-3.5-flash` no está disponible en `us-central1`. Si Google lo retira, cámbialo con `MODEL_ID`/`GEMINI_MODEL` y ajusta `VERTEX_LOCATION`.
