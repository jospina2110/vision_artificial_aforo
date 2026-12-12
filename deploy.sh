#!/usr/bin/env bash
# Despliegue: APIs, Firestore (+TTL), secretos, Cloud Run y webhook de Telegram.
# Uso:
#   export PROJECT_ID=mi-proyecto TELEGRAM_BOT_TOKEN=123:ABC TELEGRAM_CHAT_ID=123456789
#   [opcional] DASHBOARD_TOKEN=... API_KEY=... TELEGRAM_WEBHOOK_SECRET=... REGION=us-central1 ALLOWED_CHAT_IDS=111,222
#              DATABASE_ID=db0jorge MODEL_ID=gemini-3.5-flash VERTEX_LOCATION=global FIRESTORE_CREATE_IF_MISSING=1
#   ./deploy.sh
set -euo pipefail

: "${PROJECT_ID:?Define PROJECT_ID}"
: "${TELEGRAM_BOT_TOKEN:?Define TELEGRAM_BOT_TOKEN (BotFather)}"
: "${TELEGRAM_CHAT_ID:?Define TELEGRAM_CHAT_ID (chat que recibe alertas)}"

REGION="${REGION:-us-central1}"
SERVICE="${SERVICE:-aforo}"
FIRESTORE_LOCATION="${FIRESTORE_LOCATION:-nam5}"
VERTEX_LOCATION="${VERTEX_LOCATION:-global}"
GEMINI_MODEL="${GEMINI_MODEL:-${MODEL_ID:-gemini-3.5-flash}}"
FIRESTORE_DATABASE="${FIRESTORE_DATABASE:-${DATABASE_ID:-(default)}}"
ALLOWED_CHAT_IDS="${ALLOWED_CHAT_IDS:-}"
SA_NAME="aforo-run"
SA_EMAIL="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
API_KEY="${API_KEY:-$(openssl rand -hex 24)}"
DASHBOARD_TOKEN="${DASHBOARD_TOKEN:-$(openssl rand -hex 12)}"
TELEGRAM_WEBHOOK_SECRET="${TELEGRAM_WEBHOOK_SECRET:-$(openssl rand -hex 24)}"

gcloud config set project "$PROJECT_ID" >/dev/null
echo "▶ 1/6 Habilitando APIs"
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com \
  firestore.googleapis.com aiplatform.googleapis.com secretmanager.googleapis.com

echo "▶ 2/6 Cuenta de servicio"
gcloud iam service-accounts describe "$SA_EMAIL" >/dev/null 2>&1 || \
  gcloud iam service-accounts create "$SA_NAME" --display-name="Aforo Cloud Run"
for ROLE in roles/datastore.user roles/aiplatform.user roles/secretmanager.secretAccessor; do
  gcloud projects add-iam-policy-binding "$PROJECT_ID" --member="serviceAccount:${SA_EMAIL}" --role="$ROLE" --condition=None >/dev/null
done

echo "▶ 3/6 Firestore (modo nativo) y borrado automático (TTL)"
if gcloud firestore databases describe --database="$FIRESTORE_DATABASE" >/dev/null 2>&1; then
  DB_TYPE="$(gcloud firestore databases describe --database="$FIRESTORE_DATABASE" --format='value(type)' 2>/dev/null || true)"
  if [[ "$DB_TYPE" == "DATASTORE_MODE" ]]; then
    echo "ERROR: ${FIRESTORE_DATABASE} está en modo Datastore; se requiere Firestore Native." >&2
    exit 1
  fi
  DB_INFO="$(gcloud firestore databases describe --database="$FIRESTORE_DATABASE" --format='value(locationId,type,edition)' 2>/dev/null || true)"
  echo "   Firestore DB ${FIRESTORE_DATABASE} OK ${DB_INFO}"
elif [[ "$FIRESTORE_DATABASE" == "(default)" || "${FIRESTORE_CREATE_IF_MISSING:-0}" == "1" ]]; then
  gcloud firestore databases create --database="$FIRESTORE_DATABASE" --location="$FIRESTORE_LOCATION" --type=firestore-native
else
  echo "ERROR: la base Firestore '${FIRESTORE_DATABASE}' no existe." >&2
  echo "Créala en modo Native o exporta FIRESTORE_CREATE_IF_MISSING=1 FIRESTORE_LOCATION=<región>." >&2
  exit 1
fi
# Alertas (con foto): 30 días; historial por hora: 90 días. Si falla, aplícalo luego desde la consola.
gcloud firestore fields ttls update expira_en --collection-group=alertas --database="$FIRESTORE_DATABASE" --enable-ttl --async || echo "   (TTL alertas: configúralo manualmente)"
gcloud firestore fields ttls update expira_en --collection-group=historial_hora --database="$FIRESTORE_DATABASE" --enable-ttl --async || echo "   (TTL historial: configúralo manualmente)"

echo "▶ 4/6 Secretos"
put_secret() {
  if gcloud secrets describe "$1" >/dev/null 2>&1; then printf '%s' "$2" | gcloud secrets versions add "$1" --data-file=- >/dev/null
  else printf '%s' "$2" | gcloud secrets create "$1" --replication-policy=automatic --data-file=- >/dev/null; fi
}
put_secret aforo-api-key "$API_KEY"
put_secret aforo-dashboard-token "$DASHBOARD_TOKEN"
put_secret aforo-telegram-token "$TELEGRAM_BOT_TOKEN"
put_secret aforo-telegram-webhook-secret "$TELEGRAM_WEBHOOK_SECRET"

echo "▶ 5/6 Cloud Run (facturación por solicitud, min=0, max=1)"
gcloud run deploy "$SERVICE" \
  --source backend --region "$REGION" --service-account "$SA_EMAIL" --allow-unauthenticated \
  --cpu 1 --memory 1536Mi --min-instances 0 --max-instances 1 --concurrency 4 --timeout 60 --cpu-boost \
  --set-secrets "API_KEY=aforo-api-key:latest,DASHBOARD_TOKEN=aforo-dashboard-token:latest,TELEGRAM_BOT_TOKEN=aforo-telegram-token:latest,TELEGRAM_WEBHOOK_SECRET=aforo-telegram-webhook-secret:latest" \
  --set-env-vars "^@^PROJECT_ID=${PROJECT_ID}@VERTEX_LOCATION=${VERTEX_LOCATION}@GEMINI_MODEL=${GEMINI_MODEL}@FIRESTORE_DATABASE=${FIRESTORE_DATABASE}@ALERT_CHAT_ID=${TELEGRAM_CHAT_ID}@ALLOWED_CHAT_IDS=${ALLOWED_CHAT_IDS}"
URL="$(gcloud run services describe "$SERVICE" --region "$REGION" --format='value(status.url)')"
gcloud run services update "$SERVICE" --region "$REGION" --update-env-vars "PUBLIC_URL=${URL}" >/dev/null

echo "▶ 6/6 Webhook de Telegram"
curl -fsS -X POST "https://api.telegram.org/bot${TELEGRAM_BOT_TOKEN}/setWebhook" \
  --data-urlencode "url=${URL}/telegram/webhook" \
  --data-urlencode "secret_token=${TELEGRAM_WEBHOOK_SECRET}" \
  --data-urlencode 'allowed_updates=["message"]' >/dev/null && echo "   webhook OK"

cat <<MSG

✅ Listo
   Dashboard        : ${URL}        (clave: ${DASHBOARD_TOKEN})
   Cámara (cliente) : AFORO_URL=${URL}  AFORO_API_KEY=${API_KEY}
   Firestore        : ${FIRESTORE_DATABASE}
   Gemini           : ${GEMINI_MODEL} @ ${VERTEX_LOCATION}
   Guarda ambas claves; también están en Secret Manager (aforo-dashboard-token, aforo-api-key).
MSG
