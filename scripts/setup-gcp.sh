
#!/usr/bin/env bash

set -euo pipefail

umask 077

# =====================================================
# CONFIGURATION
# =====================================================

PROJECT_ID="${1:?Provide GCP project ID}"
BILLING_ACCOUNT="${2:?Provide billing account ID}"

REGION="us-central1"

INSTANCE_NAME="wedding-postgres"

GITHUB_REPO="Photon-08/wedding-chronicle"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

TF_DIR="${ROOT_DIR}/infrastructure"

APP_DIR="${ROOT_DIR}/app"

PYTHON="${PYTHON:-python3}"

PROXY_PID=""


# =====================================================
# CLEANUP
# =====================================================

cleanup() {

    if [[ -n "${PROXY_PID}" ]]; then

        kill "${PROXY_PID}" 2>/dev/null || true

    fi

}

trap cleanup EXIT


# =====================================================
# VERIFY PREREQUISITES
# =====================================================

for command in \
    gcloud \
    terraform \
    cloud-sql-proxy \
    gh \
    "${PYTHON}"; do

    if ! command -v "${command}" \
        >/dev/null 2>&1; then

        echo "Missing prerequisite: ${command}"
        exit 1

    fi

done

"${PYTHON}" -c "import google.auth, requests, psycopg"

gh auth status


# =====================================================
# STEP 1: BOOTSTRAP PROJECT
# =====================================================

echo ""
echo "========== STEP 1: GCP BOOTSTRAP =========="

bash "${ROOT_DIR}/scripts/bootstrap.sh" \
    "${PROJECT_ID}" \
    "${BILLING_ACCOUNT}"


# =====================================================
# STEP 2: CLOUD SQL FREE TRIAL
# =====================================================

echo ""
echo "========== STEP 2: FREE CLOUD SQL =========="

"${PYTHON}" \
    "${ROOT_DIR}/scripts/create-trial-sql.py" \
    --project "${PROJECT_ID}" \
    --instance "${INSTANCE_NAME}" \
    --region "${REGION}"

# If the command above fails, set -e ensures
# that infrastructure provisioning stops.


# =====================================================
# STEP 3: GENERATE TERRAFORM CONFIGURATION
# =====================================================

echo ""
echo "========== STEP 3: TERRAFORM CONFIG =========="

cat > "${TF_DIR}/terraform.tfvars" <<EOF
project_id              = "${PROJECT_ID}"
region                  = "${REGION}"
github_repository       = "${GITHUB_REPO}"
cloud_sql_instance_name = "${INSTANCE_NAME}"
database_name           = "wedding_chronicle"
database_user           = "wedding_app"
EOF


# =====================================================
# STEP 4: TERRAFORM PROVISIONING
# =====================================================

echo ""
echo "========== STEP 4: TERRAFORM APPLY =========="

terraform -chdir="${TF_DIR}" init

terraform -chdir="${TF_DIR}" fmt

terraform -chdir="${TF_DIR}" validate

terraform -chdir="${TF_DIR}" plan \
    -out=tfplan

echo ""
echo "Please review the Terraform plan."

read -r -p "Apply infrastructure? [y/N]: " CONFIRM

if [[ "${CONFIRM}" != "y" && \
      "${CONFIRM}" != "Y" ]]; then

    echo "Infrastructure apply cancelled."
    exit 1

fi

terraform -chdir="${TF_DIR}" apply tfplan


# =====================================================
# STEP 5: GET INFRASTRUCTURE OUTPUTS
# =====================================================

echo ""
echo "========== STEP 5: CONFIGURATION =========="

BUCKET=$(terraform \
    -chdir="${TF_DIR}" \
    output -raw bucket_name)

SQL_CONNECTION=$(terraform \
    -chdir="${TF_DIR}" \
    output -raw cloud_sql_connection_name)

LOCAL_DATABASE_URI=$(terraform \
    -chdir="${TF_DIR}" \
    output -raw local_database_uri)


# =====================================================
# STEP 6: GENERATE LOCAL ENVIRONMENT
# =====================================================

if [[ -f "${APP_DIR}/.env" ]]; then

    BACKUP="${APP_DIR}/.env.backup.$(date +%s)"

    cp "${APP_DIR}/.env" "${BACKUP}"

    chmod 600 "${BACKUP}"

    echo "Existing .env backed up."

fi

cat > "${APP_DIR}/.env" <<EOF
STORAGE_BACKEND=gcs
GCS_BUCKET=${BUCKET}
DEEPFACE_POSTGRES_URI=${LOCAL_DATABASE_URI}
EOF

chmod 600 "${APP_DIR}/.env"

echo "Local environment configured."


# =====================================================
# STEP 7: START CLOUD SQL AUTH PROXY
# =====================================================

echo ""
echo "========== STEP 7: SQL PROXY =========="

cloud-sql-proxy \
    "${SQL_CONNECTION}" \
    --address 127.0.0.1 \
    --port 5433 \
    > "${TF_DIR}/sql-proxy.log" 2>&1 &

PROXY_PID=$!


# =====================================================
# STEP 8: ENABLE PGVECTOR
# =====================================================

echo ""
echo "========== STEP 8: PGVECTOR =========="

export DATABASE_URI="${LOCAL_DATABASE_URI}"

"${PYTHON}" <<'PYTHON_SCRIPT'
import os
import time
import psycopg

uri = os.environ["DATABASE_URI"]

connection = None

for attempt in range(30):

    try:

        connection = psycopg.connect(
            uri,
            connect_timeout=5
        )

        break

    except psycopg.OperationalError:

        print("Waiting for Cloud SQL connectivity...")
        time.sleep(3)

if connection is None:

    raise RuntimeError(
        "Could not connect to Cloud SQL."
    )

with connection:

    with connection.cursor() as cursor:

        cursor.execute(
            "CREATE EXTENSION IF NOT EXISTS vector;"
        )

        cursor.execute(
            """
            SELECT extversion
            FROM pg_extension
            WHERE extname = 'vector';
            """
        )

        version = cursor.fetchone()

        print("pgvector installed:", version[0])

PYTHON_SCRIPT

unset DATABASE_URI


# =====================================================
# STEP 9: UPLOAD MODEL CHECKPOINT
# =====================================================

echo ""
echo "========== STEP 9: MODEL CHECKPOINT =========="

CHECKPOINT="${APP_DIR}/checkpoints/best_model.pth"

if [[ -f "${CHECKPOINT}" ]]; then

    gcloud storage cp \
        "${CHECKPOINT}" \
        "gs://${BUCKET}/checkpoints/best_model.pth"

    echo "Model checkpoint uploaded."

else

    echo "WARNING: Model checkpoint not found."
    echo "Upload it before running GitHub Actions."

fi


# =====================================================
# STEP 10: CONFIGURE GITHUB
# =====================================================

echo ""
echo "========== STEP 10: GITHUB =========="

bash "${ROOT_DIR}/scripts/configure-github.sh"


# =====================================================
# FINISH
# =====================================================

echo ""
echo "========================================"
echo " GCP INFRASTRUCTURE SETUP COMPLETED"
echo "========================================"

echo ""
echo "Project: ${PROJECT_ID}"
echo "Region: ${REGION}"
echo "Bucket: ${BUCKET}"
echo "Cloud SQL: ${SQL_CONNECTION}"

echo ""
echo "Your local .env has been configured."

echo ""
echo "To start local testing, run:"
echo ""
echo "cloud-sql-proxy ${SQL_CONNECTION} --port 5433"
echo ""
echo "Then, in another terminal:"
echo ""
echo "cd app"
echo "python3 face_search.py index"
echo "uvicorn app:app --reload --port 8000"
echo ""

echo "IMPORTANT:"
echo "The Cloud SQL trial has a 30-day lifetime."
echo "Do not upgrade it to a paid instance."
