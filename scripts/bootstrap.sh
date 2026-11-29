
#!/usr/bin/env bash

set -euo pipefail

PROJECT_ID="${1:?Provide GCP project ID}"
BILLING_ACCOUNT="${2:?Provide billing account ID}"

echo "Bootstrapping project: ${PROJECT_ID}"

# Create project

if ! gcloud projects describe "${PROJECT_ID}" \
    >/dev/null 2>&1; then

    gcloud projects create "${PROJECT_ID}" \
        --name="Wedding Chronicle"

fi

# Enable billing

gcloud billing projects link "${PROJECT_ID}" \
    --billing-account="${BILLING_ACCOUNT}"

gcloud config set project "${PROJECT_ID}"

# Enable required services

gcloud services enable \
    serviceusage.googleapis.com \
    cloudresourcemanager.googleapis.com \
    sqladmin.googleapis.com \
    iam.googleapis.com \
    --project="${PROJECT_ID}"

# Enable Cloud SQL MCP access

gcloud beta services mcp enable \
    sqladmin.googleapis.com \
    --project="${PROJECT_ID}"

# Identify authenticated user

ACCOUNT=$(gcloud auth list \
    --filter="status:ACTIVE" \
    --format="value(account)")

if [[ -z "${ACCOUNT}" ]]; then

    echo "No authenticated gcloud account found."
    exit 1

fi

# Grant required MCP permissions

gcloud projects add-iam-policy-binding \
    "${PROJECT_ID}" \
    --member="user:${ACCOUNT}" \
    --role="roles/mcp.toolUser" \
    --condition=None \
    --quiet

gcloud projects add-iam-policy-binding \
    "${PROJECT_ID}" \
    --member="user:${ACCOUNT}" \
    --role="roles/cloudsql.admin" \
    --condition=None \
    --quiet

# Configure Application Default Credentials

gcloud auth application-default set-quota-project \
    "${PROJECT_ID}"

echo "Bootstrap completed."
