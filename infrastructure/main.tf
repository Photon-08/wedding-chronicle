
terraform {
  required_version = ">= 1.5"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 6.0"
    }

    random = {
      source  = "hashicorp/random"
      version = "~> 3.6"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}


# =====================================================
# ENABLE GCP APIs
# =====================================================

locals {
  required_apis = toset([
    "compute.googleapis.com",
    "storage.googleapis.com",
    "sqladmin.googleapis.com",
    "run.googleapis.com",
    "artifactregistry.googleapis.com",
    "secretmanager.googleapis.com",
    "cloudscheduler.googleapis.com",
    "iam.googleapis.com",
    "iamcredentials.googleapis.com",
    "sts.googleapis.com",
    "cloudresourcemanager.googleapis.com"
  ])
}

resource "google_project_service" "apis" {
  for_each = local.required_apis

  project = var.project_id
  service = each.value

  disable_on_destroy = false
}


# =====================================================
# CLOUD STORAGE
# =====================================================

resource "google_storage_bucket" "photos" {
  name     = "${var.project_id}-photos"
  location = var.region

  storage_class = "STANDARD"

  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"

  # Protect wedding photographs against
  # accidental Terraform destruction.

  force_destroy = false

  versioning {
    enabled = false
  }

  # Avoid additional storage consumption
  # from soft-deleted objects.

  soft_delete_policy {
    retention_duration_seconds = 0
  }

  depends_on = [
    google_project_service.apis
  ]
}


# =====================================================
# EXISTING CLOUD SQL FREE TRIAL INSTANCE
# =====================================================

# IMPORTANT:
# This is a DATA SOURCE, not a Terraform resource.
# Terraform cannot create a paid SQL instance here.

data "google_sql_database_instance" "postgres" {
  name    = var.cloud_sql_instance_name
  project = var.project_id

  depends_on = [
    google_project_service.apis
  ]
}

# Verify the database region.

check "database_region" {
  assert {
    condition = (
      data.google_sql_database_instance.postgres.region
      == var.region
    )

    error_message = "Cloud SQL and GCS must use the same region."
  }
}


# =====================================================
# DATABASE PASSWORD
# =====================================================

resource "random_password" "database" {
  length  = 32
  special = false
}


# =====================================================
# CREATE DATABASE
# =====================================================

resource "google_sql_database" "wedding" {
  name = var.database_name

  instance = (
    data.google_sql_database_instance.postgres.name
  )
}


# =====================================================
# CREATE APPLICATION DATABASE USER
# =====================================================

resource "google_sql_user" "application" {
  name = var.database_user

  instance = (
    data.google_sql_database_instance.postgres.name
  )

  password = random_password.database.result

  depends_on = [
    google_sql_database.wedding
  ]
}


# =====================================================
# SECRET MANAGER
# =====================================================

resource "google_secret_manager_secret" "database_uri" {
  secret_id = "DEEPFACE_POSTGRES_URI"

  replication {
    auto {}
  }

  depends_on = [
    google_project_service.apis
  ]
}

resource "google_secret_manager_secret_version" "database_uri" {

  secret = (
    google_secret_manager_secret.database_uri.id
  )

  secret_data = format(
    "postgresql://%s:%s@/%s?host=/cloudsql/%s",
    var.database_user,
    random_password.database.result,
    var.database_name,
    data.google_sql_database_instance.postgres.connection_name
  )

  depends_on = [
    google_sql_user.application
  ]
}


# =====================================================
# ARTIFACT REGISTRY
# =====================================================

resource "google_artifact_registry_repository" "docker" {
  location      = var.region
  repository_id = var.artifact_repository

  description = "Wedding Chronicle Docker images"

  format = "DOCKER"

  # Automatically clean up older images.

  cleanup_policy_dry_run = false

  cleanup_policies {
    id     = "delete-old-versions"
    action = "DELETE"

    condition {
      older_than = "604800s"
    }
  }

  cleanup_policies {
    id     = "keep-recent-versions"
    action = "KEEP"

    most_recent_versions {
      keep_count = 2
    }
  }

  depends_on = [
    google_project_service.apis
  ]
}


# =====================================================
# SERVICE ACCOUNTS
# =====================================================

resource "google_service_account" "runtime" {
  account_id   = "wedding-runtime"
  display_name = "Wedding Chronicle Runtime"

  depends_on = [
    google_project_service.apis
  ]
}

resource "google_service_account" "deployment" {
  account_id   = "wedding-deploy"
  display_name = "GitHub Actions Deployment"

  depends_on = [
    google_project_service.apis
  ]
}

resource "google_service_account" "scheduler" {
  account_id   = "wedding-scheduler"
  display_name = "Wedding Chronicle Scheduler"

  depends_on = [
    google_project_service.apis
  ]
}


# =====================================================
# RUNTIME PERMISSIONS
# =====================================================

resource "google_storage_bucket_iam_member" "runtime" {
  bucket = google_storage_bucket.photos.name

  role = "roles/storage.objectUser"

  member = (
    "serviceAccount:${google_service_account.runtime.email}"
  )
}

resource "google_project_iam_member" "runtime_sql" {
  project = var.project_id

  role = "roles/cloudsql.client"

  member = (
    "serviceAccount:${google_service_account.runtime.email}"
  )
}

resource "google_secret_manager_secret_iam_member" "runtime" {

  secret_id = (
    google_secret_manager_secret.database_uri.id
  )

  role = "roles/secretmanager.secretAccessor"

  member = (
    "serviceAccount:${google_service_account.runtime.email}"
  )
}


# =====================================================
# DEPLOYMENT PERMISSIONS
# =====================================================

resource "google_project_iam_member" "deployment" {

  for_each = toset([
    "roles/run.admin",
    "roles/cloudscheduler.admin",
    "roles/serviceusage.serviceUsageConsumer"
  ])

  project = var.project_id
  role    = each.value

  member = (
    "serviceAccount:${google_service_account.deployment.email}"
  )
}

resource "google_artifact_registry_repository_iam_member" "deployment" {

  location = var.region

  repository = (
    google_artifact_registry_repository.docker.name
  )

  role = "roles/artifactregistry.writer"

  member = (
    "serviceAccount:${google_service_account.deployment.email}"
  )
}

resource "google_storage_bucket_iam_member" "deployment" {

  bucket = google_storage_bucket.photos.name

  role = "roles/storage.objectViewer"

  member = (
    "serviceAccount:${google_service_account.deployment.email}"
  )
}

resource "google_service_account_iam_member" "deploy_runtime" {

  service_account_id = (
    google_service_account.runtime.name
  )

  role = "roles/iam.serviceAccountUser"

  member = (
    "serviceAccount:${google_service_account.deployment.email}"
  )
}

resource "google_service_account_iam_member" "deploy_scheduler" {

  service_account_id = (
    google_service_account.scheduler.name
  )

  role = "roles/iam.serviceAccountUser"

  member = (
    "serviceAccount:${google_service_account.deployment.email}"
  )
}


# =====================================================
# WORKLOAD IDENTITY FEDERATION
# =====================================================

resource "google_iam_workload_identity_pool" "github" {

  workload_identity_pool_id = "github-pool"

  display_name = "GitHub Actions"

  depends_on = [
    google_project_service.apis
  ]
}

resource "google_iam_workload_identity_pool_provider" "github" {

  workload_identity_pool_id = (
    google_iam_workload_identity_pool.github.workload_identity_pool_id
  )

  workload_identity_pool_provider_id = "github-provider"

  display_name = "GitHub Actions Provider"

  attribute_mapping = {
    "google.subject"       = "assertion.sub"
    "attribute.repository" = "assertion.repository"
    "attribute.ref"        = "assertion.ref"
  }

  attribute_condition = (
    "assertion.repository == '${var.github_repository}' && assertion.ref == 'refs/heads/main'"
  )

  oidc {
    issuer_uri = "https://token.actions.githubusercontent.com"
  }
}

resource "google_service_account_iam_member" "github" {

  service_account_id = (
    google_service_account.deployment.name
  )

  role = "roles/iam.workloadIdentityUser"

  member = "principalSet://iam.googleapis.com/${google_iam_workload_identity_pool.github.name}/attribute.repository/${var.github_repository}"
}
