
output "project_id" {
  value = var.project_id
}

output "region" {
  value = var.region
}

output "bucket_name" {
  value = google_storage_bucket.photos.name
}

output "cloud_sql_connection_name" {

  value = (
    data.google_sql_database_instance.postgres.connection_name
  )
}

output "cloud_sql_instance_name" {

  value = (
    data.google_sql_database_instance.postgres.name
  )
}

output "artifact_repository" {
  value = var.artifact_repository
}

output "runtime_service_account" {
  value = google_service_account.runtime.email
}

output "deployment_service_account" {
  value = google_service_account.deployment.email
}

output "scheduler_service_account" {
  value = google_service_account.scheduler.email
}

output "workload_identity_provider" {

  value = (
    google_iam_workload_identity_pool_provider.github.name
  )
}

output "database_password" {
  value     = random_password.database.result
  sensitive = true
}

output "local_database_uri" {

  value = format(
    "postgresql://%s:%s@127.0.0.1:5433/%s",
    var.database_user,
    random_password.database.result,
    var.database_name
  )

  sensitive = true
}
