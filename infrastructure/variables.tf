
variable "project_id" {
  type        = string
  description = "Google Cloud project ID"
}

variable "region" {
  type        = string
  description = "GCP deployment region"
  default     = "us-central1"

  validation {
    condition = contains(
      ["us-central1", "us-east1", "us-west1"],
      var.region
    )

    error_message = "Select a GCS Always Free eligible US region."
  }
}

variable "github_repository" {
  type    = string
  default = "Photon-08/wedding-chronicle"
}

variable "cloud_sql_instance_name" {
  type    = string
  default = "wedding-postgres"
}

variable "database_name" {
  type    = string
  default = "wedding_chronicle"
}

variable "database_user" {
  type    = string
  default = "wedding_app"
}

variable "artifact_repository" {
  type    = string
  default = "wedding-chronicle"
}
