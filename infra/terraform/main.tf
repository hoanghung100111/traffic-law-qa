terraform {
  required_version = ">= 1.6.0"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 5.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

variable "project_id" {
  type        = string
  description = "GCP project identifier"
}

variable "region" {
  type        = string
  default     = "asia-southeast1"
  description = "Primary GCP deployment region (co-located with Redis, Cloud SQL, Qdrant)"
}

variable "image_digest" {
  type        = string
  description = "Immutable Artifact Registry image digest (sha256:...) built by CI"
}

variable "qdrant_url" {
  type        = string
  description = "Managed Qdrant Cloud HTTPS endpoint"
}

variable "qdrant_collection" {
  type        = string
  default     = "traffic_law_vn"
  description = "Validated Qdrant collection alias"
}

variable "litellm_model" {
  type        = string
  default     = "gemini/gemini-2.5-flash-lite"
  description = "Primary LiteLLM model route identifier (Hard tier)"
}

variable "litellm_medium_model" {
  type        = string
  default     = ""
  description = "Optional fast LiteLLM model route for Medium comparative queries"
}

variable "litellm_fallback_model" {
  type        = string
  default     = ""
  description = "Optional fallback LiteLLM model on upstream 429/503 transient failure"
}

variable "litellm_api_base" {
  type        = string
  default     = ""
  description = "Optional self-hosted vLLM/SGLang OpenAI-compatible base URL"
}

variable "embedding_provider" {
  type        = string
  default     = "litellm"
  description = "Cloud embedding provider ('litellm', 'fastembed', or 'local_torch')"
}

variable "reranking_enabled" {
  type        = bool
  default     = false
  description = "Enable confidence-gated cross-encoder reranking stage"
}

variable "google_client_id" {
  type        = string
  default     = ""
  description = "OAuth2 audience for /chat user authentication"
}

variable "enable_redis" {
  type        = bool
  default     = false
  description = "Provision Memorystore Redis plus Direct VPC Egress private networking"
}

variable "vpc_network_name" {
  type        = string
  default     = "default"
  description = "VPC network attached to Memorystore Redis and Cloud Run Direct VPC Egress"
}

variable "vpc_subnetwork_name" {
  type        = string
  default     = "default"
  description = "Regional VPC subnetwork used by Cloud Run Direct VPC Egress"
}

variable "min_instance_count" {
  type        = number
  default     = 1
  description = "Warm minimum Cloud Run instances balancing cold-start TTFT against idle cost"
}

variable "max_instance_count" {
  type        = number
  default     = 10
  description = "Hard upper bound on Cloud Run scale-out protecting upstream quotas and budget"
}

variable "container_concurrency" {
  type        = number
  default     = 40
  description = "Explicit per-instance request concurrency tuned for I/O-bound RAG streaming"
}

variable "cpu_idle" {
  type        = bool
  default     = false
  description = "Disable CPU throttling (false) so async SSE streams and heartbeats never stall"
}

variable "gemini_api_key_secret_id" {
  type        = string
  default     = "traffic-law-gemini-api-key"
  description = "Secret Manager secret ID storing GEMINI_API_KEY"
}

variable "qdrant_key_secret_id" {
  type        = string
  default     = "traffic-law-qdrant-api-key"
  description = "Secret Manager secret ID storing QDRANT_KEY"
}

variable "database_url_secret_id" {
  type        = string
  default     = "traffic-law-database-url"
  description = "Secret Manager secret ID storing PostgreSQL DATABASE_URL"
}

variable "ops_auth_token_secret_id" {
  type        = string
  default     = ""
  description = "Secret Manager secret ID guarding /metrics and /ops/diagnostics (required in prod)"
}

variable "deepseek_api_key_secret_id" {
  type        = string
  default     = ""
  description = "Optional Secret Manager secret ID storing DEEPSEEK_API_KEY"
}

variable "dashscope_api_key_secret_id" {
  type        = string
  default     = ""
  description = "Optional Secret Manager secret ID storing DASHSCOPE_API_KEY"
}

variable "langfuse_public_key_secret_id" {
  type        = string
  default     = ""
  description = "Optional Secret Manager secret ID storing LANGFUSE_PUBLIC_KEY"
}

variable "langfuse_secret_key_secret_id" {
  type        = string
  default     = ""
  description = "Optional Secret Manager secret ID storing LANGFUSE_SECRET_KEY"
}

data "google_compute_network" "selected" {
  count = var.enable_redis ? 1 : 0
  name  = var.vpc_network_name
}

resource "google_artifact_registry_repository" "repo" {
  location      = var.region
  repository_id = "traffic-law-qa"
  format        = "DOCKER"
}

resource "google_service_account" "runtime_sa" {
  account_id   = "traffic-law-qa-runtime"
  display_name = "Least-privilege runtime identity for Traffic Law QA"
}

resource "google_secret_manager_secret_iam_member" "gemini_secret_access" {
  secret_id = var.gemini_api_key_secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.runtime_sa.email}"
}

resource "google_secret_manager_secret_iam_member" "qdrant_secret_access" {
  secret_id = var.qdrant_key_secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.runtime_sa.email}"
}

resource "google_secret_manager_secret_iam_member" "database_secret_access" {
  secret_id = var.database_url_secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.runtime_sa.email}"
}

resource "google_secret_manager_secret_iam_member" "optional_secret_access" {
  for_each = toset([
    for s in [
      var.ops_auth_token_secret_id,
      var.deepseek_api_key_secret_id,
      var.dashscope_api_key_secret_id,
      var.langfuse_public_key_secret_id,
      var.langfuse_secret_key_secret_id,
    ] : s if s != ""
  ])
  secret_id = each.value
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.runtime_sa.email}"
}

resource "google_redis_instance" "cache" {
  count              = var.enable_redis ? 1 : 0
  name               = "traffic-law-cache"
  tier               = "BASIC"
  memory_size_gb     = 1
  region             = var.region
  authorized_network = data.google_compute_network.selected[0].id
  connect_mode       = "DIRECT_PEERING"
  redis_version      = "REDIS_7_0"
}

locals {
  image_uri = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.repo.repository_id}/traffic-law-qa@${var.image_digest}"
  effective_concurrency = (
    var.embedding_provider == "local_torch"
    ? min(var.container_concurrency, 12)
    : var.container_concurrency
  )
}

resource "google_cloud_run_v2_service" "api" {
  name     = "traffic-law-qa-api"
  location = var.region
  ingress  = "INGRESS_TRAFFIC_ALL"

  template {
    service_account                  = google_service_account.runtime_sa.email
    timeout                          = "90s"
    max_instance_request_concurrency = local.effective_concurrency

    scaling {
      min_instance_count = var.min_instance_count
      max_instance_count = var.max_instance_count
    }

    dynamic "vpc_access" {
      for_each = var.enable_redis ? [1] : []
      content {
        egress = "PRIVATE_RANGES_ONLY"
        network_interfaces {
          network    = var.vpc_network_name
          subnetwork = var.vpc_subnetwork_name
        }
      }
    }

    containers {
      image = local.image_uri

      resources {
        cpu_idle          = var.cpu_idle
        startup_cpu_boost = true
        limits = {
          cpu    = var.embedding_provider == "local_torch" ? "2" : "1"
          memory = var.embedding_provider == "local_torch" ? "4Gi" : "1Gi"
        }
      }

      env {
        name  = "APP_ENV"
        value = "production"
      }
      env {
        name  = "DEPLOYMENT_MODE"
        value = "unified"
      }
      env {
        name  = "SERVICE_ROLE"
        value = "unified"
      }
      env {
        name  = "MAX_CONCURRENT_REQUESTS"
        value = tostring(local.effective_concurrency + 8)
      }
      env {
        name  = "TRUSTED_PROXY_HOPS"
        value = "1"
      }
      env {
        name  = "LITELLM_MODEL"
        value = var.litellm_model
      }
      env {
        name  = "LITELLM_MEDIUM_MODEL"
        value = var.litellm_medium_model
      }
      env {
        name  = "LITELLM_FALLBACK_MODEL"
        value = var.litellm_fallback_model
      }
      env {
        name  = "LITELLM_API_BASE"
        value = var.litellm_api_base
      }
      env {
        name  = "EMBEDDING_PROVIDER"
        value = var.embedding_provider
      }
      env {
        name  = "RERANKING_ENABLED"
        value = tostring(var.reranking_enabled)
      }
      env {
        name  = "QDRANT_URL"
        value = var.qdrant_url
      }
      env {
        name  = "QDRANT_COLLECTION"
        value = var.qdrant_collection
      }
      env {
        name  = "DB_BACKEND"
        value = "postgres"
      }
      env {
        name  = "CACHE_BACKEND"
        value = var.enable_redis ? "redis" : "memory"
      }
      env {
        name  = "REDIS_URL"
        value = var.enable_redis ? "redis://${google_redis_instance.cache[0].host}:6379" : "redis://localhost:6379"
      }
      env {
        name  = "GOOGLE_CLIENT_ID"
        value = var.google_client_id
      }
      env {
        name = "GEMINI_API_KEY"
        value_source {
          secret_key_ref {
            secret  = var.gemini_api_key_secret_id
            version = "latest"
          }
        }
      }
      env {
        name = "QDRANT_KEY"
        value_source {
          secret_key_ref {
            secret  = var.qdrant_key_secret_id
            version = "latest"
          }
        }
      }
      env {
        name = "DATABASE_URL"
        value_source {
          secret_key_ref {
            secret  = var.database_url_secret_id
            version = "latest"
          }
        }
      }

      dynamic "env" {
        for_each = {
          for k, v in {
            OPS_AUTH_TOKEN      = var.ops_auth_token_secret_id
            DEEPSEEK_API_KEY    = var.deepseek_api_key_secret_id
            DASHSCOPE_API_KEY   = var.dashscope_api_key_secret_id
            LANGFUSE_PUBLIC_KEY = var.langfuse_public_key_secret_id
            LANGFUSE_SECRET_KEY = var.langfuse_secret_key_secret_id
          } : k => v if v != ""
        }
        content {
          name = env.key
          value_source {
            secret_key_ref {
              secret  = env.value
              version = "latest"
            }
          }
        }
      }

      startup_probe {
        http_get {
          path = "/ready"
        }
        initial_delay_seconds = 5
        period_seconds        = 5
        failure_threshold     = 18
      }

      liveness_probe {
        http_get {
          path = "/health"
        }
        period_seconds    = 30
        failure_threshold = 3
      }
    }
  }

  depends_on = [
    google_secret_manager_secret_iam_member.gemini_secret_access,
    google_secret_manager_secret_iam_member.qdrant_secret_access,
    google_secret_manager_secret_iam_member.database_secret_access,
  ]
}

resource "google_cloud_run_v2_service_iam_member" "public_invoker" {
  project  = var.project_id
  location = var.region
  name     = google_cloud_run_v2_service.api.name
  role     = "roles/run.invoker"
  member   = "allUsers"
}

output "api_url" {
  value       = google_cloud_run_v2_service.api.uri
  description = "Public HTTPS URL of the deployed Traffic Law QA Cloud Run service"
}
