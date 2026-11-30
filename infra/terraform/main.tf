# infra/terraform/main.tf

terraform {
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

# ── VARIABLES ─────────────────────────────────────────────────
variable "project_id" { type = string }
variable "region"     { default = "asia-southeast1" }  # Singapore, gần VN nhất

variable "qdrant_url" { type = string }
variable "qdrant_key" { type = string, sensitive = true }
variable "gemini_key" { type = string, sensitive = true }

# ── ARTIFACT REGISTRY ─────────────────────────────────────────
resource "google_artifact_registry_repository" "repo" {
  location      = var.region
  repository_id = "traffic-law-qa"
  format        = "DOCKER"
}

locals {
  image_base = "${var.region}-docker.pkg.dev/${var.project_id}/traffic-law-qa"
}

# ── CLOUD RUN: EMBEDDER ───────────────────────────────────────
resource "google_cloud_run_v2_service" "embedder" {
  name     = "embedder"
  location = var.region

  template {
    containers {
      image = "${local.image_base}/embedder:latest"

      resources {
        limits = {
          cpu    = "2"
          memory = "4Gi"   # model 2.27GB cần ít nhất 4GB
        }
      }

      startup_probe {
        http_get { path = "/health" }
        initial_delay_seconds = 60
        period_seconds        = 10
        failure_threshold     = 10
      }
    }

    scaling {
      min_instance_count = 1   # luôn warm, tránh cold start load model
      max_instance_count = 3
    }
  }
}

# ── CLOUD RUN: RETRIEVER ──────────────────────────────────────
resource "google_cloud_run_v2_service" "retriever" {
  name     = "retriever"
  location = var.region

  template {
    containers {
      image = "${local.image_base}/retriever:latest"

      resources {
        limits = {
          cpu    = "1"
          memory = "512Mi"
        }
      }

      env {
        name  = "EMBEDDER_URL"
        value = google_cloud_run_v2_service.embedder.uri
      }
      env {
        name  = "QDRANT_URL"
        value = var.qdrant_url
      }
      env {
        name  = "QDRANT_KEY"
        value = var.qdrant_key
      }
    }

    scaling {
      min_instance_count = 0
      max_instance_count = 5
    }
  }

  depends_on = [google_cloud_run_v2_service.embedder]
}

# ── CLOUD RUN: AGENT ──────────────────────────────────────────
resource "google_cloud_run_v2_service" "agent" {
  name     = "agent"
  location = var.region

  template {
    containers {
      image = "${local.image_base}/agent:latest"

      resources {
        limits = {
          cpu    = "1"
          memory = "512Mi"
        }
      }

      env {
        name  = "RETRIEVER_URL"
        value = google_cloud_run_v2_service.retriever.uri
      }
      env {
        name  = "GEMINI_API_KEY"
        value = var.gemini_key
      }
    }

    timeout = "120s"   # agent có thể chạy lâu

    scaling {
      min_instance_count = 0
      max_instance_count = 3
    }
  }

  depends_on = [google_cloud_run_v2_service.retriever]
}

# ── REDIS MEMORYSTORE ─────────────────────────────────────────
resource "google_redis_instance" "cache" {
  name           = "traffic-law-cache"
  tier           = "BASIC"
  memory_size_gb = 1
  region         = var.region
}

# ── CLOUD RUN: GATEWAY ────────────────────────────────────────
resource "google_cloud_run_v2_service" "gateway" {
  name     = "gateway"
  location = var.region

  template {
    containers {
      image = "${local.image_base}/gateway:latest"

      resources {
        limits = {
          cpu    = "1"
          memory = "512Mi"
        }
      }

      env {
        name  = "EMBEDDER_URL"
        value = google_cloud_run_v2_service.embedder.uri
      }
      env {
        name  = "RETRIEVER_URL"
        value = google_cloud_run_v2_service.retriever.uri
      }
      env {
        name  = "AGENT_URL"
        value = google_cloud_run_v2_service.agent.uri
      }
      env {
        name  = "REDIS_URL"
        value = "redis://${google_redis_instance.cache.host}:6379"
      }
    }

    scaling {
      min_instance_count = 0
      max_instance_count = 10
    }
  }

  depends_on = [
    google_cloud_run_v2_service.embedder,
    google_cloud_run_v2_service.retriever,
    google_cloud_run_v2_service.agent,
    google_redis_instance.cache,
  ]
}

# ── ALLOW PUBLIC ACCESS GATEWAY ───────────────────────────────
resource "google_cloud_run_v2_service_iam_member" "gateway_public" {
  project  = var.project_id
  location = var.region
  name     = google_cloud_run_v2_service.gateway.name
  role     = "roles/run.invoker"
  member   = "allUsers"
}

# ── OUTPUTS ───────────────────────────────────────────────────
output "gateway_url" {
  value = google_cloud_run_v2_service.gateway.uri
}
output "embedder_url" {
  value = google_cloud_run_v2_service.embedder.uri
}