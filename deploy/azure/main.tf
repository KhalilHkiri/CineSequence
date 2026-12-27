# The app and the trainer on Azure Container Apps. Both only run when needed. See docs/deployment.md.

terraform {
  required_version = ">= 1.9"
  required_providers {
    azurerm = {
      source  = "hashicorp/azurerm"
      version = "~> 5.0"
    }
  }

  # Where Terraform remembers what it created. GitHub Actions passes the name of the storage account.
  backend "azurerm" {
    container_name = "tfstate"
    key            = "cinesequence.tfstate"
  }
}

provider "azurerm" {
  features {}
  resource_provider_registrations = "none" # The pipeline may only change our resource group.
}

locals {
  name  = "cinesequence"
  image = "ghcr.io/khalilhkiri/cinesequence:${var.image_tag}"
}

# Created by hand, together with the rights of the pipeline. Everything in it uses the same region.
data "azurerm_resource_group" "main" {
  name = local.name
}

resource "azurerm_log_analytics_workspace" "main" {
  name                = local.name
  resource_group_name = data.azurerm_resource_group.main.name
  location            = data.azurerm_resource_group.main.location
  sku                 = "PerGB2018"
  retention_in_days   = 30
  daily_quota_gb      = 0.1 # At most 3 GB per month. The first 5 GB are free.
}

resource "azurerm_container_app_environment" "main" {
  name                       = local.name
  resource_group_name        = data.azurerm_resource_group.main.name
  location                   = data.azurerm_resource_group.main.location
  logs_destination           = "log-analytics"
  log_analytics_workspace_id = azurerm_log_analytics_workspace.main.id

  # Without a profile, Azure creates an "express" environment, which cannot run the trainer.
  # Consumption means that we only pay while something runs.
  workload_profile {
    name                  = "Consumption"
    workload_profile_type = "Consumption"
  }
}

resource "azurerm_container_app" "main" {
  name                         = local.name
  resource_group_name          = data.azurerm_resource_group.main.name
  container_app_environment_id = azurerm_container_app_environment.main.id
  revision_mode                = "Single"

  secret {
    name  = "database-url"
    value = var.database_url
  }
  secret {
    name  = "tmdb-token"
    value = var.tmdb_token
  }

  ingress {
    external_enabled = true # Azure provides HTTPS and the certificate.
    target_port      = 8000
    traffic_weight {
      latest_revision = true
      percentage      = 100
    }
  }

  template {
    min_replicas = 0 # Without visitors, nothing runs and nothing costs.
    max_replicas = 1 # Limits the costs if the app gets flooded with requests.

    container {
      name   = "app"
      image  = local.image
      cpu    = 0.5
      memory = "1Gi"

      env {
        name        = "DATABASE_URL"
        secret_name = "database-url"
      }
      env {
        name        = "TMDB_READ_ACCESS_TOKEN"
        secret_name = "tmdb-token"
      }
    }
  }
}

resource "azurerm_container_app_job" "trainer" {
  name                         = "${local.name}-trainer"
  resource_group_name          = data.azurerm_resource_group.main.name
  location                     = data.azurerm_resource_group.main.location
  container_app_environment_id = azurerm_container_app_environment.main.id
  replica_timeout_in_seconds   = 900
  replica_retry_limit          = 1

  schedule_trigger_config {
    cron_expression = "0 3 * * *" # Every night at 3:00 UTC
  }

  secret {
    name  = "database-url"
    value = var.database_url
  }

  template {
    container {
      name    = "trainer"
      image   = local.image
      command = ["python", "-m", "cinesequence.training"]
      cpu     = 0.5
      memory  = "1Gi"

      env {
        name        = "DATABASE_URL"
        secret_name = "database-url"
      }
    }
  }
}
