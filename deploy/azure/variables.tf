variable "image_tag" {
  description = "The commit to run. GitHub Actions builds one image for each commit on main."
  type        = string
}

variable "database_url" {
  description = "Connection string of the PostgreSQL database"
  type        = string
  sensitive   = true
}

variable "tmdb_token" {
  description = "TMDB API Read Access Token, for the posters"
  type        = string
  sensitive   = true
}
