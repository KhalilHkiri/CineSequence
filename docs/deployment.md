# How to put the app on Azure

The app only runs while someone uses it. After about 5 minutes without visitors, Azure stops it, and it
costs nothing until the next visitor arrives.

```mermaid
flowchart LR
    visitor([Visitor]) -- HTTPS --> app
    github[GitHub Actions] -- image --> app
    subgraph azure [Azure Container Apps]
        app["App (0 or 1 running)"]
        trainer["Trainer (once a night)"]
    end
    app --> db[(PostgreSQL at Neon)]
    trainer --> db
```

| Part | On your own computer | On Azure |
|---|---|---|
| App | Always runs | Starts with the first visitor |
| Trainer | Checks every hour | Checks every night, then stops |
| Database | PostgreSQL container | [Neon](https://neon.com), which also sleeps when unused |
| Monitoring | Prometheus and Grafana | Metrics and logs of Azure |

**Why no Prometheus on Azure?** It has to run all the time, and its regular checks could keep the app awake.

## What it costs

Azure gives every subscription [a free amount each month](https://learn.microsoft.com/azure/container-apps/billing).
With half a processor core and 1 GB of memory, that is about **100 hours in which the app is awake**.
Neon's free plan is enough for the database.

If the app never slept, for example because a bot calls it every few minutes, it would cost up to about $45
a month. There is never more than one copy, so it cannot cost much more. Set a budget alert in the Azure portal
under **Cost Management**, then **Budgets**. It sends an email, but does not stop anything.

## Once: prepare

1. **Database.** Create a free project at [Neon](https://neon.com) in Frankfurt. Copy the connection string
   with **connection pooling turned off**.
2. **Image.** Every push to `main` builds one, see
   [`checks.yml`](../.github/workflows/checks.yml). After the first one, open the package on GitHub and make it
   public under **Package settings**, so that Azure can download it. It contains the code, but no data
   or passwords.
3. **Tools.** Install the [Azure CLI](https://learn.microsoft.com/cli/azure/install-azure-cli) and
   [Terraform](https://developer.hashicorp.com/terraform/install), then run `az login`.
4. **Settings.** Create `deploy/azure/terraform.tfvars`, which Git ignores:

```hcl
subscription_id = "..."         # az account show --query id --output tsv
location        = "austriaeast" # Policy > Assignments in the Azure portal shows the allowed regions
database_url    = "postgresql://..."
tmdb_token      = "..."
```

Terraform also writes the passwords to `terraform.tfstate`. Git ignores that file too. Keep it: without it,
Terraform no longer knows what it created.

## Create or update it

Wait until GitHub has built the image of your latest commit, then run this in Git Bash:

```
terraform -chdir=deploy/azure init
terraform -chdir=deploy/azure apply -var "image_tag=$(git rev-parse origin/main)"
```

Terraform first shows what it would change, and only starts after you type `yes`. At the end, it prints the
address of the app. To go back to an older version, use the tag of an older commit.

## Look after it

| Task | Command |
|---|---|
| See what the app does | `az containerapp logs show --name cinesequence --resource-group cinesequence --follow` |
| Train now, if there are enough new ratings | `az containerapp job start --name cinesequence-trainer --resource-group cinesequence` |
| **Delete everything on Azure** | `terraform -chdir=deploy/azure destroy` |

The database stays at Neon until you delete it there.

## What to know

- **The first visitor waits** until the app has started and downloaded MovieLens. If the MovieLens
  server is down at that moment, the app cannot start.
- **Posters are looked up again after each start**, because the app has no permanent disk.
