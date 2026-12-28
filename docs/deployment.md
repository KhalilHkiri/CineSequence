# How to put the app on Azure

The app only runs while someone uses it. After about 5 minutes without visitors, Azure stops it, and it
costs nothing until the next visitor arrives.

```mermaid
flowchart LR
    visitor([Visitor]) -- HTTPS --> app
    github[GitHub Actions] -- image --> app
    subgraph azure [Azure Container Apps]
        app["App (0 or 1 running)"]
    end
    subgraph actions [GitHub Actions]
        trainer["Trainer (once a night)"]
    end
    app --> db[(PostgreSQL at Neon)]
    trainer --> db
```

| Part | On your own computer | On Azure |
|---|---|---|
| App | Always runs | Starts with the first visitor |
| Trainer | Checks every hour | GitHub checks every night, see [`training.yml`](../.github/workflows/training.yml) |
| Database | PostgreSQL container | [Neon](https://neon.com), which also sleeps when unused |
| Monitoring | Prometheus and Grafana | Metrics and logs of Azure |

**Why no Prometheus on Azure?** It has to run all the time, and its regular checks could keep the app awake.

## What it costs

Azure gives every subscription [a free amount each month](https://learn.microsoft.com/azure/container-apps/billing).
With half a processor core and 1 GB of memory, that is about **100 hours in which the app is awake**.
Neon's free plan is enough for the database. The storage account costs a few cents.

If the app never slept, for example because a bot calls it every few minutes, it would cost up to about $45
a month. There is never more than one copy, so it cannot cost much more. Set a budget alert in the Azure portal
under **Cost Management**, then **Budgets**. It sends an email, but does not stop anything.

## How a change gets online

```mermaid
flowchart LR
    merge[Merge to main] --> checks[Tests] --> image[Build the image] --> deploy[Update Azure]
    deploy --> test[Is the app healthy?] --> page[Update the permanent address]
```

[`pipeline.yml`](../.github/workflows/pipeline.yml) does all of this by itself. If a test fails, nothing
is deployed. Pull requests are only tested. To go back to an older version, revert the commit.

GitHub signs in to Azure **without a stored password**: Azure trusts short-lived tokens that GitHub issues
for this repository only. The pipeline may only change the resource group `cinesequence`.

### The permanent address

<https://khalilhkiri.github.io/CineSequence/> never changes. It is a [small page](../deploy/page/index.html) on
GitHub Pages that wakes the app up, shows that it is starting, and then forwards the visitor to Azure.

The address on Azure belongs to the environment, and stays the same as long as the environment exists.
Terraform refuses to replace it (`prevent_destroy`). If you want to replace it on purpose, remove that line
first. The page gets the new address with the same deployment.

## Once: prepare

**Database.** Create a free project at [Neon](https://neon.com) in Frankfurt.

**Azure.** In the [portal](https://portal.azure.com), with an allowed region (Policy > Assignments):

1. **Subscription > Resource providers:** register `Microsoft.App`, `Microsoft.OperationalInsights`,
   `Microsoft.ManagedIdentity` and `Microsoft.Storage`.
2. **Resource group:** create `cinesequence`. All other parts get its region.
3. **Storage account:** create one with any free name, locally redundant and without anonymous access. Add a
   private container `tfstate`. Terraform remembers there what it created, including the passwords.
4. **Managed identity:** create the user-assigned identity `cinesequence-github`.
5. **Its rights:** `Contributor` on the resource group and `Storage Blob Data Contributor` on the storage
   account.
6. **Whom it trusts:** under Federated credentials, add one for GitHub Actions with this repository and
   the branch `main`. The subject must be
   `repo:KhalilHkiri@89980203/CineSequence@1508625883:ref:refs/heads/main`.

**GitHub.** In the settings of the repository:

1. **Secrets and variables > Actions > Secrets:** `AZURE_CLIENT_ID` (of the managed identity),
   `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`, `DATABASE_URL` (Neon, with connection pooling turned off) and
   `TMDB_TOKEN`.
2. **Variables:** `STATE_ACCOUNT` (name of the storage account) and `DEPLOY` with the value `true`.
3. **Pages:** choose **GitHub Actions** as the source.
4. After the first build, make the package `cinesequence` public, so that Azure can download it. It contains the
   code, but no data or passwords.

## Look after it

The portal can do all of this too. The commands need the
[Azure CLI](https://learn.microsoft.com/cli/azure/install-azure-cli) and `az login`.

| Task | Command |
|---|---|
| See what the app does | `az containerapp logs show --name cinesequence --resource-group cinesequence --follow` |
| Train now, if there are enough new ratings | On GitHub: **Actions > training > Run workflow** |
| **Delete everything on Azure** | `az group delete --name cinesequence` |

The database stays at Neon until you delete it there.

## What to know

- **We use an express environment.** In a standard one, the first visitor waited 42 seconds. Express cannot
  run scheduled jobs, which is why GitHub runs the trainer.
- **GitHub switches off the nightly training** after 60 days without a commit. It can be switched on again
  under **Actions > training**.
- **The first visitor waits** until the app has started and downloaded MovieLens. If the MovieLens
  server is down at that moment, the app cannot start.
- **Posters are looked up again after each start**, because the app has no permanent disk.
