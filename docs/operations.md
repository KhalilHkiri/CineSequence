# How we run the app, and how the model keeps learning

```mermaid
flowchart LR
    visitor([Visitor]) --> app[App]
    app -- "shared ratings" --> db[(PostgreSQL)]
    db -- "enough new ratings?" --> trainer[Trainer]
    trainer -- "new model" --> db
    db -- "live model" --> app
    app -- "numbers" --> prometheus[Prometheus]
    prometheus --> grafana[Grafana]
```

Everything is described in [`compose.yaml`](../compose.yaml). The app and the trainer use the same image,
which contains no ratings: MovieLens is downloaded on the first start.

## Continuous training

The app serves item kNN, trained on `ml-latest-small`. Every hour ([every
night](deployment.md) on Azure), the trainer looks for new shared ratings:

1. **Are there enough?** It needs at least 200 new or changed ratings from at least 10 visitors. Otherwise a
   single visitor could change the model.
2. **Compare two models** on the same held-out ratings: one knows only the ratings of the live model, the
   other also the new ones. Both recommend based on a user's full history, as in the app.
3. **Decide.** The new model is rejected if its Recall@10 or NDCG@10 drops by more than 5%, or if it is
   worse for clearly more users (sign test, p < 0.05).
4. **Go live.** The accepted model trains once more on all ratings, including the held-out ones. The app
   loads it within 30 seconds, without a restart.

**Why not demand a better score?** With only a few hundred test users, small differences are chance. New ratings also
bring movies and tastes that the held-out ratings hardly contain. So we only stop clear losses.

**What this cannot show:** whether visitors like the recommendations more. That needs an experiment in which
two groups of visitors get different models.

### Versions

The last 5 models stay in the database, and any of them can go live again:

```
docker compose exec trainer python -m cinesequence.training --list
docker compose exec trainer python -m cinesequence.training --rollback 3
```

### Privacy and misuse

- **Sharing is off until a visitor turns it on.** We store the movie, the rating, the time and a random
  number. Turning it off deletes the ratings. Trained models keep what they learned until the next training.
- **Movie data from TMDB is never used for training.** Its terms do not allow that.
- **Fake ratings are still possible.** Someone could pretend to be 10 visitors. The comparison stops a model
  that got clearly worse, but not a small push for a single movie.

## Monitoring

The app publishes its numbers on port 9000, which only the other containers can reach. Prometheus collects
them every 15 seconds, and Grafana shows them.

![The dashboard shows traffic, answer times, errors, the live model and the ratings waiting for training](images/dashboard.png)

*Simulated visitors.*

| Alert | When |
|---|---|
| AppDown | The app has not answered for 2 minutes |
| ManyErrors | More than 5% of the requests fail |
| SlowRecommendations | 5% of the recommendations take longer than half a second |
| TrainingOverdue | Enough new ratings for 3 hours, but no training |
| ModelsRejected | 3 rejected models within a week |

Alerts appear at http://localhost:9090/alerts. Nobody gets a message yet: that needs Alertmanager and a
mail or chat account.
