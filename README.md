# Personal Netflix

A movie recommender built end to end: from simple baselines to a transformer, trained on 30 million
ratings, and compared on what users liked later. A web app serves the item kNN model and explains each
recommendation.

![The app recommends Fight Club because the user liked The Matrix and Inception](docs/images/app.png)

- **Models without recommender libraries:** item kNN, matrix factorisation and a transformer that reads
  a user's movies in order.
- **A fair comparison:** trained on the past, scored on what users liked later, and compared user by user
  with significance tests.
- **Explained decisions:** [how each model works, and why](docs/approach.md), and
  [how we evaluate, and why](docs/evaluation.md).

Built with Python, PyTorch, NumPy, SciPy, FastAPI, React and TypeScript.

## Results

Each model recommends 10 movies per user, and we check them against movies the user liked later.

- **Recall@10:** how many of the liked movies did we find?
- **NDCG@10** (Normalized Discounted Cumulative Gain): did we also put them near the top?

| Model | Recall@10 | NDCG@10 |
|---|---|---|
| Popularity baseline | 0.0250 | 0.0529 |
| Item kNN | 0.0465 | 0.0894 |
| Matrix factorisation on star ratings | 0.0489 | 0.0833 |
| **Matrix factorisation on who watched what** | **0.0515** | **0.0973** |
| Transformer | 0.0488 | 0.0792 |

*MovieLens 32M: trained on 30 million ratings from before 2022, scored on what 5,665 users liked in
2022. The ratings from 2023 are kept for the final comparison.*

Matrix factorisation lost to item kNN on a small dataset. With more users, and trained on who watched
what instead of on the stars, it became our best model.

The first version of the transformer does not beat it on average. But it finds about twice as many liked
movies for users with more than 1,000 ratings, and guesses the very next movie more often. See
[the comparison](docs/evaluation.md#the-transformer-against-matrix-factorisation).

## Setup

Needs [uv](https://docs.astral.sh/uv/) and [Node.js](https://nodejs.org/).

```
uv sync
uv run python -m personal_netflix.data.download
uv run pytest
uv run python -m personal_netflix.evaluation.evaluate
```

This uses the small dataset. For the results above, add `ml-32m` to the last command. That downloads
MovieLens 32M (about 1 GB unpacked) and takes roughly 15 minutes and 4 GB of free memory.

The transformer has its own command. It takes about 80 minutes on an RTX 2060 graphics card. The second
command shows the progress at http://localhost:6006:

```
uv run python -m personal_netflix.evaluation.train_transformer
uv run tensorboard --logdir data/logs
```

## Run the app

```
npm --prefix frontend install
npm --prefix frontend run build
uv run python -m personal_netflix.api
```

Open http://127.0.0.1:8000 and rate a movie you love with 4 or 5 stars. The recommendations come from
the item kNN model, trained on the small dataset, and each one says which of your movies it is based on.
Your ratings stay in your browser.

Movies have designed covers by default. For real posters and plot summaries, copy `.env.example` to
`.env`, add a free TMDB token and look up every movie once:

```
uv run python -m personal_netflix.api.fetch_posters
```

You can stop this at any time and run it again to continue.

To work on the frontend with live reload, keep the server running, start
`npm --prefix frontend run dev` and open the address it prints.

## Roadmap

- [x] 1. Data, evaluation and popularity baseline
- [x] 2. Item kNN and matrix factorisation from scratch
- [ ] 3. Two-tower network and a model of watch order in PyTorch
- [x] 4. FastAPI backend with recommendations for new users
- [ ] 5. React interface with a model comparison page
- [ ] 6. Docker, automated checks, experiment tracking and a live demo

## Data

[MovieLens](https://grouplens.org/datasets/movielens/) `ml-latest-small` for the app and `ml-32m` for
the model comparison, both for non-commercial use.
F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context.
ACM Transactions on Interactive Intelligent Systems 5, 4, Article 19. https://doi.org/10.1145/2827872

## Licence

The code is under the [MIT licence](LICENSE). It does not cover the MovieLens data, which has its own
terms of use. This is a personal learning project and has no connection to Netflix.
