# Personal Netflix

A movie recommender built end to end: from simple baselines to deep learning, served in a web app.

## Setup

Needs [uv](https://docs.astral.sh/uv/) and [Node.js](https://nodejs.org/).

```
uv sync
uv run python -m personal_netflix.data.download
uv run pytest
uv run python -m personal_netflix.evaluation.evaluate
```

## Run the app

```
npm --prefix frontend install
npm --prefix frontend run build
uv run python -m personal_netflix.api
```

Open http://127.0.0.1:8000 and rate a movie you love with 4 or 5 stars. The recommendations come from
the item kNN model, and each one says which of your movies it is based on. Your ratings stay in your
browser.

Movies have designed covers by default. For real posters and plot summaries, copy `.env.example` to
`.env`, add a free TMDB token and look up every movie once:

```
uv run python -m personal_netflix.api.fetch_posters
```

You can stop this at any time and run it again to continue.

To work on the frontend with live reload, keep the server running, start
`npm --prefix frontend run dev` and open the address it prints.

## How it works

[How we recommend movies, and why](docs/approach.md) explains each model and the reasons for our choices.

## Evaluation

Each model recommends 10 movies per user, and we check them against movies the user liked later.

- **Recall@10:** how many of the liked movies did we find?
- **NDCG@10** (Normalized Discounted Cumulative Gain): did we also put them near the top?

| Model | Recall@10 | NDCG@10 |
|---|---|---|
| Popularity baseline | 0.0733 | 0.0642 |
| Item kNN | 0.1144 | 0.0993 |

*Validation set of `ml-latest-small`, 561 users.*

[How we evaluate, and why](docs/evaluation.md) explains the metrics, the data split and the known
limitations.

## Roadmap

- [x] 1. Data, evaluation and popularity baseline
- [ ] 2. Item kNN and matrix factorisation from scratch
- [ ] 3. Two-tower network and a model of watch order in PyTorch
- [x] 4. FastAPI backend with recommendations for new users
- [ ] 5. React interface with a model comparison page
- [ ] 6. Docker, automated checks, experiment tracking and a live demo

## Data

[MovieLens](https://grouplens.org/datasets/movielens/latest/) `ml-latest-small`, for non-commercial use.
F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context.
ACM Transactions on Interactive Intelligent Systems 5, 4, Article 19. https://doi.org/10.1145/2827872
