# Personal Netflix

A movie recommender built end to end: from simple baselines to deep learning, served in a web app.

## Setup

Needs [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run python -m personal_netflix.data.download
uv run pytest
uv run python -m personal_netflix.evaluation.evaluate
```

## Evaluation

- Each user's latest 20% of ratings are the test set, and the 10% before those are validation.
- A held-out movie counts as relevant if the user rated it 4 or higher.
- Models are compared on validation with Recall@10 and NDCG@10. Test is for the final comparison only.
- Known limitation: training data from one user can be later than test data from another. See
  `src/personal_netflix/data/split.py` for the reason.

## Roadmap

- [x] 1. Data, evaluation and popularity baseline
- [ ] 2. Item kNN and matrix factorisation from scratch
- [ ] 3. Two-tower network and a model of watch order in PyTorch
- [ ] 4. FastAPI backend with recommendations for new users
- [ ] 5. React interface with a model comparison page
- [ ] 6. Docker, automated checks, experiment tracking and a live demo

## Data

[MovieLens](https://grouplens.org/datasets/movielens/latest/) `ml-latest-small`, for non-commercial use.
F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context.
ACM Transactions on Interactive Intelligent Systems 5, 4, Article 19. https://doi.org/10.1145/2827872
