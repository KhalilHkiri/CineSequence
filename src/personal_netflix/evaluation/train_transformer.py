"""Train the transformer on MovieLens 32M and validate it after every epoch.

Run: uv run python -m personal_netflix.evaluation.train_transformer
Watch: uv run tensorboard --logdir data/logs
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

import torch

from personal_netflix.data.download import LARGE, download
from personal_netflix.data.ratings import load_ratings
from personal_netflix.data.split import split_by_date
from personal_netflix.evaluation.evaluate import evaluate
from personal_netflix.models.transformer_recommender import TransformerRecommender


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    n_epochs = parser.parse_args().epochs

    train, validation, _ = split_by_date(load_ratings(download(LARGE)), "2022-01-01", "2023-01-01")
    train = train[["userId", "movieId", "timestamp"]].copy()  # The model ignores the stars.
    run = f"transformer-{datetime.now():%Y-%m-%d-%H%M}"
    folder = Path("data/models") / run
    folder.mkdir(parents=True)
    model = TransformerRecommender(n_epochs=n_epochs)
    start = time.perf_counter()

    def after_epoch(number: int) -> dict[str, float]:
        torch.save(model.model.state_dict(), folder / f"epoch{number}.pt")
        scores = evaluate(model, validation)
        scores.to_csv(folder / f"epoch{number}-validation.csv")
        means = scores.mean()
        minutes = (time.perf_counter() - start) / 60
        print(f"Epoch {number} after {minutes:.0f} min: {means.round(4).to_dict()}", flush=True)
        # TensorBoard does not allow @ in names.
        return {f"validation/{name.replace('@', '_at_')}": mean for name, mean in means.items()}

    model.fit(train, log_dir=Path("data/logs") / run, after_epoch=after_epoch)


if __name__ == "__main__":
    main()
