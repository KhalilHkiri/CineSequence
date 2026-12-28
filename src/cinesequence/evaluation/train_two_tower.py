"""Train the two-tower model on MovieLens 32M and validate it after every epoch.

Run: uv run python -m cinesequence.evaluation.train_two_tower
Watch: uv run tensorboard --logdir data/logs
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch

from cinesequence.data.download import LARGE, download
from cinesequence.data.ratings import load_ratings
from cinesequence.data.split import split_by_date
from cinesequence.evaluation.evaluate import evaluate
from cinesequence.models.two_tower_recommender import TwoTowerRecommender


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument(
        "--no-correction", action="store_true", help="let popular movies be pushed down"
    )
    arguments = parser.parse_args()

    data = download(LARGE)
    train, validation, _ = split_by_date(load_ratings(data), "2022-01-01", "2023-01-01")
    movies = pd.read_csv(data / "movies.csv")
    name = "two-tower-uncorrected" if arguments.no_correction else "two-tower"
    if arguments.learning_rate != parser.get_default("learning_rate"):
        name += f"-lr{arguments.learning_rate}"
    run = f"{name}-{datetime.now():%Y-%m-%d-%H%M}"
    folder = Path("data/models") / run
    folder.mkdir(parents=True)
    model = TwoTowerRecommender(
        n_epochs=arguments.epochs,
        learning_rate=arguments.learning_rate,
        correct_popularity=not arguments.no_correction,
    )
    start = time.perf_counter()

    def after_epoch(number: int) -> dict[str, float]:
        torch.save(model.model.state_dict(), folder / f"epoch{number}.pt")
        scores = evaluate(model, validation)
        scores.to_csv(folder / f"epoch{number}-validation.csv")
        means = scores.mean()
        minutes = (time.perf_counter() - start) / 60
        print(f"Epoch {number} after {minutes:.1f} min: {means.round(4).to_dict()}", flush=True)
        # TensorBoard does not allow @ in names.
        return {f"validation/{name.replace('@', '_at_')}": mean for name, mean in means.items()}

    model.fit(train, movies, log_dir=Path("data/logs") / run, after_epoch=after_epoch)


if __name__ == "__main__":
    main()
