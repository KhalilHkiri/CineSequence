"""Check for new ratings and train again. Run: uv run python -m cinesequence.training"""

import argparse
import logging
import os
import time

from cinesequence.data.download import download
from cinesequence.data.ratings import load_ratings
from cinesequence.store import Store
from cinesequence.training.retrain import Rules, ratings_to_learn, retrain

logger = logging.getLogger("cinesequence.training")


def rules_from_environment() -> Rules:
    return Rules(
        int(os.getenv("RETRAIN_MIN_RATINGS", Rules().min_ratings)),
        int(os.getenv("RETRAIN_MIN_VISITORS", Rules().min_visitors)),
    )


def check(store: Store, rules: Rules) -> None:
    new = ratings_to_learn(store, rules)
    if new is None:
        logger.info("Not enough new ratings yet")
        return
    logger.info("Training with %d new ratings from %d visitors", *new)
    retrain(store, load_ratings(download()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--every", type=float, metavar="MINUTES", help="keep checking")
    parser.add_argument("--list", action="store_true", help="show all versions of the model")
    parser.add_argument("--rollback", type=int, metavar="VERSION", help="make a version live again")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    store = Store(os.environ["DATABASE_URL"])

    if arguments.rollback is not None:
        store.make_live(arguments.rollback)
    if arguments.list or arguments.rollback is not None:
        for model in store.models():
            print(model)
        return
    while True:
        try:
            check(store, rules_from_environment())
        except Exception:
            if arguments.every is None:
                raise
            logger.exception("Training failed. The live model stays as it is")
        if arguments.every is None:
            return
        time.sleep(arguments.every * 60)


if __name__ == "__main__":
    main()
