# How we evaluate recommendations, and why

The app shows each user a short list of movies. A good model fills that list with movies the user
will like and puts the best ones first. We measure this with two metrics:

| Metric | Question it answers |
|---|---|
| Recall@10 | How many of the movies the user liked did we find? |
| NDCG@10 | Did we also put them near the top? |

The code is in [`metrics.py`](../src/personal_netflix/evaluation/metrics.py) and
[`evaluate.py`](../src/personal_netflix/evaluation/evaluate.py).

## The setup

1. Split each user's ratings by time: the oldest 70% for training, the next 10% for validation and
   the newest 20% for testing.
2. Train the model on the training ratings only.
3. Ask it for 10 movies per user, leaving out those the user rated in training.
4. Compare that list with the held-out movies the user rated 4 or higher. We call these *relevant*.
5. Average the scores over all users with at least one relevant movie.

We compare models and choose settings on validation. The test set is used once, for the final
comparison. Choosing on test would make the results look better than they are.

**K** is the number of recommendations that count. We use 10, roughly what fits on one screen.

## Recall@K

```
Recall@K = relevant movies in the first K recommendations / all relevant movies
```

Recall ignores order: a hit at rank 1 counts the same as a hit at rank 10.

## NDCG@K

NDCG stands for **Normalized Discounted Cumulative Gain**. Read it from right to left:

- **Gain:** each relevant movie in the list earns points. Ours earn 1, all others 0.
- **Cumulative:** add up the points over the first K recommendations.
- **Discounted:** divide each point by `log2(rank + 1)`, so later hits are worth less. Rank 1 is
  worth 1, rank 3 is worth 0.5 and rank 10 is worth 0.29.
- **Normalized:** divide by the score of a perfect list, so that 1 is the best possible score for
  every user, however many movies they liked.

```
DCG@K  = sum of 1 / log2(rank + 1) over the hits in the first K
NDCG@K = DCG@K / DCG@K of a perfect list
```

## Why we use both

Suppose a user liked movies 10, 30 and 99, and three models each recommend five movies:

| Recommendations | Ranks of the hits | Recall@5 | NDCG@5 |
|---|---|---|---|
| 10, 30, 20, 40, 50 | 1 and 2 | 0.67 | 0.77 |
| 10, 20, 30, 40, 50 | 1 and 3 | 0.67 | 0.70 |
| 20, 40, 50, 10, 30 | 4 and 5 | 0.67 | 0.38 |

Recall sees no difference, but users look at the top of a list first, so the first model is the best.
NDCG shows that. Recall is still useful because it is easy to interpret: "we found two thirds of the
movies this user liked".

## Why not something else?

- **RMSE** measures how closely a model predicts star ratings. Users never see those predictions,
  only the list. A model can predict ratings well on average and still order the top 10 badly.
- **Accuracy** rewards doing nothing. Almost every movie is not relevant to a given user, so a model
  that recommends nothing would be right nearly all the time.
- **Precision@K** is the share of the K recommendations that are relevant. It is reasonable, but
  half of our scored users have at most 4 relevant movies in validation, so even a perfect list of
  10 would give them a precision of 0.4 or less.

## We evaluate with these metrics, we do not train on them

Swapping two movies changes NDCG in a jump, and tiny changes to a model's scores usually change
nothing at all. The gradient is therefore zero almost everywhere, and gradient descent cannot use it.
Models that need training minimise a smooth loss instead. Recall and NDCG then tell us which model
and which settings give the best lists.

## How to read the scores

| Model | Recall@10 | NDCG@10 |
|---|---|---|
| Popularity baseline | 0.0733 | 0.0642 |
| Item kNN | 0.1144 | 0.0993 |

*Validation set of `ml-latest-small`, 561 users.*

The scores are low, but they are for comparing models under the same setup, not grades out of 1:

- **Unrated is not disliked.** Users have rated only 1.7% of all user-movie pairs. A recommendation
  the user would have loved still counts as a miss if they never rated it.
- **Recall@10 cannot reach 1 here.** About 24% of scored users liked more than 10 held-out movies,
  so a perfect model would average 0.90.

## Choosing the number of neighbours for item kNN

| Neighbours | Recall@10 | NDCG@10 |
|---|---|---|
| 1 | 0.0641 | 0.0722 |
| 2 | 0.0905 | 0.0883 |
| 5 | 0.1029 | 0.0977 |
| 10 | 0.1088 | 0.0980 |
| **20** | 0.1144 | 0.0993 |
| 50 | 0.1113 | 0.0981 |
| 100 | 0.1107 | 0.0979 |
| 500 | 0.1141 | 0.1024 |
| 2,000 | 0.1140 | 0.1034 |
| 7,534 (all) | 0.1139 | 0.1033 |

Very few neighbours clearly hurt. From 20 upwards, the averages barely change, so we compared 20 and
2,000 user by user:

| Metric | 2,000 better | 20 better | Tie | p-value |
|---|---|---|---|---|
| Recall@10 | 53 | 45 | 463 | 0.48 |
| NDCG@10 | 107 | 86 | 368 | 0.15 |

The p-value comes from a sign test: if both settings were equally good, a split at least this uneven
would happen by chance 48% and 15% of the time. That is too often to call 2,000 better. It does not
prove that they are equal, because 561 users are too few to detect a small difference.

We keep 20, the simpler model. To reproduce the tables, run
`uv run python -m personal_netflix.evaluation.tune_knn`.

## Known limitations

- **Time overlap between users.** One user's training ratings can be newer than another user's test
  ratings. A single cutoff date would prevent this but leaves only about 28 usable users in this
  small dataset. We plan to revisit it on a larger one.
- **All likes count equally.** A movie rated 5 is worth the same as one rated 4.
- **Quality is more than accuracy.** These metrics do not reward variety or new discoveries, and
  they favour popular movies because those are rated most often.
