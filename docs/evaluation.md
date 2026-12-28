# How we evaluate recommendations, and why

The app shows each user a short list of movies. A good model fills that list with movies the user
will like and puts the best ones first. We measure this with two metrics:

| Metric | Question it answers |
|---|---|
| Recall@10 | How many of the movies the user liked did we find? |
| NDCG@10 | Did we also put them near the top? |

The code is in [`metrics.py`](../src/cinesequence/evaluation/metrics.py) and
[`evaluate.py`](../src/cinesequence/evaluation/evaluate.py).

## The setup

1. Split the ratings by time, so that models learn from the past and are tested on what came later:
   - **MovieLens 32M:** train on everything before 2022, validate on 2022 and test on 2023. This is how
     a live system works. We score users with at least 5 earlier ratings.
   - **`ml-latest-small`:** too few users are active on both sides of a date. Each user gets their own
     cutoff instead: the oldest 70% for training, the next 10% for validation, the newest 20% for test.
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

## Results on MovieLens 32M

| Model | Recall@10 | NDCG@10 |
|---|---|---|
| Popularity baseline | 0.0250 | 0.0529 |
| Item kNN | 0.0465 | 0.0894 |
| Matrix factorisation on star ratings | 0.0489 | 0.0833 |
| **Matrix factorisation on who watched what** | **0.0515** | **0.0973** |
| Transformer | 0.0488 | 0.0792 |

*5,665 validation users, 30.3 million training ratings.*

We compared the models user by user with a sign test:

| Comparison | Metric | Better | Worse | Tie | p-value |
|---|---|---|---|---|---|
| Watched against kNN | Recall@10 | 1,117 | 859 | 3,689 | < 0.001 |
| Watched against kNN | NDCG@10 | 1,419 | 1,152 | 3,094 | < 0.001 |
| Stars against kNN | Recall@10 | 1,029 | 1,128 | 3,508 | 0.03 |
| Stars against kNN | NDCG@10 | 1,246 | 1,392 | 3,027 | 0.005 |

Training on who watched what clearly beats kNN. Training on the stars does not: its average recall is
higher, but it does worse for more users than it helps.

The settings were chosen on the same validation data, from only a few options per model: 20, 50 and 200
neighbours for kNN (20 was best), two penalties for each matrix factorisation, picked after a search on
about 25,000 users, and 5 epochs for the transformer (the fourth was best). The scores are therefore
slightly optimistic. The test set will settle it.

## The transformer against matrix factorisation

We saved the transformer after every epoch:

| Epoch | Training loss | Validation loss | Recall@10 | NDCG@10 |
|---|---|---|---|---|
| 1 | 6.68 | 8.22 | 0.0453 | 0.0743 |
| 2 | 6.40 | 8.15 | 0.0477 | 0.0781 |
| 3 | 6.35 | 8.13 | 0.0475 | 0.0796 |
| **4** | 6.33 | 8.12 | **0.0488** | 0.0792 |
| 5 | 6.31 | 8.12 | 0.0480 | 0.0770 |

The validation loss has levelled off, so more epochs alone are unlikely to help much. The two losses come
from different users and years, so the gap between them does not by itself show overfitting.

The rest of this section uses epoch 4 and compares it with matrix factorisation on who watched what:

| Metric | Transformer better | Worse | Tie | p-value |
|---|---|---|---|---|
| Recall@10 | 1,146 | 1,459 | 3,060 | < 0.001 |
| NDCG@10 | 1,321 | 1,697 | 2,647 | < 0.001 |

The average hides a large difference between users:

| Ratings before 2022 | Users | Recall@10, matrix factorisation | Recall@10, transformer | Transformer better / worse |
|---|---|---|---|---|
| 5 to 50 | 429 | **0.0962** | 0.0629 | 72 / 141 |
| 51 to 200 | 1,546 | **0.0657** | 0.0461 | 210 / 466 |
| 201 to 1,000 | 2,772 | 0.0460 | 0.0479 | 571 / 685 |
| More than 1,000 | 918 | 0.0235 | **0.0487** | 293 / 167 |

- **Long histories favour the transformer.** Between 201 and 1,000 ratings, the result is mixed: its
  average is slightly higher, but it does worse for more users.
- **It is better at what it was trained for.** The first movie a user rated in 2022, whatever the stars, is in
  its top 10 for 8.5% of users, against 4.7% for matrix factorisation. Our metrics ask a different
  question: which movies did the user like during the whole year?
- **It recommends a wider range of movies:** 3,966 different ones across all users, against 2,180. They are
  also less well known. Half of its recommendations rank below about 1,700th in popularity, against
  about 250th.

We chose these groups after seeing the average, on validation data, so the test set has to confirm them. If
they hold, the two models complement each other, and a ranking model could combine their candidates.

## Does the transformer need the stars?

In the first version, a movie with 1 star looks the same as one with 5. The second version also sees the
stars. Everything else stayed the same, and both versions trained for 4 epochs:

| Epoch | Recall@10 without stars | Recall@10 with stars | With stars better | Worse | p-value |
|---|---|---|---|---|---|
| 1 | 0.0453 | 0.0450 | 757 | 754 | 0.96 |
| 2 | 0.0477 | 0.0437 | 693 | 836 | < 0.001 |
| 3 | 0.0475 | 0.0454 | 727 | 861 | < 0.001 |
| 4 | 0.0488 | 0.0491 | 768 | 776 | 0.86 |

After epoch 4, the best one for both versions, there is no clear difference. NDCG@10 agrees: 0.0792 without
stars and 0.0793 with them. Epochs 2 and 3 were worse with stars, so the scores depend on when we stop. We
trained each version only once, and the sign test does not cover how much the results change from one
training run to the next.

One possible reason is that the model still practises guessing every movie the user rated next, including
those they disliked. We keep the version without stars, because it is simpler.

## First results of the two-tower network

We trained it for 60 epochs with three learning rates and changed nothing else. One run takes about 15
minutes on an RTX 2060. Single epochs jump up and down, so we compare the average of the last 10:

| Learning rate | Recall@10 | NDCG@10 | Best single epoch (Recall@10) |
|---|---|---|---|
| 0.001 | 0.0472 | 0.0880 | 0.0488 (epoch 58) |
| **0.003** | **0.0501** | **0.0921** | 0.0520 (epoch 60) |
| 0.01 | 0.0404 | 0.0728 | 0.0475 (epoch 43) |

For each user, we averaged the recall over these 10 epochs and compared with 0.003:

| Comparison | 0.003 better | 0.003 worse | p-value |
|---|---|---|---|
| Against 0.001 | 1,498 | 1,096 | < 0.001 |
| Against 0.01 | 1,842 | 1,014 | < 0.001 |

- **0.001 is too small.** After 60 epochs it is still behind.
- **0.01 is too big.** Its scores get worse after epoch 30, and even the training loss goes up for a while.
- **It comes close to matrix factorisation (0.0515), but does not beat it.** The best single epoch is higher,
  but picking the best of 60 favours lucky ones.

With 0.003, the scores barely change after epoch 30, so training longer is unlikely to help much. Next, we
give the model more information about the movies: the tags. To reproduce the best run, use
`uv run python -m cinesequence.evaluation.train_two_tower`.

## How to read the scores

| Model | Recall@10 | NDCG@10 |
|---|---|---|
| Popularity baseline | 0.0733 | 0.0642 |
| Item kNN | 0.1144 | 0.0993 |
| Matrix factorisation on star ratings | 0.0788 | 0.0677 |

*Validation set of `ml-latest-small`, 561 users.*

Compare scores only within one table. These are higher than the ones on MovieLens 32M because the task is
easier: there are ten times fewer movies to choose from.

The scores are low, but they are for comparing models under the same setup, not grades out of 1:

- **Unrated is not disliked.** Here, users have rated only 1.7% of all user-movie pairs. A recommendation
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
`uv run python -m cinesequence.evaluation.tune_knn`.

## Known limitations

- **Time overlap between users.** One user's training ratings can be newer than another user's test
  ratings. This affects only `ml-latest-small`, where a single cutoff date leaves about 28 usable users.
- **Rated is not watched.** More than half of the users of MovieLens 32M entered all their ratings within
  a day, so the dates often say when a movie was rated, not when it was watched.
- **All likes count equally.** A movie rated 5 is worth the same as one rated 4.
- **Quality is more than accuracy.** These metrics do not reward variety or new discoveries, and
  they favour popular movies because those are rated most often.
