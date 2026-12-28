# How we recommend movies, and why

This page explains the models, from the simplest to the most complex, and the reasons for our choices.
[How we evaluate recommendations](evaluation.md) explains how we compare them.

| Model | Idea | Status |
|---|---|---|
| Popularity | Recommend what most people have rated | Done |
| Item kNN | Recommend movies similar to the ones you liked | Done |
| Matrix factorisation | Learn a short vector for every user and movie | Done |
| Transformer | Read the movies in order and guess the next one | First version done |

## The data

All models learn from the same input: which user gave which movie which rating. We picture it as a
table with one row per user and one column per movie:

| | Mad Max | The Notebook | Mr. & Mrs. Smith |
|---|---|---|---|
| Lina | 5 | 1 | |
| Ben | | 4 | 2.5 |

The training part has 610 users, 7,535 movies and 70,580 ratings, so about 98% of the table is empty.
We do not use genres or any other details about the movies. The app only displays them.

**An empty cell does not mean "disliked".** The user may never have heard of the movie. It is not pure
chance either, because people choose what they watch. Every model has to deal with this somehow.

## Popularity

Rank the movies by their number of ratings and skip those the user has already rated. Everyone gets
nearly the same list. This is the baseline that every other model has to beat.

## Item kNN

*Code: [`item_knn.py`](../src/cinesequence/models/item_knn.py)*

Each movie is a point whose coordinates are the ratings of all users.

1. **Compare all pairs of movies** with the cosine similarity of their columns.
2. **Trust pairs with few shared users less.** We multiply each similarity by $`n / (n + 10)`$, where
   $`n`$ is the number of users who rated both movies. Of the pairs that share any user, 65% share
   only one, which says very little.
3. **Keep the 20 most similar movies** of each movie.
4. **Score the unseen movies.** A movie's score is the sum of its similarities to the movies the user
   rated 4 or higher. The 10 highest scores are recommended.

### Why these choices

- **Movies instead of users as points.** A new visitor gets recommendations from the first liked movie
  without new training, and we can explain them: "Because you liked Toy Story".
- **Empty cells count as 0.** As a rating, this is wrong: it lowers the similarity more than a 1-star
  rating would. As a weak hint that the user was not interested, it is useful for ranking. A user who
  rated neither of two movies has no effect on their similarity.
- **20 neighbours.** Only 1 or 2 neighbours do much worse, and 2,000 are not clearly better. See
  [the experiment](evaluation.md#choosing-the-number-of-neighbours-for-item-knn).

### Limits

- Ratings below 4 only hide a movie. They do not push similar movies down.
- Someone who has not liked any movie yet gets no recommendations.
- The simple version stores the similarities of all pairs of movies, which does not fit in memory for a
  large dataset. [`sparse_item_knn.py`](../src/cinesequence/models/sparse_item_knn.py) gives the same
  results and stores only the neighbours it keeps.

## Matrix factorisation

*Code: [`matrix_factorisation.py`](../src/cinesequence/models/matrix_factorisation.py), and
[`sparse_matrix_factorisation.py`](../src/cinesequence/models/sparse_matrix_factorisation.py) for
large data*

Item kNN describes a movie by 610 ratings, most of them missing. Matrix factorisation describes it by
a few learned numbers without gaps, called latent factors. With so few numbers, the model has to find
patterns that many users share, and can predict ratings for movies a user has not seen.

### The model

Every user $`u`$ gets a vector $`p_u`$ and every movie $`i`$ a vector $`q_i`$, both with $`k`$ numbers.
The predicted rating is their dot product:

```math
\hat r_{ui} = p_u^\top q_i
```

The user vectors are the rows of $`P`$ and the movie vectors are the rows of $`Q`$, so
$`P Q^\top`$ predicts the whole table. For example, with $`k = 2`$:

| | Factor 1 | Factor 2 |
|---|---|---|
| Lina | 5 | 1 |
| Mr. & Mrs. Smith | 0.5 | 0.5 |

The prediction is 5 × 0.5 + 1 × 0.5 = 3. The factors are learned and have no given meaning. One may end
up resembling "action", but nobody tells the model so.

### The loss

```math
L(P, Q) = \sum_{(u,i) \in \mathcal{K}} \left(r_{ui} - p_u^\top q_i\right)^2
+ \lambda_1 \sum_u \lVert p_u \rVert^2 + \lambda_2 \sum_i \lVert q_i \rVert^2
```

- $`\mathcal{K}`$ holds only the pairs with a rating. A classic SVD needs a complete table, and filling
  the gaps with 0 would pull all predictions towards 0.
- The penalties keep the vectors small. Without them, a movie with a single rating would fit that
  rating perfectly and learn nothing general.

### The training

We use alternating least squares (ALS):

1. Fill $`P`$ and $`Q`$ with small random numbers. Zeros would not work, because each step would
   return zeros again.
2. Keep $`Q`$ fixed and calculate the best $`P`$.
3. Keep $`P`$ fixed and calculate the best $`Q`$.
4. Repeat steps 2 and 3 until the loss barely improves.

Each step has an exact solution. With $`Q`$ fixed, users do not affect each other. For one user, let
$`X`$ hold the vectors of the movies they rated, one per row, and $`r`$ their ratings. The loss is then
ridge regression:

```math
L(p) = \lVert r - Xp \rVert^2 + \lambda_1 \lVert p \rVert^2
```

Setting the gradient $`-2X^\top(r - Xp) + 2\lambda_1 p`$ to zero gives

```math
\left(X^\top X + \lambda_1 I\right) p = X^\top r
```

The movie step works the same way, with the roles of users and movies swapped.

### What we have to choose

| Hyperparameter | Too low | Too high |
|---|---|---|
| Factors $`k`$ | Underfitting: with 1 factor, all users with a positive value get the same ranking | Overfitting: 600 factors mean 4.9 million parameters for 70,580 ratings |
| Penalties $`\lambda_1, \lambda_2`$ | Overfitting | Underfitting: all predictions shrink towards 0 |
| Training rounds | The loss is still falling | Wasted time, possibly overfitting |

The factors and the penalties affect each other, so we tune them together on the validation set.

### Learning from who watched what

Trained on the stars, the model answers "how would this user rate the movie *if* they watched it?" We need
the answer to another question: "will they watch it and like it?" Which movies people choose to watch is a
strong hint, and the loss above ignores it because it skips every empty cell.

The second version follows Hu, Koren and Volinsky (2008). Every cell of the table now has a target and a
weight:

| | Target $`t_{ui}`$ | Weight $`c_{ui}`$ |
|---|---|---|
| Rated | 1 | $`1 + \alpha r_{ui}`$ |
| Not rated | 0 | 1 |

```math
L(P, Q) = \sum_{u,i} c_{ui} \left(t_{ui} - p_u^\top q_i\right)^2
+ \lambda \sum_u \lVert p_u \rVert^2 + \lambda \sum_i \lVert q_i \rVert^2
```

- **A rated movie weighs more**, and more stars weigh more still. For an empty cell we do not know whether
  the user dislikes the movie or has never heard of it, so it counts less.
- **The weight of empty cells is not 0.** Otherwise all targets would be 1 and nothing would stop the model
  from predicting high values everywhere.
- **It stays fast.** The sum covers every pair, but the part with weight 1 is the same for all users. We
  calculate it once per step and add a correction for the movies each user rated.

We treat a rated movie as watched, because the data has no other sign of it. A 1-star rating therefore still counts
as a small vote for similar movies.

On MovieLens 32M, this version is [our best model so far](evaluation.md#results-on-movielens-32m).

## Transformer

*Code: [`transformer.py`](../src/cinesequence/models/transformer.py),
[`transformer_training.py`](../src/cinesequence/models/transformer_training.py) and
[`transformer_recommender.py`](../src/cinesequence/models/transformer_recommender.py)*

The models above see which movies a user rated, but not in which order. A transformer reads them in order
and guesses the next one, much like a language model guesses the next word. We follow SASRec (Kang and
McAuley, 2018, "Self-Attentive Sequential Recommendation").

### The training data

1. Group the ratings by user and sort them by time. Each user becomes one ordered list of movies.
2. The target is the same list, shifted by one: after each movie, the model has to guess the next.
3. Bring all lists to the same length. Short ones are padded, long ones are shortened or cut into pieces.

| Position | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Input | Toy Story | Shrek | Alien | The Matrix |
| Target | Shrek | Alien | The Matrix | Terminator |

### First version: ignore the stars

The first version only sees which movies were rated and in what order. A 1-star movie looks the same as a
5-star one. This is a known weakness, because we only count movies rated 4 or higher as relevant. We accept
it to get a simple baseline, and then test these changes one at a time, so that we know which one helps:

| Change | Idea | Result |
|---|---|---|
| Stars in the input | Add a learned vector for the rating, like the one for the position | [No clear difference](evaluation.md#does-the-transformer-need-the-stars) |
| Liked movies as targets | Only practise guessing movies rated 4 or higher | Written, but not trained yet |

### The training

| Setting | Value |
|---|---|
| Movies the model sees at once | 50 |
| Numbers per vector | 64 |
| Blocks | 2 |
| Pieces of history per step | 64 |
| Optimiser | Adam with learning rate 0.001 |
| Epochs | 5, about 15 minutes each on an RTX 2060 |

An epoch is one round through all 694,385 pieces of history. The loss is the cross-entropy over all 73,483
movies. We have not tuned any setting except the number of epochs.

### Results of the first version

It scores below matrix factorisation on average, but clearly above it for users with long histories. See
[the comparison](evaluation.md#the-transformer-against-matrix-factorisation).

### The order is not the order of watching

The timestamps say when a movie was rated. Half of the ratings in MovieLens 32M come 10 seconds or less
after the same user's previous one, and 17% have exactly the same time. Part of the order may therefore
reflect how the website listed the movies, not what people watched next. A service that records when a movie
is played would have a much better signal.

## Two-tower network (in progress)

*Code: [`two_tower.py`](../src/cinesequence/models/two_tower.py),
[`two_tower_training.py`](../src/cinesequence/models/two_tower_training.py),
[`two_tower_recommender.py`](../src/cinesequence/models/two_tower_recommender.py),
[`hidden_movies.py`](../src/cinesequence/data/hidden_movies.py) and
[`genres.py`](../src/cinesequence/data/genres.py)*

Because the order of the ratings says little about the order of watching, the next model ignores it. It
sees the liked movies of a user as an unordered collection. It also reads the genres, which none of the
models above use.

| Part | Input | Output |
|---|---|---|
| Movie tower | A learned vector for the movie, next to its genres (1 or 0 for each) | A vector for the movie |
| User tower | The average of the vectors of the movies the user liked | A vector for the user |
| Score | Both vectors | Their dot product |

- **Two towers, because there are many movies.** The movie tower never sees the user, so all movie vectors
  can be calculated in advance. For a visitor, only the small user tower has to run.
- **An average and not a sum.** A sum would grow with the number of liked movies.
- **A small network in each tower** (linear, ReLU, linear), so that two genres together can mean something
  else than each one alone.

### The training: guess the hidden movie

For each user, we hide one random liked movie and build the user's vector from the others, at most 50.
The model must then recognise the hidden movie. The hidden movies of the other users in the batch are the
wrong answers (in-batch negatives). The loss is the cross-entropy over these 1,024 movies, which is much
cheaper than scoring all 73,483. In each epoch, every user gets one question with a newly chosen movie.

### Popular movies need a correction

A popular movie is hidden for many users, so it is also a wrong answer for almost everybody else. Training
pushes its score down again and again, while an unknown film is almost never in a batch. We therefore
subtract $`\log Q`$ from each score during training, where $`Q`$ is the chance that the movie is the
hidden one (Yi et al., 2019, "Sampling-Bias-Corrected Neural Modeling for Large Corpus Item
Recommendations"). When recommending, we use the scores without it.

It decides whether the model works at all. We trained on half of the users for 20 epochs and checked 600
validation users:

| | Recall@10 | NDCG@10 | Likes of the median recommended movie |
|---|---|---|---|
| Without the correction | 0.0003 | 0.0002 | 1 |
| With the correction | 0.0374 | 0.0739 | 16,872 |

The first results on all users are in
[the evaluation](evaluation.md#first-results-of-the-two-tower-network).
