# How we recommend movies, and why

This page explains the models, from the simplest to the most complex, and the reasons for our choices.
[How we evaluate recommendations](evaluation.md) explains how we compare them.

| Model | Idea | Status |
|---|---|---|
| Popularity | Recommend what most people have rated | Done |
| Item kNN | Recommend movies similar to the ones you liked | Done |
| Matrix factorisation | Learn a short vector for every user and movie | In progress |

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

*Code: [`item_knn.py`](../src/personal_netflix/models/item_knn.py)*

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
- The similarities are stored as a full table of all pairs, which will not fit in memory for a much
  larger dataset.

## Matrix factorisation

*In progress: this section describes the plan.*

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

The factors and the penalties affect each other, so we will tune them together on the validation set.
