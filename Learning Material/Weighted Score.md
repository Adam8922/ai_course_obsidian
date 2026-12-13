---
title: "Weighted Score"
aliases:
  - Weighted Sum Model
  - WSM
  - Weighted Scoring
tags:
  - learning-material
  - ai-team
  - weighted-score
  - ranking
---
# Weighted Score

> [!abstract] Summary
> A weighted score turns several criteria (interest, rating, price, distance) into **one number** so options can be ranked. It runs **after** [[Rule-Based Filtering]]: rules decide what is *allowed*, the score decides what is *best*.

## Map of this note

1. [[#1. The idea]]
2. [[#2. Criteria and direction]]
3. [[#3. Normalisation with Min-Max scaling]]
4. [[#4. Choosing weights]]
5. [[#5. Ratings with few votes]]
6. [[#6. The full scoring pipeline]]
7. [[#7. Testing the scorer]]
8. [[#8. Pitfalls]]
9. [[#9. Practice]]
10. [[#10. Glossary and sources]]

---

## 1. The idea

This is the [Weighted Sum Model](https://en.wikipedia.org/wiki/Weighted_sum_model) (WSM), also called *simple additive weighting*. Think of a school report card:

1. Pick the things you care about (**criteria**).
2. Say how much each one matters (**weights**).
3. Give every option a mark on each criterion (**values**).
4. Multiply mark × weight, then add. **Highest total wins.**

$$
\text{score}(A_i) = \sum_{j=1}^{n} w_j \cdot a_{ij}
$$

| Symbol | Meaning |
| --- | --- |
| $A_i$ | Option number $i$ (a place) |
| $w_j$ | Weight of criterion $j$ |
| $a_{ij}$ | Value of option $i$ on criterion $j$ |

### Example by hand

All values are already on a 0 to 1 scale, where 1 is best.

| Place | Interest (0.5) | Rating (0.3) | Price (0.2) | Score |
| --- | --- | --- | --- | --- |
| History Museum | 0.9 | 0.9 | 0.7 | 0.45 + 0.27 + 0.14 = **0.86** |
| Desert Safari | 1.0 | 0.9 | 0.1 | 0.50 + 0.27 + 0.02 = **0.79** |
| Hidden Gallery | 0.6 | 0.8 | 0.9 | 0.30 + 0.24 + 0.18 = **0.72** |

> [!important] Three conditions for a meaningful sum
> 1. All values are on the **same scale**. Adding pounds to kilometres means nothing.
> 2. **Higher is better** for every value.
> 3. Weights are not negative and (by convention) **sum to 1**.

```mermaid
flowchart LR
    A["Raw values"] --> B["Fix direction<br/>(cost or benefit)"]
    B --> C["Normalise<br/>0 to 1"]
    C --> D["Multiply by weights"]
    D --> E["Sum = score"]
    E --> F["Sort = ranking"]
```

---

## 2. Criteria and direction

| Type | Better when | Examples |
| --- | --- | --- |
| **Benefit** | Higher | Rating, interest match, popularity |
| **Cost** | Lower | Price, distance, travel time, crowding |

Cost criteria must be **flipped** so that 1 always means "best": $\text{value} = 1 - \text{scaled}$.

---

## 3. Normalisation with Min-Max scaling

### Why scale at all

Without scaling, the biggest numbers win. With equal weights, a rating of 4.6 and a price of 300 give $0.5 \times 4.6 + 0.5 \times 300 = 152.3$: the price decides almost everything.

![](https://www.youtube.com/watch?v=sxEqtjLC0aM)

[Watch on YouTube](https://youtu.be/sxEqtjLC0aM): *Standardization vs Normalization Clearly Explained!*, Normalized Nerd.

> [!summary] Video summary
> - **Feature scaling** changes a feature's values, for example subtract one number, then divide by another. On a histogram this shifts and squeezes it.
> - **Min-max normalisation** maps the data to the range 0 to 1.
> - **Standardisation** subtracts the mean and divides by the standard deviation, giving mean 0 and standard deviation 1.
> - **Common myth:** standardisation does **not** make data normally distributed. It is a linear change, so a skewed shape stays skewed. Changing the shape needs non-linear transforms such as log or square root.
> - **Why it matters (1):** gradient descent converges faster. With very different feature ranges, step sizes are uneven and the updates can oscillate.
> - **Why it matters (2):** in distance-based methods (k-NN, k-means), the feature with the larger scale would otherwise dominate the distance.

> [!warning] Slip in the video's wording
> For min-max, the transcript says to divide by the difference between the max and **mean**. The correct divisor is max minus **min**, as in the formula below.

### What `MinMaxScaler` does

In our own words, from the [scikit-learn documentation](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MinMaxScaler.html):

> [!quote] MinMaxScaler in short
> It rescales each column **separately** so that the data it was fitted on lands inside a chosen range, **0 to 1** by default. It is a common alternative to standardising (mean 0, variance 1). It does **not** reduce the effect of outliers: the largest value becomes the top of the range and everything else is placed relative to it.

$$
x_{std} = \frac{x - x_{min}}{x_{max} - x_{min}}
\qquad
x_{scaled} = x_{std} \cdot (max - min) + min
$$

$x_{min}, x_{max}$ come from the data. $min, max$ are the target range (`feature_range`).

### Example: ticket prices

| Price | Scaled | As a cost ($1 - x$) |
| --- | --- | --- |
| 100 | 0.00 | **1.00** (cheapest) |
| 300 | 0.25 | 0.75 |
| 900 | 1.00 | **0.00** (most expensive) |

```python
import numpy as np
from sklearn.preprocessing import MinMaxScaler

prices = np.array([[100.0], [300.0], [900.0]])     # one column = one feature
scaled = MinMaxScaler().fit_transform(prices)
print(1 - scaled.ravel())
```

**Output:** `[1.   0.75 0.  ]`

### Traps

| Trap | What happens | Fix |
| --- | --- | --- |
| Outlier | Prices `100, 200, 300, 10000` scale to about `0, 0.01, 0.02, 1` | Cap values, or use fixed bounds |
| Constant column | All values become `0` | Harmless for ranking, but know why |
| New value outside the fitted range | Result goes below 0 or above 1 | `clip=True` |
| Missing value (`NaN`) | Ignored in `fit`, stays `NaN` in `transform` | Fill it on purpose first |
| Fitting on **filtered** results | The same place gets a different score for each search | Fit on the whole catalogue, or use fixed bounds |

> [!tip] Stable scores with fixed bounds
> Fit on limits we choose, not on whatever happens to be in the list:
> ```python
> from sklearn.preprocessing import MinMaxScaler
>
> scaler = MinMaxScaler(clip=True).fit([[0.0], [1000.0]])   # our min and max price
> print(scaler.transform([[300.0], [1500.0]]).ravel())
> ```
> **Output:** `[0.3 1. ]`

### Min-max or standardisation?

| | Min-max | Standardisation |
| --- | --- | --- |
| Formula | $\frac{x - x_{min}}{x_{max} - x_{min}}$ | $\frac{x - \mu}{\sigma}$ |
| Result | 0 to 1 | Mean 0, std 1. Can be negative, no fixed limits |
| Prices 100, 300, 900 | 0.00, 0.25, 1.00 | -0.98, -0.39, 1.37 |
| Shape of the data | Unchanged | Unchanged |

```python
import numpy as np
from sklearn.preprocessing import StandardScaler

prices = np.array([[100.0], [300.0], [900.0]])
print(StandardScaler().fit_transform(prices).ravel().round(2))
```

**Output:** `[-0.98 -0.39  1.37]`

> [!tip] Our choice: min-max
> Every criterion lands between 0 and 1, so the weighted total maps cleanly to a 0 to 100 score. Negative z-scores would not.

---

## 4. Choosing weights

| Method | How | Note |
| --- | --- | --- |
| Equal | Every criterion gets $1/n$ | Simple starting point |
| Team judgement | We set them and write down why | Easy, but subjective |
| User preference | Sliders or onboarding questions | Personalised |
| Learned | Fit from user clicks and saves | Needs data, later stage |

If weights come from points (for example 4, 3, 2, 1), divide each by the total: $0.4, 0.3, 0.2, 0.1$.

### Weights change the winner

Same three places, same values, different weights (from the code in section 6):

| Profile (interest, rating, price, distance) | 1st | 2nd | 3rd |
| --- | --- | --- | --- |
| Balanced (0.4, 0.3, 0.2, 0.1) | Museum 85.9 | Gallery 76.5 | Safari 69.1 |
| Interest first (0.7, 0.2, 0.05, 0.05) | Museum 88.9 | Safari 86.1 | Gallery 67.9 |
| Tight budget (0.2, 0.2, 0.5, 0.1) | Gallery 83.1 | Museum 79.9 | Safari 43.9 |

> [!tip] Sensitivity check
> Change each weight a little. If the top results flip easily, the ranking is fragile and the weights deserve more thought.

---

## 5. Ratings with few votes

### The problem

| Place | Average | Votes |
| --- | --- | --- |
| Hidden Gallery | 5.0 | 4 |
| History Museum | 4.6 | 900 |

Sorting by average puts the gallery first, on the word of only 4 people.

### Bayesian average

Idea: **start every item with some imaginary "average" votes.** Real votes gradually take over. ([Wikipedia](https://en.wikipedia.org/wiki/Bayesian_average))

$$
WR = \frac{v}{v+m} \cdot R + \frac{m}{v+m} \cdot C
$$

| Symbol | Meaning |
| --- | --- |
| $R$ | This item's average rating |
| $v$ | This item's number of votes |
| $C$ | Average rating across **all** items (the prior) |
| $m$ | Weight of the prior, in votes |

**Example** with $C = 4.3$ and $m = 50$:

- Gallery: $\frac{4 \times 5.0 + 50 \times 4.3}{4 + 50} = 4.35$
- Museum: $\frac{900 \times 4.6 + 50 \times 4.3}{900 + 50} = 4.58$ → the museum now wins.

How fast a perfect 5.0 is trusted:

| Votes | 1 | 4 | 50 | 500 |
| --- | --- | --- | --- | --- |
| Adjusted rating | 4.31 | 4.35 | 4.65 | 4.94 |

```mermaid
flowchart LR
    F["Few votes<br/>v much smaller than m"] -->|"score stays near"| C["C: global average"]
    M["Many votes<br/>v much larger than m"] -->|"score moves to"| R["R: own average"]
```

### IMDb weighted rating

The best-known use of this formula: IMDb published it for its **Top 250** list, on a 10-point scale. There, $m$ is the *minimum votes required to be listed* (its value changed over the years). IMDb says it publishes weighted averages, and its **current** exact method is not disclosed.

**Example** with $C = 7.0$ and $m = 25{,}000$:

| Film | $R$ | $v$ | Calculation | $WR$ |
| --- | --- | --- | --- | --- |
| X | 9.0 | 5,000 | $\frac{5}{30} \times 9.0 + \frac{25}{30} \times 7.0$ | **7.33** |
| Y | 8.5 | 500,000 | $\frac{500}{525} \times 8.5 + \frac{25}{525} \times 7.0$ | **8.43** |

Film Y ranks higher: its rating is backed by far more people.

> [!warning] Letters differ between sources
> Some guides (for example [Algolia](https://www.algolia.com/doc/guides/managing-results/must-do/custom-ranking/how-to/bayesian-average/)) use **C** for the *confidence number of votes* and **m** for the *global mean*, the reverse of IMDb. Read the definitions before copying a formula.

> [!tip] Picking $C$ and $m$
> $C$: mean rating of the catalogue (or of the category). $m$: start with the median number of votes, then tune.

---

## 6. The full scoring pipeline

```mermaid
flowchart TD
    P["Places that PASSED the filter"] --> V1["Interest match 0 to 1"]
    P --> V2["Rating: Bayesian, then min-max"]
    P --> V3["Price: min-max, flipped"]
    P --> V4["Distance: min-max, flipped"]
    V1 --> S["Weighted sum x 100"]
    V2 --> S
    V3 --> S
    V4 --> S
    S --> R["Ranked list + breakdown"]
```

### `scoring.py`

`min_max` below is the `MinMaxScaler` formula with fixed bounds. Prices and places are **made-up demo data**, and we assume all three passed the filter.

```python
# file: scoring.py
import math

from pydantic import BaseModel, Field


class Candidate(BaseModel):
    name: str
    interest_match: float = Field(ge=0, le=1)
    rating: float = Field(ge=0, le=5)
    votes: int = Field(ge=0)
    price: float | None = Field(default=None, ge=0)   # None = unknown
    distance_km: float = Field(ge=0)


class Scored(BaseModel):
    name: str
    score: float = Field(ge=0, le=100)
    breakdown: dict[str, float]


WEIGHTS = {"interest": 0.4, "rating": 0.3, "price": 0.2, "distance": 0.1}
MAX_PRICE = 1000       # demo bounds
MAX_DISTANCE = 30


def bayesian(rating, votes, mean_rating, m=50):
    return (votes * rating + m * mean_rating) / (votes + m)


def min_max(value, low, high):
    return min(max((value - low) / (high - low), 0.0), 1.0)   # clipped to 0..1


def score(c: Candidate, mean_rating: float, weights=WEIGHTS) -> Scored:
    if not math.isclose(sum(weights.values()), 1.0):
        raise ValueError("weights must sum to 1")

    values = {
        "interest": c.interest_match,
        "rating": min_max(bayesian(c.rating, c.votes, mean_rating), 1, 5),
        "price": 0.5 if c.price is None else 1 - min_max(c.price, 0, MAX_PRICE),
        "distance": 1 - min_max(c.distance_km, 0, MAX_DISTANCE),
    }
    points = {k: 100 * weights[k] * values[k] for k in weights}
    return Scored(
        name=c.name,
        score=round(sum(points.values()), 1),
        breakdown={k: round(v, 1) for k, v in points.items()},
    )


def rank(candidates, mean_rating, weights=WEIGHTS) -> list[Scored]:
    scored = [score(c, mean_rating, weights) for c in candidates]
    return sorted(scored, key=lambda s: (-s.score, s.name))   # name breaks ties


if __name__ == "__main__":
    places = [
        Candidate(name="Museum", interest_match=0.9, rating=4.6, votes=900,
                  price=300, distance_km=3),
        Candidate(name="Gallery", interest_match=0.6, rating=5.0, votes=4,
                  price=100, distance_km=2),
        Candidate(name="Safari", interest_match=0.95, rating=4.7, votes=400,
                  price=900, distance_km=25),
    ]
    profiles = {
        "balanced": WEIGHTS,
        "interest first": {"interest": 0.7, "rating": 0.2, "price": 0.05, "distance": 0.05},
        "tight budget": {"interest": 0.2, "rating": 0.2, "price": 0.5, "distance": 0.1},
    }
    for label, weights in profiles.items():
        ranked = rank(places, mean_rating=4.3, weights=weights)
        print(f"{label}:", [(s.name, s.score) for s in ranked])

    print(rank(places, mean_rating=4.3)[0].breakdown)
```

**Output:**

```text
balanced: [('Museum', 85.9), ('Gallery', 76.5), ('Safari', 69.1)]
interest first: [('Museum', 88.9), ('Safari', 86.1), ('Gallery', 67.9)]
tight budget: [('Gallery', 83.1), ('Museum', 79.9), ('Safari', 43.9)]
{'interest': 36.0, 'rating': 26.9, 'price': 14.0, 'distance': 9.0}
```

> [!success] The breakdown is the explanation
> "The museum scored 85.9: 36 points for matching your interests, 26.9 for rating, 14 for price, 9 for being close."

> [!note] Swapping ranking methods
> Plain average and Bayesian rating are interchangeable functions. See the Strategy pattern in [[Rule-Based Filtering#5. Organising rules with the Strategy pattern]].

---

## 7. Testing the scorer

PyTest basics are in [[Rule-Based Filtering#7. Testing with PyTest]].

```python
# file: test_scoring.py
import pytest

from scoring import WEIGHTS, Candidate, bayesian, rank, score


def place(**changes):
    data = dict(name="A", interest_match=0.5, rating=4.0, votes=100,
                price=300, distance_km=5)
    return Candidate(**(data | changes))


def test_few_votes_are_pulled_to_the_mean():
    assert bayesian(5.0, 4, mean_rating=4.3) == pytest.approx(4.35, abs=0.01)


def test_cheaper_wins_when_all_else_is_equal():
    ranked = rank([place(name="dear", price=800), place(name="cheap", price=100)], 4.3)
    assert [s.name for s in ranked] == ["cheap", "dear"]


@pytest.mark.parametrize("price", [0, 1000, 5000, None])
def test_score_stays_in_range(price):
    assert 0 <= score(place(price=price), 4.3).score <= 100


def test_bad_weights_are_rejected():
    with pytest.raises(ValueError):
        score(place(), 4.3, weights={**WEIGHTS, "price": 0.9})
```

---

## 8. Pitfalls

| Pitfall | Why it matters | Fix |
| --- | --- | --- |
| **Compensation** | A great rating can hide an impossible price | Hard limits go in [[Rule-Based Filtering]] |
| Mixed units | The biggest numbers dominate | Normalise first |
| Forgetting to flip cost criteria | Expensive places rank higher | $1 - x$ |
| Double counting | Rating and popularity may say the same thing | Merge them or lower their weights |
| Unknown treated as 0 | Unfair, or wrongly favoured after flipping | Neutral value (we use 0.5) and flag it |
| Ties | Order looks random | Fixed tie-breaker |
| Untested weights | Arbitrary rankings | Sensitivity check, user feedback |

---

## 9. Practice

- [ ] Redo the table in section 1 with weights 0.2, 0.3, 0.5. Does the winner change?
- [ ] Add a `crowding` cost criterion and rebalance the weights.
- [ ] In `bayesian()`, change the default `m` to `0`, then `10000`, and explain the two rankings.
- [ ] Chain it: feed the `PASS` list from [[Rule-Based Filtering]] into `rank()`.

![[ws-minmax.svg]]

> [!example] Weight simulator
> Move the weights and see the ranking and each place's points change.

```dataviewjs
const p = "Learning Material/assets/weight-simulator.html";
let html = await app.vault.adapter.read(p);
const simCss = await app.vault.adapter.read("Learning Material/assets/simulators.css");
html = html.replace('<link rel="stylesheet" href="simulators.css">', `<style>${simCss}</style>`);

const f = dv.container.createEl("iframe");
f.scrolling = "no";
f.setAttribute("allowtransparency", "true");
f.style.cssText = "width:100%;border:none;background-color:transparent!important;overflow:hidden;box-sizing:border-box;color-scheme:inherit";

const resize = () => {
  const doc = f.contentDocument;
  if (doc?.body) {
    f.style.height = (Math.ceil(doc.body.getBoundingClientRect().height) + 2) + "px";
  }
};

f.addEventListener("load", () => {
  resize();
  const doc = f.contentDocument;
  if (doc?.body) {
    new ResizeObserver(resize).observe(doc.body);
  }
});

f.srcdoc = html;
```

![[ws-bayesian.svg]]

> [!example] Practice lab notebook
> Build `min_max`, `bayesian` and `score` step by step, with a check after each. [Open the notebook](https://colab.research.google.com/drive/1Y_IzobK2CkD_aUTzeYtSHfKqDKzhftj9).

---

## 10. Glossary and sources

| Term | Meaning |
| --- | --- |
| Criterion | One thing we judge options on |
| Weight | How much a criterion matters |
| Normalisation | Putting values on a shared scale |
| Standardisation | Rescaling to mean 0 and standard deviation 1 |
| Prior | What we assume before seeing an item's own votes |
| Sensitivity analysis | Checking how results react to weight changes |

**Sources and further reading**

- [Weighted sum model](https://en.wikipedia.org/wiki/Weighted_sum_model)
- [Standardization vs Normalization (video)](https://youtu.be/sxEqtjLC0aM)
- [MinMaxScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MinMaxScaler.html)
- [Bayesian average](https://en.wikipedia.org/wiki/Bayesian_average)
- [IMDb weighted average ratings](https://help.imdb.com/article/imdb/track-movies-tv/weighted-average-ratings/GWT2DSBYVT2F25SK)
- [IMDb on Wikipedia](https://en.wikipedia.org/wiki/IMDb)
