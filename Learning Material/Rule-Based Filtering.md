---
title: "Rule-Based Filtering"
aliases:
  - Rule Based Filtering
  - Hard Constraint Filtering
tags:
  - learning-material
  - ai-team
  - rule-based-filtering
  - pydantic
  - pytest
---
# Rule-Based Filtering

> [!abstract] Summary
> Rule-based filtering removes every option that **breaks a condition**, using rules that we write ourselves. No training data, no model. Each decision is `PASS` or `REJECT`, **with a reason**. What survives is then ranked with [[Weighted Score]].

## Map of this note

1. [[#1. The idea]]
2. [[#2. Anatomy of a rule]]
3. [[#3. Data models with Pydantic]]
4. [[#4. Writing the rules]]
5. [[#5. Organising rules with the Strategy pattern]]
6. [[#6. The filter engine]]
7. [[#7. Testing with PyTest]]
8. [[#8. Design tips and pitfalls]]
9. [[#9. Practice]]
10. [[#10. Glossary and sources]]

---

## 1. The idea

A user wants a trip in Cairo, has a budget, and uses a wheelchair. A place that fails any of these should **never** be recommended, however good its rating is.

```mermaid
flowchart LR
    A["All places"] --> B["1. Validate data<br/>(Pydantic)"]
    B --> C["2. Rule-based filter"]
    C -->|"PASS"| D["3. Weighted score"]
    C -->|"REJECT + reason"| E["Explain to user / log"]
    D --> F["Ranked itinerary"]
```

### Hard rules vs soft preferences

| | Hard rule | Soft preference |
| --- | --- | --- |
| Meaning | **Must** be true | **Nice** if true |
| Effect | Removes the option | Raises or lowers its score |
| Example | Must be wheelchair accessible | Prefers cheaper places |
| Where it lives | This note | [[Weighted Score]] |

> [!tip] The test question
> "If this fails, would the user call the recommendation **wrong**?" Yes → hard rule. No, just less good → soft preference.

### When to use it

| Good fit | Poor fit |
| --- | --- |
| Clear yes/no constraints (budget, city, safety, accessibility) | Fuzzy taste ("cozy", "authentic") |
| Decisions that must be explained | Ordering many acceptable options |
| No user history yet (cold start) | Patterns nobody can write down |

---

## 2. Anatomy of a rule

A rule is a small function:

$$
\text{rule}(\text{place}, \text{trip}) \rightarrow (\text{verdict}, \text{reason})
$$

A place passes only if **every** rule says `PASS` (logical AND).

```mermaid
flowchart TD
    P["Place"] --> R1{"Right city?"}
    R1 -->|"no"| X["REJECT"]
    R1 -->|"yes"| R2{"Price known?"}
    R2 -->|"no, strict"| X
    R2 -->|"no, flexible"| R4
    R2 -->|"yes"| R3{"Within budget?"}
    R3 -->|"no"| X
    R3 -->|"yes"| R4{"Accessible if needed?"}
    R4 -->|"no"| X
    R4 -->|"yes"| R5{"Rating high enough?"}
    R5 -->|"no"| X
    R5 -->|"yes"| OK["PASS"]
```

*Drawn one after another for clarity. Our engine runs every rule, so it can report every reason.*

> [!important] Missing data is a third case
> "Price is unknown" is **not** "price is 0". Decide on purpose what each rule does with unknown values.

---

## 3. Data models with Pydantic

Rules are only as good as their input. **Pydantic** checks data against Python type hints before any rule sees it.

```bash
pip install pydantic
```

> [!note] About these snippets
> Each snippet in this section is a small standalone example. The combined version used by the engine is in [[#6. The filter engine]].

### 3.1 Models

#### Basic usage

Inherit from `BaseModel`, annotate fields, create an instance.

```python
from pydantic import BaseModel

class Place(BaseModel):
    name: str              # required
    city: str              # required
    ticket_price: float    # required
    indoor: bool = False   # has a default, so optional

p = Place(name="History Museum", city="Cairo", ticket_price="200")
print(p.ticket_price)
```

**Output:** `200.0`

> [!warning] Pydantic converts by default
> The text `"200"` became the number `200.0`. This is **lax mode**. Use **strict mode** if values must already have the right type. Unknown extra keys are silently ignored unless you set `extra="forbid"`.

#### Nested models

A model can be the type of another model's field. Nested dictionaries are validated too.

```python
from pydantic import BaseModel

class UserProfile(BaseModel):
    name: str
    interests: list[str]

class TripConfig(BaseModel):
    city: str
    days: int

class TripRequest(BaseModel):
    user: UserProfile
    trip: TripConfig

req = TripRequest.model_validate({
    "user": {"name": "Lina", "interests": ["history"]},
    "trip": {"city": "Cairo", "days": 3},
})
print(req.trip.days)
```

**Output:** `3`

#### Error handling

Bad input raises **one** `ValidationError` that lists **all** the problems.

```python
from pydantic import BaseModel, ValidationError

class TripConfig(BaseModel):
    city: str
    days: int

try:
    TripConfig(city=None, days="three")
except ValidationError as e:
    for err in e.errors():
        print(err["loc"], "->", err["msg"])
```

**Output:**

```text
('city',) -> Input should be a valid string
('days',) -> Input should be a valid integer, unable to parse string as an integer
```

`loc` says **where** (useful for nested models), `msg` says **why**.

### 3.2 Fields

#### Default values and mutable defaults

```python
from pydantic import BaseModel, Field

class TripConfig(BaseModel):
    city: str
    total_budget: float | None = None                    # optional
    must_see: list[str] = Field(default_factory=list)    # new list each time

a = TripConfig(city="Cairo")
b = TripConfig(city="Luxor")
a.must_see.append("Citadel")
print(b.must_see)
```

**Output:** `[]`

> [!warning] `| None` alone does not make a field optional
> `budget: float | None` is still **required** (it may be `None`, but you must pass it). Write `= None` to make it optional.

#### Numerical constraints

| Argument | Meaning |
| --- | --- |
| `gt` | greater than |
| `ge` | greater than or equal |
| `lt` | less than |
| `le` | less than or equal |

```python
from pydantic import BaseModel, Field

class TripConfig(BaseModel):
    days: int = Field(ge=1, le=30)
    total_budget: float | None = Field(default=None, gt=0)

class ScoredPlace(BaseModel):
    name: str
    score: float = Field(ge=0, le=100)   # 120 raises ValidationError
```

### 3.3 Types

#### Enums: a fixed set of states

```python
from enum import Enum
from pydantic import BaseModel

class DataStatus(str, Enum):
    VERIFIED = "Verified"
    ESTIMATED = "Estimated"
    UNKNOWN = "Unknown"

class Verdict(str, Enum):
    PASS = "PASS"
    REJECT = "REJECT"

class Check(BaseModel):
    data: DataStatus
    verdict: Verdict

c = Check(data="Verified", verdict="PASS")
print(c.verdict is Verdict.PASS)
```

**Output:** `True`

#### Literal: exact allowed strings

```python
from typing import Literal
from pydantic import BaseModel

class TripConfig(BaseModel):
    budget_flexibility: Literal["strict", "flexible"] = "strict"

# TripConfig(budget_flexibility="Strict")  -> ValidationError (case matters)
```

| Use `Enum` when | Use `Literal` when |
| --- | --- |
| The values are reused in many places | It is a small choice used by one field |
| You want `Verdict.PASS` in code | A plain string is enough |

### 3.4 Unions

#### Discriminated unions: known value or Unknown

A **discriminator** is a field whose value tells Pydantic which model to use.

```mermaid
classDiagram
    class KnownPrice {
        status: Verified or Estimated
        value: float
    }
    class UnknownPrice {
        status: Unknown
    }
    class Place {
        name: str
        price: Price
    }
    Place --> KnownPrice : status picks
    Place --> UnknownPrice : status picks
```

```python
from enum import Enum
from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field

class DataStatus(str, Enum):
    VERIFIED = "Verified"
    ESTIMATED = "Estimated"
    UNKNOWN = "Unknown"

class KnownPrice(BaseModel):
    status: Literal[DataStatus.VERIFIED, DataStatus.ESTIMATED]
    value: float = Field(ge=0)

class UnknownPrice(BaseModel):
    model_config = ConfigDict(extra="forbid")    # a value here is an error
    status: Literal[DataStatus.UNKNOWN] = DataStatus.UNKNOWN

Price = Annotated[KnownPrice | UnknownPrice, Field(discriminator="status")]

class Place(BaseModel):
    name: str
    price: Price

a = Place(name="Museum", price={"status": "Verified", "value": 200})
b = Place(name="Bazaar", price={"status": "Unknown"})
print(type(a.price).__name__, type(b.price).__name__)
```

**Output:** `KnownPrice UnknownPrice`

Why this is better than `price: float | None` or `-1`:

- A known price **must** have a number. An unknown price **cannot** have one.
- We keep *how reliable* the number is (`Verified` or `Estimated`).
- Error messages point at the chosen model only, not at every option.

### 3.5 Validators

Use them for checks that types and `Field` limits cannot express.

| Decorator | Checks | Runs |
| --- | --- | --- |
| `@field_validator(..., mode="before")` | One field, **raw** input | Before type validation |
| `@field_validator(..., mode="after")` | One field, **typed** value | After type validation |
| `@model_validator(mode="after")` | **Several fields** together | After all fields are valid |

```python
from typing import Literal
from pydantic import BaseModel, Field, field_validator, model_validator

class TripConfig(BaseModel):
    city: str
    interests: list[str] = Field(default_factory=list)
    total_budget: float | None = Field(default=None, gt=0)
    budget_flexibility: Literal["strict", "flexible"] | None = None

    @field_validator("city", mode="before")
    @classmethod
    def clean_city(cls, v):
        return v.strip().title() if isinstance(v, str) else v

    @field_validator("interests", mode="after")
    @classmethod
    def normalise_interests(cls, v: list[str]) -> list[str]:
        return sorted({item.strip().lower() for item in v})

    @model_validator(mode="after")
    def budget_needs_flexibility(self):
        if self.total_budget is not None and self.budget_flexibility is None:
            raise ValueError("budget_flexibility is required when total_budget is set")
        return self

t = TripConfig(city="  cairo ", interests=["History", "history ", "Food"])
print(t.city, t.interests)
```

**Output:** `Cairo ['food', 'history']`

### 3.6 Serialization

Turn validated objects back into plain data, for the API, database or logs.

```python
from enum import Enum
from pydantic import BaseModel

class Verdict(str, Enum):
    PASS = "PASS"
    REJECT = "REJECT"

class Item(BaseModel):
    place: str
    verdict: Verdict
    reasons: list[str]

item = Item(place="Museum", verdict="PASS", reasons=["within budget"])

print(item.model_dump(mode="json"))
print(item.model_dump_json())
```

**Output:**

```text
{'place': 'Museum', 'verdict': 'PASS', 'reasons': ['within budget']}
{"place":"Museum","verdict":"PASS","reasons":["within budget"]}
```

| Call | Returns | Enum fields become |
| --- | --- | --- |
| `model_dump()` | `dict` | Enum objects |
| `model_dump(mode="json")` | `dict` | Plain strings |
| `model_dump_json()` | JSON `str` | Plain strings |

---

## 4. Writing the rules

Each rule takes the same inputs and returns the same output type. That makes rules easy to add, remove and test.

| Rule | Rejects when |
| --- | --- |
| `city_rule` | Place is in another city |
| `budget_rule` | Ticket costs more than the limit, or price is unknown in `strict` mode |
| `access_rule` | User needs wheelchair access and the place lacks it |
| `min_rating_rule(x)` | Rating is below `x` |

> [!note] Example policy, not a standard
> "`flexible` allows 15% over budget" is our demo choice. The team should decide the real value.

The code is in the next two sections (`rules.py`).

---

## 5. Organising rules with the Strategy pattern

Many rules inside one long `if / elif` block become hard to change. The **Strategy pattern** makes each behaviour a separate, swappable piece.

![](https://www.youtube.com/watch?v=n2b_Cxh20Fw)

[Watch on YouTube](https://youtu.be/n2b_Cxh20Fw): *How to Implement the Strategy Design Pattern in Python*, ArjanCodes.

> [!summary] Video summary
> **Example:** a support-ticket app that processes tickets first in first out, first in last out, or in random order. The starting code chooses with an `if / elif` chain on a string.
>
> **The pattern:** agree on one signature, write each behaviour to match it, and pass the chosen one in. The caller knows *how to call it*, not what it does.
>
> | Time | Version | How a strategy is defined | Trade-off |
> | --- | --- | --- | --- |
> | 4:40 | Classic OO | Abstract base class plus subclasses | Stricter, but the most code |
> | 11:58 | Protocol | Any class with a matching method | No inheritance, but a mismatch may not be caught |
> | 14:20 | `__call__` | The object itself is called | Shorter |
> | 16:21 | Functions | Plain functions, typed with a `Callable` alias | Simplest, but passing settings is awkward |
> | 22:45 | Closures | A function takes the settings and returns the strategy | Settings without a class |
>
> **Main message:** the goal is **less coupling**, not using this exact pattern. Functions, classes and callable objects all work, so the choice is partly taste.

> [!tip] Copying the closure example?
> The video adds a `use_seed` variable to show that a closure can hold local settings. The [code repository](https://github.com/ArjanCodes/2021-pythonic-strategy) leaves it `False`, so the seed you pass is ignored. Make it a parameter if you need it.

### How it maps to our filter

```mermaid
flowchart LR
    T["Rule = Callable<br/>(place, trip) to RuleResult"]
    T --> A["city_rule"]
    T --> B["budget_rule"]
    T --> C["access_rule"]
    T --> D["min_rating_rule(4.0)<br/>closure"]
    A --> L["RULES list"]
    B --> L
    C --> L
    D --> L
    L --> E["evaluate()"]
```

Plain functions are enough for us. Use a **closure** when a rule needs a setting.

---

## 6. The filter engine

Three files in one folder. Copy them and run.

### 6.1 `models.py`

```python
# file: models.py
from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DataStatus(str, Enum):
    VERIFIED = "Verified"
    ESTIMATED = "Estimated"
    UNKNOWN = "Unknown"


class Verdict(str, Enum):
    PASS = "PASS"
    REJECT = "REJECT"


class KnownPrice(BaseModel):
    status: Literal[DataStatus.VERIFIED, DataStatus.ESTIMATED]
    value: float = Field(ge=0)


class UnknownPrice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal[DataStatus.UNKNOWN] = DataStatus.UNKNOWN


Price = Annotated[KnownPrice | UnknownPrice, Field(discriminator="status")]


class Place(BaseModel):
    name: str
    city: str
    price: Price
    rating: float = Field(ge=0, le=5)
    wheelchair_accessible: bool = False


class TripConfig(BaseModel):
    city: str
    total_budget: float | None = Field(default=None, gt=0)
    budget_flexibility: Literal["strict", "flexible"] | None = None
    needs_wheelchair: bool = False

    @model_validator(mode="after")
    def budget_needs_flexibility(self):
        if self.total_budget is not None and self.budget_flexibility is None:
            raise ValueError("budget_flexibility is required when total_budget is set")
        return self


class RuleResult(BaseModel):
    rule: str
    verdict: Verdict
    reason: str


class Decision(BaseModel):
    place: str
    verdict: Verdict
    results: list[RuleResult]
```

### 6.2 `rules.py`

```python
# file: rules.py
from collections.abc import Callable

from models import Place, RuleResult, TripConfig, UnknownPrice, Verdict

Rule = Callable[[Place, TripConfig], RuleResult]

FLEX_MARGIN = 0.15   # demo value: "flexible" allows 15% over budget


def _result(rule: str, ok: bool, reason: str) -> RuleResult:
    return RuleResult(rule=rule, verdict=Verdict.PASS if ok else Verdict.REJECT, reason=reason)


def city_rule(place: Place, trip: TripConfig) -> RuleResult:
    ok = place.city.casefold() == trip.city.casefold()
    return _result("city", ok, f"place is in {place.city}, trip is in {trip.city}")


def budget_rule(place: Place, trip: TripConfig) -> RuleResult:
    if trip.total_budget is None:
        return _result("budget", True, "no budget set")

    flexible = trip.budget_flexibility == "flexible"
    if isinstance(place.price, UnknownPrice):
        return _result("budget", flexible, "price unknown")

    limit = trip.total_budget * (1 + FLEX_MARGIN if flexible else 1)
    ok = place.price.value <= limit
    return _result("budget", ok, f"price {place.price.value:.0f}, limit {limit:.0f}")


def access_rule(place: Place, trip: TripConfig) -> RuleResult:
    ok = place.wheelchair_accessible or not trip.needs_wheelchair
    return _result("access", ok, "accessibility requirement met" if ok else "no wheelchair access")


def min_rating_rule(minimum: float) -> Rule:
    """Closure: builds a rule with its own setting."""
    def rule(place: Place, trip: TripConfig) -> RuleResult:
        ok = place.rating >= minimum
        return _result("min_rating", ok, f"rating {place.rating}, minimum {minimum}")
    return rule


RULES: list[Rule] = [city_rule, budget_rule, access_rule, min_rating_rule(4.0)]
```

### 6.3 `engine.py`

```python
# file: engine.py
from models import Decision, Place, TripConfig, Verdict
from rules import RULES, Rule


def evaluate(place: Place, trip: TripConfig, rules: list[Rule] = RULES) -> Decision:
    results = [rule(place, trip) for rule in rules]   # run all, keep every reason
    rejected = any(r.verdict is Verdict.REJECT for r in results)
    return Decision(
        place=place.name,
        verdict=Verdict.REJECT if rejected else Verdict.PASS,
        results=results,
    )


def filter_places(places: list[Place], trip: TripConfig):
    decisions = [evaluate(p, trip) for p in places]
    passed = [p for p, d in zip(places, decisions) if d.verdict is Verdict.PASS]
    return passed, decisions


if __name__ == "__main__":
    trip = TripConfig(city="Cairo", total_budget=500, budget_flexibility="strict")
    places = [
        Place(name="History Museum", city="Cairo", rating=4.6,
              price={"status": "Verified", "value": 300}),
        Place(name="Desert Safari", city="Cairo", rating=4.7,
              price={"status": "Estimated", "value": 900}),
        Place(name="Old Bazaar", city="Cairo", rating=4.3,
              price={"status": "Unknown"}),
    ]
    passed, decisions = filter_places(places, trip)

    print("PASSED:", [p.name for p in passed])
    for d in decisions:
        why = [r.reason for r in d.results if r.verdict is Verdict.REJECT]
        print(d.place, d.verdict.value, why)
```

```bash
python engine.py
```

**Output** (made-up demo data):

```text
PASSED: ['History Museum']
History Museum PASS []
Desert Safari REJECT ['price 900, limit 500']
Old Bazaar REJECT ['price unknown']
```

`Decision.model_dump_json()` gives the frontend the verdict **and** the reasons.

---

## 7. Testing with PyTest

### 7.1 Overview

**PyTest** is a Python testing framework. You write normal functions with plain `assert`, and it finds and runs them.

| Concept | Meaning |
| --- | --- |
| Discovery | Runs files named `test_*.py` or `*_test.py`, and functions named `test_*` |
| `assert` | Plain Python. On failure PyTest shows the actual values |
| `pytest.raises` | Passes only if the code raises that exception |
| `pytest.approx` | Compares floats with a small tolerance |
| Fixture | Reusable setup, requested by naming it as a parameter |
| `parametrize` | One test body, many input rows |

Rules are ideal to test: same input always gives the same output.

### 7.2 `test_rules.py`

```python
# file: test_rules.py
import pytest
from pydantic import ValidationError

from engine import evaluate
from models import Place, TripConfig, Verdict
from rules import budget_rule


def make_place(price, **extra):
    data = {"name": "Museum", "city": "Cairo", "rating": 4.5, "price": price}
    return Place(**(data | extra))


@pytest.fixture
def strict_trip():
    return TripConfig(city="Cairo", total_budget=500, budget_flexibility="strict")


@pytest.mark.parametrize(
    "amount, flexibility, expected",
    [
        (500, "strict", Verdict.PASS),      # exactly on the limit
        (501, "strict", Verdict.REJECT),
        (575, "flexible", Verdict.PASS),    # 15% over
        (576, "flexible", Verdict.REJECT),
    ],
)
def test_budget_limits(amount, flexibility, expected):
    trip = TripConfig(city="Cairo", total_budget=500, budget_flexibility=flexibility)
    place = make_place({"status": "Verified", "value": amount})
    assert budget_rule(place, trip).verdict is expected


def test_unknown_price_rejected_when_strict(strict_trip):
    place = make_place({"status": "Unknown"})
    assert evaluate(place, strict_trip).verdict is Verdict.REJECT


def test_all_failures_are_reported(strict_trip):
    place = make_place({"status": "Verified", "value": 900}, city="Luxor")
    failed = [r.rule for r in evaluate(place, strict_trip).results
              if r.verdict is Verdict.REJECT]
    assert failed == ["city", "budget"]


def test_budget_without_flexibility_is_invalid():
    with pytest.raises(ValidationError):
        TripConfig(city="Cairo", total_budget=500)
```

### 7.3 Run it

```bash
pip install pytest
pytest -v              # list every test
pytest -k budget       # only tests with "budget" in the name
pytest -x              # stop at the first failure
```

> [!tip] Test the edges
> Test **exactly on** the limit, **just over** it, and **missing** data. Most rule bugs hide there.

---

## 8. Design tips and pitfalls

| Pitfall | Fix |
| --- | --- |
| **Over-filtering:** nothing survives | Count rejections per rule, tell the user which limit to relax |
| Treating unknown as `0` or `False` | Model it explicitly (see 3.4) |
| Magic numbers inside rules | Named constants or config |
| Preferences written as hard rules | Move them to [[Weighted Score]] |
| Rule pile grows without limit | Keep few, review them, give each a test |
| Per-place budget treated as trip budget | `budget_rule` checks **one ticket**. The total of a whole plan must be checked when building the itinerary |

> [!note] Filter early
> Apply hard rules **before** scoring. Then you score fewer items, and a high score can never rescue a forbidden option.

---

## 9. Practice

- [ ] Add a `max_distance_rule(km)` closure and test its edges.
- [ ] Add an `avoid_categories` list to `TripConfig` and a rule for it.
- [ ] Print a "rejections per rule" summary.
- [ ] Add `extra="forbid"` to `TripConfig` and see which typos it catches.

![[rbf-funnel.svg]]

*How the list shrinks, rule by rule.*

> [!example] Rule playground
> Toggle the trip settings and watch each place pass or fail, with the reason.

```dataviewjs
const p = "Learning Material/assets/rule-playground.html";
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

> [!example] Practice lab notebook
> Fill in the blanks for the models, rules and tests. Solutions are at the bottom. [Open the notebook](https://colab.research.google.com/drive/1SwYpPD3HlIt-kc0I4oxWN5kBiU36R0Ce).

---

## 10. Glossary and sources

| Term | Meaning |
| --- | --- |
| Hard constraint | A condition that must hold |
| Candidate | An option still being considered |
| Verdict | `PASS` or `REJECT` |
| Cold start | No history about the user or item yet |
| Discriminator | Field that selects the model inside a union |
| Closure | A function that remembers values from where it was created |

**Sources and further reading**

- Pydantic: [Models](https://pydantic.dev/docs/validation/latest/concepts/models/) · [Unions](https://pydantic.dev/docs/validation/latest/concepts/unions/)
- PyTest: [Get Started](https://docs.pytest.org/en/9.0.x/getting-started.html)
- Strategy pattern: [video](https://youtu.be/n2b_Cxh20Fw) · [code](https://github.com/ArjanCodes/2021-pythonic-strategy)
- Felfernig et al., [Constraint-Based Recommender Systems](https://web-ainf.aau.at/pub/jannach/files/BookChapter_Constraint-BasedRS_2015.pdf)
