---
title: RAG Day 4 Explained - Evaluating a RAG System
aliases:
  - RAG Day 4
  - Week 5 Day 4
  - RAG Evaluation Explained
tags:
  - ai-course
  - week-5
  - day-4
  - rag
  - evaluation
  - llm-as-a-judge
lab: https://colab.research.google.com/drive/1US2yB6dpgN1VMVnnt2Gop6bbwmCd-qa5#scrollTo=LWgA1gksCrn8
---

# RAG Day 4 Explained - Evaluating a RAG System

> [!abstract] Summary
> Day 4 is about proving that a RAG system works instead of guessing. You build a golden test set (150 questions), measure retrieval with MRR, nDCG and keyword coverage, measure answers with an LLM acting as a judge, and then use those numbers to run controlled experiments on chunk size, text splitters and embedding models. The best setup lifted MRR from 0.7298 to 0.7903 and answer accuracy from 3.99 to 4.21.

## Map of this note

- [[#1. What today is]]
- [[#2. Why RAG needs evaluations]]
- [[#3. The three-step evaluation recipe]]
- [[#4. The metrics explained]]
- [[#5. Building the golden test data]]
- [[#6. LLM as a judge and structured outputs]]
- [[#7. The lab notebook]]
- [[#8. Running the evaluator app and setting a baseline]]
- [[#9. Experiment 1 - chunk size]]
- [[#10. Experiment 2 - a markdown splitter]]
- [[#11. Experiment 3 - embedding models]]
- [[#12. Final results]]
- [[#13. Things to try yourself]]
- [[#14. Key takeaways]]
- [[#15. What comes next]]
- [[#16. Glossary]]

---

## 1. What today is

Day 4 of RAG week is the evaluation day. The lecturer calls it perhaps the single most important topic of the entire course, and warns that it is a hardcore day. You already have a RAG system that answers questions. Today's question is: how do you tell whether it is any good?

The goals of the day:

1. Understand why RAG, which the lecturer calls a hack, needs scientific rigor around it.
2. Learn what a golden test set is (questions, keywords and reference answers) and load 150 of them in Python.
3. Measure two things: how good the retrieval is, and how good the final answers are.
4. Learn the metrics: MRR, nDCG, recall, keyword coverage and precision.
5. See an LLM used as a judge, with structured outputs.
6. Run an evaluator app and write down a baseline.
7. Use those numbers to experiment with chunk size, chunking strategy and embedding model, and see which changes really help.

> [!tip] Keep your own business in mind
> The lecturer asks you to think all day about how you would apply this to your business. RAG is one of the most immediately applicable LLM solutions for any business, so every idea today should be read as "how would I evaluate my own system?"

---

## 2. Why RAG needs evaluations

The lecturer motivates evals by listing what is great about RAG and then, playing the naysayer, what is not so great.

### What is great about RAG

| Strength | What the lecturer said |
|---|---|
| Quick to build | A question answering system that knew the company knowledge base took only minutes to build. |
| Scalable | You could ingest 100 times as much data. It takes longer, but it can run overnight. Once the vector store is populated, querying is fast. |
| Cheap compared with fine tuning | Fine tuning (covered later in the course) is hard work, takes time and is expensive. RAG is quick. |
| Saves context length | You do not fill the context with lots of information, you select the part that matters. |
| Avoids polluting the context | Irrelevant information stays out, so the context window focuses on what the LLM needs for this exact question. |

### What is not so great about RAG

**RAG is basically a big old hack.** Transformers have layers that are responsible for paying attention to what matters in the input, and they have been trained to be very good at it. The problem is that we have too much information, and we do not want to waste a powerful transformer spinning its wheels to discover that only a tiny part is important.

So RAG uses an encoder and vector similarity as a shortcut. It zooms in on the chunk that probably matters, and since the vectors of other chunks sit in different places, they are probably irrelevant. Notice how many "probablys" are in that sentence. RAG is a performance trick for throwing out stuff that is probably not important and focusing on what is.

That has four consequences.

1. **It is empirical.** In other words, it is trial and error. Students often ask which encoder, which chunking or which kind of RAG they should use. The lecturer can have an instinct, can guess, and often does, but you do not know until you try.
2. **Surprise failures happen.** You think you did everything right, you ask "who won the prestigious award?" and get this:

> **You:** Who won the prestigious award?
>
> **Assistant:** I don't know.

   When you dig in, the system did surface some context, but because of your chunking strategy (or something else) the wrong bits got in.
3. **It can be whack-a-mole.** You fix one problem and another pops up somewhere else, then you fix that and another appears. These are the side effects of RAG being a shortcut and not a rigorous method like training the attention heads of a transformer.
4. **The tyranny of RAG.** What ultimately matters is the answers to your questions, and it does not always end up the way you think. The lecturer has had ideas that seemed fantastic, put lots of work in, and then got the wrong answer or "I don't know". The reverse happens too: something you try "just in case" suddenly makes things great.

> [!warning] Great ideas do not always work in RAG
> Because you never quite know whether the right chunks will be surfaced, intuition is unreliable. Things you are sure will help sometimes do nothing, and throwaway experiments sometimes work wonders.

### The chunking dilemma

Chunking shows why guessing fails. You break each document into pieces and make a vector per piece, on the thinking that a question probably applies to a chunk of a document and not the whole document. Whether that works depends on the question and on the chunk size.

| Chunk size | What goes right | What goes wrong |
|---|---|---|
| Too big | The chunk contains lots of information. | Too many questions are being asked in one place, so a particular question is unlikely to be a close match to the whole chunk. If Maxine's whole HR document is one chunk, the question "who won the IOTY award?" is less likely to be close to her entire history. |
| Too small | The IOTY award sits in a chunk of its own, so the question matches it. | The chunk may lose the heading that carries her name. It may contain only the first name "Maxine", so even when it is selected it is not enough to answer the question. |

Sometimes chunks need to be bigger, sometimes smaller, and sometimes you need more overlap between them. Any of these could improve RAG, and it sounds like alchemy.

### The way out

There is a process for taking this art form and putting science around it: evaluations. The lecturer notes this is a recurring theme with LLMs. Working with them is very experimental and iterative (try this prompt, try that one), which can feel unsatisfying. The cure is to build evals, meaning a quantitative way to measure the performance of your setup. Then you pick a metric as your North Star and keep iterating until it goes up. That gives you a procedure around the alchemy.

---

## 3. The three-step evaluation recipe

```mermaid
flowchart LR
    A["1. Build a golden test set"] --> B["2. Measure retrieval"]
    A --> C["3. Measure answers"]
    B --> D["Change one thing, such as chunk size or encoder"]
    C --> D
    D --> E["Re-run the evals and compare the numbers"]
    E --> D
```

### Step 1 - build the golden data set

Collate and curate a set of questions and answers that become your reference for measuring performance. For a company, that means a set of great prototypical questions about the company. There are many ways to do it. The way used this week, which is common, has three parts per test:

- **A question.**
- **A few keywords** that should appear in the relevant context. This lets you test whether the chunks you surface contain them. For "who won the prestigious IOTY award?", the keywords would be Maxine and Thompson (first and last name) and IOTY. We already know that Maxine makes it into the surfaced chunks, but the last name does not.
- **A reference answer**, which is a perfect answer, such as "Maxine Thompson won the prestigious IOTY award."

### Where the questions come from

- You can write them yourself by looking through your data and deciding "if my system can answer these, I am satisfied". That is where you set the bar.
- A better source is your users. If the system is in production, or you are automating questions that currently arrive as emails and take 24 hours to answer, you already have real end user questions and real expert answers. That is always your best golden data, and you may have lots of it.

### The test set is a living thing

You can add to it over time as you gather more examples. This matters because of a built-in disadvantage: you will be optimizing for this test set, so your system becomes highly dependent on it.

> [!warning] Beware of a test set that does not generalize
> You might solve every test and still fail on a new kind of question. So spend time building the best possible test set, and keep adding to it, particularly whenever you find a problem.

### Step 2 and step 3 - two types of test

1. **Retrieval tests** measure how good you are at retrieving relevant content (metrics in the next section).
2. **Answer tests** compare the answer your RAG system produces from the context with the reference answer you already recorded.

### Trade-offs between the layers of measurement

Retrieval is very much in our control. If it goes down, we know what to look at: which context was surfaced, and how to control it. It is close to a model metric, so a small change to RAG changes the number instantly and you can iterate rapidly (change the chunk size, see what happens). But it is not the ultimate business problem, which is good answers.

Answer quality is slightly less in our control, but more aligned with the end user objective. You need to connect more dots to work out why answers score badly.

Further downstream is end user feedback. When ChatGPT asks which of two answers you prefer, it is collecting training data so it can correct itself later. That is always the best signal, but it is the furthest downstream and the hardest to tie back to the accuracy of your model.

| | Retrieval metrics | Answer quality | End user feedback |
|---|---|---|---|
| Closeness to the model | Very close | Further | Furthest |
| Speed of iteration | Fastest, instant impact | Slower | Slowest |
| Alignment with the business goal | Lower | Higher | Highest |
| Effort to trace a problem back | Easy | More dots to connect | Hardest |

```mermaid
flowchart TD
    R["Retrieval metrics - closest to the model, fastest to iterate"] --> A["Answer quality - closer to the business goal"]
    A --> U["End user feedback - the best signal, hardest to trace back"]
```

In practice you typically measure retrieval and then the accuracy of the answers.

---

## 4. The metrics explained

The lecturer mentions the popular ones, without going deep. People have their favorites, and there are lots of metrics.

| Metric | The question it answers |
|---|---|
| MRR (mean reciprocal rank) | How far up the list was the first relevant chunk? |
| nDCG (normalized discounted cumulative gain) | How well are all the relevant chunks pushed to the top? |
| Recall@K | Across the tests, how often was there relevant context in the top K chunks? |
| Keyword coverage | What share of the expected keywords showed up in the surfaced chunks? |
| Precision | What share of the surfaced chunks had relevant content? |

### MRR (mean reciprocal rank)

Look at how far up the surfaced chunks the first hit (the first relevant content) appears.

| Position of the first hit | Score |
|---|---|
| 1 | 1 |
| 2 | 1/2 |
| 3 | 1/3 |
| 4 | 1/4 |
| 5 | 1/5 |

Then take the average. An MRR of 1 means the first retrieved chunk always has the relevant content, which would be great. The lecturer says MRR is the one to focus on, and knowing it is a good thing.

### nDCG (normalized discounted cumulative gain)

Less common, so the lecturer does not dwell on it. The formula has logs in it, so it is not easy. The idea: it does not only look at the first hit, it looks at all the hits and asks how well they are distributed. Do the relevant chunks tend to be the first few, or do they come lower down? If all the chunks with relevant content are your top few, you score a perfect 1.

### Recall@K

Recall at 3 means: in what percentage of your tests did the top three chunks contain relevant context? If you score 50%, then in half of your test cases the top three chunks had relevant context somewhere in them. Recall at K is the same idea for the top K chunks.

> [!warning] This slide definition was corrected in the notebook
> What the slide describes is actually a simpler metric called Hit Rate, which is similar to recall. The proper definition of Recall@K is in the lab section, [[#7. The lab notebook]].

### Keyword coverage

In our case each test has several keywords, so it is a bit more complicated than plain recall: all the keywords could sit in one chunk, or be spread over different chunks. So you typically use keyword coverage percentage: what percentage of your keywords are covered across the surfaced chunks. It is a slight variation on recall, a recall-style metric.

### Precision

Precision is the other way round: what proportion of the surfaced chunks had relevant content? If K is 5 and precision is 50%, then on average about half of the five chunks had relevant content. You could have a hit in 100% of your test cases and still have 50% precision. With six chunks, it would be three of the six.

Why care? If your concern is wasting the model's time with irrelevant content, or distracting it, then scrutinize precision. But it is not so common in RAG. We do not care too much about some irrelevant content being in there. What we really care about is recall or keyword coverage, ideally with the good stuff high up in the surfaced chunks.

> [!important] What to remember
> The lecturer says the maths is not that important. Do know MRR, know that keyword coverage is obvious and recall-style, and above all hold on to the three-part idea: curate a test set, measure retrieval effectiveness, measure answer quality, and use that as the basis for experimentation.

---

## 5. Building the golden test data

### Think about success, not architecture

> [!important] The hard part is not the framework
> The lecturer says people often focus on architecture questions, such as which RAG framework to use or whether to use LangChain. He suspects it is engineers falling into their comfort zone. It honestly does not matter whether you use LangChain. It only decides whether you use their glue code.
>
> What does matter: how you evaluate success, and whether you have aligned your RAG performance with end business goals. That is the hard part. It may sound more business than technical, but technical people who know the problem are the ones who can connect those dots. That is a superpower.

### The evaluation package

Inside week five there is a whole Python package called `evaluation`, containing the test data, a module to load it, and the evaluation logic.

```mermaid
flowchart TD
    J["Tests JSONL file - 150 rows"] --> L["load_tests"]
    L --> T["List of TestQuestion objects"]
    T --> ER["evaluate_retrieval"]
    T --> EA["evaluate_answer"]
    ER --> M["MRR, nDCG, keyword coverage"]
    EA --> S["Judge scores - accuracy, completeness, relevance"]
    M --> G["Evaluator app built with Gradio"]
    S --> G
```

### The JSONL file

JSONL is a type of JSON file where each line is a well-formed JSON document, but the whole file is not. It is like a JSON list without the square brackets and without the commas at the end of each line. Each line is a dictionary, a JSON object in its own right.

| Format | Shape | Why you would use it |
|---|---|---|
| JSON list | One collection with square brackets and commas. | General purpose. |
| JSONL | One JSON object per line, no brackets, no commas between lines. | Much more convenient for quickly appending extra lines. The lecturer calls it the JSON version of a CSV file, where each line is a row. Very common for test data, and for batch data that we will meet when making batch API calls. |

Each row holds:

| Field | Meaning | Example from the first row |
|---|---|---|
| question | What the user asks. | "Who won the prestigious IOTY award in 2023?" |
| keywords | Words that should surface in the retrieved context. | Maxine, Thompson, IOTY |
| reference_answer | The perfect answer. | Maxine Thompson won the prestigious inaugural Innovator of the Year award in 2023. |
| category | The kind of question, convenient for analysis later. | Direct fact |

> [!note] There is no standard test format
> Hugging Face has a format of its own, but this is just a JSON file, a bit like a CSV file full of testing material. You can use whatever format you want, because you load it with Python.

### Pydantic describes the schema

The test module uses Pydantic. A Python class that subclasses `BaseModel` is a way of describing a JSON schema as a Python object. The course uses Pydantic a lot because it comes up all the time in framework programming. Here, a `TestQuestion` class has the four fields (question, keywords, reference answer, category), and a single `load_tests` function loads every row. It is all boilerplate Python. The payoff is that instead of treating a loaded row as a dictionary and indexing with square brackets, you can use Python attribute names such as `question` and `category`.

### Where do 150 questions come from?

The lecturer wrote the first one and then asked Claude for the rest, a joke at the expense of anyone imagining a hard-working author. LLMs are great at generating synthetic data. You may even have built a synthetic data generator in the Week 3 exercise, in which case you have already made a JSON data set, and you can come back and use that approach to make a test set for your own business.

### The seven categories

Counting the tests per category (the lab does this with `Counter`) shows 70 direct fact questions, 20 temporal and 20 spanning, plus comparative, numerical, relationship and holistic ones.

| Category | What it asks | Example from the lecture | Difficulty for RAG |
|---|---|---|---|
| Direct fact | Look up one fact. | The IOTY award question. | Pretty good. |
| Temporal | Timing questions. | How long someone was somewhere. | Not singled out. |
| Spanning | Needs several documents to answer. | How many employees have a salary above $60,000? | The Achilles heel of RAG, because the answer is not in any one chunk. |
| Comparative | Compare two things. | Who has been around longer, two employees. | Not singled out. |
| Numerical | Numbers. | Whose salary is above a given amount. | Did best of all in the baseline retrieval results. |
| Relationship | How things relate. | Who reports to whom. | Hard, because the answer sits between different chunks. |
| Holistic | A question about everything as a whole, which you only know if you have read lots of the documents. | (no example given) | Also an Achilles heel, because RAG only selects a few chunks at a time. |

> [!note] Few tests, big headaches
> Spanning and holistic have only a small number of questions in the set, but they are two of the areas where RAG struggles most.

### How the evaluation module is built

The `eval` module has two main functions. `evaluate_retrieval` takes one test and works out how good the retrieval was. `evaluate_answer` handles the answer side (next section). The retrieval function calculates three things:

1. **MRR.** For each keyword it takes the reciprocal rank of where it was found (1 divided by the rank: first position gives 1, second gives a half, third gives a third) and averages across all the keywords.
2. **Keyword coverage.** Keywords found divided by total keywords, which says how well the keywords of this test were covered.
3. **nDCG.** The calculation has a log of (i + 2) in the denominator. It is normalized: if the best that could possibly be done is to surface two good chunks, then the metric just wants those two chunks in the first two positions, and the system is not penalized because other chunks lack content. That is what normalizing is about.

---

## 6. LLM as a judge and structured outputs

Retrieval metrics are simple calculations. To judge the answers we need something smarter.

### Why an LLM judge

You have the reference answer and you have the answer your RAG system generated. How do you compare them?

- A word comparison, counting how many words overlap, is a bit janky.
- You could vectorize both and measure similarity.
- The widely used and very easy approach is **LLM as a judge**. You tell another LLM: here is an answer, here is the reference answer, please score the answer compared with the reference. LLMs are very good at this, and it is a relatively easy task for them.

It is recommended to use a stronger LLM as your judge. Today a lightweight one is used because the comparison is simple.

### What the judge scores

You can ask for a single score from 1 to 5, or break it into dimensions. This lab uses accuracy, completeness, relevance, plus free-text feedback.

| Field | What it judges | Example from the lecture |
|---|---|---|
| feedback | A written explanation of the verdict. | "Correctly identifies Maxine but omits Thompson." |
| accuracy | Is the answer right? | Naming Maxine as the winner is accurate. |
| completeness | Does it contain all the needed information? | "Maxine" on its own is not enough. You want to see Maxine Thompson, both names together. |
| relevance | Is everything in it relevant to the question? | Giving the right name and then lots of other stuff about Maxine is penalized for too much extra material. |

To score well on all three, an answer must be right, have all the information and contain nothing irrelevant. Three illustrations of the idea, with paraphrased replies:

> **You:** Who won the prestigious IOTY award in 2023?
>
> **Assistant:** (gives the full name, Maxine Thompson, and nothing else) - accurate, complete and relevant.

> **You:** Who won the prestigious IOTY award in 2023?
>
> **Assistant:** (says only that Maxine won it, with no surname) - accurate but not complete.

> **You:** Who won the prestigious IOTY award in 2023?
>
> **Assistant:** (gives the full name, then lots of extra facts about Maxine unrelated to the question) - accurate and complete but not fully relevant.

### How `evaluate_answer` works

```mermaid
flowchart TD
    Q["Test question"] --> RET["Retrieve context chunks"]
    RET --> AQ["answer_question - the RAG answer function"]
    AQ --> GA["Generated answer"]
    GA --> JUDGE["Judge LLM"]
    Q --> JUDGE
    REF["Reference answer"] --> JUDGE
    JUDGE --> OUT["AnswerEval - feedback, accuracy, completeness, relevance"]
```

1. It calls `answer_question` for the test question. That is the very function written the day before, in the implementation folder, which decides how to answer a question after looking up context. It started as five lines of code and has grown to about ten.
2. It builds a prompt that tells the judge LLM it is an expert evaluator assessing the quality of answers, to evaluate the generated answer by comparing it with the reference answer, and to only give five out of five for perfect answers.
3. The prompt then includes the question, the generated answer and the reference answer, and asks for an evaluation on the dimensions above.
4. The call goes through LiteLLM's `completion` function.

*Preview (not from the lecture): LiteLLM is a Python library that gives one `completion` function for many model providers.*

### Structured outputs

The lecturer asks you to take a leap of faith here: structured outputs are a really powerful technique, used all the time, and they will be covered properly later in the course (the lecturer mentions week eight). Here is the intuition, to plant the seed.

- Normally an LLM replies in any old language. With structured outputs you say: reply in JSON that follows this schema.
- With LiteLLM you do this by passing a Pydantic class as the `response_format`. Here it is a class called `AnswerEval`, a subclass of `BaseModel`, with four fields: feedback, accuracy, completeness and relevance, each with a short description.
- Whatever the model generates must conform to that spec, so you can turn the reply straight into an `AnswerEval` object.
- The lecturer calls it a go-to technique for getting LLMs to produce consistent, high-quality outputs.

### Which judge model, and what does it cost?

| Option | Cost | Notes |
|---|---|---|
| GPT-4.1-nano (used in the lab) | About $0.02 to $0.03 at most for the full set of tests | Nice and cheap, though not super cheap. Does a fine job for this task. |
| GPT-4.1-mini | Roughly $0.10 to $0.15 | Might give more accurate results, and probably slightly more critical ones, because it can think things through. |
| A local Ollama model | Free | Change the model in LiteLLM, or replace the LiteLLM call with a call of your choice. |

*Preview (not from the lecture): Ollama runs open source models locally on your own machine.*

---

## 7. The lab notebook

*Outputs below are abbreviated and the exact wording varies from run to run.*

> [!tip] The notebook's reminder
> The notebook opens with the same message as the lecture: keep in mind how you would evaluate RAG for your business. This is an important part of building an accurate and reliable RAG pipeline, and it applies to many ways of solving business problems with LLMs. People focus on RAG architecture and frameworks, but evaluations matter even more.

### Load the tests

```python
from evaluation import test
```

1. `evaluation` is the Python package (a folder inside the week five directory).
2. `test` is the module inside it that holds the Pydantic test model and the loader.
3. Importing it makes `test.load_tests` available.

```python
tests = test.load_tests()
```

1. Reads the JSONL test file.
2. Turns each line into a `TestQuestion` object with question, keywords, reference answer and category.
3. Stores them all in a list called `tests`.

```python
len(tests)
```

1. Counts the loaded tests.

**Output:** `150`

### Inspect one test

```python
example = tests[0]
print(example.question)
print(example.category)
print(example.reference_answer)
print(example.keywords)
```

1. Picks the first test (index 0) and calls it `example`.
2. Prints each field using Python attribute names. Because Pydantic is used, there is no dictionary indexing with square brackets.

**Output:** `Who won the prestigious IOTY award in 2023? | direct fact | Maxine Thompson won the prestigious inaugural Innovator of the Year award in 2023. | Maxine, Thompson, IOTY`

### Count tests per category

```python
from collections import Counter

count = Counter([t.category for t in tests])
count
```

1. Imports `Counter` from the standard library `collections` module, which counts things up.
2. The list comprehension collects the category of every test.
3. `Counter` tallies how many tests fall in each category, and the last line displays the tally.

**Output:** `Counter({... direct fact: 70, temporal: 20, spanning: 20, ...})` (seven categories in total: direct fact, temporal, spanning, comparative, numerical, relationship, holistic)

### Import the two evaluation functions

```python
from evaluation.eval import evaluate_retrieval, evaluate_answer
```

1. `evaluate_retrieval` calculates the retrieval statistics for one test.
2. `evaluate_answer` runs the full pipeline and uses the LLM judge.

> [!note] The first import is slow
> The lecturer points out that when this import runs it takes its time, so do not worry if it seems stuck for a moment.

### Evaluate retrieval for one test

```python
evaluate_retrieval(example)
```

1. Takes the single IOTY test.
2. Retrieves the relevant context and judges only that retrieved context.
3. Works out where in the ranked chunks the keywords appear, which gives MRR.
4. Computes nDCG over the hits.
5. Counts keywords found out of the total and gives keyword coverage.
6. It is very fast, because it only retrieves and calculates, with no LLM call.

**Output:** `MRR and nDCG on the low side | keywords found: 2 of 3 | keyword coverage: two thirds`

Read the result like this. The chunk containing "Maxine" was surfaced, but it did not include the last name and it was not particularly high up. That is exactly the too-small-chunk problem from [[#2. Why RAG needs evaluations]]. The MRR says the important chunk was further down, the nDCG is fairly low because the two keywords found were found lower down, and two out of three keywords gives a coverage of two thirds.

### A correction to Recall@K

The notebook contains a markdown cell correcting the slide.

> [!warning] Correction - Recall@K versus Hit Rate
> Thanks to student Yulia G. for spotting this gaffe.
>
> On one slide, Recall was defined as the proportion of tests where relevant context was surfaced. That is actually a simpler metric called **Hit Rate**, which is similar to recall. People often use Hit Rate loosely instead of Recall with RAG, as the slide does, because only one relevant chunk is needed to answer the question.
>
> The right definition of Recall@K for a single test is the number of relevant chunks found in the top K, divided by the total number of relevant chunks. If a test has 5 relevant chunks and 3 are surfaced, its recall is 3/5.
>
> For a complete test set, Recall is the average across the tests. This equals Hit Rate when each test has exactly one relevant chunk.

A worked example from the notebook: suppose 50% of your tests surfaced 1 relevant chunk.

| Situation | Hit Rate | Recall |
|---|---|---|
| Only 1 relevant chunk could be surfaced | 50% | 50% |
| 2 chunks could have been surfaced | 50% | 25% |

### Evaluate an answer with the LLM judge

```python
eval, answer, chunks = evaluate_answer(example)
```

1. Runs the RAG retrieval for the example question.
2. Calls the answer function from the implementation to generate an answer from the context.
3. Sends the question, generated answer and reference answer to the judge LLM, which replies with structured output.
4. Returns three values, named `eval` (the judge's verdict), `answer` (the generated answer) and `chunks` (the context chunks involved).

```python
eval
```

1. Displays the `AnswerEval` object with its four fields.

**Output:** `AnswerEval(feedback='... identifies Maxine as the winner and mentions the IOTY award, but omits Thompson's full name ...', accuracy=5, completeness=..., relevance=5)`

```python
print(eval.feedback)
print(eval.accuracy)
print(eval.completeness)
print(eval.relevance)
```

1. Prints the four fields one by one, using attribute names again.

**Output:** `feedback: correctly identifies Maxine as the winner and mentions the IOTY award, but omits the surname Thompson | accuracy: 5 | completeness: below 5 | relevance: 5`

Reading the verdict: the answer is accurate, and everything in it is relevant. Completeness drops below five because "Thompson" is missing, and the prompt tells the judge to give five only for perfect answers. To score 5, 5, 5 the answer would have needed the last name too. It is still a good score, and it makes total sense.

---

## 8. Running the evaluator app and setting a baseline

### The Evaluator app

The `Evaluator` class is "the business", the place where the work happens. It is a Gradio app, and the lecturer does not walk through the code because he did not write it. He asked Claude to write it.

> [!tip] A good use of an LLM
> LLMs can be painful with some things, data science in particular. But if the business logic already exists (here, the `eval` module) and you can describe the interface, they are amazing at churning out a Gradio app. As long as you proofread it and tweak it, you are in great shape.

To run it, go into week five and run `uv run evaluator.py`. Zoom the browser out so everything fits on one screen. The app has two panes: one button runs the retrieval evaluation, and one runs the answer evaluation.

### Retrieval baseline

Pressing the retrieval button is pretty quick. The results:

| Metric | Baseline value |
|---|---|
| MRR | 0.7298 |
| nDCG | 0.7387 |
| Keyword coverage | Just above 80% (83.8% as quoted in the final lecture) |
| Tests run | 150 (one per row of the JSONL file) |

The app also draws a bar chart of performance for each of the seven categories.

| Category | Baseline retrieval result |
|---|---|
| Spanning | Worst. |
| Relationship, spanning and holistic | All did kind of badly. These are the difficult ones. Relationship is hard because the answer is between two different chunks. |
| Holistic | The lecturer was surprised it did not do too terribly, since it is very difficult. |
| Direct fact | Pretty good. |
| Numerical | Best of all. |

The results are colored with thresholds the lecturer chose arbitrarily, as a target to shoot for: red at the low end (around 70%), yellow from about 80% and green from about 90%.

> [!note] There is no universal good number
> The right number depends on your business problem and on what would be acceptable to you. You do some experiments to learn what good looks like for your problem, then make sure you reach the bar your business sets. It is not the case that MRR should always be 0.9.

### Answer baseline

Setting bars for retrieval is a bit abstract. What is not abstract is evaluating the actual answers. This run is not super fast, and the lecturer goes offline for a minute while it completes.

| Metric | Baseline value | Comment |
|---|---|---|
| Accuracy | 3.99 | Fell into the red territory. |
| Completeness | 3.85 | Not great either. |
| Relevance | 4.57 (as quoted in the final lecture) | Fine. The model did not give irrelevant information, which is what you would expect. |

On the per-category chart, holistic was where it really struggled and spanning did not do great either. Numerical was again one of the best.

> [!note] Why the answer evaluation is slow, and how to speed it up
> The lecturer built a multithreaded version that ran everything in parallel, but kept the course version simple because the aim is not to teach multithreading or async. If you want speed, make it async if you know how, or use multiprocessing with a Pool. It is not necessary. You just wait a minute.

### Write the numbers down

There is plenty of room for growth, and now we have something to shoot for. The lecturer asks you to write down two numbers: **MRR 0.7298** and **accuracy 3.99**. Take notes or a screenshot, run the evaluator yourself, and expect slightly different results each time, since the LLM parts always vary a little.

These numbers replace feelings. Earlier, when we looked at vector spaces, we got a sense that one encoder looked prettier, with things clustered more neatly, but that did not necessarily mean something meaningful. Now a change of strategy, such as the chunking strategy, shows up as a number and gives a quantitative way of knowing we did better.

> [!important] Be excited by the right thing
> The charts and the fancy UI are the least valuable part. The UI is about half an hour with Claude Code, and observability tools can do this kind of thing too. MRR is an easy calculation. The value is in the golden test set: digging into the data, building it, checking it, and making sure it is representative and aligned with business expectations. The questions and answers might even be collected from real business users. Spending time curating that test set is where the value is.

---

## 9. Experiment 1 - chunk size

### How the experiments work

For all the experiments you live in the implementation folder, because you only change either the ingest approach or the answer approach, then rerun the evaluation.

```mermaid
flowchart TD
    A["Edit ingest or answer"] --> B["Run ingest.py to rebuild the vectors"]
    B --> C["Quit the old evaluator app and start a new one"]
    C --> D["Run the evaluation"]
    D --> E["Write down the numbers"]
    E --> A
```

The commands: go to the implementation folder and run `uv run ingest.py` (this re-ingests and rebuilds the vectors), then go up to week five and run `uv run evaluator.py`.

> [!warning] Restart the app after re-ingesting
> Because the database was regenerated, the old Gradio app must be quit and a new one launched. Otherwise you are not looking at the new vectors.

### Keep the context budget the same

The default is a chunk size of about 1000 characters and five chunks surfaced (the retrieval K is 5, set where the retriever is invoked in `answer.py`). If you shrink the chunks, it is only fair to surface more of them, otherwise there is less context overall. The lecturer varies chunk size and K together so that roughly the same amount of context is used every time: apples to apples.

| Setup | Chunk size | Chunks surfaced (K) | Context in characters | Vectors in the store | MRR |
|---|---|---|---|---|---|
| Baseline | about 1000 | 5 | about 5,000 | 400-something | 0.7298 |
| Smaller chunks | 500 | 10 | about 5,000 | 970 | 0.7604 (see note) |
| Bigger chunks | 1667 | 3 | about 5,000 | about 235 | 0.7475 |

The 0.7604 figure is what the lecturer calls the best so far when starting the embedding tests, so it is the result of the 500 character setup.

### Smaller chunks (500 characters, K of 10)

1. Change the chunk size to 500 in ingest and the retrieval K to 10 in answer.
2. Run ingest. Twice as many chunks were expected, so 800 or 900 vectors. With overlap, there should be more than double, and the result was 970 vectors.
3. Rerun the evaluator against the baseline MRR of 0.7298.

Result: smaller chunks did better. MRR and all three metrics improved, and keyword coverage went right into the green. The lecturer keeps a note tab with the results and tells you to do the same: if we are going to be scientific, we might as well be scientific.

### Bigger chunks (1667 characters, K of 3)

The lecturer does not simply double to 2000. A chunk size of 1667 with K of 3 uses the same context (3 times 1667 is about 5000), so it stays a fair comparison.

1. Change the chunk size to 1667 and the retrieval K to 3.
2. Rerun ingest, expecting far fewer vectors (about 235).
3. Launch a fresh evaluator and run.

Result: the lecturer expected worse and got slightly better. MRR is 0.7475, better than the 1000 character baseline. So a bigger chunk size beats 1000, and 500 beats both.

> [!important] Change one thing at a time
> There are clearly more experiments to run here, and you can get better numbers by continuing. Keep all things equal: roughly the same amount of information in the context window, so that you vary only one parameter. If you are willing to put more into the context window, that changes the picture.

---

## 10. Experiment 2 - a markdown splitter

Now a different kind of chunking strategy. One reason people love LangChain, and the lecturer sees why, is that it is "batteries included" with lots of useful parts, among them many splitters that divide up your chunks in different ways. Our knowledge base is made of markdown documents, and there is indeed a splitter designed for them. There are actually two: a markdown text splitter that just figures it out, and a markdown header text splitter where you specify how it splits.

1. Comment out the recursive character text splitter line and use the markdown text splitter instead. No further configuration was needed.
2. Keep K at 3, because these are clearly bigger chunks, to stay roughly apples to apples.
3. Run ingest. It produced 109 vectors.
4. Rerun the evaluator.

Result: MRR of 0.738. That beats the original 0.7298 (simple character splitting at 1000), but it is worse than both the 500 and 1667 character results.

> [!warning] A fancier splitter is not automatically better
> The lecturer does not know exactly why, but suspects that when you split on headings only, the chunks are way too big, so performance suffers. It is still nice to know the markdown splitter exists should you wish to use it.

---

## 11. Experiment 3 - embedding models

First everything is reset to the best configuration so far: chunk size 500 with the recursive character text splitter. Now the encoder changes. So far the embedding model is the Hugging Face model all-MiniLM-L6-v2. Next come OpenAI embeddings.

### Switching to OpenAI embeddings (small)

1. Import OpenAI embeddings, create the embeddings object with the text-embedding-3-small model, and comment out the old line, in the ingest file.
2. Make the same change in the answer file, so both sides use the same embeddings. Check the import is there too.
3. Run ingest again. The vectors now have about 1500 dimensions.
4. Run the evaluator. It takes a little longer than with the Hugging Face model, because the vectors are being computed through OpenAI, but it is still pretty fast.

> [!warning] Two gotchas
> 1. Create the OpenAI embeddings object after your `.env` file has been loaded, so that the OpenAI key is set up.
> 2. The embedding model must be changed in both places, ingest and answer.

Result: MRR of 0.7849, beating the previous best of 0.7604. The lecturer finds it satisfying that something as abstract as the embedding model behind the scenes can now be shown, quantitatively, to give a better outcome. Remember his warning, though: things you expect to make the biggest difference often make little. Who is to say? Here it did help.

### Switching to the large model

1. Change the word "small" to "large" in the two places, ingest and answer.
2. Quit the evaluator, rerun ingest. The store holds 970 vectors with about 3000 dimensions each.
3. Run the evaluator again. It is a bit slower than with the Hugging Face model, but still fine.

Result: MRR of 0.7903, beating 0.7849. The lecturer's comment: the number is a lot better, and a long way from the starting 0.7298.

---

## 12. Final results

### The MRR journey

| Step | What changed | MRR |
|---|---|---|
| Baseline | Chunk size about 1000, MiniLM embeddings | 0.7298 |
| Bigger chunks | 1667 characters, K of 3 | 0.7475 |
| Markdown splitter | Markdown text splitter, K of 3 | 0.738 |
| Smaller chunks | 500 characters, K of 10 | 0.7604 |
| OpenAI small embeddings | On top of the 500 character setup | 0.7849 |
| OpenAI large embeddings | On top of the 500 character setup | 0.7903 |

### Full evaluation, before and after

The lecturer then runs the full evaluation, including the LLM judge, to see whether the better MRR helps the answers. It does, on every dimension.

| Metric | Start | End |
|---|---|---|
| MRR | 0.7298 | 0.7903 |
| nDCG | 0.7387 | Improved (value not stated in the lecture) |
| Keyword coverage | 83.8% | 92.5% (in the green) |
| Accuracy | 3.99 (slightly in the red) | 4.21 |
| Completeness | 3.85 | 4.05 |
| Relevance | 4.57 | 4.71 (the least important, but a nice uptick) |

What gave the improvement: experimenting with chunk sizes (picking the best, 500) and with three different encoder models. The surprising winner is the most expensive and juiciest option, the one with the most dimensions, the heftiest encoder. It is still very cheap for such a small number of documents. It retrieved the most accurate context and produced the most accurate answers in the tests.

---

## 13. Things to try yourself

These are the experiments, exercises and suggestions the lecturer makes across the day.

1. Run the evaluator yourself, write down MRR 0.7298 and accuracy 3.99 (or screenshot them), and expect small differences from run to run.
2. Build a golden test set for your own business. Use real user questions and expert answers if you have them, and reuse the synthetic data generator exercise from Week 3 if you built one.
3. Keep adding to the test set, especially when you find a failure.
4. Try more chunk sizes, keeping the amount of context constant by adjusting K.
5. Try the markdown header text splitter, the second markdown splitter, where you specify how to split.
6. Swap the judge model. Use a local Ollama model to make it free, or GPT-4.1-mini for a probably more critical judge.
7. Parallelize the answer evaluation with async code or multiprocessing with a Pool.
8. Do many more experiments. The lecturer finds this stuff fascinating, and says experiments are what engineering is all about.

---

## 14. Key takeaways

1. RAG is a hack: an encoder and vector similarity used to guess which chunks matter. It is empirical, so you cannot rely on intuition about what will help.
2. Evaluations put science around the alchemy. Pick a metric as your North Star and iterate until it goes up.
3. The golden test set (questions, keywords, reference answers) is the real asset. Curate it carefully, prefer real user questions, and keep adding to it so you do not overfit.
4. Measure retrieval and answers. Retrieval metrics are fast to iterate on and close to the model. Answer metrics are closer to the business goal. End user feedback is best and furthest downstream.
5. Know MRR, nDCG, keyword coverage, recall and precision, but do not get bogged down. MRR and keyword coverage matter most. Recall@K properly means relevant chunks found divided by total relevant chunks, and the slide version is really Hit Rate.
6. LLM as a judge with structured outputs gives a score for accuracy, completeness and relevance, and written feedback.
7. Per-category results reveal where RAG is weak. Spanning, holistic and relationship questions are the hardest.
8. When experimenting, change one thing at a time and keep the context budget equal.
9. Results can surprise you: bigger chunks beat the baseline, the markdown splitter did not beat smaller chunks, and the largest embedding model won.
10. Do not obsess over the architecture or framework. Focus on how you measure success and how it connects to business goals.

---

## 15. What comes next

The next lecture unveils a ton of pro techniques. There is practically a cottage industry of ways to take RAG further, and you will try many of them hands on, including reranking and query pre-processing, to drive better RAG performance. That completes week five, and by the end of it, the lecturer promises, you will be a RAG pro.

---

## 16. Glossary

| Term | Meaning |
|---|---|
| Evals | Evaluations. Quantitative measurements that put scientific rigor around building with LLMs. |
| North Star metric | The one number you decide to push up while iterating. |
| Golden data set | The curated test set of questions, keywords and reference answers that you measure against. |
| Reference answer | The perfect answer recorded for a test question. |
| Keywords | Words that should appear in the retrieved context for a test. |
| JSONL | A file with one well-formed JSON object per line. Easy to append to, like a JSON version of a CSV. |
| Pydantic / BaseModel | A way to describe a JSON schema as a Python class by subclassing `BaseModel`. |
| TestQuestion | The Pydantic class holding question, keywords, reference answer and category. |
| Retrieval evaluation | Measuring how good the surfaced chunks are. |
| Answer evaluation | Measuring how good the final generated answer is, by comparing with the reference answer. |
| MRR | Mean reciprocal rank. 1 divided by the rank of the first hit, averaged. 1 is best. |
| nDCG | Normalized discounted cumulative gain. How well all the relevant chunks are pushed to the top, normalized so you are not penalized for chunks that cannot be good. |
| Recall@K | Relevant chunks found in the top K divided by the total number of relevant chunks, averaged over tests. |
| Hit Rate | The share of tests with relevant context in the top K. Often used loosely in place of recall in RAG. |
| Keyword coverage | Keywords found divided by total keywords. A recall-style metric. |
| Precision | The share of surfaced chunks that contain relevant content. |
| LLM as a judge | Asking an LLM to score an answer against the reference answer. |
| Structured outputs | Forcing an LLM to reply in JSON that follows a schema, here passed as a Pydantic class. |
| AnswerEval | The Pydantic class with feedback, accuracy, completeness and relevance. |
| LiteLLM | The library whose `completion` function is used to call LLMs. |
| Ollama | A way to run models locally, offered as a free judge option. |
| Chunk size | How many characters go in each chunk of a document. |
| Retrieval K | How many chunks are surfaced for each question. |
| Ingest | The step that splits documents, embeds them and fills the vector store. Rerun after changing chunking or embeddings. |
| Embedding model (encoder) | The model that turns chunks and questions into vectors. |
| Spanning question | A question needing information from multiple documents. An Achilles heel of RAG. |
| Holistic question | A question about the whole knowledge base. Another Achilles heel of RAG. |
| Whack-a-mole | Fixing one RAG problem only to have another pop up elsewhere. |
| Evaluator | The Gradio app that runs the retrieval and answer evaluations. |