---
title: "Transformers, Tokens and the Illusion of Memory — Week 1 Day 4"
aliases:
  - "Day 4 Explained"
  - "Transformers and Tokens Day 4"
tags:
  - ai-course
  - week-1
  - transformers
  - tokens
  - llm-foundations
---

# Transformers, Tokens and the Illusion of Memory — Week 1 Day 4

> [!summary]
> Day 4 is the foundations day: the story of the transformer, what tokens and parameters really are, context windows and API costs — plus a hands-on lab that tokenizes text with `tiktoken` and exposes the trick behind an LLM's "memory": every call is stateless, and we replay the entire conversation each time.

## What today is

The goals of the day, in the lecturer's framing:

- Be able to talk about how transformers took over data science, and about the hot topics: agentic AI, context engineering, agent loops.
- Understand the basics that everything else rests on: tokens, context windows, parameters, API costs.
- Get hands-on: tokenize text in code, and see the "illusion of memory" demonstrated live.
- Even if you already know this material, the lecturer aims to sprinkle in something new for the pros too.

## Map of this note

- [[#What today is]]
- [[#1. Outsmart results and rankings]]
- [[#2. GPT and the story of the transformer]]
- [[#3. The world reacts and emergent intelligence]]
- [[#4. From prompt engineering to agentic AI]]
- [[#5. Parameters and the two kinds of scaling]]
- [[#6. Tokens — the middle ground]]
- [[#7. Lab — tokenizing with code]]
- [[#8. Lab — the illusion of memory]]
- [[#9. Context windows]]
- [[#10. API costs]]
- [[#Key takeaways]]
- [[#What comes next]]
- [[#Glossary]]

## 1. Outsmart results and rankings

Before the theory, the lecturer reveals the results of the class competition: Outsmart, a game where frontier models play characters against each other.

Results of the run shown in the lecture:

| Rank | Character | Model behind it | Note |
|---|---|---|---|
| 1 | Charlie | Grok | Won with a score of 14; a close race |
| 2 | OSS | GPT-OSS | Second place |
| 3 | — | GPT-5 | Third place |
| 4 | Drew | Claude Sonnet | Last; "quite wordy about it" |

Grok — "one of the more devious of the models" — triumphed this time. For a while Drew was actually winning, but then the others ganged up on Drew.

The rankings page (also linked from the main site) has a **Calculate Rankings** button. More than 2,000 games have been played there. Grok sits at the top — but it has only played 3 games and won all 3.

> [!warning] Small samples mislead
> Only trust rankings for models with many games played. Claude 3.5 Sonnet has played the most games and is the one that really rose to the surface as strongest on the public site.

Ways to go further, straight from the lecture:

- Run the game yourself to get insight into how the models behave.
- Read the repo (the code) and the lecturer's blog post on how it was written and the tactics involved.
- Make your own variant of the game.
- Run it locally with any models you wish — use it as a chance to learn about models.

## 2. GPT and the story of the transformer

**GPT** decodes as:

| Letter | Meaning | What it says |
|---|---|---|
| G | Generative | Generates tokens — predicts what comes next after a sequence of inputs |
| P | Pre-trained | Trained on tons of data scraped from the internet and other sources (controversially) |
| T | Transformer | The architecture underneath |

The lecturer's teaching approach: theory through practice, not a theory dump up front. Internals like decoders and self-attention layers arrive gradually over the coming weeks, as working Python code. Today is the story and the intuition.

### The 2017 paper

It starts in 2017, when Google scientists published **"Attention Is All You Need"** (linked in the resources — the lecturer recommends looking at it even if it does not make sense initially). The title follows a series of papers named "X is all you need".

> [!note] They did not know what they had found
> It is evident from the paper that the authors did not realize what an extraordinary discovery they were making, or how it would change the years ahead. They thought it was a bit of an optimization.

### From statistics to deep learning

- **Traditional data science**: mostly statistical models that predict an outcome from parameters (controls), learned by looking at lots of example data. Example: predicting a loan applicant's credit score from ~20–30 factors, by comparing against real-world data of people with those factors and their known scores.
- **1950s idea — neural networks**: a special kind of data science model loosely (only loosely) inspired by the human mind. Instead of one statistical program, many small algorithms ("artificial neurons") connected together, a nod to connected real neurons. Very effective at learning patterns and making predictions.
- **A checkered history**: neural networks went in and out of vogue. The breakthroughs were mostly about working with larger networks that could absorb more training data and detect patterns more deeply — hence **deep** neural networks / **deep learning**: neurons stacked in layers on layers; the deeper the stack, the more "intelligent" the network.

### What the transformer changed

An **architecture** is just the approach used to connect the neurons together. The 2017 architecture was especially good at handling **sequences** of inputs and looking back over them to figure out which parts matter — via a layer called **self-attention**.

That "what should I pay attention to?" layer was a huge step forward: much bigger networks, much bigger datasets, less time, better scaling.

| Era | Model | The lecturer's take |
|---|---|---|
| 2018 | GPT-1 (OpenAI, then small and almost unheard of) | Okay, quite basic |
| 2019 | GPT-2 | When the lecturer first really noticed |
| 2020 | GPT-3 | "This is something huge" — a long argument with the lecturer's dad, who said "it's just statistics" |
| 2022 | ChatGPT (GPT-3.5 + RLHF) | Caught everyone off guard, even industry practitioners |
| 2023 | GPT-4 | "Whoa" |
| Then | GPT-4o | The multimodal version |
| Now | GPT-5 and beyond | "Maybe you're on GPT-6" — the rest is history |

*One-line preview: RLHF (reinforcement learning from human feedback) — training the model on chat-style exchanges (system prompt, user prompt, response) so it works as a chat assistant rather than just extending text.*

### Efficiency, not magic

> [!important] The transformer is an optimization, not a law of nature
> There is nothing super fundamental about the transformer that means GPT-5 or Claude 4.5 Sonnet could not exist without it. It is a really clever efficiency play: scale, more data, more parameters, trained faster and cheaper. Without it we might have arrived later, and API costs might be 10–100 times higher.

Alternatives exist — **state space architectures** and **hybrid architectures**. Many are roughly on par with the transformer, but none has yet proven definitively superior, so the transformer remains the predominant LLM architecture.

### What came before: the LSTM

Before transformers, the workhorse was the **LSTM** (long short-term memory), a type of **recurrent neural network (RNN)**.

| | LSTM (RNN) | Transformer |
|---|---|---|
| Sequence understanding | Many think it is actually more powerful — deeper grasp of relationships in a sequence | A simplification; drops some of the clever machinery |
| Processing | Step by step; each output feeds the next | Attention looks across the sequence at once |
| Parallelization | Very hard — slow, complicated training | Highly parallel — scales far better |
| Verdict | Theoretically appealing | The parallelism gains far outweighed the simplification |

That is the meaning of the paper's title: you do not need all the clever recurrent stuff — attention alone is good enough, and because it scales and parallelizes so much better, it gets much further. The results speak for themselves.

## 3. The world reacts and emergent intelligence

In 2023 the reaction came in two waves:

1. **Astonishment.** Transformers were everywhere, in all the papers; the lecturer's friends started asking "what's a transformer?" — surreal for someone whose day job it was.
2. **Backlash.** Famously, the **"stochastic parrots"** paper by prominent scientists warned that people were treating simple statistical models — "predictive text on steroids" — as if their most-likely next words were truth. Worth reading to sense what people were thinking at the time; the lecturer notes it did not age well.

The genuinely surprising part, which still perplexes even experts inside the frontier labs:

- It is **not** surprising that we can predict realistic-looking text from an input sequence.
- It **is** surprising that, as a by-product, the predicted tokens so often happen to be **true**. Give it a math problem and you expect plausible-sounding answer-shaped words — you do not expect the actual correct answer.

We understand the mechanics — the statistics and the numbers — but not fully **why** it works so well.

> [!important] Emergent intelligence
> With enough scale — enough of these little algorithms hooked together — the model produces not just plausible tokens but accurate, intelligent-looking ones: it imitates an intelligent response very accurately. Why this emerges is still something of a mystery.

## 4. From prompt engineering to agentic AI

The innovations of the last few years, in order:

**Prompt engineering.** For a while "prompt engineer" was a real job commanding a high six-figure salary. It came and went as a profession: now we are all prompt engineers — giving context, background, style. Sorry, prompt engineers.

**Copilots.** These came and stayed: Microsoft Copilot, GitHub Copilot. The big moment was realizing humans and LLMs can operate collaboratively — on documents and similar work — both automating manual tasks and enriching the work by going hand in hand with an LLM.

**Context engineering.** The evolution of prompt engineering: thinking broadly about **all** the information you give an LLM to set it up for success — business-specific commercial information stitched into the prompt in a compelling way, plus **tools** (next week's topic). It sounds fancy; it is not.

- Example: if customers ask about ticket prices to different destinations, those prices must be in the input sequence, so the predicted tokens include the right prices. That is fundamentally what context engineering is.

**Agentic AI.** Surely the hottest topic in AI right now (the lecturer has a whole companion course on it). Two common definitions:

| Definition | What it means |
|---|---|
| LLM controls the workflow | An LLM figures out what happens next — potentially calling other LLMs, using tools or your own functionality |
| LLM in a loop | An LLM called repeatedly, with access to tools that let it take actions |

```mermaid
flowchart LR
    A["Input sequence"] --> B["LLM"]
    B --> C["Output tokens: next action"]
    C --> D["Tool call"]
    D -->|"result appended to input"| A
```

If you have used Claude Code, you have seen this front and center: the to-do list it plans, then ticks off item by item — just a series of LLM calls carrying out each action.

**Autonomy.** People love this word with agentic AI: the LLM as master of its own destiny. It sounds like voodoo, but it is still just input sequence in, output sequence out — except the output can include instructions about what to do next. When predicted tokens say "this is what I want to do next", that is, in a way, autonomous. That is the sign you are working with agentic AI.

Examples already seen: Claude Code, and the GPT agent demo that found an evening reservation for banoffee pie. The class builds agents in the final week.

## 5. Parameters and the two kinds of scaling

**Parameters** are the learned knobs of a model. In traditional machine learning there were 20–200 of them (e.g. creditworthiness from 20–30 factors). Then came the explosion:

| Model | Parameters |
|---|---|
| GPT-1 | 117 million |
| GPT-2 | 1.5 billion |
| GPT-3 | 175 billion |
| GPT-4 | 1.76 trillion |
| Latest frontier models | Undisclosed — probably tens of trillions |

The lecturer remembers seeing GPT-1's 117 million and thinking "I can't imagine we're ever going to need a model bigger than this." A bit wrong there.

Two nuances:

- Parameter counts have actually come **down** somewhat: we are much better at packing information into fewer parameters. The smallest Gemma is 270 million — smaller than GPT-2, yet way more powerful.
- As a general rule, **more parameters means more intelligence**: more training information absorbed into the network.

Model families are size tiers (labs are not explicit, but this is everybody's understanding, and it is reflected in the prices — which are basically the compute cost of calculating all those parameters):

| Family | Small | Medium | Large |
|---|---|---|---|
| GPT-5 | nano | mini | GPT-5 |
| Claude | Haiku | Sonnet | Opus |

### Two orthogonal ways to get more out of a model

| | Training-time scaling | Inference-time scaling |
|---|---|---|
| When | While training | While running the trained model (inference) |
| How | Bigger model, more parameters, more training data, more training cost | Tricks at run time |
| Examples | The parameter table above | Reasoning: generate tokens describing how to answer first (even the janky trick of shoving "wait" in to make it think more); richer input: put the ticket prices in the prompt, as in RAG |
| Trend | The old story: bigger is better | Took off in the last year or so; RAG two years ago, reasoning techniques since |

*One-line preview: RAG (retrieval-augmented generation) — pulling relevant data into the input at inference time; covered later in the course.*

You can do **both** — they are parallel, orthogonal tracks, and the course shows real examples of each.

**Chinchilla scaling laws** (a few years old, less discussed now): the number of parameters is roughly proportional to how much training data the model can successfully absorb. More parameters, beefier model, more trainable data.

### Open-source models on the scale

The lecturer's chart is **logarithmic**: each tick is 10x the previous (1B, 10B, 100B — not 1, 2, 3).

| Model | Parameters | Note |
|---|---|---|
| Gemma (smallest) | 270 million | Smaller than GPT-2, far more powerful |
| Llama 3.2 | 3 billion | The yellow dot, just above GPT-2 |
| Llama 3.1 | 8 billion | Smaller version number, bigger model — outperforms 3.2 |
| Llama 3.3 | (spoken figure garbled in the transcript) | Larger again |
| Llama 4 | ~245 billion (common variant) | Multimodal, comes in several varieties |
| GPT-OSS | 20 billion / 120 billion | The 120B one played Outsmart |
| DeepSeek | 671 billion | Biggest on the chart |

Most of these big models are **mixture of experts**: they contain many smaller models inside, activated based on the question asked. Take a moment to marvel at the scale — and check the lecturer's parameter videos in the resources if you want more.

## 6. Tokens — the middle ground

How should text be fed into a neural network? Three approaches were tried:

| Approach | Vocabulary | Problem |
|---|---|---|
| Character by character | ~100 (upper, lower, punctuation) — small, memory-efficient | Too much left to the network: it must learn both how characters form words and what words mean |
| Word by word | Explodes — all of language plus proper nouns and place names | Rare words had to be dropped from the vocab, leaving gaps; we put up with this for a long time |
| **Tokens** (chunks) | Constrained, limited set | The efficient compromise: a chunk may be a word, a fragment, or even two common words; can fall back to character level when needed |

Tokens let fragments carry meaning, with a nice extra property: **word stems**. One common chunk followed by different endings mirrors how we actually spell and construct words, so the network captures meaning faster. Like the transformer itself, tokens are not fundamental — characters or huge word dictionaries could have worked — they are simply an efficient compromise that learns fast.

> [!warning] Token IDs are not vectors
> The very first input to the network is the **token ID** — the number of that token in the vocabulary. Vectors are different and come further down inside the network; they are covered later. Do not confuse the two.

### The tokenizer UI

Try it at **platform.openai.com/tokenizer**. There is a model picker because different models made slightly different tokenization decisions during training.

> [!note] Do not shop for models by tokenizer
> The differences do not matter much — it is not worth picking a model for token efficiency. If you are investigating tokens, just pick the model you are interested in.

**Example 1 — common words:** "An important sentence for my class of AI engineers" — 50 characters, 9 tokens. Every word gets its own token.

The subtle point: the coloring includes the **space before each word**. The token is not just "important" — it also encodes "beginning of word". So "unimportant" would not contain that token: it might be "un" plus a different "important" token **without** the leading space. Start-of-word tokens and mid-word fragment tokens are different.

**Example 2 — rarer words:** "An exquisitely handcrafted quip for my masterers of LLM witchcraft" (yes, "masterers" is invented) — 66 characters, 18 tokens:

| Word | Split | Why it is interesting |
|---|---|---|
| exquisitely | several fragments | Uncommon word, so multiple pieces |
| handcrafted | hand + crafted | "crafted" has no leading space — a word-ending fragment recognized wherever it appears |
| quip | two fragments | Less common word |
| for, my | own tokens | Common words |
| masterers | master + ers | "master" the verb, "ers" the doer — mirrors the word's construction |
| LLM | two tokens | Insanely common now, but not when the tokenizer was built |
| witchcraft | witch + craft | Compound pieces carry meaning |

None of this is required — it just trains faster and captures meaning quicker when the pieces resemble how words are built.

**Example 3 — numbers:** "Edna's fave number is 3.141592653589793". The digits are split into **three-digit chunks**: GPT's vocabulary contains a separate token for every possible three-digit number (1,000 tokens).

A historical curiosity: early GPTs aced three-digit arithmetic but floundered on four digits — because four digits split across multiple tokens instead of matching a single trained token. People joked that when the AI overlords come for us, we will stump them with a four-digit sum. Unfortunately for us, they now handle those easily.

### Rules of thumb

| Rule | Value |
|---|---|
| Characters per token | ~4 |
| Words per token | ~0.75 (1,000 tokens ≈ 750 words) |
| Complete works of Shakespeare | ~900,000 words ≈ 1.2 million tokens |
| "Cost per million tokens" | Roughly the cost of processing all of Shakespeare |

> [!warning] The ratio degrades for code and math
> These rules hold for common English. Math, scientific terms and code (obscure variable names, dense syntax) use many more tokens — closer to one token per character, though always a bit more efficient. Paste some code into the tokenizer to feel it.

The pipeline end to end:

```mermaid
flowchart LR
    A["Text"] --> B["Tokenizer"]
    B --> C["Token IDs"]
    C --> D["LLM (transformer)"]
    D --> E["Next token"]
    E -->|"appended, whole input re-fed"| C
```

> [!tip] Suggested experiments
> Even if you are a pro: mess around in the tokenizer UI; try code; and hunt for words with very small and very large token IDs. Not relevant to anything — just fun, and it builds a gut feel.

## 7. Lab — tokenizing with code

*Outputs in both lab sections are abbreviated, and exact wording will vary.*

Setup: open the day 4 notebook, click **Select Kernel** (top right) → **Python Environments** → **.venv**.

**Cell 1 — encode text into token IDs**

```python
import tiktoken

# gpt-6-luna isn't in tiktoken yet, so we use the encoding of recent OpenAI models
encoding = tiktoken.get_encoding("o200k_base")
tokens = encoding.encode("Hi my name is Ed and I like banoffee pie")
tokens
```

Step by step:

1. Import `tiktoken`, the tokenizer library.
2. Get an encoding — the text-to-token mapping used by recent OpenAI models.
3. `encode` breaks the sentence into chunks and looks up each chunk's ID in the vocabulary.
4. This is **not** an API call — nothing goes to the cloud; it is a local lookup of a mapping.

**Output:** `[12194, ...]`

**Cell 2 — decode each ID back to its fragment**

```python
for token_id in tokens:
    token_text = encoding.decode([token_id])
    print(f"{token_id} = {token_text}")
```

Step by step:

1. Loop over the IDs from cell 1.
2. `decode([token_id])` turns a single ID back into the text fragment it represents.
3. Print the pairing to see exactly how the sentence was chopped up.

**Output:** `12194 = Hi ... 6117 =  Ed ... 26458 = offee ...`

What the lecture points out in these results:

- "Hi" is token 12194, and "Ed" gets its own token — number 6117, no less.
- "banoffee" does **not** get its own token: it splits into "ban" + "offee", with "offee" at 26458.
- A smaller ID means higher up in the vocabulary — one of the earlier, more primary words. The lecturer is not sure it means very much, but it is fun to guess which words sit high in the vocab.

**Cell 3 — decode a specific ID**

```python
encoding.decode([326])
```

Step by step: look up token 326 directly — and confirm it is the fragment " and" (leading space included), exactly as seen in the loop.

**Output:** `' and'`

> [!tip] Suggested experiments
> Use `tiktoken` to translate text to tokens and back, count tokens for different texts, and set yourself a challenge: find a word with a really small token number and one with a really big number. It is not relevant to anything — it just builds intuition for how words break into fragments.

## 8. Lab — the illusion of memory

Many of you know this already; for those who do not, this is the "AHA" moment of the day.

**Cell 1 — load and sanity-check the API key**

```python
import os

from dotenv import load_dotenv

load_dotenv(override=True)
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    print(
        "No API key was found - please head over to the "
        "troubleshooting notebook in this folder to identify & fix!"
    )
elif not api_key.startswith("sk-proj-"):
    print(
        "An API key was found, but it doesn't start sk-proj-; "
        "please check you're using the right key - see troubleshooting notebook"
    )
else:
    print("API key found and looks good so far!")
```

Step by step:

1. `load_dotenv(override=True)` loads the `.env` file, bringing in the secrets.
2. Read `OPENAI_API_KEY` from the environment.
3. Failure case A: no key at all → pointed to the troubleshooting notebook in this folder.
4. Failure case B: a key that does not start with `sk-proj-` → probably the wrong kind of key; check the troubleshooting notebook.
5. Otherwise, all good so far.

**Output:** `API key found and looks good so far!`

If you are not using OpenAI, by now you should know exactly how to switch this to a Llama instead.

**Cell 2 — create the client**

```python
from openai import OpenAI

openai = OpenAI()
```

Step by step: this does **not** spin up an LLM. It creates an instance of the OpenAI Python client library — a lightweight wrapper around making HTTP calls to an endpoint. By default the endpoint is OpenAI; it can be switched to other providers.

**Cell 3 — the messages list**

```python
messages = [
    {"role": "system", "content": "You are a helpful assistant"},
    {"role": "user", "content": "Hi! I'm Ed!"},
]
```

Step by step: a message to OpenAI is a list of dicts. Each dict has a `role` — `system` for the system prompt, `user` for the user prompt — and `content`, the text.

**Cell 4 — first call**

```python
response = openai.chat.completions.create(
    model="gpt-6-luna",
    reasoning_effort="none",
    messages=messages,
)
response.choices[0].message.content
```

Step by step: call the chat completions API with the model and the messages list; it is an HTTP call under the hood. Unpack the reply via `choices[0].message.content`.

**Output:** `Hi Ed! Nice to meet you. How can I help you today?`

> **You:** Hi! I'm Ed!
> **Assistant:** Hi Ed! Nice to meet you. How can I help you today?

**Cell 5 — the follow-up (watch it fail)**

```python
messages = [
    {"role": "system", "content": "You are a helpful assistant"},
    {"role": "user", "content": "What's my name?"},
]
response = openai.chat.completions.create(
    model="gpt-6-luna",
    reasoning_effort="none",
    messages=messages,
)
response.choices[0].message.content
```

Step by step: build a fresh messages list containing only the new question, call again, unpack the reply — and watch it forget the name we just gave it.

**Output:** `I don't have access to your personal information. How can I assist you today?`

Wait, wha?? We just told it!

> [!warning] The gotcha — every call is stateless
> Every call to an LLM is a totally new call. It receives this input sequence and nothing else, predicts the most likely next tokens fresh, and has no idea you called it 20 seconds ago with your name.

"But that's not my experience of ChatGPT — it holds conversations!" Correct, and that is because of a trick. It is **our job** as AI engineers to fool the user into thinking the LLM remembers.

**Cell 6 — the fix: pass the whole conversation**

```python
messages = [
    {"role": "system", "content": "You are a helpful assistant"},
    {"role": "user", "content": "Hi! I'm Ed!"},
    {"role": "assistant", "content": "Hi Ed! How can I assist you today?"},
    {"role": "user", "content": "What's my name?"},
]
response = openai.chat.completions.create(
    model="gpt-6-luna",
    reasoning_effort="none",
    messages=messages,
)
response.choices[0].message.content
```

Step by step:

1. Rebuild the messages list with the **entire conversation so far**.
2. New role introduced: `assistant` — a record of what the model replied last time.
3. Append the new user question at the end.
4. Call again: now "My name is Ed ... What's my name?" is all in the input sequence, so the likely next tokens are "Your name is Ed".

**Output:** `Your name is Ed! How can I help you today, Ed?`

> **You:** Hi! I'm Ed!
> **Assistant:** Hi Ed! How can I assist you today?
> **You:** What's my name?
> **Assistant:** Your name is Ed! How can I help you today, Ed?

```mermaid
flowchart TD
    A["Call 1 input: system + 'Hi! I'm Ed!'"] --> B["Stateless LLM call"]
    B --> C["Reply: 'Hi Ed!'"]
    C --> D["Call 2 input: system + full history + 'What's my name?'"]
    D --> E["Stateless LLM call"]
    E --> F["Reply: 'Your name is Ed'"]
```

**To recap** (with apologies if obvious — it needs to be second nature):

1. Every call to an LLM is stateless.
2. We pass in the entire conversation so far in the input prompt, every time.
3. This gives the illusion that the LLM has memory — it apparently keeps the context of the conversation.
4. But it is a trick: a by-product of providing the entire conversation, every time.
5. An LLM just predicts the most likely next tokens in the sequence; if that sequence contains "My name is Ed" and later "What's my name?", it will predict... Ed! Without the earlier line, the likely continuation is "I don't know your name."

The ChatGPT product uses exactly this trick — every message you send replays the whole conversation.

**"Does that mean we pay extra each time for the whole conversation so far?"** For sure we do — and that is what we **want**. We want the model to look back over the entire conversation when predicting what comes next; that requires more computation (trillions of calculations), so we pay the electricity bill for it. Input tokens are very cheap — each extra token is a fraction of a fraction of a cent for most models. You could send only the latest message and skip the cost, but then your results would not be good.

## 9. Context windows

The **context window** is the maximum number of tokens a model can fit — the most it can look back on when generating the next token. Pass in more than that and the call fails: bigger than the context window, cannot do it.

What must fit inside it is more than people expect:

- Not just your latest message — the **whole conversation so far** (as the lab just proved).
- Plus the reply being generated: the model produces one token at a time ("Your" → "name" → "is" → "Ed"), and after each token the **whole input plus everything generated so far** is fed back in. Everything up to (not including) the very last generated token has to fit.

The context window therefore governs how much background, reference content and context the model can "remember":

- The ticket-prices example: how many prices you can cram in.
- **Multi-shot prompting**: putting a series of example questions and answers in the input for the model to draw on — needs window space.
- RAG and other inference-time techniques make hefty use of the window.
- Claude Code users know the feeling of the window filling up.
- A question about the complete works of Shakespeare (~1.2M tokens) needs a roughly million-token window — only models like Gemini handle that.

## 10. API costs

Everybody's favorite topic. First, two different worlds:

| | Chat products (e.g. ChatGPT) | API |
|---|---|---|
| Pricing | Free tier + paid tiers, ~$20–$200/month | Pay per use, regardless of any subscription |
| Limits | Some rate limiting | Your bill |
| Purpose | Use the product | Build your own product — your own rival to ChatGPT — and monetize it |

API fees pay for **inference compute** (trillions of calculations per call), and presumably a little goes toward repaying the $100 million-plus spent training the model. Cost depends on **input tokens + output tokens**, with two catches:

> [!warning] Catch 1 — you pay for the whole history, every turn
> Input tokens include the full conversation (the "fake memory") and anything else you inject, like RAG content. Costs accumulate — but that is the compute you are asking for. Skip the history and the answers get worse.

> [!warning] Catch 2 — hidden reasoning tokens are billed
> On reasoning models, the tokens describing the thought process are output tokens you pay for. With GPT models you do not even get to see them — they happen behind the scenes. The compute happened, so it is fair to pay, but it makes costs a little unpredictable.

### The Vellum leaderboard

The lecturer will use leaderboards a lot (ranked model comparisons, especially in week 4). One to check right away: **Vellum's leaderboard** — its middle table lists context windows and API costs for major models:

| Model | Context window | Input $/M tokens | Output $/M tokens |
|---|---|---|---|
| GPT-5 | 400,000 | $1.25 | $10 |
| GPT-5 nano | — | $0.05 | $0.40 |
| Claude range | 200,000 | — | — |
| GPT-OSS | ~130,000 | — | — |
| Gemini 2.5 Flash | 1,000,000 | — | — |

Perspective on those numbers:

- $10 per **million** output tokens means generating the complete works of Shakespeare costs about $10 with GPT-5 — a lot of content. With GPT-5 nano, under a dollar.
- Gemini 2.5 Flash's million-token window means you could fit (almost all of) Shakespeare in one prompt and ask for a quote from a play. Insane.
- For individual experimenting, costs are tiny: a 10-token call means dividing those per-million prices by ~100,000. The $5 upfront top-up is annoying, but everyday small calls barely register.
- At scale — many concurrent users, or an agent loop that eats through tokens — you must work out your unit costs per user and factor them in.

> [!tip] Caching
> Send the same input twice within a few minutes and you pay less: some of it is cached. Automatic with GPT; with Claude it is more of a story. More on this another day.

## Key takeaways

- The transformer (2017, "Attention Is All You Need") won through parallelizable attention, not through being fundamental — it is an efficiency play that made scale cheap; alternatives exist but none has proven superior.
- The shock is not fluent text but **emergent intelligence**: likely tokens turning out to be accurate ones, which even frontier-lab experts do not fully understand.
- Prompt engineering → copilots → context engineering → agentic AI (an LLM in a loop with tools, choosing its next actions via predicted tokens).
- Parameters grew from 117M (GPT-1) to trillions; size tiers (nano/mini, Haiku/Sonnet/Opus) are parameter counts; efficiency is improving (Gemma 270M beats GPT-2).
- Two orthogonal scaling tracks: training-time (bigger model, Chinchilla) and inference-time (reasoning, richer input, RAG) — do both.
- Tokens are the efficient middle ground between characters and words; leading spaces matter; ~4 characters or ~0.75 words per token; code and math cost more.
- Every LLM call is **stateless**; "memory" is us replaying the whole conversation — and paying for that compute, which is what we want.
- The context window must hold the entire conversation plus the tokens generated so far; API costs = input + output tokens, including hidden reasoning; per-call costs are tiny, agent loops and scale are where bills grow.

## What comes next

By the end of this week, per the lecturer's closing:

- Confidence with the OpenAI **chat completions API**.
- **One-shot prompting**.
- **Streaming**, **markdown** and **JSON** results.
- Implementing a business solution in a matter of minutes — all practical, sleeves rolled up, building.

## Glossary

| Term | One-line meaning |
|---|---|
| GPT | Generative Pre-trained Transformer — generates tokens, pre-trained on masses of data |
| Transformer | The 2017 neural network architecture built on attention; dominant for LLMs |
| Architecture | The approach used to connect a network's neurons together |
| Neural network | Many small connected algorithms ("artificial neurons"), loosely brain-inspired |
| Deep learning | Neural networks with many stacked layers, absorbing more data and deeper patterns |
| Self-attention | The layer that figures out which parts of the input sequence matter |
| LSTM | Long short-term memory — the pre-transformer workhorse; powerful but hard to parallelize |
| RNN | Recurrent neural network — processes sequences step by step, feeding outputs forward |
| RLHF | Reinforcement learning from human feedback — training on chat-style exchanges (preview term) |
| Stochastic parrots | The critique that LLMs are just predictive text on steroids, mistakable for truth |
| Emergent intelligence | At scale, predicted tokens become accurate and intelligent-looking, not just plausible |
| Prompt engineering | Crafting prompts with context, background and style; once a job title, now everyone's skill |
| Context engineering | Giving the LLM all the information (and tools) it needs, stitched into the input |
| Copilot | Human + LLM collaboration products (Microsoft Copilot, GitHub Copilot) |
| Agentic AI | An LLM controlling the workflow, or an LLM in a loop with tools |
| Agent loop | Repeated LLM calls where output tokens choose the next action |
| Autonomy | The LLM choosing its own next steps via its predicted output |
| Parameter | A learned knob of the model; more parameters generally means more absorbed training |
| Training-time scaling | Getting more from a model by making it bigger and training it on more data |
| Inference-time scaling | Getting more at run time: reasoning traces, richer input, RAG |
| Chinchilla scaling laws | Parameters roughly proportional to the training data a model can absorb |
| Mixture of experts | A big model containing many smaller ones, activated per question |
| Inference | Running a trained model |
| Token | A chunk of text — word, fragment, or two common words — the model's input unit |
| Tokenizer | The mapping between text and token IDs (e.g. the OpenAI tokenizer UI, tiktoken) |
| Token ID | The number identifying a token in the vocabulary; the network's very first input |
| Vocabulary | The fixed set of possible tokens a model knows |
| Context window | Maximum tokens (whole conversation + generated tokens so far) a model can handle |
| Multi-shot prompting | Putting example questions and answers in the input for the model to draw on |
| RAG | Retrieval-augmented generation — pulling relevant data into the prompt (preview term) |
| Stateless | Keeping nothing between calls; each call sees only the input it is given |
| tiktoken | The Python library used in the lab to encode and decode tokens locally |
| System / user / assistant roles | The three message roles: instructions, human turns, and recorded model replies |
| Caching | Discounted input pricing when the same input is resent within minutes |