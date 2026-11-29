---
title: "Week 5, Day 1: RAG Fundamentals"
aliases:
  - RAG Day 1
  - Week 5 Day 1
tags:
  - llm-engineering
  - rag
  - embeddings
  - week-5
lab: https://colab.research.google.com/drive/1YKJcX3cqYLSVJ8HNFBQqnyIJetL4FhkX
---
# Week 5, Day 1: RAG Fundamentals

> [!abstract] Summary
> Day 1 of RAG week is an ideas day. It covers the **small idea** behind Retrieval Augmented Generation (put relevant knowledge into the prompt), a toy keyword-based implementation for a fictional company called Insurellm, and then the **big idea**: using vector embeddings from encoder models to find relevant context by meaning instead of by exact words.

## Map of this note

1. [[#1. What today is]]
2. [[#2. The small idea behind RAG]]
3. [[#3. The lab project: Insurellm]]
4. [[#4. Lab walkthrough: a toy RAG]]
5. [[#5. Two kinds of LLM]]
6. [[#6. Vector embeddings]]
7. [[#7. Tokens versus vectors]]
8. [[#8. How vectors represent meaning]]
9. [[#9. The big idea behind RAG]]
10. [[#10. Small idea versus big idea]]
11. [[#11. RAG is a hack, and that is fine]]
12. [[#12. Recap and what comes next]]
13. [[#13. Glossary]]

---

## 1. What today is

Day 1 is an **ideas day**. There are three goals:

1. Understand the small idea behind RAG.
2. Understand the big idea behind RAG.
3. Walk through the high-level flow and implement a toy, "fake" RAG to build intuition before the real RAG is built in the next session.

---

## 2. The small idea behind RAG

### Starting point: techniques you already use

RAG stands for **Retrieval Augmented Generation**. When you know everything about it, it feels very simple and almost obvious. You have probably already thought of much of it yourself, even without knowing its name.

So far in the course you have used several inference-time techniques to get better outcomes from a model:

- **Multi-shot prompting:** put several example questions and answers in the context.
- **Tools:** for example, a tool that finds ticket prices.
- **Extra context in the prompt:** the more relevant information you put in the prompt, the more expertise you get out of the LLM.

All of these are really about prompting, which means equipping the LLM to answer our questions better. The motivation for RAG is to **take this one step further**: keep finding ways to put relevant information in the prompt so the model is best equipped to answer a business question.

### The idea

Imagine you build a database full of information you would like the model to know about.

- For a travel business it could hold ticket prices to any location and the activities available at each location.
- For an airline it could hold the flights, their timings, and so on.

Every time the user asks a question, you first run a few queries (for example SQL) while building the prompt, and pull out anything relevant to what the user just asked.

A very simple way to decide "relevant":

1. Look for a city name as a literal string in the question, such as `London`.
2. If it is found, query the database for anything about London.
3. Put whatever comes back into the prompt, with a line such as "here is some background information on London". The same applies to New York, Tokyo, or any other city.

A database of background information like this is called a **knowledge base**. That is just a fancier term for a database.

> [!note] Irrelevant extras are fine
> You always take whatever information you can find and put it in the prompt. Some of it may turn out not to be relevant, but the LLM does not mind. You are effectively saying: "here is some extra information, the question may pertain to it, and if so, use it when answering".

This is the **small idea behind RAG**. There is nothing more complicated than that.

### The flow

There are three components:

| Component | Role |
| --- | --- |
| Code (Python) | Receives the question, queries the knowledge base, builds the prompt |
| LLM | The model we call to produce the answer |
| Knowledge base | A database of useful information |

```mermaid
sequenceDiagram
    participant U as User
    participant C as Python code
    participant K as Knowledge base
    participant L as LLM
    U->>C: What are ticket prices to London?
    C->>K: Query for anything about London
    K-->>C: Ticket prices and other London data
    C->>L: Question plus the retrieved data in the prompt
    L-->>C: Answer
    C-->>U: Answer
```

Step by step:

1. A question comes into your code.
2. You could send the question straight to the LLM, **or** you could first query the knowledge base. If the question contains the word London, you query for anything about London.
3. You put the retrieved data in the prompt: "The user has asked this question (ticket prices to London). Here is some data that might be relevant. Now please answer the question."
4. The LLM answers, and the answer goes back to the user, who receives it as if the LLM had this expertise all along.

### Why this works

An LLM generates tokens that are likely to be coherent and consistent with its input prompt. When the prompt contains the London ticket prices, the model is biased toward producing tokens that use that information, so it is very likely to include the prices in its reply.

> [!tip] Reading the name
> Retrieval = looking up information. Augmented = the prompt is enriched with that information. Generation = the LLM writes the answer.

---

## 3. The lab project: Insurellm

### The scenario

To bring the small idea to life, imagine you work for a fictional insurance tech startup called **Insurellm** (pronounced like "insure LM").

- The **knowledge base** is the company share drive, which holds a large amount of information about the company.
- The **task** is to build an AI knowledge worker: an assistant that knows about insurance, knows all about the company, and can answer expert questions about it.
- The **requirements** are that it must be **accurate** and the solution must be **low cost**.
- The plan is to start with a small, trivial implementation and build it up during the week into something quite advanced.

The technique used to reach the accuracy goal is RAG. For today it is implemented in a super simplistic way.

### The blunt instrument approach

Today's version is deliberately janky:

1. Read the files in the share drive.
2. Find the names of products and employees.
3. When a user asks a question, check whether it contains any product or employee name. If it does, **put the whole matching document in the prompt**.

It is super easy to build. The lab then shows how far that gets you, and where it breaks.

### Why this matters commercially

> [!info] Business applications
> RAG is perhaps the most immediately applicable technique in the whole course, for almost any business vertical. Building a product that has expertise about your business and can answer questions using that knowledge should add value immediately.
>
> There are already commercial products that act as expert knowledge workers and attach to company share drives in a generic way. After Week 5 you can build one yourself for your own company. The notebook describes the use case as nuanced querying across large bodies of information, such as company contracts or product specs.

**RAG versus fine-tuning.** The harder way to get knowledge into an LLM, and the way it used to be done, is **fine-tuning**: training the model further on your data. RAG gives a quick-to-market, low-cost, low-barrier way to adapt an LLM to your business area.

### Tooling for the lab

- The lecture uses the Cursor editor and the Day 1 notebook in the Week 5 folder.
- Remember to **select the kernel** at the top right of the notebook.
- The model is a very cheap and quick one. The lecture uses **GPT-4.1 nano**.

---

## 4. Lab walkthrough: a toy RAG

The whole lab builds this pipeline:

```mermaid
flowchart TD
    A["User message"] --> B["Remove punctuation, lowercase, split into words"]
    B --> C{"Is a word a key in the knowledge dict?"}
    C -->|"yes"| D["Collect that document"]
    C -->|"no"| E["Ignore the word"]
    D --> F["additional_context builds the context text"]
    E --> F
    F --> G["SYSTEM_PREFIX + context = system message"]
    G --> H["Messages = system message + history + user message"]
    H --> I["OpenAI chat completions call"]
    I --> J["Reply shown in the Gradio chat"]
```

*Outputs are shown as a short line under the cells that matter. Long documents are abbreviated with `...`, and chat replies are paraphrased from the lecture, so exact wording varies between runs.*

### 4.1 Setup

Imports first. These cover file handling (`os`, `glob`, `pathlib`), the Gradio UI, loading the `.env` file, and the OpenAI client.

```python
import os
import glob
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv
from openai import OpenAI
```

Then load the API key, check that it looks right, and set the model.

```python
load_dotenv(override=True)
openai_api_key = os.getenv("OPENAI_API_KEY")

if openai_api_key:
    print(f"OpenAI API Key exists and begins {openai_api_key[:8]}")
else:
    print("OpenAI API Key not set")

MODEL = "gpt-6-luna"
openai = OpenAI()
```

**Output:** `OpenAI API Key exists and begins sk-proj-`

### 4.2 The knowledge base

In the Week 5 folder there is a `knowledge-base` subfolder with four directories:

```text
knowledge-base/
    company/
    contracts/
    employees/
    products/
```

Each directory holds a lot of data: many employees, many products and tons of contracts. All of it is **markdown**, so it opens easily and can be viewed with the editor's preview (right-click, then open preview).

> [!note] Only two folders are used today
> The lab code loads only `employees` and `products`. The `company` and `contracts` folders exist but are not read in this toy version.

**The data is synthetic.** It was generated by an LLM, using the same kind of techniques from the Week 3 exercises on generating synthetic data. Nobody typed it by hand.

Example: the employee file for **Avery Lancaster**, the co-founder and Chief Executive Officer of Insurellm. Her record includes a period of being below expectations during the Covid-19 pandemic, and it reads very naturally, the way a real record would if a CEO fell behind.

> [!warning] Lesson: always check LLM outputs
> While generating the test data, the lecturer noticed that almost every employee record was incredibly gushing, with everyone exceeding expectations. That is a telltale sign that LLMs tend to be very effusive, optimistic and positive, because they have been fine-tuned that way: positive answers tend to earn the best feedback from human users. The fix was to correct this in the prompts so the generated data contains a realistic range of performance reports. Observe, check, then correct.

Take time to click around the data. It is substantive enough to ask detailed questions about the company.

### 4.3 Load the employees into a dictionary

The goal is a Python dictionary called `knowledge`, with the last name of each employee as the key and the employee's HR record (the file contents) as the value.

```python
knowledge = {}

filenames = glob.glob("knowledge-base/employees/*")

for filename in filenames:
    name = Path(filename).stem.split(" ")[-1]
    with open(filename, "r", encoding="utf-8") as f:
        knowledge[name.lower()] = f.read()
```

How it works:

- `glob.glob("knowledge-base/employees/*")` returns every file path in the folder. The `*` is a wildcard.
- `Path(filename).stem` is the file name without the folder and extension. Employee files are named after the person, so splitting on a space and taking the last item (`[-1]`) gives the **last name**.
- The last name, lowercased, becomes the dictionary key. The file contents become the value.

> [!tip] Path style
> The path uses forward slashes (Unix style). The lecturer believes this also works on Windows with `glob`, but it is not the most cross-platform approach. If it does not work for you, switch to backslashes or build the path with `pathlib`.

Check the result:

```python
knowledge
```

**Output:** `{'lancaster': '<HR record for Avery Lancaster ...>', 'thompson': '<HR record for Maxine Thompson ...>', ...}`

This is just a dictionary of last names mapped to HR records. Pull out one record:

```python
knowledge["lancaster"]
```

**Output:** `'<HR record for Avery Lancaster ...>'`

This returns the document about Avery Lancaster.

### 4.4 Load the products into the same dictionary

The same pattern again, this time for products. The key is the **whole file name** (the product name) instead of the last word.

```python
filenames = glob.glob("knowledge-base/products/*")

for filename in filenames:
    name = Path(filename).stem
    with open(filename, "r", encoding="utf-8") as f:
        knowledge[name.lower()] = f.read()
```

```python
knowledge.keys()
```

**Output:** `dict_keys(['lancaster', 'thompson', ..., 'carllm', ...])`

Now `knowledge` holds two kinds of keys in one dictionary: employee last names, and product names (for example `carllm`, which the lab queries later). Each product key matches a file in the `products` folder.

### 4.5 The system prefix

Before calling the LLM, define the instructions it will receive. This variable is called `SYSTEM_PREFIX` rather than a system prompt, because the retrieved context will be appended to the end of it.

```python
SYSTEM_PREFIX = """
You represent Insurellm, the Insurance Tech company.
You are an expert in answering questions about Insurellm; its employees and its products.
You are provided with additional context that might be relevant to the user's question.
Give brief, accurate answers. If you don't know the answer, say so.

Relevant context:
"""
```

What each part does:

- Tells the model who it represents and that it is an expert on the company's employees and products.
- Tells the model it will be given **additional context that might be relevant**.
- Asks for brief, accurate answers.
- "If you don't know the answer, say so" is a good way to try to **prevent hallucinations**.
- Ends with `Relevant context:` so that the retrieved text can follow directly.

### 4.6 The retrieval function

This is the simplistic RAG step: take the user's message and look for anything relevant in the `knowledge` dictionary.

**Version 1, plain loop**

```python
def get_relevant_context_simple(message):
    text = "".join(ch for ch in message if ch.isalpha() or ch.isspace())
    words = text.lower().split()
    relevant_context = []
    for word in words:
        if word in knowledge:
            relevant_context.append(knowledge[word])
    return relevant_context
```

Line by line:

1. **Strip punctuation.** Go through each character and keep it only if it is a letter or a space. (There are sharper ways, such as a regular expression, but this is simple.)
2. **Normalise.** Lowercase the text and split it into a list of words.
3. **Brute-force lookup.** Start with an empty list. For each word, if it is a key in `knowledge`, append the stored document.
4. **Return** the list of any context found.

**Version 2, the more pythonic version**

The first two lines are identical. Everything after them collapses into a list comprehension with an `if` filter:

```python
def get_relevant_context(message):
    text = "".join(ch for ch in message if ch.isalpha() or ch.isspace())
    words = text.lower().split()
    return [knowledge[word] for word in words if word in knowledge]
```

It reads as: for each word in `words`, if the word is in `knowledge`, pluck out `knowledge[word]`, and collect all of it in a list. The behaviour is exactly the same as version 1.

### 4.7 Test the retrieval

```python
get_relevant_context("Who is lancaster?")
```

**Output:** `['<HR record for Avery Lancaster ...>']`

The punctuation is removed, the text is lowercased, and the only word found in `knowledge` is `lancaster`. The result is a list with **one element**: the record for Avery Lancaster.

```python
get_relevant_context("Who is Lancaster and what is carllm?")
```

**Output:** `['<HR record for Avery Lancaster ...>', '<product document for Carllm ...>']`

Two keys match, so the result is a list with **two elements**: Avery Lancaster's record and the document for the car insurance product Carllm.

### 4.8 Where it breaks

> [!bug] This approach is brittle
> The lecturer deliberately shows how janky it is.

Run the retrieval function with only a first name, and then with a different first name:

```python
get_relevant_context("Who is Avery?")
```

**Output:** `[]`

```python
get_relevant_context("Who is Alex Lancaster?")
```

**Output:** `['<HR record for Avery Lancaster ...>']`

| Question | What happens | Problem type |
| --- | --- | --- |
| `Who is lancaster?` (lowercase l) | Works | Fine, because everything is lowercased |
| `Who is Avery?` | Returns nothing | **False negative.** Only last names are keys, so the first name finds nothing |
| `Who is Alex Lancaster?` | Returns Avery Lancaster's record | **False positive.** The word "lancaster" matches, so unrelated context is treated as relevant |

- The first-name problem could be patched by adding the first name as a second key. The lecture does **not** do this on purpose, because the point is to illustrate brittleness: change the question slightly and it stops working.
- This is the two-sided weakness of simplistic lookup: it can miss relevant context and it can include wrong context.
- True RAG is meant to be immune to this and to handle vaguer, **fuzzy** matching.

### 4.9 Package the context into text

Wrap the retrieval function in a higher-level function that produces the text to place into the prompt.

```python
def additional_context(message):
    relevant_context = get_relevant_context(message)
    if not relevant_context:
        result = "There is no additional context relevant to the user's question."
    else:
        result = (
            "The following additional context might be relevant "
            "in answering the user's question:\n\n"
        )
        result += "\n\n".join(relevant_context)
    return result
```

- If nothing was found, it says explicitly that there is no additional context.
- Otherwise it adds an introduction sentence and joins all the retrieved documents, separated by blank lines.
- `result += ...` is the slightly simpler (more pythonic) way to append to a string, compared with `result = result + ...`.

Test it with a few questions, changing the argument each time:

```python
print(additional_context("Who is Avery Lancaster?"))
```

**Output:** the line `The following additional context might be relevant in answering the user's question:` followed by the record `<HR record for Avery Lancaster ...>`

```python
print(additional_context("Who is Avery?"))
```

**Output:** `There is no additional context relevant to the user's question.`

```python
print(additional_context("Who is Alex Lancaster?"))
```

**Output:** the line `The following additional context might be relevant in answering the user's question:` followed by the record `<HR record for Avery Lancaster ...>`

The second call is a false negative (nothing found), and the third is a false positive (Avery's record returned for a different person). Both failure types show up in the same function.

### 4.10 The chat function (where the LLM finally appears)

The chat function takes a `message` and a `history`. The `history` parameter is there because Gradio supplies it.

```python
def chat(message, history):
    system_message = SYSTEM_PREFIX + additional_context(message)
    messages = (
        [{"role": "system", "content": system_message}]
        + history
        + [{"role": "user", "content": message}]
    )
    response = openai.chat.completions.create(
        model=MODEL,
        reasoning_effort="none",
        messages=messages,
    )
    return response.choices[0].message.content
```

What happens on each call:

1. Build the **system message** by taking the carefully written `SYSTEM_PREFIX` and appending the additional context for this message.
2. Build the **messages list**: the system message, then the whole conversation `history`, then the new user message.
3. Call OpenAI's chat completions with the cheap model.
4. Return `response.choices[0].message.content`, which is the text of the first choice.

That is all there is to the simplistic RAG.

### 4.11 Launch it in Gradio

Gradio's `ChatInterface` is a quick and easy way to prototype a chat with an LLM. Passing `type="messages"` makes the history a list of role and content dictionaries, so it can be added straight into the messages list. `inbrowser=True` opens it in a browser tab immediately.

```python
view = gr.ChatInterface(chat, type="messages").launch(inbrowser=True)
```

**Output:** `Running on local URL: http://127.0.0.1:7860`, plus a line about making a public link with `share=True`

If this is new to you, you may have skipped Week 2, which covers Gradio.

### 4.12 Trying it out

What happens behind the scenes on every message: the chat function calls the lookup, which tries each word in the `knowledge` dictionary, takes any text it finds, and puts it in the prompt next to your question.

**Chat window, first session**

> **You:** Who is Avery Lancaster?
>
> **Assistant:** Avery Lancaster is the co-founder and Chief Executive Officer (CEO) of Insurellm.
>
> **You:** What is carllm?
>
> **Assistant:** Carllm is an auto insurance product developed by Insurellm.
>
> **You:** Who is Avery?
>
> **Assistant:** Avery refers to Avery Lancaster, the co-founder and CEO of Insurellm.

**Chat window, fresh session (Gradio cell re-run)**

> **You:** Who is Avery?
>
> **Assistant:** I don't have information about Avery.
>
> **You:** Who is Lancaster?
>
> **Assistant:** Lancaster refers to Avery Lancaster, the co-founder and CEO of Insurellm.

The same results in table form, with the reason for each:

| You type | Result | Why |
| --- | --- | --- |
| `hi there` | Normal chat reply | No keywords, so the context says there is nothing extra |
| `Who is Avery Lancaster?` | Co-founder and Chief Executive Officer of Insurellm | `lancaster` matched, so her record was in the prompt |
| `What is carllm?` | An auto insurance product developed by Insurellm | `carllm` matched a product key |
| `Who is Avery?` (same chat) | Still answers correctly: Avery Lancaster, co-founder and CEO | Surprise, explained below |
| `Who is Avery?` (fresh chat) | Says it has no information about Avery | No key matches `avery`, and no history contains her |
| `Who is Lancaster?` (even lowercase) | Immediately identifies Avery | The key matches, and later turns in that chat also work |

### 4.13 The conversation history trap

> [!danger] Trap when testing RAG
> In the same chat, `Who is Avery?` gets a correct answer even though the lookup finds no context. The reason is that the chat function sends the **whole conversation history**, and the history already contains the information about Avery Lancaster from the earlier answer. The model reads it there.
>
> When you test RAG workflows and check what the system can and cannot answer, remember that conversation history can change the result. Start a **fresh chat** (re-run the Gradio cell to get a new interface) to test properly.

### 4.14 The takeaway from the toy

You have built a RAG-style lookup system that adds relevant context based on the words in the question, but it does so by taking each word, looking it up in a dictionary, and putting the matches in the prompt.

The whole idea of RAG is to take this further. Instead of matching strings, use **smart, fuzzy matching** so you retrieve relevant context even when:

- someone uses the first name instead of the last name, or
- there is a typo in the name (for example a misspelt "Avery", which should still be understood and corrected).

That kind of fuzzy matching, for adding relevant context, is the problem RAG really solves.

### 4.15 Suggested experiments

- Ask a deeper question that requires expertise, for example the cost of the health product. It is exactly the same mechanism: the product is looked up, its details are found, and you can confirm against the docs that the answer is right.
- Ask `Who is Thompson?` The assistant should say that Thompson likely refers to **Maxine Thompson, a senior data engineer** at Insurellm.
- Ask other employee and product questions.
- **Add print statements** to see the retrieved context and the full prompt. For example, print `additional_context(message)` inside `chat`. This builds strong intuition for what is going on.

---

## 5. Two kinds of LLM

Vectors are the big idea behind RAG. They are what allow the fuzzy lookup: given a user's question, find what might be relevant context. To get there, we first need to understand that there are **two types of LLM**.

### Autoregressive LLMs (what we have used so far)

Everything used so far in the course (GPT, Claude, Gemini, DeepSeek, Grok and so on) is one flavour of LLM, the **autoregressive LLM**. It is by far the most common, so when someone says "LLM" with no framing, they almost certainly mean this kind.

- It is trained to do one job: take an input sequence and **predict the next token** that should come after it.
- It is "regressive" because it looks back over the input to predict what comes next.
- It predicts **one token at a time**. The new token is added to the end of the original input, the longer input is fed in again, and the next token is generated. This repeats again and again.
- It behaves this way because the architecture supports it and because it was trained on lots of data of the form "input sequence, then next token".

```mermaid
flowchart LR
    A["Input tokens"] --> B["Autoregressive LLM"]
    B --> C["Next token"]
    C -->|"append to the input and repeat"| A
```

### Autoencoding LLMs (the other kind)

The other kind goes by several names: **autoencoding LLM**, **encoder**, **embedding model**, or **vector embedding model**.

- It does not generate the next token by looking back.
- It takes a **full input sequence** and produces **one output that reflects the whole input**, not just what comes next.

### Side by side

| | Autoregressive LLM | Autoencoding LLM |
| --- | --- | --- |
| Also called | Just "LLM" | Encoder, embedding model, vector embedding model |
| Input | A token sequence | A full token sequence |
| Output | The next token, repeated one at a time | One output reflecting the entire input |
| Examples so far | GPT, Claude, Gemini, DeepSeek, Grok | BERT, OpenAI embeddings, all-MiniLM-L6-v2 |

### What are autoencoding models used for?

Whenever you want one output that reflects an entire input:

- **Classification:** take a whole input and classify it, such as sentiment analysis (positive or negative, happy or sad) or deciding what the text pertains to.
- **Producing a set of numbers that represents the meaning of the input.** This is the application that matters for RAG, covered next.

---

## 6. Vector embeddings

### What a vector embedding is

Use an autoencoder model to produce a list of numbers that best represents an input. Say it produces ten numbers. Those ten numbers are meant to reflect the meaning of the input in some way: the concept covered by the sentence or token sequence.

A mathematician calls such a list of numbers a **vector**, a set of numbers that represents a point in space.

- Three numbers would literally be an x, y and z coordinate of a point in 3D space.
- Ten numbers is a point in ten-dimensional space. That sounds fancy, but it just means ten numbers used as coordinates.

Mapping an input sequence of tokens to such a list of numbers is called creating a **vector embedding**.

### Models you will meet

| Model | Notes |
| --- | --- |
| **BERT** | Created by Google in 2018. The name stands for Bidirectional Encoder Representations from Transformers. It predates GPT and even the term "LLM", and it is still used and very popular today |
| **OpenAI embeddings** | A whole category of embedding models from OpenAI. The one used in the course is `text-embedding-3-large`, and there is also `text-embedding-3-small` |
| **all-MiniLM-L6-v2** | A very popular open source embedding model, which the course will also experiment with |

These are all autoencoding LLMs, also known as embedding models. Each takes an input (a series of tokens) and turns it into a vector.

```mermaid
flowchart LR
    T["Text"] --> TK["Tokenizer"]
    TK --> TOK["Tokens (numbers)"]
    TOK --> E["Encoder / embedding model"]
    E --> V["Vector (a list of numbers)"]
```

---

## 7. Tokens versus vectors

A common source of confusion for people meeting this for the first time is the difference between tokens and vectors. They are very different.

> [!important] The one-line version
> **Tokens are inputs. Vectors are outputs.**

### Tokens

- A model is a mathematical thing: it adds and multiplies numbers. It cannot take a word as input.
- So at the very start each piece of text is mapped to a number (for example "the" might be 1 and "and" might be 2). These numbers are **tokens**. They are a numeric representation of the input, the input in another form.
- Choosing what a token represents is a trade-off:
  - **One token per word** runs into problems: what happens when you run out of vocabulary, and what do you do with proper names?
  - **One token per character** was tried too, but things got complicated really fast.
  - **Fragments of words** are the happy medium (explored in Week 1) and work really well.
- There is some "hocus pocus" in how tokens are created from text, but it is basically a mapping plus a few rules. **Tokenizers are very simplistic bits of code.** Mapping text to tokens is just something you do to get numbers that can be inputs to a model.

### Vectors

- A vector is what comes out the other side after the model has taken in those simplistic tokens.
- By then the model has gotten meaning from the input: it has understood the relationships between the words, what point is being made, and how to represent that information.
- It turns all of this into a series of numbers that reflect the **meaning** of the input. That output is a vector.

### The full path

It always starts with tokens. Even encoder models take tokens as their inputs.

text -> tokens -> model -> vector

### The pro caveat

Vectors are not only outputs. Inside any LLM, the information moving from one layer to the next can be thought of as vectors at each step. Even for an autoregressive model, the incoming tokens are turned into vectors as the internal representation. You do not need to worry about this detail.

### Summary

| | Tokens | Vectors |
| --- | --- | --- |
| Role | Input | Output (or intermediate output inside a model) |
| What they are | A simple numeric representation of the input text | An advanced, internal transformer representation of information as a series of numbers |
| Produced by | A simple tokenizer (mapping and rules) | A model that has understood the tokens |
| Carries | The text in numeric form | The meaning of the input |

---

## 8. How vectors represent meaning

Saying "numbers represent meaning" needs unpacking. There are two ways it happens.

### What can be embedded

A vector can represent the meaning of:

- a character,
- a token,
- a word,
- a sentence,
- a paragraph,
- a document,
- or something abstract.

For example, at the lecturer's day job (Nebula), vectors represent job postings (opportunities) and also people at different points in their careers. So a vector can represent something very abstract.

### How many numbers?

Not just three. A vector can have **hundreds** or even **thousands** of dimensions. A thousand numbers represent a block of text as a point in 1000-dimensional space, whatever that really means.

### Way 1: close points mean similar meaning

Picture just three numbers (x, y and z). Points that are close to each other represent things that mean the same thing, **even if the words are completely different**.

| Sentence | Meaning |
| --- | --- |
| "What are ticket prices to travel from New York to London?" | Cost of travelling between the two cities |
| "What's the price of a flight from JFK to Heathrow Airport?" | The same question, with different words and concepts |

Both sentences should become points that are very close together in the space. The model is **trained** so that it produces numbers with exactly this property.

### Way 2: you can do arithmetic with meaning (word2vec)

This was discovered back in the era of **NLP (Natural Language Processing)**, before Transformers and LLMs, and it is in some ways the predecessor of what we do now. The algorithm was called **word2vec**. It mapped each individual word (a token representing a word) to a vector.

- For example, the word "orange" gets a vector, and points near it are similar things: other fruits such as mandarin and tangerine, and perhaps other colours.

The surprising finding is that you can **add and subtract these vectors**, which means moving around in the space by that amount.

**King minus man plus woman**

1. Take the vector for `king` (with similar words around it, such as prince and emperor).
2. Subtract the vector for `man` (subtracting its x, y and z).
3. Add the vector for `woman`.
4. Look for the closest point to where you land. It is `queen`.

```mermaid
flowchart LR
    K["king"] -->|"subtract man"| X["king without the concept man"]
    X -->|"add woman"| Q["nearest point is queen"]
```

You take out one meaning and add in another, and you move the meaning from one to the other.

**Paris minus France plus England**

Take `Paris`, subtract the concept of France, add the concept of England, and the closest point is `London`.

It is crazy the first time you see it.

**It works for paragraphs too.** With word2vec it worked on words. Modern encoder models do the same for entire paragraphs of text. You can map a paragraph to a vector, remove some meaning and add other meaning. The exact words you choose do not matter, only the meaning they represent. You move to another vector that reflects the new meaning.

### Summary of this section

> [!summary]
> Encoders take an input and map it to a set of numbers called a **vector embedding**, such that **numbers close to each other mean similar things**. Similar numbers means similar concepts.

> [!note] A technicality: cosine similarity
> In practice, "close" is decided with something called **cosine similarity**, which is slightly different from plain closeness of points. The lecture says this is a technicality that is not super important for now and will be covered later. (As a preview, cosine similarity compares the direction of two vectors rather than the straight-line distance between them.)
>
> If you got a bit lost in this section, it really does not matter. The only thing you need is the line above.

---

## 9. The big idea behind RAG

### The problem with the small idea

Take the earlier diagram again, but change the question to: **"What are ticket prices to Heathrow?"** (Heathrow is the name of London's airport.)

The database holds ticket prices to *London*, not to *Heathrow*. A string lookup would not find the word Heathrow, so the lookup fails. This is the same brittleness seen in the lab.

### The solution: look up by meaning

Instead of looking the raw question up in the database, do the following.

1. **Choose an encoder model** (an encoding or embedding LLM).
2. **Prepare the knowledge base separately.** Use the encoder to turn everything in the knowledge base into vectors. Store in the data store the **text** (for example the ticket price information) **together with the vector** that represents that text.
3. **A data store like this is called a vector data store.**
4. **At question time, turn the question into a vector** with the same encoder. It becomes a set of numbers representing its meaning.
5. **Ask the vector data store:** "what information do you have that is closest to this point?" Items close to the question point have a similar meaning, even if the choice of words differs. For "ticket prices to Heathrow Airport" it still finds the London ticket prices.
6. **Retrieve the text** associated with those nearby vectors.
7. **Put that text in the prompt** to the LLM, next to the question.
8. The LLM answers correctly, because it has the London ticket prices in front of it.

```mermaid
flowchart TD
    subgraph Prep["Prepared beforehand"]
        KB["Knowledge base documents"] --> ENC1["Encoder model"]
        ENC1 --> VS[("Vector data store: text + vector")]
    end
    subgraph Ask["At question time"]
        Q["User question"] --> ENC2["Same encoder model"]
        ENC2 --> QV["Question vector"]
        QV -->|"find nearest vectors"| VS
        VS -->|"matching text"| P["Prompt: question + retrieved text"]
        Q --> P
        P --> LLM["Autoregressive LLM"]
        LLM --> A["Answer"]
    end
```

This is the **fuzzy lookup** mentioned earlier. You are not doing a simple string match. You are trying to understand the meaning of the question and asking: "what information do I have that has a similar meaning to this question?"

### The point that confuses even pros

> [!important] The encoder and the answering LLM are two separate things
> The encoder LLM in the diagram has **nothing to do with** the autoregressive LLM on the right. The encoder is used only to help with the fuzzy search: it turns the question into a vector, and the same encoder was already used to turn all the data in the database into vectors.
>
> The vectors are used to pluck out relevant information. **What is sent to the answering LLM is not vectors.** An LLM would not know what to do with a bunch of numbers: its input has to be natural language. It receives the user's question and the relevant natural-language text retrieved from the vector data store.

So the encoder's purpose is to find relevant content that has the **same meaning**, not necessarily the same words. What goes to the LLM is just useful context as plain language.

---

## 10. Small idea versus big idea

| | Small idea (today's lab) | Big idea |
| --- | --- | --- |
| How lookup works | Exact word match against dictionary keys | Nearest vectors, so matching by meaning |
| First name versus last name | Fails (false negative) | Intended to work |
| Typos or different wording (Heathrow versus London) | Fails | Intended to work |
| Needs an encoder model | No | Yes |
| What is stored | Text keyed by names | Text plus its vector (a vector data store) |
| What is sent to the answering LLM | Question plus matched text | Question plus matched text (the same) |

Only the **retrieval step** changes. The rest of the pipeline (build the prompt, call the LLM) stays the same.

---

## 11. RAG is a hack, and that is fine

At the end of the day, a thought may occur to you: this all feels like a bit of a hack, and not very scientific. We take the user's question, turn it into a vector, and use that to **guess** what is plausible and likely to be useful to put in an LLM prompt. It is a way to avoid putting everything in the context by sub-selecting.

The lecturer's answer: **you are exactly right.** It is one big hack.

- RAG comes with a whole **zoo of hacks**: hack upon hack upon hack to get better and better at picking the right, relevant context.
- It is really a hokey business of using trickery with encoder models to work out the context most likely to help the LLM.
- It is very **empirical**, which is another way of saying experimental. There is a lot of trial and error.

You will get a good sense of this when you build the proper RAG pipeline in the next sessions.

---

## 12. Recap and what comes next

### What you can now do

- Generate text and code with frontier models.
- Use tools.
- Use open source models with Hugging Face Transformers.
- Choose the right model for a project, backed by facts.
- **New today:** explain vector embeddings, and explain how a vector data store is used to look up items similar to a user's question and put them in the prompt of an LLM.

### Key takeaways

1. **Small idea:** look up relevant information in a knowledge base and put it in the prompt so the LLM can answer with expertise.
2. **The lab:** a dictionary keyed by names, matched word by word. Easy to build, but it gives false negatives and false positives.
3. **Two kinds of LLM:** autoregressive (predict the next token) and autoencoding (one output reflecting the whole input).
4. **Vector embedding:** a list of numbers produced by an encoder, where nearby points mean similar meaning.
5. **Tokens are inputs, vectors are outputs.**
6. **Big idea:** embed the question, find the nearest stored vectors, retrieve their text, and put that text in the prompt.
7. **The encoder is separate from the answering LLM,** and the LLM only ever receives natural language.
8. **RAG is empirical,** a collection of hacks refined by trial and error.

### Next time

- Don't worry if you did not understand everything. The next sessions actually create vectors and store them.
- **LangChain** will be unveiled properly (you have had a peek before) and used to take a knowledge base, turn it into vectors, and put them in a vector store called **Chroma**.
- You will build the proper RAG pipeline, and by the time you finish you will know this material very well.

---

## 13. Glossary

| Term | Meaning |
| --- | --- |
| RAG | Retrieval Augmented Generation: retrieve relevant information and add it to the prompt before the LLM generates an answer |
| Knowledge base | A database (or folder of documents) of useful information about a domain |
| Small idea | Query a knowledge base by simple matching and put the result in the prompt |
| Big idea | Use vector embeddings and a vector data store to retrieve by meaning |
| Multi-shot prompting | Putting several example questions and answers in the context |
| Fine-tuning | Training a model further on your own data. Slower to market than RAG |
| Synthetic data | Data generated by an LLM rather than written by hand |
| Hallucination | The model confidently producing an answer that is not grounded in fact |
| System prefix | The fixed first part of the system message, to which the retrieved context is appended |
| Autoregressive LLM | A model that predicts the next token, one at a time. The usual meaning of "LLM" |
| Autoencoding LLM | A model that maps a whole input to one output. Also called an encoder or embedding model |
| Token | A numeric representation of a piece of input text (usually a word fragment). Model input |
| Vector | A list of numbers that is a point in space. Model output representing meaning |
| Vector embedding | The vector produced by an encoder for a piece of input |
| Dimension | One number in a vector. Embeddings have hundreds to thousands |
| Vector data store | A store that keeps text together with its vector so you can find the nearest items to a query vector |
| Fuzzy lookup | Retrieving by similar meaning instead of exact string match |
| Cosine similarity | The measure normally used to decide whether two vectors are close (covered later) |
| BERT | Google's 2018 encoder model: Bidirectional Encoder Representations from Transformers |
| word2vec | An early NLP algorithm that mapped single words to vectors and showed meaning arithmetic such as king - man + woman = queen |
| all-MiniLM-L6-v2 | A popular open source embedding model |
| text-embedding-3-large / small | OpenAI embedding models |
| LangChain | A framework introduced properly in the next session |
| Chroma | The vector store that will be used with LangChain |
| Gradio | A library for quickly building a chat UI around a function |
