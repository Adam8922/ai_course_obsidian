---
title: "Frontier Models and APIs — Day 2 Explained"
aliases:
  - "Day 2: Frontier Models, Chat Completions, and Local Inference"
  - "LLM APIs Day 2"
tags:
  - ai
  - llm-engineering
  - frontier-models
  - chat-completions
  - ollama
  - open-source
---

> [!summary]
> Day 2 connects the model landscape to the plumbing: what frontier and open-weight models are, how the Chat Completions API works as an HTTP call, why a Python client library is only a wrapper, and how the same pattern reaches OpenAI, Gemini, and local Ollama.

## Map of this note

- [[#1. What today is|1. What today is]]
- [[#2. Learning by building|2. Learning by building]]
- [[#3. The three building blocks of LLM engineering|3. The three building blocks of LLM engineering]]
- [[#4. Frontier models versus open models|4. Frontier models versus open models]]
- [[#5. The closed-source frontier families|5. The closed-source frontier families]]
- [[#6. The open-source families|6. The open-source families]]
- [[#7. Three ways to use a model|7. Three ways to use a model]]
- [[#8. Lab setup and the Chat Completions API|8. Lab setup and the Chat Completions API]]
  - [[#8.1 Check the OpenAI key|8.1 Check the OpenAI key]]
- [[#9. Calling the endpoint with raw HTTP|9. Calling the endpoint with raw HTTP]]
  - [[#9.1 Build the headers and payload|9.1 Build the headers and payload]]
  - [[#9.2 POST to the Chat Completions endpoint|9.2 POST to the Chat Completions endpoint]]
  - [[#9.3 Pull the reply out of the JSON|9.3 Pull the reply out of the JSON]]
- [[#10. The Python client library and compatible endpoints|10. The Python client library and compatible endpoints]]
  - [[#10.1 Use the OpenAI client|10.1 Use the OpenAI client]]
- [[#11. Optional: call Gemini through the same client|11. Optional: call Gemini through the same client]]
  - [[#11.1 Load the Google key|11.1 Load the Google key]]
  - [[#11.2 Ask Gemini for a fun fact|11.2 Ask Gemini for a fun fact]]
- [[#12. Local inference with Ollama and Llama|12. Local inference with Ollama and Llama]]
  - [[#12.1 Check that Ollama is running|12.1 Check that Ollama is running]]
  - [[#12.2 Pull Llama|12.2 Pull Llama]]
  - [[#12.3 Point the client at localhost|12.3 Point the client at localhost]]
  - [[#12.4 Ask local Llama for a fun fact|12.4 Ask local Llama for a fun fact]]
- [[#13. Local distilled DeepSeek|13. Local distilled DeepSeek]]
  - [[#13.1 Pull the small DeepSeek variant|13.1 Pull the small DeepSeek variant]]
  - [[#13.2 Ask distilled DeepSeek for a fun fact|13.2 Ask distilled DeepSeek for a fun fact]]
- [[#14. Homework and suggested experiments|14. Homework and suggested experiments]]
- [[#15. Ollama installation recap and failure cases|15. Ollama installation recap and failure cases]]
- [[#16. Key takeaways|16. Key takeaways]]
- [[#17. What comes next|17. What comes next]]
- [[#18. Glossary|18. Glossary]]

## 1. What today is

Today is about moving from “I can call a model” to “I understand what I am calling, where it runs, and how to swap providers.”

The goals are to:

- Recognize frontier labs, frontier models, and the main open-source model families.
- Distinguish a packaged product from a cloud API from local inference.
- Understand endpoints, HTTP headers, JSON payloads, and JSON responses.
- See that the OpenAI Python package is a lightweight client library, not model code.
- Use OpenAI-compatible endpoints to call OpenAI, Gemini, and local Ollama with the same pattern.
- Run Llama and a small distilled DeepSeek variant locally.
- Adapt a web-page summarizer so it uses a local open-source model instead of a paid cloud API.

## 2. Learning by building

The lecturer’s frame is practical: the point is to deliver commercial impact with LLMs, whether you are at a startup, starting a company, or working inside a large enterprise. Theory is taught in the context of putting things into action.

The advice for working through the material is:

- Follow along with the code. Watching first and then running it yourself is often better than trying to type everything live.
- Typing from scratch is optional. Understanding, changing, and experimenting with the code matters more than transcription.
- Add print statements, inspect intermediate values, and mess with the code to build intuition.
- Complete the lab exercises and push your changes to your own GitHub so you have a record of solutions.
- If you want to share improvements, make a pull request so the lecturer can merge them.
- Apply examples to something personal or work-related. The lecturer highlights a student who built an LLM-based tool to help an elderly relative track medication refills, pharmacies, and dependencies between them.
- If parts feel too easy, speed up the video. If parts feel too hard, use the self-study guides, ask for help, and keep moving; you can revisit material later.
- The ideal background is intermediate Python, but beginners have completed the course using the beginner and intermediate Python guides. Cursor and other LLM tools can fill in code and explain unfamiliar lines, such as generators or set comprehensions.
- Stick with it, keep the lecturer posted, and reach out when stuck; the lecturer says they reply quickly.
- Treat the labs as a reusable code cookbook: keep snippets you can lift into your own projects.

> [!tip]
> The best learning loop is: run the cell, inspect what came back, change one thing, and connect the result to a problem you actually care about.

## 3. The three building blocks of LLM engineering

The lecturer organizes LLM engineering into three layers that build on each other.

| Layer | What it covers | Examples named in the lecture |
|---|---|---|
| Models | The underlying open-source and closed-source models, multimodal models that generate images and audio, model architecture, and how to select the right model for a task | Frontier models, open-source models, multimodal models |
| Tools and frameworks | Libraries and platforms that make models usable | Hugging Face, LangChain, Gradio, Weights and Biases, Modal |
| Techniques | Ways of using models and tools to solve problems | API calls, multi-shot prompting, RAG, fine-tuning, agentic AI |

The lecturer calls API calls already familiar, multi-shot prompting easy, RAG “juicy,” fine-tuning powerful, and agentic AI the hottest topic.

*Outside preview: multi-shot prompting supplies examples in a prompt; RAG retrieves relevant external knowledge; fine-tuning trains a model further; agentic AI coordinates multi-step tool use.*

## 4. Frontier models versus open models

“Frontier model” is informal. It usually means the biggest, strongest models from the major labs, and most often the closed-source models you pay to use. Sometimes people also use “frontier” for very strong open-source models, so watch the context.

| Idea | Closed-source frontier models | Open-source / open-weight models |
|---|---|---|
| Access | Usually paid API or product access | Weights can be downloaded and run yourself |
| Why they are closed | Training can cost hundreds of millions of dollars, and running enormous models is expensive | The lab releases weights, though not necessarily training data or full methodology |
| Typical examples | GPT, Claude, Gemini, Grok | Llama, Mixtral, Qwen, Gemma, Phi, DeepSeek, gpt-oss |
| Main trade-off | Very capable, but hosted and metered | Can be local and private, but smaller local variants are less capable |

> [!note]
> “Open-source” is often used loosely. Some people prefer “open-weight” because the weights are available even when the training data and methods are not fully released.

## 5. The closed-source frontier families

The lecture’s “big four” are OpenAI, Anthropic, Google, and xAI.

| Lab | Model family | Lecture notes |
|---|---|---|
| OpenAI | GPT | ChatGPT brought GPT-3.5 to wide attention around November 2022. At recording, the lecturer points to GPT-5 and says the earlier o-series, including o1, o3, and o4-mini, has converged with the GPT line. |
| Anthropic | Claude | A West Coast US startup founded by former OpenAI people. Claude comes in Haiku, Sonnet, and Opus varieties; at recording, Sonnet 4.5 is described as the most powerful and neck-and-neck with GPT-5. Claude also powers Claude Code. |
| Google | Gemini | Google started late with Bard, which the lecturer describes as a poor early effort, then caught up. At recording, Gemini 2.5 Pro is current and Gemini 3 is expected soon. Smaller versions may have student or regional deals. |
| xAI | Grok | Grok, with a “k,” is Elon Musk’s model and the fourth headline-grabbing frontier family. |

The lecturer also names a next tier: the model behind Perplexity, Cohere’s models from the Canadian company, and Mistral’s closed and open models from the French company.

You do not need keys for every provider to follow the course; you can watch the comparisons. The lecture postpones systematic model selection and focuses today on recognizing the families and calling them.

## 6. The open-source families

| Family | Source | What the lecture emphasizes |
|---|---|---|
| Llama | Meta | Meta was first to open-source models “in anger.” Llama 4 is the bigger, powerful open release at recording; Llama 3.2 is notable for small 1B and 3B variants that run locally. |
| Mixtral | Mistral | A mixture-of-experts model: smaller specialist models inside, with traffic routed by question type. |
| Qwen | Alibaba Cloud | Less famous than Llama but very powerful; the lecturer recommends trying it. |
| Gemma | Google | The open-source cousin of Gemini. A 270M-parameter variant is tiny enough to be a true small language model, though not especially impressive. |
| Phi | Microsoft | Phi-4 is the latest at recording; the lecturer highlights tool calling and commercial work. |
| DeepSeek | DeepSeek AI | Took attention by storm about six months before recording because it reached frontier-level capability at a fraction of the training cost, then open-sourced it. The main model is 671B parameters; smaller local variants are distilled. |
| gpt-oss | OpenAI | OpenAI’s recent open release at recording, with a smaller version and a larger 120B version. The lecturer speculates DeepSeek’s open release helped push OpenAI to do it. |

Meta’s open-source move is presented as strategically successful: whether or not it was a response to losing headline ground, it made Meta a leader in open-source AI.

DeepSeek’s cost story is the key point. The lecturer contrasts OpenAI spending north of $100 million with DeepSeek’s claimed roughly $4 million training cost. The surprise was efficiency, not that DeepSeek beat GPT-5 or Claude Sonnet 4.5.

The small DeepSeek variants are not simply shrunk DeepSeek. They are smaller Llama or Qwen models trained further on synthetic data generated by the big DeepSeek model. That process is distillation. The lecture notes there are several ways to distill; this is one.

> [!important]
> Model size changes what “local” means. A 1B or 3B model can be convenient on a laptop; a 671B model or the larger gpt-oss variant is not a normal laptop workload.

## 7. Three ways to use a model

| Way | What you are using | Examples |
|---|---|---|
| Packaged product | A user interface and features built around a model | ChatGPT, Claude’s web interface |
| Cloud API | A request to a model running in the cloud, directly or through a service | OpenAI API, Gemini API, Amazon Bedrock, Google Vertex AI, Azure ML, Groq, OpenRouter |
| Local inference | Downloaded weights and code running on your own machine | Ollama, Hugging Face Transformers |

A product is not the same thing as a model. ChatGPT includes UI, memory, web search, and glue code around GPT. Claude’s interface is similar: engineers build an experience around the model.

Cloud APIs can be direct provider calls, calls through local frameworks, or calls through managed services. Groq, with a “q,” is different from Grok, with a “k”: Groq runs open-source models quickly in the cloud using proprietary hardware. OpenRouter routes requests to many model providers.

For local inference, the lecture contrasts two tools:

| Tool | What it does |
|---|---|
| Hugging Face Transformers | You run the model code and weights yourself in Python. It wraps the neural-network code, including Python and C++ pieces, in a usable library. |
| Ollama | A packaged product for running selected open-source models efficiently. It uses optimized C++ and compressed weights in a GGUF file, then exposes a local API on your computer. |

Inference simply means running a model: give it new inputs and get an output.

```mermaid
flowchart TD
    A["Your application"] --> B["Packaged product"]
    A --> C["Cloud API"]
    A --> D["Local inference"]
    B --> E["UI and features around a model"]
    C --> F["Provider or managed service"]
    C --> G["Groq or OpenRouter"]
    D --> H["Ollama"]
    D --> I["Hugging Face Transformers"]
```

> [!warning]
> Do not confuse Grok with Groq. One is a model family; the other is a fast cloud inference service for open-source models.

## 8. Lab setup and the Chat Completions API

*Outputs below are abbreviated, and chat wording varies from run to run.*

In Cursor, open the `LLM ENGINEERING` project, then `week1/day2`. Before running anything, select the kernel: choose **Python Environments**, then the `.venv` matching Python 3.12.

The lecturer also points to the course resources page, which includes slides and will keep growing: [LLM engineering resources](https://edwarddonner.com/2024/11/13/llm-engineering-resources/). Bookmark it.

The Chat Completions API is the simplest standard way to call an LLM. The name is a clue: you pass a conversation so far and ask the model to predict what should come next. It is like predictive text or completing a chat. As a side effect, it answers questions well.

The API was invented by OpenAI, became popular, and is now offered broadly by providers.

*Outside preview: a token is a small unit of text that a model processes or generates.*

### 8.1 Check the OpenAI key

```python
import os

from dotenv import load_dotenv

load_dotenv(override=True)
api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    print(
        "No API key was found - please head over to the troubleshooting "
        "notebook in this folder to identify & fix!"
    )
elif not api_key.startswith("sk-proj-"):
    print(
        "An API key was found, but it doesn't start sk-proj-; please check "
        "you're using the right key - see troubleshooting notebook"
    )
else:
    print("API key found and looks good so far!")
```

Step by step:

1. Import `os` and `load_dotenv`.
2. Load the `.env` file, overriding existing environment values.
3. Read `OPENAI_API_KEY`.
4. If the key is missing, print the troubleshooting message.
5. If the key exists but does not start with `sk-proj-`, print the wrong-key warning.
6. Otherwise, print that the key looks good so far.

**Output:** `API key found and looks good so far!`

> [!warning]
> This check only validates presence and prefix. If it fails, check the `.env` file and the troubleshooting notebook before debugging the API call itself.

## 9. Calling the endpoint with raw HTTP

An endpoint is an HTTP URL you call to make an API request. If APIs and endpoints are new, the lecturer points to the Technical Foundations guide.

The raw call has three parts: headers, a JSON payload, and a POST request to the Chat Completions URL.

```mermaid
flowchart LR
    A["Headers and JSON payload"] --> B["HTTP POST"]
    B --> C["Chat Completions endpoint"]
    C --> D["JSON response"]
    D --> E["choices[0].message.content"]
```

### 9.1 Build the headers and payload

```python
import requests

headers = {
    "Authorization": f"Bearer {api_key}",
    "Content-Type": "application/json",
}

payload = {
    "model": "gpt-6-luna",
    "reasoning_effort": "none",
    "messages": [{"role": "user", "content": "Tell me a fun fact"}],
}

payload
```

Step by step:

1. Import `requests` for HTTP calls.
2. Build headers. `Authorization` uses the standard `Bearer` pattern with the API key. `Content-Type` says the request body is JSON.
3. Build the payload dictionary with the notebook’s model setting and a `messages` list.
4. The message list contains one dictionary with `role: user` and the fun-fact request.
5. The final `payload` expression displays the dictionary that will be sent.

The payload is just JSON-shaped data. The headers authorize you and describe the content type.

### 9.2 POST to the Chat Completions endpoint

```python
response = requests.post(
    "https://api.openai.com/v1/chat/completions",
    headers=headers,
    json=payload,
)

response.json()
```

Step by step:

1. Send an HTTP POST to `https://api.openai.com/v1/chat/completions`.
2. Pass the authorization and content-type headers.
3. Pass `payload` as JSON.
4. Store the HTTP response.
5. Call `response.json()` to inspect the returned JSON.

In REST-style language, a POST can be thought of as creating a resource: here, “chat completions create.” The response contains fields such as an ID and a `choices` list. The first choice contains a `message`, and that message contains `content`.

This works, but it is fussy: you manually assemble HTTP pieces and then dig through JSON dictionaries.

### 9.3 Pull the reply out of the JSON

```python
response.json()["choices"][0]["message"]["content"]
```

Step by step:

1. Parse the response as JSON.
2. Go to the `choices` list.
3. Take index `0`, the first choice.
4. Read its `message` dictionary.
5. Read `content`, which is the model’s reply text.

**Output:** `Fun fact: there are more possible unique games of chess than atoms in the observable universe, about 10^120 possible games.`

The same exchange as plain dialogue:

> **You:** Tell me a fun fact.
>
> **Assistant:** Possible chess games outnumber atoms in the observable universe; the reply gives roughly 10^120 possible games.

The lecturer’s point is not the trivia itself. It is that the reply lives at a predictable path inside the JSON response.

## 10. The Python client library and compatible endpoints

The `openai` package is a Python client library. It is lightweight, open-source wrapper code that manufactures the HTTP request and turns the response into Python objects. It does not contain GPT model code and does not run GPT locally.

Using the client gives you attributes such as `response.choices[0].message.content` instead of dictionary keys. That is cleaner, and editor tooling can help check attribute names.

### 10.1 Use the OpenAI client

```python
from openai import OpenAI

openai = OpenAI()

response = openai.chat.completions.create(
    model="gpt-6-luna",
    reasoning_effort="none",
    messages=[{"role": "user", "content": "Tell me a fun fact"}],
)

response.choices[0].message.content
```

Step by step:

1. Import the `OpenAI` client class.
2. Create a client. By default it looks for `OPENAI_API_KEY` in the environment.
3. Call `openai.chat.completions.create(...)`, which corresponds to POSTing to `/chat/completions`.
4. Pass the notebook’s arguments and the same one-message conversation.
5. Read the reply through Python attributes rather than JSON dictionary keys.

**Output:** `Bananas are berries, but strawberries are not.`

The same exchange as plain dialogue:

> **You:** Tell me a fun fact.
>
> **Assistant:** Bananas count as berries, while strawberries do not.

This is the same kind of cloud call as the raw HTTP version, just wrapped more elegantly.

OpenAI’s API shape became so popular that other providers created OpenAI-compatible endpoints. Google had a Gemini-specific endpoint and added a compatible one. Anthropic held out longest, then also added compatibility.

The notebook illustrates the pattern with a schematic snippet:

```python
gemini = OpenAI(
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    api_key="AIz....",
)
gemini.chat.completions.create(...)
```

Step by step:

1. Create the same kind of client object.
2. Override `base_url` so requests go to another provider’s compatible endpoint.
3. Pass that provider’s API key.
4. Call `chat.completions.create(...)` as before.

This snippet is illustrative, not a complete runnable cell. The important lesson is that `OpenAI` in the code can mean only “use this lightweight client library,” not “use an OpenAI model.”

> [!note]
> If this still feels confusing, review Guide 9 in the guides folder. The mental model is: client library plus base URL plus key equals a call to whichever endpoint you chose.

## 11. Optional: call Gemini through the same client

This part is optional. If you do not want a Google key, skip the next two cells.

To try it, visit [Google AI Studio](https://aistudio.google.com/), create a key at [API keys](https://aistudio.google.com/api-keys), and add it to `.env`:

```text
GOOGLE_API_KEY=AIz...
```

Save the `.env` file after changing it.

### 11.1 Load the Google key

```python
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

load_dotenv(override=True)

google_api_key = os.getenv("GOOGLE_API_KEY")

if not google_api_key:
    print(
        "No API key was found - please be sure to add your key to the .env "
        "file, and save the file! Or you can skip the next 2 cells if you "
        "don't want to use Gemini"
    )
elif not google_api_key.startswith(("AIz", "AQ.")):
    print("An API key was found, but it doesn't start with AIz or AQ.")
else:
    print("API key found and looks good so far!")
```

Step by step:

1. Store Gemini’s OpenAI-compatible base URL.
2. Reload `.env` with override enabled.
3. Read `GOOGLE_API_KEY`.
4. If missing, print the add/save/skip guidance.
5. If present but not starting with `AIz` or `AQ.`, print the prefix warning.
6. Otherwise, print that the key looks good so far.

### 11.2 Ask Gemini for a fun fact

```python
gemini = OpenAI(base_url=GEMINI_BASE_URL, api_key=google_api_key)

response = gemini.chat.completions.create(
    model="gemini-3.1-flash-lite",
    messages=[{"role": "user", "content": "Tell me a fun fact"}],
)

response.choices[0].message.content
```

Step by step:

1. Create a client pointed at Gemini’s compatible endpoint.
2. Pass the Google key.
3. Call `chat.completions.create(...)` with the notebook’s Gemini model setting and the same user message.
4. Read the reply from `response.choices[0].message.content`.

**Output:** `A group of flamingos is called a flamboyance.`

The same exchange as plain dialogue:

> **You:** Tell me a fun fact.
>
> **Assistant:** A group of flamingos is called a flamboyance.

Even though the client class is named `OpenAI`, the request goes to Google because of the base URL and key.

## 12. Local inference with Ollama and Llama

Ollama also exposes an OpenAI-compatible endpoint, but it is on your local machine.

### 12.1 Check that Ollama is running

```python
requests.get("http://localhost:11434").content
```

Step by step:

1. Send a GET request to the local Ollama server.
2. Read the response body as bytes.
3. Confirm that Ollama is running.

**Output:** `b'Ollama is running'`

If this does not show that Ollama is running, open a terminal and run `ollama serve`, or launch the Ollama application. If `ollama serve` says the port is already in use, that usually means Ollama is already running.

### 12.2 Pull Llama

```python
!ollama pull llama3.2
```

Step by step:

1. Use the notebook shell command to ask Ollama to download the model.
2. If the model is already present, this finishes quickly.
3. If not, wait for the download; it takes a few gigabytes.

> [!warning]
> For a smaller machine, the notebook allows `llama3.2:1b`. Do not use `llama3.3` or `llama4` for this local lab; the notebook says they are too big for your computer.

### 12.3 Point the client at localhost

```python
OLLAMA_BASE_URL = "http://localhost:11434/v1"

ollama = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")
```

Step by step:

1. Set the local base URL. The `/v1` path mirrors the versioned API pattern used by OpenAI-compatible endpoints.
2. Create the same client class, but point it at localhost.
3. Pass an API key value because the client expects one; Ollama ignores it locally.

There is no cloud secret and no credit-card-backed API call here. The model runs on your own box.

### 12.4 Ask local Llama for a fun fact

```python
response = ollama.chat.completions.create(
    model="llama3.2",
    messages=[{"role": "user", "content": "Tell me a fun fact"}],
)

response.choices[0].message.content
```

Step by step:

1. Reuse the local Ollama client.
2. Select the model you pulled.
3. Send the same one-message fun-fact request.
4. Read the reply through the same Python attribute path.

**Output:** `Did you know there is a type of jellyfish, Turritopsis, known as the immortal jellyfish?`

The same exchange as plain dialogue:

> **You:** Tell me a fun fact.
>
> **Assistant:** There is a jellyfish called Turritopsis, also known as the immortal jellyfish.

This reply was generated locally. The earlier OpenAI and Gemini replies came from cloud models; this one came from Llama running through Ollama on your machine.

> [!tip]
> Local inference is useful when data must not leave your computer. The lecturer jokes that you could unplug from the internet: the video would stop, but the local model call would still work.

The trade-off is explicit:

| Benefit | Cost |
|---|---|
| No API charges | Significantly less power than a frontier model |
| Data does not leave your box | Smaller local models are less capable on difficult tasks |

The lecturer notes that a local Llama can be roughly a thousand times smaller than frontier models, and that shows up in capability.

> [!warning]
> The model name in the call must match a model you have pulled. If you use the smaller variant, pull that variant and use its exact name, or Ollama will return an error.

## 13. Local distilled DeepSeek

The next experiment uses a very small DeepSeek variant. The lecture explains that this is DeepSeek distilled into Qwen: a small Qwen model trained further on synthetic data generated by the large DeepSeek model.

### 13.1 Pull the small DeepSeek variant

```python
!ollama pull deepseek-r1:1.5b
```

Step by step:

1. Ask Ollama to download the small DeepSeek variant.
2. Wait for the download to finish before calling it.
3. Once Ollama reports success, the model is available locally.

### 13.2 Ask distilled DeepSeek for a fun fact

```python
response = ollama.chat.completions.create(
    model="deepseek-r1:1.5b",
    messages=[{"role": "user", "content": "Tell me a fun fact"}],
)

response.choices[0].message.content
```

Step by step:

1. Keep using the same local Ollama client.
2. Change only the selected model to the pulled DeepSeek variant.
3. Send the same fun-fact message.
4. Read the reply from the same response path.

**Output:** `The sun can look like a golden crown at sunset, with coloration changing with weather and the sun's position.`

The same exchange as plain dialogue:

> **You:** Tell me a fun fact.
>
> **Assistant:** At sunset the sun can look like a golden crown; its color changes with weather and whether it is high or low in the sky.

The lecturer finds this answer less riveting than the frontier-model answers, but still credible. That is the point: the variant is about half the size of the local Llama used above and far smaller than frontier models, yet it can still produce a plausible response.

| Exchange | Where inference happened | What it demonstrates |
|---|---|---|
| Raw HTTP call | OpenAI cloud | The endpoint call without a client library |
| OpenAI client call | OpenAI cloud | The same call wrapped in Python objects |
| Gemini compatible call | Google cloud | Same client pattern, different base URL and key |
| Ollama Llama call | Local machine | Open-weight model through a local compatible endpoint |
| Ollama DeepSeek call | Local machine | A distilled small model with weaker but still plausible output |

The suggested experiment is to keep pulling and trying different open-source models through Ollama, asking fun facts or any questions you like, and comparing what different sizes can do.

## 14. Homework and suggested experiments

The assignment is to take the web-page summarization project and make it run locally through Ollama instead of OpenAI. The result should still produce a summarized Markdown version of a website, but using an open-source model of your choice.

A clean way to approach it:

1. Start from the existing web-page summarizer logic.
2. Keep the page-fetching and summarization flow.
3. Replace the cloud client setup with the local Ollama pattern: local base URL, placeholder key, and a pulled local model.
4. Run it and inspect the Markdown summary.
5. Personalize it: change the system prompt, output language, tone, or another aspect that makes the summarizer yours.
6. Put your version in `community contributions` and consider opening a pull request.

The notebook says there is a solution in the solution folder, but encourages you not to look first. The change is meant to be small: copy the earlier pattern, adjust the client, and make it work.

| Homework benefit | Homework trade-off |
|---|---|
| No API charges | Less power than a frontier model |
| Data stays on your machine | You must pull and run a suitable local model |
| Same technique can be reused for later projects if you prefer not to use paid APIs | Local model quality depends heavily on size and task |

Suggested experiments from the lecture and lab:

- Try different open-source models locally via Ollama.
- Ask fun facts or your own questions and compare answers.
- Use the smaller Llama variant if your machine is slow or small.
- Change the summarizer’s system prompt, language, or tone.
- Add print statements and inspect intermediate values while learning.
- Apply the pattern to a personal or work problem, not just the toy example.

## 15. Ollama installation recap and failure cases

Installation recap from the notebook:

1. Visit [ollama.com](https://ollama.com) and install Ollama.
2. The local server should already be running after installation.
3. Visit [http://localhost:11434/](http://localhost:11434/) and look for `Ollama is running`.
4. If it is not running, open Terminal on Mac or PowerShell on Windows and run `ollama serve`.
5. In another terminal, run `ollama pull llama3.2`.
6. Check the local URL again.
7. If Ollama is slow, pull `llama3.2:1b` and use that smaller variant in the code.

| Symptom | What the lecture or notebook says to do |
|---|---|
| No OpenAI key found | Check `.env` and the troubleshooting notebook |
| OpenAI key has the wrong prefix | Make sure you are using the right key |
| No Google key | Add and save `GOOGLE_API_KEY`, or skip the Gemini cells |
| Google key has the wrong prefix | Check that it starts with `AIz` or `AQ.` |
| Ollama health check fails | Run `ollama serve` or launch the Ollama app |
| `ollama serve` says port already in use | Ollama is probably already running |
| Model call fails because model is missing | Pull the exact model name first |
| Machine is small or slow | Use the smaller Llama variant |
| Local model is much weaker than frontier models | Expected trade-off; local variants are much smaller |
| You want privacy and no API charges | Use local inference, accepting the capability trade-off |

> [!important]
> Most failures in this lab are setup failures: missing key, unsaved `.env`, Ollama not running, or a model name that has not been pulled. Check those before assuming the API pattern is wrong.

## 16. Key takeaways

- Frontier usually means the major closed-source models, but the word is informal and sometimes includes strong open models.
- Open-source often really means open-weight: weights are available, while training data and methods may not be.
- A product such as ChatGPT is not just a model; it includes UI and features around the model.
- The Chat Completions API is a standard way to ask a model to continue a conversation.
- An endpoint is just an HTTP URL. Headers authorize you; the payload carries the request; the response contains the reply.
- The OpenAI Python package is a lightweight wrapper around HTTP calls, not GPT model code.
- OpenAI-compatible endpoints let the same client pattern call different providers by changing base URL and key.
- Ollama gives you a local compatible endpoint, so local inference can use the same code shape.
- Local inference gives privacy and no API charges, but smaller models are less capable.
- Distillation can create small local variants by training a smaller model on synthetic data from a larger one.
- The best way to learn is to run, inspect, change, and apply the code to something real.

## 17. What comes next

The next session compares frontier models through their products and websites, getting a feel for what each is good at and where it is weaker. The goal is a deeper practical perspective on the models, not just their names.

## 18. Glossary

| Term | Meaning in this day’s material |
|---|---|
| LLM | Large language model; a model that generates language. |
| SLM | Small language model; the lecture uses this for very small variants, while noting that a 3B model is still fairly large. |
| Frontier model | Informal term for the strongest major-lab models, usually closed-source. |
| Frontier lab | A major company building frontier models. |
| Closed-source model | A model you typically access through a paid product or API rather than download and run yourself. |
| Open-source / open-weight model | A model whose weights are released; training data and methods may still be unavailable. |
| Weights | The learned values downloaded and used to run a model. |
| Parameters | The size counts used in the lecture, such as 1B, 3B, 120B, or 671B. |
| Multimodal model | A model discussed as generating images and audio as well as language. |
| Mixture of experts | A model with smaller specialist models inside, routing questions to different specialists. |
| Synthetic data | Data generated by a model, used here to train smaller distilled variants. |
| Distillation | Training a smaller model using data generated by a larger model; the lecture notes there are several ways to do it. |
| Inference | Running a model on new inputs to get an output. |
| Packaged product | A user-facing application built around a model, such as ChatGPT. |
| API | A way for code to call a service or model. |
| Endpoint | An HTTP URL that receives an API request. |
| HTTP header | Metadata sent with a request, such as authorization or content type. |
| Bearer token | The `Authorization: Bearer ...` pattern used to send an API key. |
| JSON | The data format used for the request payload and response. |
| Payload | The dictionary or JSON body sent to the endpoint. |
| POST | An HTTP request method; the lecturer likens it to creating a resource. |
| Chat Completions API | The standard API shape where you pass messages and ask the model to predict the next reply. |
| Token | See the labeled outside preview in the lab section. |
| Python client library | Lightweight code that wraps HTTP calls and returns Python objects. |
| OpenAI-compatible endpoint | Another provider’s endpoint that accepts the same request shape as OpenAI’s Chat Completions API. |
| Base URL | The endpoint root a client should call instead of its default. |
| API key | A secret used to authorize a cloud API call; Ollama ignores the local placeholder. |
| `.env` | A file for local secrets and configuration loaded by `load_dotenv`. |
| Kernel | The Python environment a notebook runs in; the lab selects the `.venv` with Python 3.12. |
| Ollama | A packaged local runner for selected open-source models, exposing a local API. |
| GGUF | The compressed weight file format used by Ollama in the lecture’s description. |
| Hugging Face Transformers | A library for running model code and weights yourself in Python. |
| Groq | A cloud service for fast open-source model inference, spelled with a “q.” |
| Grok | xAI’s model family, spelled with a “k.” |
| OpenRouter | A platform that routes requests to many model providers. |
| Managed model service | A cloud service such as Bedrock, Vertex AI, or Azure ML that runs models for you. |
| Pull request | A proposed code change that can be merged into a project. |
| RAG | Named technique; see the labeled outside preview in the building-blocks section. |
| Fine-tuning | Named technique; see the labeled outside preview in the building-blocks section. |
| Agentic AI | Named technique; see the labeled outside preview in the building-blocks section. |
| Multi-shot prompting | Named technique; see the labeled outside preview in the building-blocks section. |