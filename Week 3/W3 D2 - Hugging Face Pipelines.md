---
title: "Hugging Face Pipelines - Week 3 Day 2 Explained"
aliases:
  - Week 3 Day 2
  - HF Pipelines Day 2
  - Pipelines Explained
tags:
  - ai-course
  - week-3
  - huggingface
  - pipelines
  - inference
  - colab
  - open-source
---

> [!summary]
> Hugging Face gives you a high-level API called **pipelines**: build one with `pipeline("task")`, then call it like a function with your input. Today the lecturer uses that two-line pattern for eleven open-source inference jobs - sentiment, entities, question answering, summarisation, two translations, zero-shot classification, text generation, image generation and speech - all on a free Colab T4.

## 1. What today is

- Understand that Hugging Face is two things (the Hub and the libraries), and that the libraries have two levels: **pipelines** (easy) and **tokenizers plus models** (powerful).
- Use pipelines for a batch of common **inference** tasks with pre-configured, sensible defaults.
- Generate **text, images and audio** with the same simple pattern.
- Get comfortable in Google Colab: checking the GPU, ignoring harmless warnings, and recovering when the runtime breaks.
- Everything is open source and free, so the real goal of the day is to experiment.

## Map of this note

- [[#1. What today is]]
- [[#2. Hugging Face is two things, and the API has two levels]]
- [[#3. Training versus inference]]
- [[#4. Colab pro tips before you run anything]]
- [[#5. Setup: notebook, T4 and Hugging Face token]]
- [[#6. How every pipeline works]]
- [[#7. The lab, cell by cell]]
    - [[#7.1 Cell 1 - installs and version pinning]]
    - [[#7.2 Cell 2 - check the GPU]]
    - [[#7.3 Cell 3 - imports]]
    - [[#7.4 Cell 4 - log in to Hugging Face]]
    - [[#7.5 Cell 5 - sentiment analysis with the default model]]
    - [[#7.6 Cell 6 - the same pipeline, a harder sentence]]
    - [[#7.7 Cell 7 - a better sentiment model]]
    - [[#7.8 Cell 8 - named entity recognition]]
    - [[#7.9 Cell 9 - question answering with context]]
    - [[#7.10 Cell 10 - summarization]]
    - [[#7.11 Cell 11 - translation, English to French]]
    - [[#7.12 Cell 12 - translation, English to Spanish]]
    - [[#7.13 Interlude: why not just use ChatGPT]]
    - [[#7.14 Cell 13 - zero-shot classification]]
    - [[#7.15 Cell 14 - text generation]]
    - [[#7.16 Cell 15 - image generation]]
    - [[#7.17 Cell 16 - audio generation]]
- [[#8. All the other pipelines]]
- [[#9. Colab extras: corgi mode and power level]]
- [[#10. Failure cases and gotchas]]
- [[#11. Experiments the lecturer suggests]]
- [[#12. Key takeaways]]
- [[#13. What comes next]]
- [[#14. Glossary]]

## 2. Hugging Face is two things, and the API has two levels

Hugging Face is **the Hub** (the website where models are published and browsed) and **the code libraries** you run yourself. The libraries themselves split into two levels.

```mermaid
flowchart TD
    HF["Hugging Face"] --> HUB["The Hub: the website of models"]
    HF["Hugging Face"] --> LIB["The code libraries"]
    LIB --> HIGH["High level: pipelines"]
    LIB --> LOW["Low level: tokenizers and models"]
    HIGH --> QUICK["Common tasks, pre-configured, fast to run"]
    LOW --> DEEP["Tokens, model calls, the deep neural network"]
```

| | Pipelines (high level) | Tokenizers and models (low level) |
|---|---|---|
| What it is | A simple interface built on top of the lower level | The granular API onto the underlying network |
| Best for | Out-of-the-box, pre-configured inference tasks | Messing with tokens and individual model calls |
| Effort | A few lines, sensible defaults picked for you | A real learning curve |
| Payoff | Get running and experimenting immediately | The most power and the most control |

The tasks the lecturer lists as classic pipeline material: sentiment analysis (happy or sad sentence, positive or negative review), classification, named entity recognition (tagging words as people, places and so on), question answering given context, summarisation, and translation. On top of those you can generate text, images and audio.

> [!note]
> Pipelines exist because you *could* do all of this with the lower-level libraries, but Hugging Face wrote the plumbing for the common cases so you do not have to.

## 3. Training versus inference

| Activity | What happens |
|---|---|
| Training | You feed the model lots of data so it adapts and gets better; it updates its internal settings, the parameters or weights |
| Fine-tuning | Training a model that has already had some training |
| Inference | Running an already-trained model on new inputs it never saw during training; also called execution or running a model |

The "P" in GPT stands for **pre-trained**: OpenAI spent something like a hundred million dollars pushing the internet through the model so it became very good at predicting the next token. Once that huge palaver is done, everything you do with the model afterwards is inference. Calling GPT, Claude or Gemini through an API is inference too.

> [!important]
> The pipelines API is **inference only**. Fine-tuning and training your own model come later in the course and need the lower-level Hugging Face APIs.

The lecturer also shares his recorded playlist on parameters, training and inference: https://www.youtube.com/playlist?list=PLWHe-9GP9SMMdl6SLaovUQF2abiLGbMjs

## 4. Colab pro tips before you run anything

**Pro tip 1: data science code is chatty.** Libraries emit notes, messages and deprecation warnings constantly. A deprecation warning only means something *may be removed in future* - it still works now. Glance at them, do not let them hold you up, and remember what you saw in case it becomes a clue when something actually breaks later.

> [!tip]
> Build the instinct for "this is a real error and something is broken" versus "this is just Hugging Face being talkative". Until then, let the warnings wash over you.

**Pro tip 2: the misleading CUDA error.** Mid-session you may hit something like `Runtime error: CUDA is required but not available for bitsandbytes. Please consider installing [...]`. People read that, start installing packages, changing versions, and end up pages deep in installs and stuck.

The real cause: Google bumped you off a GPU box onto a CPU box, and the little notice about it is easy to miss. Nothing is installed or working on the new machine.

```mermaid
flowchart TD
    E["CUDA is required but not available"] --> R["Runtime menu: disconnect and delete runtime"]
    R --> C["Edit menu: clear all outputs"]
    C --> T["Connect to a fresh T4, top right"]
    T --> V["View resources: confirm you have a GPU"]
    V --> P["Rerun cells from the top, pip installs first"]
```

> [!warning]
> Do not try to fix that error by installing or re-versioning packages. Reset the runtime instead.

Two more runtime habits from the lecture: check the runtime type is a **hosted T4** runtime, and keep **View resources** open on the right so you can watch GPU RAM. `Runtime > Restart session` clears RAM but keeps your disk, which matters later when the image model fills the GPU.

## 5. Setup: notebook, T4 and Hugging Face token

**Finding the notebook.** In Cursor, open the week 3 folder, then day 2 (Hugging Face pipelines), and click the Colab link there. The notebook itself is at https://colab.research.google.com/drive/1aMaEw8A56xs0bRM4lu8z7ou18jqyybGm

**The Hugging Face account.** A free account on https://huggingface.co is required. Avatar menu, then Tokens, then create an API token - and it must have **WRITE** permissions, otherwise things will go wrong. Add it to Colab secrets with the key button in the left sidebar, as `HF_TOKEN`.

> [!important]
> Even if you created the token yesterday, you must click the key icon and turn on the switch for **this** notebook every time. Colab remembers the token; it does not automatically grant each notebook access.

**The GPU.** Connect to a T4 from the top right. You should see a Tesla T4 with about 15GB of GPU RAM.

## 6. How every pipeline works

Two steps, and only two.

```python
# Step 1: build the pipeline (this does not run the task)
my_pipeline = pipeline(task, model=xx, device=xx)

# Step 2: call it as often as you like
my_pipeline(input1)
my_pipeline(input2)
```

1. **Create the pipeline.** The `task` is the only thing you must pass. `model` is optional - leave it out and Hugging Face picks a default for that task; or name any model from the Hub. `device` is optional - ask for the GPU explicitly.
2. **Call it.** The pipeline object is effectively a function. Building it is a one-time cost (including the model download); afterwards you can throw as many inputs at it as you want, quickly.

```mermaid
flowchart LR
    T["Pick a task"] --> P["pipeline(task, model, device)"]
    P --> D["Model downloaded once"]
    D --> F["my_pipeline is callable"]
    F --> I1["my_pipeline(input1)"]
    F --> I2["my_pipeline(input2)"]
    I1 --> R1["result"]
    I2 --> R2["result"]
```

| Device string | Where you use it |
|---|---|
| `"cuda"` | An NVIDIA GPU, like the Colab T4, or a PC with an NVIDIA chip. CUDA is NVIDIA's technology, similar to C++, for massively parallel maths on graphics cards |
| `"mps"` | Apple Silicon Macs. Metal Performance Shaders, Apple's graphics libraries |

> [!warning]
> When you skip `model=`, Hugging Face warns that using a pipeline without specifying a model name and revision is not recommended in production. That is fine for learning and experimenting; just know it is picking a default for you.

## 7. The lab, cell by cell

*Outputs below are abbreviated and paraphrased from the lecture; exact scores, wording and generated content will vary on your run.*

### 7.1 Cell 1 - installs and version pinning

```python
!pip install -q --upgrade datasets==3.6.0 transformers==4.57.6 huggingface_hub diffusers
```

1. Pip installs always live in the top cell, and you rerun them whenever you land on a fresh machine.
2. `-q` means quiet, so pip does not fill your screen with output.
3. `--upgrade` means reinstall according to these instructions even if the package is already present.
4. `datasets` ships pre-installed on every Colab, but it is forced to `3.6.0` here: a later release changed things and broke some Hugging Face code.
5. Forcing an exact version like this is called **pinning a version**. Expect more pins in future notebooks - things change and people break things, so course authors keep re-pinning. The extra fix in this cell came from student Daniel M.

> [!note]
> If your kernel resets or you get moved to a new box, this cell must run again before anything else.

### 7.2 Cell 2 - check the GPU

```python
gpu_info = !nvidia-smi
gpu_info = '\n'.join(gpu_info)

if gpu_info.find('failed') >= 0:
    print('Not connected to a GPU')
else:
    print(gpu_info)

if gpu_info.find('Tesla T4') >= 0:
    print("Success - Connected to a T4")
else:
    print("NOT CONNECTED TO A T4")
```

1. `!nvidia-smi` runs the NVIDIA system tool and captures its output as a list of lines.
2. Those lines are joined into one string so they can be searched.
3. If the output contains "failed", you are not on a GPU at all.
4. Otherwise the full GPU report prints, and a second check confirms specifically that it is a Tesla T4.

**Output:** `... Tesla T4 ... Success - Connected to a T4`

### 7.3 Cell 3 - imports

```python
import torch
import soundfile as sf
from datasets import load_dataset
from diffusers import DiffusionPipeline
from google.colab import userdata
from huggingface_hub import login
from transformers import pipeline
from IPython.display import Audio
```

1. `pipeline` from `transformers` is the key import of the day.
2. `DiffusionPipeline` from `diffusers` is the equivalent family of pipelines for diffusion models, which generate images rather than text.
3. `userdata` reads your Colab secret, `login` signs you in to the Hub.
4. `load_dataset`, `soundfile` and `Audio` are here for the speech example at the end.

### 7.4 Cell 4 - log in to Hugging Face

```python
hf_token = userdata.get('HF_TOKEN')

if hf_token and hf_token.startswith("hf_"):
    print("HF key looks good so far")
else:
    print("HF key is not set - please click the key in the left sidebar")

login(hf_token, add_to_git_credential=True)
```

1. Pull the token out of Colab secrets.
2. Sanity-check it exists and starts with `hf_`, the prefix Hugging Face tokens use.
3. If it is missing, the message tells you exactly where to go: the key icon in the left sidebar.
4. Log in to the Hub with that token.

**Output:** `HF key looks good so far`

### 7.5 Cell 5 - sentiment analysis with the default model

```python
my_simple_sentiment_analyzer = pipeline("sentiment-analysis", device="cuda")

result = my_simple_sentiment_analyzer(
    "I'm super excited to be on the way to LLM mastery!"
)
print(result)
```

1. Create the pipeline: task first, then the GPU device. No model is named, so a default is chosen.
2. A wall of text appears: "No model was supplied, defaulting to...", the production warning, and "Device set to use cuda". All expected.
3. Call the pipeline with a sentence. It classifies the sentiment and returns a label with a confidence score.
4. This ran on the machine you are renting from Google, not on your laptop.

**Output:** `[{'label': 'POSITIVE', 'score': 0.999...}]`

### 7.6 Cell 6 - the same pipeline, a harder sentence

```python
result = my_simple_sentiment_analyzer(
    "I should be more excited to be on the way to LLM mastery!"
)
print(result)
```

1. No new pipeline is built - the existing one is simply called again with a different input.
2. This sentence is deliberately tricky: "I should be more excited" is really a lukewarm sentiment.
3. Any model hunting for obvious clues will see the enthusiastic words and call it positive.

**Output:** `[{'label': 'POSITIVE', 'score': 0.901...}]`

> [!note]
> Still positive, but less confident than before. The lecturer counts this as a misclassification - a good reminder that a confident-looking score is not the same as a correct answer.

### 7.7 Cell 7 - a better sentiment model

```python
better_sentiment = pipeline(
    "sentiment-analysis",
    model="nlptown/bert-base-multilingual-uncased-sentiment",
    device="cuda",
)

result = better_sentiment(
    "I should be more excited to be on the way to LLM mastery!!"
)
print(result)
```

1. Same task, but now `model=` names a specific model from the Hub.
2. Reading the name, as the lecturer does: **BERT** is a famous early transformer from Google; **uncased** means it ignores case, so uppercase and lowercase are treated alike; **multilingual** means it handles several languages; **sentiment** is what it was built for.
3. This model returns a **star rating** rather than a plain positive/negative label, which is a more refined answer.
4. The lecturer first tried the "I'm super excited" sentence on it and got five stars at roughly 60% confidence, then ran the lukewarm sentence shown in the cell.

**Output:** `[{'label': '3 stars', 'score': ...}]`

| Model | Input | Result reported in the lecture |
|---|---|---|
| Default sentiment model | "I'm super excited..." | POSITIVE, about 99.9% |
| Default sentiment model | "I should be more excited..." | POSITIVE, about 90.1% |
| nlptown star-rating model | "I'm super excited..." | 5 stars, about 60% confidence |
| nlptown star-rating model | "I should be more excited...!!" | 3 stars |

> [!tip]
> A three-star review is distinctly iffy in real life, so the star model read the sentence better. Browse the Hub's Models tab, filter by task, read who made each model, its results and its stars, and try a few - pipelines make swapping models trivial.

### 7.8 Cell 8 - named entity recognition

```python
ner = pipeline("ner", device="cuda")

result = ner(
    "AI Engineers are learning about the amazing pipelines from "
    "HuggingFace in Google Colab from Ed Donner"
)

for entity in result:
    print(entity)
```

1. The task string is `"ner"` - named entity recognition, which tags words by the kind of thing they refer to.
2. The sentence is deliberately packed with entities.
3. The result is a list, so the cell iterates and prints one entry per tagged token, each with an index.
4. More warnings appear on the way; ignore them.

**Output:** `{'entity': 'ORG', ...} ... {'entity': 'MISC', ...} ... {'entity': 'PER', ...}`

| Tag | Meaning |
|---|---|
| ORG | Organisation |
| MISC | Miscellaneous |
| PER | Person |

What the lecturer observed in the output: "AI" and "Engineers" came back as the first entities; "HuggingFace" was split across tokens because the model works token by token, but the pieces belong to the same thing; "Google Colab" was tagged MISC because the model does not know what it is; and "Ed Donner" was correctly tagged PER.

> [!note]
> Pulling the things a sentence refers to out of free text is a genuinely useful business capability, not just a demo.

### 7.9 Cell 9 - question answering with context

```python
question = "What are Hugging Face pipelines?"
context = "Pipelines are a high level API for inference of LLMs with common tasks"

question_answerer = pipeline("question-answering", device="cuda")
result = question_answerer(question=question, context=context)
print(result)
```

1. Define a question and a short context that contains the answer.
2. Build the question-answering pipeline.
3. Call it with both `question=` and `context=`; it extracts the answer from the context.
4. The answer is not rocket science, and these are quite small models - but it works.

**Output:** `{'answer': 'a high level API for inference of LLMs with common tasks', ...}`

> [!note]
> The first call is slow because the model has to download. That cost is paid once when building the pipeline; every call afterwards is fast. The lecturer's runs look quick only because he had already downloaded everything.

**The building-block idea.** Question answering only works if you can supply relevant context. So: run NER on the incoming question, take the entities it finds, look them up in your database, and feed what you find back in as the context. If a customer is chatting about a product, NER plucks out the product name, your database supplies the details, and the QA pipeline answers.

```mermaid
flowchart LR
    Q["Customer question"] --> N["NER pipeline"]
    N --> E["Entities, e.g. a product name"]
    E --> DB["Look them up in your database"]
    DB --> C["Context"]
    Q --> QA["Question answering pipeline"]
    C --> QA
    QA --> A["Answer"]
```

> [!note]
> One-line preview: RAG (retrieval-augmented generation) is the more general way of fetching relevant material and handing it to the model as context; the course covers it properly in a couple of weeks.

### 7.10 Cell 10 - summarization

```python
summarizer = pipeline("summarization", device="cuda")

text = """
The Hugging Face transformers library is an incredibly versatile and powerful tool for natural language processing (NLP).
It allows users to perform a wide range of tasks such as text classification, named entity recognition, and question answering, among others.
It's an extremely popular library that's widely used by the open-source data science community.
It lowers the barrier to entry into the field by providing Data Scientists with a productive, convenient way to work with transformer models.
"""

summary = summarizer(text, max_length=50, min_length=25, do_sample=False)
print(summary[0]['summary_text'])
```

1. Build the summarization pipeline.
2. The input is a few sentences of the lecturer's waffle about the transformers library.
3. Call it with the length settings from the notebook.
4. The result is a list; take the first item and read its `summary_text`.

**Output:** `The Hugging Face transformers library is an incredibly versatile and powerful tool for natural language processing ...`

### 7.11 Cell 11 - translation, English to French

```python
translator = pipeline("translation_en_to_fr", device="cuda")

result = translator(
    "The Data Scientists were truly amazed by the power and simplicity "
    "of the HuggingFace pipeline API."
)
print(result[0]['translation_text'])
```

1. Here the language pair is part of the task name: `translation_en_to_fr`.
2. No model is named, so the default for that pair is used.
3. Call it with the English sentence and read `translation_text` from the first result.

**Output:** `...`

The lecturer declined to read the French aloud, on the grounds that his high-school French would not survive scrutiny.

### 7.12 Cell 12 - translation, English to Spanish

```python
translator = pipeline(
    "translation_en_to_es",
    model="Helsinki-NLP/opus-mt-en-es",
    device="cuda",
)

result = translator(
    "The Data Scientists were truly amazed by the power and simplicity "
    "of the HuggingFace pipeline API."
)
print(result[0]['translation_text'])
```

1. Same pattern, different language pair, and this time an explicit model from the Hub.
2. Translation models are listed here, already filtered: https://huggingface.co/models?pipeline_tag=translation&sort=trending
3. Filter by language and pick the model that translates the pair you need.

**Output:** `...`

> [!note]
> There is a real movement behind translators for rarer and fading languages, so that more people can use them. The Hub has a lot of models for exactly that.

### 7.13 Interlude: why not just use ChatGPT

You could do summarisation and translation with a frontier API. The lecturer's answer:

| | Frontier API | Small open-source model via a pipeline |
|---|---|---|
| Cost | You pay for it | Basically free here; cheap even at scale |
| Compute | Trillions of calculations | A much smaller model |
| Specialisation | General purpose | Optimised or fine-tuned for just this task |
| Speed | Slower for the same job | Very fast |
| Ownership | Someone else's service | You have the code and the weights |

> [!important]
> By focusing on one task with a small model specialised for it, you do more with less: more accomplished, at a very cheap price point, very fast.

### 7.14 Cell 13 - zero-shot classification

```python
classifier = pipeline("zero-shot-classification", device="cuda")

result = classifier(
    "Hugging Face's Transformers library is amazing!",
    candidate_labels=["technology", "sports", "politics"],
)
print(result)
```

1. **Zero-shot** means no examples: you hand over a sentence and some buckets, and ask which bucket it belongs in.
2. The buckets here are technology, sports and politics.
3. Warnings first, as always, then the ranked labels with scores.

**Output:** `{'labels': ['technology', 'sports', 'politics'], 'scores': [0.95..., 0.03..., 0.018...]}`

| Label | Score reported in the lecture |
|---|---|
| technology | about 95% |
| sports | about 3% |
| politics | about 1.8% |

> [!tip]
> Experiment with what kinds of buckets work well, and with different models - see whether any model can be absolutely confident that this sentence is technology.

### 7.15 Cell 14 - text generation

```python
generator = pipeline("text-generation", device="cuda")

result = generator(
    "If there's one thing I want you to remember about using HuggingFace "
    "pipelines, it's"
)
print(result[0]['generated_text'])
```

1. The default model here is **GPT-2**, from a bygone era, kept because it is instructive fun.
2. You pass a prompt that ends mid-sentence and the model continues it.
3. Read `generated_text` from the first result.

**Output:** `If there's one thing ... it's that you don't need to be a programmer to understand how they work. The best way to learn about them is simply by using it for a few days ...`

The continuation as the lecturer read it out:

> **You:** If there's one thing I want you to remember about using HuggingFace pipelines, it's
> **Assistant:** ...that you don't need to be a programmer to understand how they work. The best way to learn about them is simply by using it for a few days. However, there are some things you should do to learn the tools. You can use the following commands to add some features into your Hugo lists... this means you can use any tool, such as HuggingFace's own plugin, for example.

> [!note]
> The analogy: GPT-2 is like picking up your phone and pressing the predictive text button again and again - if anything, worse than predictive text. The opening is plausible, then it drifts into complete nonsense, delivered earnestly with parentheses.

> [!important]
> What an LLM actually does is generate *believable* text, not true text. It imitates plausible tokens. That bigger models are so often truthful is remarkable and slightly surprising; with a small early model you see the believable nonsense underneath.

### 7.16 Cell 15 - image generation

```python
import torch
from diffusers import AutoPipelineForText2Image
from IPython.display import display

pipe = AutoPipelineForText2Image.from_pretrained(
    "stabilityai/sdxl-turbo",
    torch_dtype=torch.float16,
    variant="fp16",
)
pipe.to("cuda")

prompt = "A class of students learning AI engineering in a vibrant pop-art style"
image = pipe(prompt=prompt, num_inference_steps=4, guidance_scale=0.0).images[0]
display(image)
```

1. Pipelines are not only for transformers: this is the diffusion side, the image-generating models, via `diffusers`.
2. Load the pretrained pipeline, then move it onto the GPU with `.to("cuda")`.
3. Naming, since the lecturer muddled it previously: **Stable Diffusion** is the model, **Stability AI** is the company, and this one is **SDXL Turbo**.
4. Run the prompt and take the first image from `.images`.
5. Display it inline.

**Output:** `a pop-art style image of a class learning AI engineering, shown inline`

> [!warning]
> This cell can take around ten minutes and very nearly maxes out the T4's GPU. If it fails, use `Runtime > Restart session` and rerun this cell - you do not need to rerun the pip install after a mere session restart, because the packages are still on disk.

> [!note]
> A deprecation complaint says to use `dtype` instead of `torch_dtype`. You are free to make that change; as written it still works fine. The image is not fantastic, but perfectly decent for a tiny free cloud box.

### 7.17 Cell 16 - audio generation

```python
import torch
import soundfile as sf
from datasets import load_dataset
from transformers import pipeline
from IPython.display import Audio

synthesiser = pipeline("text-to-speech", "microsoft/speecht5_tts", device="cuda")

embeddings_dataset = load_dataset(
    "matthijs/cmu-arctic-xvectors",
    split="validation",
    trust_remote_code=True,
)
speaker_embedding = torch.tensor(embeddings_dataset[7306]["xvector"]).unsqueeze(0)

speech = synthesiser(
    "Hi to an artificial intelligence engineer, on the way to mastery!",
    forward_params={"speaker_embeddings": speaker_embedding},
)
Audio(speech["audio"], rate=speech["sampling_rate"])
```

1. Exactly the same shape as every other pipeline: create it, then call it. The model is Microsoft's **SpeechT5** text-to-speech synthesiser.
2. Load the dataset of speaker vectors and pull out one entry as a tensor.
3. That speaker embedding is the extra ingredient you pass in: it describes the type of voice you want.
4. Call the synthesiser with your text and the embedding in `forward_params`.
5. Play the returned audio at its own sampling rate.

**Output:** `an audio player: "Hi to an artificial intelligence engineer, on the way to mastery!"`

> [!warning]
> If you get an error about `datasets` here, it means the pinned install at the top never ran on this machine. Start again with a new server and run that pip install cell first. The GPU is also nearly full by this point, so a session restart may be needed.

## 8. All the other pipelines

That was a tour of the main pipelines, but there are many more, for both transformers and diffusers. The links (added at student Lucky P's suggestion):

- Transformers pipelines and their task list: https://huggingface.co/docs/transformers/main_classes/pipelines - scroll down to Tasks and expand the parameters to see them all.
- Diffusers pipelines, the image-related equivalents: https://huggingface.co/docs/diffusers/en/api/pipelines/overview

> [!tip]
> The mission for the day is to explore and experiment. Pipelines are easy, the models are open source and free, and everything you find was built and shared by someone for you to use. The lecturer asks you to send him cool examples of other pipelines.

## 9. Colab extras: corgi mode and power level

A student pointed the lecturer at Colab's miscellaneous settings, and he insists it is important you know the features at your disposal.

1. Open Settings, go to Miscellaneous, tick **Corgi mode**, and save. A corgi runs across the top of your Colab. Why did Google feel the need? Presumably: why not.
2. You are not limited to corgis - there are kitties and crabs too, should you desire. Useful if your manager ever doubts you are working hard enough.
3. There is also a **power level** setting, sadly defaulting to no power. Turn it up and things go a bit crazy: sparks, and a combo score on the right to demonstrate your power.

> [!tip]
> Many power used with caution. The lecturer works with many power, but turned it back to no power for the rest of the course.

## 10. Failure cases and gotchas

| Symptom | Real cause | What to do |
|---|---|---|
| `CUDA is required but not available for bitsandbytes...` | Google moved you from a GPU box to a CPU box mid-session | Disconnect and delete runtime, clear all outputs, connect a fresh T4, rerun from the top including pip installs |
| Screens of warnings and deprecation notices | The libraries being chatty | Glance, note them, carry on; they are clues only if something breaks later |
| "No model was supplied, defaulting to..." plus a production warning | You did not pass `model=` | Expected for experiments; name a model and revision for production |
| "HF key is not set" | The secret is not enabled for this notebook | Click the key icon and turn on the switch, even if you set the token up before |
| Anything fails after a kernel reset | Installs live on the machine, not in the notebook | Rerun the top pip install cell |
| Error mentioning `datasets` in the audio cell | The pinned `datasets==3.6.0` install never ran here | New server, run the install cell first |
| Image cell fails or GPU nearly full | SDXL Turbo almost maxes the T4 | `Runtime > Restart session`, rerun the cell; installs survive on disk |
| First call to a new pipeline is slow | The model is downloading | Wait once; later calls are fast |
| Lukewarm sentence classified as POSITIVE | The default sentiment model is coarse | Swap in a task-specific model, such as the star-rating one |
| Text generation dissolves into nonsense | GPT-2 is a small, old model producing plausible text | Not a bug; that is the lesson |
| `torch_dtype` deprecation complaint | The argument was renamed | Optionally switch to `dtype`; it works either way |
| Not on a T4 at all | Wrong runtime type | Change runtime type to T4, hosted runtime, and confirm via View resources |

## 11. Experiments the lecturer suggests

- Browse the Hub's Models tab, filter by task, read model cards, makers, results and star counts, then try several models on the same sentences and compare.
- Push the sentiment models with awkward, ambiguous sentences and see which one reads them properly.
- Try different candidate labels for zero-shot classification, and different models, to see what buckets work well.
- Explore other translation models and language pairs, including the rarer and fading languages.
- Chain NER into a database lookup into question answering as a home-made retrieval flow.
- Work through the full transformers and diffusers pipeline lists and build your own examples; share the good ones.
- Change `torch_dtype` to `dtype` in the image cell if the deprecation bothers you.
- Turn on corgi mode and the power level, for fun.

## 12. Key takeaways

- Hugging Face is the Hub plus the libraries; the libraries are pipelines (easy) plus tokenizers and models (powerful).
- Pipelines are a two-step API: build once with a task, then call it as many times as you like.
- `model=` is optional but swaps the brain; `device="cuda"` uses the NVIDIA GPU, `"mps"` uses Apple Silicon.
- Pipelines are for inference only - running a model that has already been trained.
- Small, task-specialised open-source models do a lot of work for very little money and time, and you own the code and weights.
- Model outputs are plausible, not guaranteed true; a high confidence score can still be a wrong answer.
- Warnings are usually noise; the CUDA error is usually a swapped runtime, not a package problem.
- Version pinning exists because upstream releases break things - rerun the install cell on any new machine.
- NER plus question answering already gives you useful building blocks for retrieval-style products.

## 13. What comes next

Next time the sleeves go up and the lecture goes under the hood: **tokenizers**, translating between text and tokens, **special tokens**, and **chat templates** - the lower-level API where the real control lives, and the one you need for training your own model later. The lecturer promises an aha moment about how these things actually work.

## 14. Glossary

| Term | Meaning |
|---|---|
| Hugging Face Hub | The website where open-source models are published, browsed and filtered by task |
| transformers | The Hugging Face library for transformer models; source of the `pipeline` API |
| diffusers | The Hugging Face library of pipelines for diffusion models, which generate images |
| datasets | The Hugging Face library for loading datasets; pinned to 3.6.0 in this notebook |
| Pipeline | A high-level, pre-configured callable for a common inference task |
| Task | The string naming what you want done, such as `"ner"` or `"summarization"` |
| Device | Where the model runs: `"cuda"` for NVIDIA GPUs, `"mps"` for Apple Silicon |
| Inference | Running an already-trained model on new inputs; also called execution |
| Training | Feeding a model data so it updates its parameters and gets better at a task |
| Fine-tuning | Further training of a model that has already been trained |
| Parameters / weights | The internal settings a model updates while training |
| Pre-trained | Already trained on lots of data; the P in GPT |
| Token | The unit the model works in; NER tags and generation both operate token by token |
| Sentiment analysis | Judging whether text is positive or negative, or rating it |
| NER | Named entity recognition: tagging words as people, organisations and so on |
| ORG / MISC / PER | NER tags for organisation, miscellaneous and person |
| Question answering | Extracting an answer to a question from supplied context |
| Summarization | Condensing a passage into a shorter version |
| Zero-shot classification | Sorting text into candidate labels with no examples given |
| Text generation | Continuing a prompt with plausible next tokens |
| GPT-2 | The small, old default model behind the text-generation demo |
| BERT | A famous early transformer from Google, used in the star-rating sentiment model |
| Uncased | Case-insensitive: uppercase and lowercase treated alike |
| Multilingual | Able to work in several languages |
| Stable Diffusion / Stability AI | The image model family, and the company behind it |
| SDXL Turbo | The specific diffusion model used for the pop-art image |
| Diffusion model | The kind of model that generates images, run here through diffusers |
| SpeechT5 | The Microsoft text-to-speech model used for the audio demo |
| Speaker embedding | A vector describing the type of voice the synthesiser should produce |
| CUDA | NVIDIA's technology, similar to C++, for massively parallel maths on graphics cards |
| MPS | Metal Performance Shaders, Apple's graphics libraries for Apple Silicon |
| T4 | The free Colab NVIDIA GPU used today, with about 15GB of GPU RAM |
| Pinning a version | Forcing an exact package version so upstream changes cannot break the code |
| Deprecation warning | A notice that something may be removed in future; it still works now |
| Colab secrets | The key-icon store where your `HF_TOKEN` lives, enabled per notebook |
| RAG | Retrieval-augmented generation; see the labelled preview in section 7.9 |
| Corgi mode | A Colab miscellaneous setting that runs corgis across the top of your notebook |