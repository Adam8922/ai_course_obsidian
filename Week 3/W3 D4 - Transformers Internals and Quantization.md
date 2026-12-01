---
title: "Models Day 4 Explained"
aliases:
  - "Week 3 Day 4 - Models"
  - "Hugging Face Models and Quantization"
  - "Inside a Transformer"
tags:
  - ai-course
  - week-3
  - huggingface
  - transformers
  - quantization
  - pytorch
  - open-source-models
---

# Models Day 4 Explained

> [!summary]
> A deliberately technical day: drive open-source LLMs through the low-level Hugging Face `models` API instead of a pipeline, shrink them with 4-bit quantization, read the printed PyTorch network to see what a Transformer actually is, and stream tokens back while comparing five models on one very silly task — telling a joke to data scientists.

## Map of this note

- [[#1. What today is]]
- [[#2. Quantization: the memory hack]]
- [[#3. Lab part one: setting up and loading Llama]]
- [[#4. Under the hood: reading the model like code]]
- [[#5. Lab part two: generating, streaming and comparing]]
- [[#6. Results at a glance]]
- [[#7. Failure cases, gotchas and experiments]]
- [[#8. Key takeaways]]
- [[#9. What comes next]]
- [[#10. Glossary]]

---

## 1. What today is

The lecturer frames this as "a day for the nerds": technical detail rather than commercial building. Tomorrow is the more commercial one.

The goals:

- Work with the **models** part of the Hugging Face `transformers` library — the low-level API that wraps the PyTorch code driving the neural network itself.
- **Run and compare five open-source models** from our own Python code, on a free T4 GPU.
- Use that as an excuse to get real intuition about how these networks work: layers, dimensionality, what sits inside a Transformer — always from a practical point of view.

Three extra topics ride along:

| Topic | What it is |
|---|---|
| Quantization | A memory-saving trick that lowers the precision of every parameter |
| Looking inside a model | Printing the network and walking its layers for intuition, not an architecture diagram |
| Streaming | Getting tokens back as they are produced instead of all at once |

> [!note]
> The lecturer's stated teaching preference: learn this from **code**, not diagrams. Many people prefer diagrams, and there are some on the YouTube channel, but today the printed model object is the teaching material.

---

## 2. Quantization: the memory hack

### 2.1 Why it is all about numbers

Working with deep neural networks means dealing with enormous quantities of numbers — the **parameters** (weights), billions of them, set during training. These numbers get multiplied and added to other numbers in big matrix calculations on GPUs.

They are typically stored as **16-bit or 32-bit** numbers: 16 or 32 binary ones and zeros make up each value. That gives a huge variety of possible values, very large magnitudes, and lots of precision.

The simplification: store each number using **fewer bits**, so the model occupies less memory.

### 2.2 The dimmer switch analogy

Think of each weight as a **dimmer switch** for a light. Turn it and the light gets brighter or darker.

- With 32 bits (or even 16), there are so many possible settings that the knob feels like it turns smoothly — almost any value, with many decimal places.
- Drop to 8 bits and there are only **256** possible values. Drop to 4 bits and there are only **16**.
- Now the dimmer goes click, click, click: the light can only sit at 16 discrete brightness levels.

Doing that to every dimmer switch across the whole network is **quantization** — turning continuous-ish values into a small set of discrete possible values, so more model fits into less memory and the calculations get simpler.

| Precision | Possible values per weight | Feel of the knob |
|---|---|---|
| 32-bit | Vast range, many decimal places | Almost perfectly smooth |
| 16-bit | Still vast | Almost smooth |
| 8-bit | 256 | Clicky |
| 4-bit | 16 | 16 brightness levels, nothing in between |

Going from 16-bit floating point down to 4-bit saves **four times the memory**.

### 2.3 "Isn't that just throwing away three quarters of the weights?"

The lecturer voices the obvious objection himself: hold your horses. If you keep all the parameters but make each one four times more simplistic, surely that is equivalent to keeping a quarter of the parameters at full precision and binning the rest? Same total information, just traded from one place to another.

It sounds like a sensible argument. Experimentally, it is wrong:

| Change | Effect on quality |
|---|---|
| Reduce precision of all weights to 4-bit | Accuracy and every other measurement go down — but only **a little** |
| Delete three quarters of the weights | Quality goes down **a lot** |

So reducing precision turns out to be an efficient way to pack more information into less space.

> [!important]
> Nobody is entirely sure why this works. The working theory is that we did not need so many parameters in the first place, and low precision happens to be a good way to synthesise more of the data into a smaller space. It is experimental and hand-wavy — it just works, so we do it.

### 2.4 NF4: four bits that are not the numbers 0 to 15

If you already know about bits, "four-bit number" probably makes you think of an integer from 0 to 15. Replacing proper floating point weights with integers 0–15 would indeed work badly.

That is not what happens. The four bits are used to **represent the floating point space** in some way. The data type is called **NF4**: a four-bit representation of floating point numbers, assuming they are normally distributed. There is a mapping technique behind it, with a paper and write-ups you can look up.

> [!note]
> It sounds crazy that 16 possible settings can stand in for a floating point weight, and it is genuinely surprising that quality holds up — but it does, and the lab demonstrates it.

---

## 3. Lab part one: setting up and loading Llama

*Outputs below are abbreviated, and the exact wording varies from run to run.*

Notebook: [Week 3 Day 4 models Colab](https://colab.research.google.com/drive/1hhR9Z-yiqjUe7pJjVQw4c74z_V3VchLy). It runs on a low-cost or free **T4** runtime.

The whole pipeline we are about to build:

```mermaid
flowchart LR
    A["messages"] --> B["apply_chat_template"]
    B --> C["token IDs as PyTorch tensors"]
    C --> D["move to CUDA"]
    D --> E["model loaded in 4-bit"]
    E --> F["model.generate"]
    F --> G["decode or stream text"]
```

### 3.1 Connect the runtime (and the misleading CUDA error)

Connect to a hosted **T4** runtime, then use **View resources** to confirm you have a GPU. You should see roughly **15 GB of GPU RAM**, nice and fresh. The lecturer's line: today we will fill it.

> [!warning]
> Mid-notebook you may hit `Runtime error: CUDA is required but not available for bitsandbytes...`. This is a super-misleading message. Do **not** start changing package versions. It happens because Google switched out your runtime, perhaps because Colab was busy.

Recovery, exactly as the notebook prescribes:

1. Kernel menu → **Disconnect and delete runtime**.
2. Reload the Colab from fresh, then Edit menu → **Clear All Outputs**.
3. Connect to a new **T4** using the button at the top right.
4. **View resources** to confirm you have a GPU.
5. Rerun the cells from the top down, starting with the pip installs.

### 3.2 Installs

```python
!pip install -q --upgrade bitsandbytes accelerate transformers==4.57.6
```

Step by step:

1. `bitsandbytes` is the Hugging Face library that deals with **quantization** — the topic above. The name is a joke: bits, bits and bytes, spelt the geeky way.
2. `accelerate` is the companion library concerned with running efficiently on GPUs.
3. `transformers` is pinned to the notebook's version.
4. This takes a minute, and even in quiet mode pip insists on being talkative.

### 3.3 Imports

```python
import gc

import torch
from google.colab import userdata
from huggingface_hub import login
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TextStreamer,
)
```

Step by step:

1. `gc` and `torch` are used later to free GPU memory.
2. `userdata` reads the Colab secret; `login` signs in to Hugging Face.
3. From `transformers`: the tokenizer class, the model class, the quantization config, and the streamer.

### 3.4 Sign in to Hugging Face

Set-up before running the cell:

1. Create a free account at [huggingface.co](https://huggingface.co).
2. Settings → **Create a new API token**, giving yourself write permissions via the **WRITE** tab.
3. Press the **key** icon in the left side panel and add a secret: `HF_TOKEN = your_token`.
4. If the secret is not enabled, the login cell will simply prompt you instead, which is fine.

```python
hf_token = userdata.get("HF_TOKEN")
login(hf_token, add_to_git_credential=True)
```

Step by step:

1. Pull the token out of Colab's secret store rather than pasting it into the notebook.
2. `login` authenticates this runtime so gated model downloads are allowed.

### 3.5 Model access and the five models

Access notes from the lecture and notebook:

- **Llama 3.1** approval should already be in place from yesterday: [Meta-Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct).
- Today uses **Llama 3.2**, which is much smaller and quicker: [Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct). Click through — you may already have access, or you may need to request it again.
- If requesting again is a nuisance, just use 3.1; it is bigger, so it takes longer. If you were not granted Llama access at all, **skip the Llama section** and do the others.
- Meta requires you to sign their terms on the model page. Use the same email as your Hugging Face account if possible; approval usually arrives in a couple of minutes, and approval for any 3.1 model applies to the whole family.
- Google now also requires accepting terms for Gemma: [gemma-3-270m-it](https://huggingface.co/google/gemma-3-270m-it). The lecturer has never heard of anyone being refused, but let him know if you are the first.
- Trouble with Llama access: work through the [troubleshooting Colab](https://colab.research.google.com/drive/1deJO03YZTXUwcq2vzxWbiBhrRuI29Vo8).

```python
LLAMA = "meta-llama/Meta-Llama-3.1-8B-Instruct"
LLAMA = "meta-llama/Llama-3.2-1B-Instruct"
PHI = "microsoft/Phi-4-mini-instruct"
GEMMA = "google/gemma-3-270m-it"
QWEN = "Qwen/Qwen3-4B-Instruct-2507"
DEEPSEEK = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
```

Step by step:

1. Both Llama lines are present; the second assignment is the one that takes effect. Comment out whichever one you are not using to avoid confusion — the lecturer comments out the 3.1 line.
2. Five families are being compared: Llama, Phi from Microsoft, Gemma from Google, Qwen, and DeepSeek.
3. Gemma is the really tiny 270 million parameter model; Qwen is the medium-sized 4B instruct/chat variant, released a few months before the lecture (2507 = July 2025).
4. The DeepSeek entry is the reasoning model **distilled into Qwen** — Qwen trained on data produced by DeepSeek — in its small 1.5B form.
5. Four of these are **instruct** variants: chat models expecting user / assistant turns. The DeepSeek one is a **reasoning** model, our first time running one through code.

| Model | Character | Size discussed |
|---|---|---|
| Llama 3.1 8B Instruct | Chat, the fallback option | Larger; 32 decoder layers; 5–10 minute download |
| Llama 3.2 1B Instruct | Chat, today's default | 1B; 16 decoder layers |
| Phi-4-mini-instruct | Chat | Around 4B; roughly 7 GB pulled in |
| Gemma 3 270m it | Chat | 270M; about half a gigabyte to download |
| Qwen3 4B Instruct 2507 | Chat | 4B; around 8 GB pulled in |
| DeepSeek-R1-Distill-Qwen-1.5B | Reasoning | 1.5B |

### 3.6 The message

```python
messages = [
    {"role": "user", "content": "Tell a joke for a room of Data Scientists"}
]
```

Step by step:

1. One user turn, no system prompt — a nice simple message to compare models on.
2. It stays in the standard chat format the instruct models expect.

### 3.7 The quantization config

```python
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
)
```

Step by step:

1. This object specifies **what kind of quantization** we want when the model loads.
2. `load_in_4bit=True` reduces precision all the way down to four bits.
3. `bnb_4bit_use_double_quant=True` is an extra efficiency step — it does it twice. The lecturer deliberately leaves the "why" as a look-it-up exercise.
4. `bnb_4bit_compute_dtype=torch.bfloat16` sets the dtype used for the calculations.
5. `bnb_4bit_quant_type="nf4"` is the important one: do **not** interpret the four bits as 0–15, map them onto normally distributed floating point values instead.

*Preview, not covered today:* double quantization also compresses the quantization constants themselves, squeezing out a little more memory.

*Preview, not covered today:* the compute dtype is the precision the maths runs in, while the weights themselves stay stored in 4 bits.

### 3.8 Tokenizer, chat template, and pushing inputs to the GPU

```python
tokenizer = AutoTokenizer.from_pretrained(LLAMA)
tokenizer.pad_token = tokenizer.eos_token
inputs = tokenizer.apply_chat_template(messages, return_tensors="pt").to("cuda")
inputs
```

Step by step:

1. `AutoTokenizer.from_pretrained` is the same call as yesterday, pointed at the Llama model.
2. `tokenizer.pad_token = tokenizer.eos_token` is the fiddly line you see everywhere. The tokenizer has special tokens; one is the end-of-sentence token **EOS**, another that Hugging Face expects is the **pad token**, used to add extra spacing when needed. Most tokenizers do not have it set, and if you leave it unset you get an error somewhere else. The lecturer's aside: why is this not simply a default somewhere?
3. `apply_chat_template` turns the messages into the model's prompt format and produces token IDs.
4. `return_tensors="pt"` gives **PyTorch** data structures ("pt" stands for PyTorch — very technical). Without it there will be an error, because the GPU needs PyTorch types.
5. `.to("cuda")` pushes those tensors onto the GPU. CUDA is the name of Nvidia's GPU technology. We did not do this yesterday because we were not running the network ourselves; today we want fast matrix maths.
6. Displaying `inputs` shows a **tensor** — basically a fancy name for a matrix of numbers — sitting on the GPU.

**Output:** `tensor([[...]], device='cuda:0')`

> [!tip]
> You do not need to memorise this. It is super standard code that you see everywhere; do it this way and it simply works. The goal is intuition, not knowing it back to front.

### 3.9 Loading the model

```python
model = AutoModelForCausalLM.from_pretrained(
    LLAMA,
    device_map="auto",
    quantization_config=quant_config,
)
```

Step by step:

1. `AutoModelForCausalLM` mirrors `AutoTokenizer`. **Causal LM** is Hugging Face's name for an LLM that generates content the way we do; the other technical name is **autoregressive** — it spits out a token, you feed that back in and run again. These days "LM" on its own usually means exactly this. There are other kinds, such as encoders, but people describe those differently.
2. `device_map="auto"` effectively picks CUDA, because we have a box with CUDA on it.
3. `quantization_config` applies the 4-bit config we built.
4. This takes a while — with Llama 3.1 expect 5–10 minutes. Even the small 1B Llama is not instant. Colab's network connection seems slower than it used to be.
5. It **downloads full precision**, then reduces precision for what it keeps in memory.

```mermaid
flowchart LR
    A["full precision download"] --> B["quantize to 4-bit NF4"]
    B --> C["weights held in GPU memory"]
```

```python
memory = model.get_memory_footprint() / 1e6
print(f"Memory footprint: {memory:,.1f} MB")
```

Step by step:

1. Ask the model for its memory footprint in bytes.
2. Divide by `1e6` to report megabytes, formatted with a thousands separator.
3. The lecturer sees roughly **1 GB** — one gigabyte of GPU memory filled with this model.

**Output:** `Memory footprint: ... MB`

> [!warning]
> A 403 permissions error at this point means one of: you are not logged in (run `login()` to check the key works), your API key lacks full read and write permissions, or your account has not been granted access on the model page. Then work through the [Llama troubleshooting Colab](https://colab.research.google.com/drive/1deJO03YZTXUwcq2vzxWbiBhrRuI29Vo8).

---

## 4. Under the hood: reading the model like code

### 4.1 What we are actually holding

The `model` variable contains **PyTorch code to run Llama 3.2**. PyTorch is a Python library for writing neural networks.

A neural network is layers upon layers of little algorithms that blend the information in the layer above. The lecturer's analogy: **audio mixers**, little sliders controlling the signals on a layer, blending them differently and spitting out a combination.

The **Transformer** is the particular architecture — invented by Google scientists in 2017 — that turns out to work very efficiently for getting information flowing layer to layer, and for letting training tweak those mixes so the output gets better and better at the task, based on the training data.

If you are completely new to neural networks, the notebook links the lecturer's [YouTube intro playlist](https://www.youtube.com/playlist?list=PLWHe-9GP9SMMdl6SLaovUQF2abiLGbMjs).

### 4.2 Print the model

One of the nice things about PyTorch models: you can just print the object and get a visual structure of the entire network.

```python
model
```

Step by step:

1. Each printed row is an object, or a group of objects, that falls under `model`.
2. The top object is `LlamaForCausalLM`, which contains the Llama model, which contains everything else — a little tree of what contains what, all encapsulated in this one variable.
3. At the top level there are three things: an **embedding**, the big block of **layers**, and the **LM head** at the end.
4. The layers are indexed 0 to 15, so **16** of them (the lecturer starts to say 15 and corrects himself). Llama 3.1 has **32**, twice as many.
5. The numbers in brackets describe **dimensionality**: how many dimensions come in and how many go out — how many numbers are fed in and how many values are sent out. Deliberately hand-wavy, for intuition.
6. Notice `Linear4bit` in place of ordinary linear layers: that is the quantization showing up in the printout. Without quantization you would not see it.

**Output:** `LlamaForCausalLM( (model): LlamaModel( (embed_tokens): Embedding(128256, 2048) (layers): ModuleList((0-15): 16 x LlamaDecoderLayer(...)) ... ) (lm_head): ... )`

```mermaid
flowchart TD
    A["input token IDs"] --> B["embedding: 128,256 tokens to 2,048 numbers"]
    B --> C["16 decoder layers"]
    C --> D["final norm"]
    D --> E["LM head: 2,048 to 128,256"]
    E --> F["probability of every possible next token"]
```

### 4.3 The embedding layer

- Sometimes called **vector embeddings**, sometimes an encoder layer.
- It takes each incoming token and turns it into a bunch of numbers that best represents its understanding of what that token means — like a set of mixes that blends every possible token into 2,048 numbers.
- The input dimension is the number of possible input tokens: **128,256**. Not the 128,000 the lecturer first assumed — the extra ones are the special tokens we counted yesterday.
- The output is **2,048** dimensions: a compressed representation of that token that makes sense to the layers below. (The notebook's markdown quotes 4,096 for the larger Llama.)
- In short: translating a single word into a vector with 2,048 dimensions.

Llama uses a particular technique here called **rotary embedding**, which makes sure the order of words in a sequence is taken into account. Google it if you want to drill deeper; embeddings come back later in the course.

### 4.4 The 16 decoder layers

This is where all the action happens: stack upon stack of mixers blending information, with lots of parameters. Each module is a **LlamaDecoderLayer**.

Transformers are often described as combining encoders with decoders; many modern Transformers have **only decoder layers**, no encoder at all.

Each decoder layer contains three kinds of component:

```mermaid
flowchart TD
    A["decoder layer: 2,048 in, 2,048 out"] --> B["self-attention: query, key, value, output"]
    A --> C["MLP: up, gate, down"]
    A --> D["layer norm: keeps the numbers well behaved"]
```

**Self-attention** — the thing Google invented in *Attention Is All You Need*:

- A set of mixers whose job is to work out **what about the layer before me should I be paying attention to**.
- Their weights are learned over time, and determine how the information above gets incorporated.
- Four kinds of parameter get learned: **query** (what am I looking for), **key** (what is each part trying to inform me about), **value** (what information is in each part), and **output** (the final result of doing all this). Hence the q, k, v and o projections.
- Input dimensionality 2,048, output dimensionality 2,048.
- Summary: self-attention is about figuring out what matters from the layers that came before.

**MLP (multi-layer perceptron)** — bog-standard deep neural network building block, connecting the layer above to the layer below:

| Projection | What it does |
|---|---|
| up | Explodes the dimensionality from roughly 2,000 out to roughly 8,000 |
| gate | Works out what matters among all those dimensions and filters it; part of this is the **non-linearity** |
| down | Converts back down to the roughly 2,000 dimensions we had before |

(The lecturer rounds 2,048 and the expanded width to 2,000 and 8,000 while talking.)

**Layer norm** — mathematical trickery to make the numbers behave themselves, so they do not fly off too large or too small. Normalising so they behave nicely; not super important for intuition. There is more norming at the end of the stack too. The notebook's markdown lists this third component as "batch norm" layers; the lecturer walks through it as layer norm.

So the whole construct is: embedding → 16 modules of attention plus MLP → LM head. That is the Transformer architecture in a nutshell.

> [!important]
> We understand why training makes the network better and better at imitating plausible next tokens. What is genuinely confusing is that it also turns out to be so good at producing **true and accurate** next tokens. Quite why that last part happens, nobody is really sure.

For a layer-by-layer walkthrough with dimensions, the notebook links a [ChatGPT canvas tutorial](https://chatgpt.com/canvas/shared/680cbea6de688191a20f350a2293c76b) written against this printout (for Llama 3.1 rather than 3.2). The original *Attention Is All You Need* paper, YouTube and ChatGPT are all fair game for going deeper.

### 4.5 The LM head

- LM head = **language model head**, the very final layer.
- It takes in the same 2,048 dimensions and outputs, interestingly, as many dimensions as there are tokens: **128,256**.
- Why? Because the output is, for every possible next token, the **probability that it is the token that should come immediately after the input**. That is the whole game — what this entire pile of matrix calculations is trying to achieve.
- People in the field call this a **fully connected layer**. For anyone with traditional data science experience, the whole thing is a **classifier**: it classifies the next token into one of 128,256 buckets.

That is why this is a next-token prediction machine.

### 4.6 Why non-linearity is the whole trick

The mixer analogy is not an oversimplification. These little algorithms literally multiply by weights and add the results together — the matrix calculation, `matmul`, that you see everywhere. That is a **linear combination**: a weighted combination of the inputs.

The lecturer's repeated line: **a linear combination of linear combinations is itself just a linear combination.**

The Beatles analogy:

1. Four singers with microphones — the four Beatles — are the input.
2. My mixer blends their four voices into the perfect blend.
3. That output feeds another mixer, and lots of other people's mixers, and more and more mixers — a billion of them.
4. A speaker is attached to the final mixer.
5. Listen at the very end: it is still just a blend of the four Beatles, some proportion of each. Nothing in the chain changed the signal in any way.
6. Therefore you could replace all billion mixers with **one** mixer whose settings average out the lot. All those q, k, v and o projections could collapse into a single linear combination of the tokens — 100,000 parameters instead of billions.

The fix: introduce a tiny **distortion** out of each mixer — perhaps the same distortion for every one — that is not a linear combination. Something **nonlinear**.

- The moment you do that, each mixer influences the final output in a slightly different way.
- Suddenly every mixer level, every parameter, is meaningful, and the whole thing cannot be replaced by one mixer.
- That is why the gate expands the dimensions, introduces something nonlinear, then contracts again.

This was realised around the 1950s, when people first tried to build machines inspired by the human mind and ran into what the lecturer calls **the tyranny of linear regression**. The idea was inspired by a human neuron: it either fires or it does not, which is quite nonlinear.

What you use for the nonlinearity does not matter that much — many things twist the output, and some just train faster than others.

| Activation | Definition / status |
|---|---|
| Sigmoid | Very common in the early days |
| ReLU (rectified linear unit) | If input is below zero, flatten to zero; otherwise return the input. Super common |
| SiLU (sigmoid linear unit) | What Llama uses; very similar to ReLU but a little smoother. Super common now |

ReLU is called nonlinear because the relationship between input and output is not a straight line — and that alone is enough to make the whole network do interesting things. The progression sigmoid → ReLU → SiLU is, again, super experimental.

> [!note]
> You do not need to know why SiLU wins. You need to know **why a nonlinearity exists at all**: to escape the tyranny of linear regression so that all those billions of parameters actually mean something.

### 4.7 How deep you need to go

> [!important]
> Your job as an AI engineer is to **select, optimise, fine-tune and apply** LLMs, not to write this PyTorch code. OpenAI, Meta and the other frontier labs spent millions building and training these models. The intuition is worth having; the implementation is optional.

If you do want the rabbit hole: the [Transformers repo](https://github.com/huggingface/transformers) and, as linked in the notebook, the [Llama 4 modelling code](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama4/modeling_llama4.py).

---

## 5. Lab part two: generating, streaming and comparing

### 5.1 Run the model

```python
outputs = model.generate(inputs, max_new_tokens=80)
outputs[0]
```

Step by step:

1. `model.generate` pumps the token IDs through every layer described above.
2. `max_new_tokens=80` caps it: do not make more than 80 new tokens.
3. Some warnings appear about attention masks; we do not care about them today.
4. `outputs[0]` is a tensor on the GPU — numbers that mean nothing to us yet.

**Output:** `tensor([...], device='cuda:0')`

*Preview, not covered today:* an attention mask tells the model which positions are real input tokens and which are padding.

The generation loop being run here:

```mermaid
flowchart LR
    A["prompt tokens"] --> B["model"]
    B --> C["next token"]
    C --> D["append to the input"]
    D --> B
```

### 5.2 Decode it

```python
tokenizer.decode(outputs[0])
```

Step by step:

1. `decode` turns the token IDs back into text.
2. The string begins with the special tokens and the chat header, then the assistant's reply.

**Output:** `'<|begin_of_text|><|start_header_id|>system ... Here is a joke tailored for a room of data scientists ... a pandemonium of numbers ...'`

> **You:** Tell a joke for a room of Data Scientists
> **Assistant:** Here's a joke tailored for a room of data scientists. Why did the pandas go to the statistics club? Because they wanted to analyse their love for data, and it was a pandemonium of numbers. It then explains that the joke combines the pandas species with a statistical concept and a pun on pandemonium.

The lecturer's verdict: this is a **1 billion parameter** model whose every weight has been downgraded to **16 possible positions**. With that handicap, not bad at all — perfectly reasonable for a tiny model at a quarter of its size. Nicely done.

### 5.3 Clean up GPU memory

```python
del model, inputs, tokenizer, outputs
gc.collect()
torch.cuda.empty_cache()
```

Step by step:

1. This stuff hangs around on the GPU, so delete the references explicitly.
2. `gc.collect()` runs Python's garbage collector.
3. `torch.cuda.empty_cache()` releases the cached CUDA allocations.
4. Thanks to student Kuan L. for helping get this to properly free memory.

> [!note]
> The **Show Resources** panel might not drop right away, and sometimes the memory still appears occupied. It does seem to be genuinely available for the next model.

### 5.4 The reusable generate function

The lecturer wraps everything in one function and adds streaming, an attention mask, and a quantization switch.

```python
def generate(model, messages, quant=True, max_new_tokens=80):
    tokenizer = AutoTokenizer.from_pretrained(model)
    tokenizer.pad_token = tokenizer.eos_token
    input_ids = tokenizer.apply_chat_template(
        messages,
        return_tensors="pt",
        add_generation_prompt=True,
    ).to("cuda")
    attention_mask = torch.ones_like(input_ids, dtype=torch.long, device="cuda")
    streamer = TextStreamer(tokenizer)

    if quant:
        model = AutoModelForCausalLM.from_pretrained(
            model, quantization_config=quant_config
        ).to("cuda")
    else:
        model = AutoModelForCausalLM.from_pretrained(model).to("cuda")

    outputs = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        streamer=streamer,
    )
```

Step by step:

1. It takes a model name, looks up the tokenizer, and does the janky `pad_token = eos_token` line again.
2. `add_generation_prompt=True` is new. It ensures the model **generates a response to the question** instead of just predicting how the user prompt continues. Thanks to student Piotr B. for raising it. See the [chat templating docs](https://huggingface.co/docs/transformers/main/en/chat_templating#what-are-generation-prompts).
3. Inputs become PyTorch tensors and go to CUDA, exactly as before.
4. `attention_mask` of ones is built to match the inputs, which stops that warning appearing.
5. `TextStreamer(tokenizer)` is the Hugging Face streaming utility — you tell it which tokenizer to use, and results stream back as they are generated.
6. `quant` chooses whether to load with the 4-bit config or at normal precision; either way the model is moved to CUDA.
7. `model.generate` now receives `input_ids`, `attention_mask`, `max_new_tokens` and `streamer`. Streaming is the only change from `outputs = model.generate(inputs, max_new_tokens=80)` to passing a `streamer`.

> [!tip]
> Suggested experiment from the notebook: set `add_generation_prompt=False` and see what happens — the model continues the user prompt rather than answering it.

### 5.5 Phi-4

```python
generate(PHI, messages)
```

Step by step:

1. Same message as before, now sent to the Microsoft model.
2. This is a bigger model, around 4 billion parameters, pulling in roughly **7 GB**.
3. It takes 5–10 minutes to come through — go and get a coffee.
4. The model itself runs quite quickly once loaded; **downloading** is the slow part.
5. Results stream back token by token via the streamer.

**Output:** `'... Why did the data scientist break up with a computer? Because it kept dumping data on them ... could not handle the relationship anymore ...'`

> **You:** Tell a joke for a room of Data Scientists
> **Assistant:** Why did the data scientist break up with a computer? Because it kept dumping data on them and they just couldn't handle the relationship anymore.

It then emits a special end token, which the lecturer says was well needed. His verdict: he preferred Llama's joke.

> [!note]
> On your own machine the download is cached on your hard drive. On Colab it has to download again every time you get a new runtime.

### 5.6 Gemma

Accept Google's terms on the [Gemma model page](https://huggingface.co/google/gemma-3-270m-it) first (thanks to student Alex K. for flagging this).

```python
messages = [
    {
        "role": "user",
        "content": "Tell a light-hearted joke for a room of Data Scientists",
    }
]
```

Step by step:

1. The prompt is reworded to ask for a **light-hearted** joke.
2. This new message is reused for Gemma, Qwen and DeepSeek.

```python
generate(GEMMA, messages, quant=False)
```

Step by step:

1. The absolutely tiny Gemma 3, 270 million parameters — if you skipped Phi, the lecturer does not blame you.
2. `quant=False`: the lecturer found that **quantization does not work with this tiny Gemma**. He does not know exactly why; he got a horrible PyTorch error, rapidly turned quantization off, and it worked fine.
3. Only about half a gigabyte to download, so it should run more quickly than Phi-4.

**Output:** `'... Why don't scientists ever go to the beach?'`

> **You:** Tell a light-hearted joke for a room of Data Scientists
> **Assistant:** Why don't scientists ever go to the beach?

And then it stopped. Whatever Gemma had in mind, we will sadly never know; run it again and you get other random fragments. The lecturer's verdict: having even an attempt at a setup is admirable for a 270 million parameter model.

### 5.7 Qwen

```python
generate(QWEN, messages)
```

Step by step:

1. A larger variant again, so the lecturer let it download ahead of time.
2. It brings in around **8 GB** — the GPU RAM is really stuffed full at this point.
3. Quantization is on (the default), and the 80-token cap applies.

**Output:** `'Sure, here is a light-hearted, data-savvy joke ... correlation ... not a strong enough p-value to justify staying together ...'`

> **You:** Tell a light-hearted joke for a room of Data Scientists
> **Assistant:** Sure, here's a light-hearted, data-savvy joke. Why did the data scientist break up with a statistician? Because of the correlation. It was just a coincidence — they were always together, and it was not a strong enough p-value to justify staying together.

Verdict: all right. Nerdy, correlations and all that. It wanted to keep going, but the 80-token limit stopped it.

### 5.8 DeepSeek: a reasoning model

```python
generate(DEEPSEEK, messages, quant=False, max_new_tokens=500)
```

Step by step:

1. This is DeepSeek R1, the famous reasoning variant, distilled into a small **1.5B** Qwen.
2. Quantization is off for this call, and the token budget is raised to **500** because reasoning takes room.
3. The first thing it generates is the **reasoning message** — the thinking through — before any answer.

**Output:** `'Okay, so I need to come up with a light-hearted joke for a room full of data scientists. Hmm. Where do I start? ... Wait ... Another angle ... Or maybe ... Alternatively ...'`

> **You:** Tell a light-hearted joke for a room of Data Scientists
> **Assistant:** Okay, so I need to come up with a light-hearted joke for a room full of data scientists. Hmm, where do I start? Well... it rambles on, considering another angle, then "Wait", then "Or maybe", then "Alternatively", and never arrives at a joke within 500 tokens.

> [!important]
> Look at the "Wait", "Or maybe", "Alternatively" tokens appearing mid-stream. The lecturer has mentioned before that slipping in the word **wait** is one of his tricks, and he believes **alternatively** is another. These tokens are slotted in during inference, token by token, to force the model to self-reflect and keep going.

It kept agonising over the joke and never produced one. So we get insight into a small model's thought process, but no punchline. Maybe you did better.

---

## 6. Results at a glance

| Model | Quantized | Token cap | Memory / download mentioned | Outcome |
|---|---|---|---|---|
| Llama 3.2 1B | Yes, 4-bit | 80 | About 1 GB footprint | Pandas / pandemonium joke, plus an explanation of the pun. The lecturer's winner of the day |
| Phi-4-mini | Yes, 4-bit | 80 | Around 7 GB | Data scientist breaks up with a computer; clean end token. Fine, but Llama's was preferred |
| Gemma 3 270M | No | 80 | About 0.5 GB download | Only a setup, then it stopped |
| Qwen3 4B | Yes, 4-bit | 80 | Around 8 GB | Correlation / p-value break-up joke; cut off mid-flow by the cap |
| DeepSeek-R1-Distill-Qwen-1.5B | No | 500 | Small 1.5B | Long visible reasoning, no joke reached |

The lecturer's conclusion: open-source models are super fun to experiment with and easy to run; the first download is a bore, but they are free. They are **not very good at telling jokes** and very good at lots of other things — so experiment to find what each one is good at.

---

## 7. Failure cases, gotchas and experiments

| Symptom | Cause | Fix |
|---|---|---|
| `CUDA is required but not available for bitsandbytes` | Google swapped your runtime | Disconnect and delete runtime, reload fresh, clear outputs, connect a new T4, rerun from the top. Do not change package versions |
| 403 permissions error on load | Not logged in, key without read/write, or model access not granted | Run `login()`, reissue the token with WRITE, check the model page, use the troubleshooting Colab |
| Llama access refused or pending | Meta terms not signed, or 3.2 needs a separate request | Sign with the same email as your Hugging Face account; use 3.1 instead; or skip Llama entirely |
| Gemma access blocked | Google's terms not accepted | Accept them on the Gemma model page |
| Error later in generation | `pad_token` not set | `tokenizer.pad_token = tokenizer.eos_token` |
| Error passing inputs to the model | Plain Python lists instead of tensors, or tensors on CPU | `return_tensors="pt"` then `.to("cuda")` |
| Horrible PyTorch error with tiny Gemma | Quantization does not work with this model | `quant=False` |
| Attention mask warnings | No mask supplied | Harmless; the wrapper builds `torch.ones_like` to silence them |
| GPU RAM still looks full after cleanup | The resource panel lags | Memory does appear to be genuinely freed for the next model |
| Model answers by continuing the prompt | `add_generation_prompt` missing | Keep `add_generation_prompt=True` |
| Reasoning model never answers | Token budget too small for the thinking phase | Raise `max_new_tokens` (500 here, and it still was not enough) |

Suggested experiments, straight from the lecture and notebook:

1. Swap `LLAMA` between 3.1 and 3.2 by commenting one line, and compare 32 layers against 16.
2. Set `add_generation_prompt=False` and watch the model continue the prompt instead of answering.
3. Toggle `quant` and compare memory footprint and quality; look for `Linear4bit` disappearing from the printout.
4. Raise `max_new_tokens` on Qwen (it wanted to keep going) and on DeepSeek (it never finished thinking).
5. Rerun Gemma to see the other random fragments it produces.
6. Look up NF4, double quantization, rotary embeddings and attention masks if you want to go deeper.
7. Read the printed model against the linked ChatGPT walkthrough, or open the Transformers source.

---

## 8. Key takeaways

- The `models` API is the low-level door into Hugging Face: it wraps the PyTorch code that actually runs the network, so you can drive generation yourself.
- **Quantization** lowers the precision of every weight — 16-bit down to 4-bit means 16 possible settings per weight and roughly four times less memory, with only a small quality loss. Deleting three quarters of the weights would be far worse.
- **NF4** is not the integers 0–15; it is a four-bit encoding of normally distributed floating point values, and it works surprisingly well.
- The standard incantation is always the same: tokenizer → `pad_token = eos_token` → `apply_chat_template` → `return_tensors="pt"` → `.to("cuda")` → `AutoModelForCausalLM` → `generate` → `decode`.
- A causal LM is an autoregressive next-token predictor: embedding → decoder layers (self-attention + MLP + norms) → LM head producing a probability over all 128,256 tokens. The head is effectively a classifier.
- Without a **non-linearity**, a billion mixers collapse into one mixer. SiLU is what stops that happening in Llama.
- Small models are free, fun and easy to run; the download is the slow part, and Colab re-downloads on every fresh runtime.
- Reasoning models emit their thinking first, and the "Wait" / "Alternatively" tokens are exactly the self-reflection trick the lecturer has described before.
- You do not need to write PyTorch. Selecting, optimising, tuning and applying models is the job; the internals are for intuition.

---

## 9. What comes next

Tomorrow is practice, and more commercial: building up strength in these skills through repetitive work, aiming at a more useful product than telling jokes.

There is also a deeper look at **running inference**, plus something **visual** for the people who feel there has been too much coding — a way to open your eyes to how generating the next token produces the outputs we see. That wraps up the week.

---

## 10. Glossary

| Term | Meaning as used today |
|---|---|
| Parameter / weight | One of the billions of numbers set during training, multiplied and added in matrix calculations |
| 16-bit / 32-bit | Numbers made of 16 or 32 binary digits; huge range and precision |
| Quantization | Storing every weight at lower precision so the model fits in less memory |
| NF4 | A four-bit data type representing normally distributed floating point values, not integers 0–15 |
| bitsandbytes | The Hugging Face library that performs quantization; the name is a geeky joke |
| accelerate | Companion library for running efficiently on GPUs |
| Double quantization | The extra "do it twice" efficiency option in the config |
| Compute dtype | The precision used for the calculations while weights stay in 4 bits |
| PyTorch | The Python framework the model's neural network is written in |
| Tensor | Basically a fancy name for a matrix of numbers |
| CUDA | Nvidia's GPU technology; `.to("cuda")` moves data onto the GPU |
| T4 | The free Colab GPU used here, with roughly 15 GB of RAM |
| Special tokens | Extra tokenizer entries such as end-of-sentence; they explain 128,256 rather than 128,000 |
| EOS token | The end-of-sentence token |
| Pad token | Token Hugging Face uses for extra spacing; usually unset, so we point it at EOS |
| Chat template | Converts user/assistant messages into the model's prompt format |
| add_generation_prompt | Makes the model answer the question rather than continue the prompt |
| Causal LM | Hugging Face's name for a generative LLM; also called autoregressive |
| Autoregressive | Spit out a token, feed it back in, run again |
| device_map="auto" | Lets the loader place the model, effectively picking CUDA here |
| Embedding / vector embedding | Turning one token into a vector of 2,048 numbers |
| Rotary embedding | Llama's technique for taking word order into account |
| Dimensionality | How many numbers go into and come out of a layer |
| Decoder layer | One repeating block; 16 in Llama 3.2, 32 in Llama 3.1 |
| Self-attention | Working out what matters in the layer before, via query, key, value and output |
| MLP | Multi-layer perceptron: up projection, gate, down projection |
| Gate | The part of the MLP that filters what matters, containing the non-linearity |
| Layer norm | Mathematical trickery that keeps numbers from flying off too large or too small |
| LM head | Language model head; fully connected layer outputting next-token probabilities |
| Classifier | The data science framing of the LM head: picking one of 128,256 buckets |
| matmul | The matrix multiply-and-add operation at the heart of every layer |
| Linear combination | A weighted blend of inputs; combining them yields only another linear combination |
| Non-linearity | The distortion that makes every parameter meaningful |
| ReLU | Rectified linear unit: below zero flatten to zero, otherwise pass through |
| SiLU | Sigmoid linear unit; like ReLU but smoother, used by Llama |
| Sigmoid | The activation that was common in the early days |
| TextStreamer | Hugging Face utility that streams generated text back through the tokenizer |
| Attention mask | Marks which positions are real tokens; supplied here to silence a warning |
| Instruct model | A chat model trained for user / assistant turns |
| Reasoning model | A model that emits thinking before its answer |
| Distillation | Training one model on data produced by another, as with DeepSeek into Qwen |
| Memory footprint | How much memory the loaded model occupies |
| max_new_tokens | The cap on how many tokens generation may produce |