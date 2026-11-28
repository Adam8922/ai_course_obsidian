# Explanation of Week 3, Day 4: Transformers, Quantization, and Neural Networks

This day is a deep technical dive into how LLMs actually work under the hood — moving from using models as black boxes to inspecting their internals, running them on GPUs, and understanding the mechanics of transformers.

---

## 1. The Big Picture (Video 15)

The day covers three advanced topics:

- **Quantization** — reducing the precision of model parameters to save memory
- **Neural network internals** — what layers actually exist inside a transformer
- **Streaming** — generating output token-by-token as it's produced

### The Core Idea: Quantization

Models have billions of parameters, each typically stored as 16-bit or 32-bit floating point numbers. Quantization reduces these to **4-bit or 8-bit** representations.

**The dimmer-switch analogy:**
- 32-bit = a smoothly turning dimmer switch (millions of possible brightness levels)
- 4-bit = a click-click-click switch with only **16 possible levels**

You'd think this would destroy the model, but experiments show:
- Reducing precision → accuracy drops only **slightly**
- Removing 75% of parameters entirely → accuracy drops **a lot**

So quantization is an efficient "hack" that packs more information into less space. Why it works isn't fully understood — likely because we had more parameters than we needed anyway.

**NF4:** Instead of treating 4 bits as integers 0–15, NF4 maps them to a normally-distributed floating point space. Surprisingly effective.

---

## 2. Hands-On with Hugging Face Low-Level API (Video 16 + Code)

### Setup

```python
!pip install bitsandbytes accelerate transformers
```

- **bitsandbytes** — handles quantization
- **accelerate** — efficient GPU execution

### Quantization Config

```python
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,    # quantize twice for extra efficiency
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4"          # the NF4 data type
)
```

### The Standard Pipeline

```python
tokenizer = AutoTokenizer.from_pretrained(LLAMA)
tokenizer.pad_token = tokenizer.eos_token      # always needed; HF quirk
inputs = tokenizer.apply_chat_template(messages, return_tensors="pt").to("cuda")

model = AutoModelForCausalLM.from_pretrained(
    LLAMA, device_map="auto", quantization_config=quant_config
)

outputs = model.generate(inputs, max_new_tokens=80)
tokenizer.decode(outputs[0])
```

Key terms:
- **Causal LM / autoregressive LM** — generates one token, feeds it back, repeats
- **`.to("cuda")`** — pushes tensors onto the GPU for fast matrix math
- **Tensors** — PyTorch's matrix data structure

### Models Tested

| Model | Size | Notes |
|---|---|---|
| Llama 3.2 1B | 1B | Small, fast |
| Phi-4-mini | 4B | Microsoft |
| Gemma-3-270m | 270M | Tiny; quantization broke it |
| Qwen3-4B | 4B | Medium |
| DeepSeek-R1-Distill-Qwen-1.5B | 1.5B | **Reasoning model** |

### Results

- **Llama**: Told a panda/pandemonium joke — decent for a 1B model at 4-bit
- **Phi**: Data scientist breakup joke — okay
- **Gemma**: Started a joke ("Why don't scientists go to the beach?") then stopped — impressive it set up a joke at all
- **Qwen**: Correlation/p-value joke — nerdy but fine
- **DeepSeek**: Kept "thinking" ("Wait...", "Alternatively...") and never landed a punchline within 500 tokens

DeepSeek revealed its **reasoning process** — tokens like "wait" and "alternatively" are deliberately used to force self-reflection during inference.

---

## 3. Inside the LLaMA Model (Video 17)

Printing `model` reveals the full architecture:

```
LlamaForCausalLM
├── model: LlamaModel
│   ├── embed_tokens: Embedding(128256 → 2048)   ← turns tokens into vectors
│   ├── layers: 16 × LlamaDecoderLayer           ← the "meat"
│   └── norm: LlamaRMSNorm                       ← stabilizes numbers
└── lm_head: Linear(2048 → 128256)               ← outputs next-token probabilities
```

### The Three Big Parts

1. **Embedding layer** — Maps each of the 128,256 vocabulary tokens into a 2,048-dimensional vector. Uses *rotary embeddings* (encodes word order).

2. **16 Decoder layers** (32 for Llama 3.1) — Where all the computation happens.

3. **LM Head** — A fully connected layer producing a probability for every possible next token. This is effectively a **classifier** over 128,256 buckets. Hence: "next-token prediction machine."

---

## 4. Inside the Decoder Layers (Video 18)

Each decoder layer has three components:

### (a) Self-Attention

The mechanism from Google's *"Attention is All You Need"* (2017). It learns four parameter types:
- **Query** — what am I looking for?
- **Key** — what can each prior token tell me?
- **Value** — what information does each token hold?
- **Output** — the combined result

Purpose: figure out *what matters* from earlier tokens. Dimensions stay 2048 → 2048.

### (b) MLP (Multi-Layer Perceptron)

Standard deep learning building blocks:
```
2048 dims → up_proj → 8192 dims → gate (non-linearity) → down_proj → 2048 dims
```

### (c) Layer Norm

Mathematical trickery to keep numbers from exploding or vanishing.

---

## The Crucial Insight: Non-Linearity

**The tyranny of linear regression:** A linear combination of linear combinations is *still just a linear combination*.

**The mixer analogy:** If every layer just blends signals linearly, all billion mixers collapse into one equivalent mixer. All those parameters would be meaningless.

**The fix:** Introduce a small **non-linearity** at each layer — a tiny distortion that isn't a weighted sum. Now each mixer contributes uniquely, and all parameters matter.

**Examples:**
- **ReLU** — `max(0, x)` (flatten negatives to zero)
- **Sigmoid** — classic S-curve
- **SELU** — used in Llama; a smoothed ReLU

It doesn't matter much *which* non-linearity you use — what matters is that it breaks linearity.

---

## 5. Wrapping Up (Video 19 + Code)

A helper function was built combining everything:

```python
def generate(model, messages, quant=True, max_new_tokens=80):
    tokenizer = AutoTokenizer.from_pretrained(model)
    tokenizer.pad_token = tokenizer.eos_token
    input_ids = tokenizer.apply_chat_template(
        messages, return_tensors="pt", add_generation_prompt=True
    ).to("cuda")
    attention_mask = torch.ones_like(input_ids, dtype=torch.long, device="cuda")
    streamer = TextStreamer(tokenizer)          # streams tokens as generated
    if quant:
        model = AutoModelForCausalLM.from_pretrained(
            model, quantization_config=quant_config).to("cuda")
    else:
        model = AutoModelForCausalLM.from_pretrained(model).to("cuda")
    model.generate(input_ids=input_ids, attention_mask=attention_mask,
                   max_new_tokens=max_new_tokens, streamer=streamer)
```

New additions:
- **`TextStreamer`** — prints output token-by-token
- **`add_generation_prompt=True`** — ensures the model *responds* rather than continuing the user's prompt
- **`attention_mask`** — suppresses a warning

**Cleanup** after each model (prevents GPU memory leaks):
```python
del model, inputs, tokenizer, outputs
gc.collect()
torch.cuda.empty_cache()
```

---

## Key Takeaways

1. **Quantization** is a practical hack: shrink model size 4× with only slight accuracy loss.
2. **Transformers** = embedding → stacked decoder layers (attention + MLP) → LM head.
3. **Non-linearity is essential** — without it, the whole network collapses to one linear transform.
4. **Reasoning models** (like DeepSeek-R1) expose chain-of-thought tokens like "wait" and "alternatively" that steer self-reflection.
5. **Your job as an AI engineer** is to select, optimize, tune, and apply models — not to write PyTorch transformer code (though understanding it helps intuition).
6. **Downloading models is the slow part** — once cached locally, inference is fast.

Tomorrow (Day 5) shifts to building a more **commercial** application and visualizing how next-token generation produces coherent text.