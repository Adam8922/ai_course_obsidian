# Tokenizers Explained Simply (with code from the notebook)

## 1. What is a tokenizer?

A **tokenizer** is the translator between **human text** and **numbers** that an LLM can understand.

> LLMs are just data-science models. They only deal in numbers. Words mean nothing to them.

The tokenizer does two steps (people often mix up the terms):

| Term | What it is |
|------|------------|
| **Token** | A small chunk of a word (e.g. `"LLM"`, `"ing"`, `" world"`) |
| **Token ID** | The number that represents that chunk (e.g. `300`, `512`) |

So:

```
"Hello world"  --tokenizer-->  token chunks  --tokenizer-->  [15496, 995]
   natural language              tokens                      token IDs
```

---

## 2. Encoding and decoding in action

From the notebook (`week_3_day_3_tokenizers.py`):

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained('gpt2')

text = "I am excited to show Tokenizers in action to my LLM engineers"
tokens = tokenizer.encode(text)   # text -> token IDs
tokens
```

Output is a list of numbers like `[40, 716, 11645, 493, ...]`.

Now count them:

```python
character_count = len(text)                      # 61 characters
word_count = len(text.split(' '))                # 12 words
token_count = len(tokens)                        # 15 tokens
print(f"{character_count} chars, {word_count} words, {token_count} tokens")
```

Notice **15 tokens but only 12 words** — a token is not a word. It's often a *fragment* of a word.

Now convert back:

```python
tokenizer.decode(tokens)
# '<|endoftext|>I am excited to show Tokenizers in action to my LLM engineers'
```

That `<|endoftext|>` at the start is a **special token** the tokenizer automatically adds.

### See the individual chunks

```python
tokenizer.batch_decode(tokens)
# ['<|endoftext|>', 'I', ' am', ' excited', ' to', ' show', ' Token', 'izers', ' in', ' action', ' to', ' my', ' LL', 'M', ' engineers']
```

Notice the **leading spaces**: `" am"` has a space, but `"LL"` doesn't. Some tokens carry a "beginning of word" meaning. That's why `"LLM"` got split into `" LL"` + `"M"`.

---

## 3. The vocabulary and special tokens

```python
tokenizer.get_added_vocab()   # list of all special tokens
len(tokenizer.vocab)          # total number of known tokens
```

The tokenizer has a **dictionary (vocab)** of every possible token. For Llama it was `128,256` tokens — including extra **special tokens** added at the end.

### What are special tokens?

Special tokens are numbers reserved for things that **aren't natural language**, for example:

- `<|begin_of_text|>` → "this is the start of a prompt"
- `<|end_of_text|>` → "this is the end"
- `<|start_header_id|>` / `<|end_header_id|>` → mark roles like system/user

**Key insight:** There is nothing magical in the neural network that knows `128000` means "beginning of prompt". The number is just *reserved* by convention, and because **all the training data used it that way**, the network learned the pattern. It's statistics, not code.

---

## 4. Chat templates — the "Aha!" moment

You've been using the OpenAI-style messages format:

```python
messages = [
    {"role": "system", "content": "You are a helpful assistant"},
    {"role": "user", "content": "Tell a light-hearted joke for a room of Data Scientists"},
]
```

But you **cannot pass a Python list of dicts to an LLM**. It needs numbers. So `apply_chat_template` converts it:

```python
prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,          # return text, not IDs
    add_generation_prompt=True  # append "assistant:" so model knows to answer
)
print(prompt)
```

Output looks like:

```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are a helpful assistant<|eot_id|>
<|start_header_id|>user<|end_header_id|>
Tell a light-hearted joke...<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>
```

**What just happened:**

1. Messages → **single string** with special tokens marking who said what
2. That string → tokenized into **token IDs**
3. The model sees only **one sequence of numbers** and predicts the next token
4. Because training data always had "assistant header" followed by helpful responses, the model statistically produces an answer there

> **Input to an LLM = a sequence of token IDs. Output = probability distribution over the next token ID.** That's it.

---

## 5. Different models = different tokenizers

Every model has its own tokenizer. Same sentence, different numbers:

```python
phi4_tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-4-mini-instruct")
deepseek_tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-V3.1")
qwen_tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-7B-Instruct")

text = "I am curiously excited to show Hugging Face Tokenizers in action to my LLM engineers"

print(tokenizer.encode(text))         # Llama   -> [40, 716, ...]
print(phi4_tokenizer.encode(text))    # Phi4    -> completely different numbers
print(deepseek_tokenizer.encode(text))# DeepSeek-> yet another set
```

And the **chat templates look completely different** too:

```python
print(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
print(phi4_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
print(deepseek_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
```

Why? Because each team designed their tokenizer to fit *their* training data. What matters is **consistency** — the same tokenizer must be used at training time and inference time. Different tokenizer = same model fails.

> Don't worry about "which tokenizer is more efficient". Differences are trivial. Focus on output quality, not token counts.

---

## 6. Code-optimized tokenizers

Some tokenizers are tuned for code. QwenCoder is one:

```python
qwen_tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-7B-Instruct")
code = """
def hello_world(person):
  print("Hello", person)
"""
tokens = qwen_tokenizer.encode(code)
for token in tokens:
  print(f"{token}={qwen_tokenizer.decode(token)}")
```

You'll see tokens like:

```
...=def
...= hello
...=_world
...=(person)
...=):
...=  print
```

Notice `":\n"` or `"()"` can be **single tokens**. The tokenizer was optimized so common coding patterns compress well — more meaning per token.

---

## 7. One more clarification: tokens ≠ vectors

- **Token IDs** = the *input* to a model (integers)
- **Vectors / embeddings** = numbers produced *inside* the model after tokens are embedded

So the pipeline is:

```
text -> tokens -> token IDs -> [model] -> embeddings -> ... -> next token prediction
```

Tokens are the very first step. Vectors come later.

---

## Summary

| Concept | Meaning |
|---------|---------|
| Tokenizer | Converts text ↔ token IDs |
| Token | A word fragment |
| Token ID | The number representing a token |
| Vocab | Dictionary of all tokens the tokenizer knows |
| Special token | Reserved ID for structure (begin, end, headers) — learned from training data |
| `apply_chat_template` | Converts OpenAI-style messages into a single token-ID sequence |
| Different models | Different tokenizers, different IDs, different templates |

**The big takeaway:** An LLM only ever sees a **flat sequence of numbers**. Everything — system prompts, user messages, roles — is flattened into tokens with special markers. If the training data used those markers consistently, the model learns to respond. That's the whole trick.