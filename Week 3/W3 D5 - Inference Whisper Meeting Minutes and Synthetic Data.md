---
title: "Meeting Minutes from Audio — Week 3 Day 5 Explained"
aliases:
  - "Week 3 Day 5 — Meeting Minutes"
  - "Token Visualizer and Meeting Minutes"
  - "Meeting Minutes Day 5"
tags:
  - llm-course
  - week-3
  - day-5
  - inference
  - speech-to-text
  - whisper
  - llama
  - quantization
  - meeting-minutes
  - synthetic-data
---

> [!summary]
> Day 5 has two halves. First, a look under the hood of inference: a visualizer that shows a model choosing one token at a time, with real probabilities for the runners-up. Second, a working commercial-style product: turn a meeting recording into minutes and action items, using Whisper or OpenAI for speech-to-text and a quantized Llama 3.2 3B on a free T4 for the writing. The week closes with an assignment: build a synthetic data generator.

## Map of this note

- [[#1. What today is]]
- [[#2. How inference really works]]
- [[#3. Lab part A: the token prediction visualizer]]
    - [[#3.1 What the visualizer code does]]
    - [[#3.2 The lecturer's run: describing blue]]
    - [[#3.3 The notebook cell: describing orange]]
    - [[#3.4 The man behind the curtain]]
- [[#4. Temperature: how the next token gets chosen]]
- [[#5. Lab part B: meeting minutes from audio]]
    - [[#5.1 The product and the data]]
    - [[#5.2 Setup: GPU, installs, imports]]
    - [[#5.3 Google Drive (optional) and the audio file]]
    - [[#5.4 Step 1, option 1: Whisper pipeline]]
    - [[#5.5 Step 1, option 2: OpenAI transcription]]
    - [[#5.6 Step 2: minutes from Llama 3.2 3B]]
    - [[#5.7 Results and the student upgrade]]
- [[#6. Failure cases, gotchas, and experiments]]
- [[#7. The assignment: a synthetic data generator]]
- [[#8. Key takeaways]]
- [[#9. What comes next]]
- [[#10. Glossary]]

## 1. What today is

The goals of the day, in the lecturer's order:

- Watch inference actually happen: see the model pick each next token, with probabilities for the alternatives it considered.
- Build a small commercial project: meeting audio in, a summary and action items out. This is a real feature that ships in popular products, and people make money from it.
- Get hands-on with open-source inference: pipelines, tokenizers, and models, not just API calls.
- Combine frontier and open-source models in one solution, and stream the results back as Markdown.
- It is a technical, in-the-weeds day, and a multimodal one: speech-to-text first, then text generation.

> [!note]
> The lecturer is explicit that this is an experimental version, not a ready-to-sell product. It is a genuine step in that direction, and you should be able to see how to extend it.

## 2. How inference really works

A transformer takes a sequence of tokens as input and produces one thing: a probability for every possible next token. For the model shown in the lecture, that is about 128,000 outputs, one per token in the vocabulary, covering only the very next token after the input.

The common way to generate text is to pick the token with the highest probability, append it to the end of the input sequence, and pass the whole thing through the same transformer again. Out comes a new distribution for the next token; pick again, append again, repeat. There are other ways to pick, which is exactly what temperature controls in [[#4. Temperature: how the next token gets chosen]].

```mermaid
flowchart LR
    A["Input token sequence"] --> B["Transformer"]
    B --> C["Probability for every possible next token (about 128,000)"]
    C --> D["Pick one token (temperature decides how)"]
    D --> E["Append it to the sequence"]
    E --> A
```

This loop is why answers stream back with a typewriter animation: the model really is producing text one token at a time.

The strange part is that this token-at-a-time process yields very meaningful responses. It is also how reasoning models "think": one token at a time. Later tokens tend to be more accurate because they want to stay consistent with the tokens already chosen.

People often do not believe this is all that is happening, so the lecturer wrote a visualizer to make it visible.

## 3. Lab part A: the token prediction visualizer

*Outputs in both labs below are abbreviated, and exact wording varies from run to run.*

The day opens in Cursor rather than Colab, using `day5.ipynb` and the helper file `visualizer.py`.

*One-line preview: Cursor is an AI-assisted code editor.*

The trick: the API can return not just the chosen next token, but the top few candidate tokens with their probabilities. Call it, collect each step, and draw the result as a graph. The lecturer says the implementation details are not the point, but here is what the code does.

### 3.1 What the visualizer code does

- `TokenPredictor.predict_tokens` calls the chat API with streaming and asks for the top three candidates and their log-probabilities at each step. It converts log-probabilities back to probabilities with `exp`, and records the chosen token, its probability, and the top two alternatives.
- `create_token_graph` builds a directed graph: a green `START` node labeled with the model name, a light-blue chain of chosen tokens (`t0`, `t1`, ...) each labeled with its percentage, gray alternative nodes (`t0_alt0`, `t0_alt1`, ...), and a red `END` node after the last token.
- A subtlety worth noticing: each alternative hangs off the *preceding* node (`START` for the first token), because it was a candidate for the next step from there. It is drawn level with the token it lost to: first alternative on the left, second on the right.
- `visualize_predictions` lays the main chain out vertically in a very tall figure, draws the nodes, straight edges, and token-plus-percentage labels, and returns pyplot so the notebook can call `show()`.

```mermaid
flowchart TD
    S["START (green)"] --> T0["t0: chosen token (light blue)"]
    S --> A0["t0_alt0: alternative (gray, left)"]
    S --> A1["t0_alt1: alternative (gray, right)"]
    T0 --> T1["t1: chosen token"]
    T0 --> B0["t1_alt0: alternative (gray, left)"]
    T1 --> E["END (red)"]
```

The same thing can be done with Hugging Face models quite easily; the lecturer used the OpenAI API here because the answers are so good.

### 3.2 The lecturer's run: describing blue

The question the lecturer likes to ask models, because the answers are so impressive:

> **You:** In one sentence, describe the color blue to someone who has never been able to see.
> **Assistant:** Blue is the cool, calming feeling of a gentle breeze on your skin, or the ...

Here is the machinery behind that answer, step by step, as walked through in the lecture:

| Step | Chosen token | Probability | Runners-up |
| --- | --- | --- | --- |
| 1 | Blue | ~100.0% (really 99.9999...%) | another token that also reads as "Blue" (a different token form of the same word); "Imagine", very unlikely |
| 2 | is | 62% | "feels" 38%, "can" much smaller |
| 3 | the | top pick | "a", "like" |
| 4 | cool | 87% | "feeling", "calm" |

Every step looks like believable pattern-matching over internet text. It is not surprising that a statistical model trained on that much data knows "Blue" is the overwhelmingly likely first word, that "is" and "feels" are plausible second words, and that "the", "a", "like" are plausible thirds. Pick the most likely token each time, and out comes "Blue is the cool, calming feeling of a gentle breeze on your skin, or the ...".

### 3.3 The notebook cell: describing orange

The notebook runs the same demo with a different color:

```python
from visualizer import TokenPredictor, create_token_graph, visualize_predictions

message = (
    "In one sentence, describe the color orange "
    "to someone who has never been able to see"
)
model_name = "gpt-6-luna"

predictor = TokenPredictor(model_name)
predictions = predictor.predict_tokens(message)
G = create_token_graph(model_name, predictions)
plt = visualize_predictions(G)
plt.show()
```

Step by step:

1. Import the three helpers from `visualizer.py`.
2. Set the prompt: a one-sentence description of orange for someone who has never been able to see.
3. Set the model name.
4. Create the predictor and collect the per-token predictions (chosen token, probability, top two alternatives at each step).
5. Build the directed graph from those predictions.
6. `visualize_predictions` draws the tall vertical figure and returns pyplot, so `plt.show()` displays it.

**Output:** `A tall vertical graph: green START, the chosen tokens of the orange description in light blue with percentages, gray alternatives branching left and right, red END.`

The orange answer leans on warmth and vibrancy instead of cool and calm. Different prompt, different statistics, different poetry.

### 3.4 The man behind the curtain

The lecturer's analogies for this moment:

- The Wizard of Oz: you are seeing the man behind the curtain, the machinery of probabilities and selection that produces the expressive answer.
- Learning the recipe behind a favorite treat: it loses a little sparkle, and you think "is that all?"

> [!important]
> The lesson the lecturer wants to land: these astonishing LLMs are statistical prediction machines. The magic is the loop, not a hidden author. Knowing this, and seeing it with your own eyes, is what turns it from a fact you know into a feel you have.

> [!tip]
> Suggested experiments: change the prompt and watch the probabilities shift; then reimplement the visualizer for Hugging Face models by swapping in the model classes. The lecturer says this is easy, and GPT or Claude could write it for you.

## 4. Temperature: how the next token gets chosen

Temperature is a field you can pass on the API call. Temperature 0 means the output is (basically) always the same; higher temperatures give more variety.

The mechanism lives in the inference loop from [[#2. How inference really works]], not inside the transformer:

- At temperature 0, the loop always picks the token with the highest probability. Same picks, same output.
- At higher temperatures, it samples from the distribution instead: higher-probability tokens are still more likely to be chosen, but the higher the temperature, the more willing the loop is to look beyond the top token.

> [!note]
> People describe higher temperature as "more imaginative". The lecturer thinks that is not quite right: it is really about variation in how the next token is selected. It is an inference-time technique, not a change to the model.

## 5. Lab part B: meeting minutes from audio

Now the Colab project: creating minutes from an audio file. It is multimodal, it mixes open-source and closed-source models, and it uses both pipelines and the models/tokenizers API. Great practice, and it runs nicely on a low-cost or free T4 box.

### 5.1 The product and the data

The product: take a recording of a meeting and produce minutes, a summary, and to-dos/actions. This capability is built into commercial products like Zoom and many others; by the end you will know how to build it yourself.

The data: Denver City Council meetings (riveting stuff, as the lecturer jokes). To keep API transcription costs down, the lecturer cut a small extract and shared it:

- Course Colab: https://colab.research.google.com/drive/1KSMxOCprsl1QRpt_Rq0UqCAyMtPqDQYx
- The extract, `denver_extract.mp3`: https://drive.google.com/file/d/1N_kpSojRR5RYzupz6nqM8hMSoEF_R7pU/view?usp=sharing
- Original dataset (MeetingBank): https://huggingface.co/datasets/huuuyeah/meetingbank
- Original audio: https://huggingface.co/datasets/huuuyeah/MeetingBank_Audio/tree/main

You can use the same extract or record your own meeting. Upload your own audio to make it yours.

*One-line preview: the T4 is the modest NVIDIA GPU that Colab offers on its free and low-cost tiers.*

The plan has two steps: audio to text (with an open-source and a closed-source option), then text to minutes.

```mermaid
flowchart LR
    A["Meeting audio: denver_extract.mp3"] --> B["Step 1: speech to text"]
    B --> W["Option 1: Whisper pipeline (open source)"]
    B --> O["Option 2: gpt-4o-mini-transcribe (OpenAI)"]
    W --> T["Transcript text"]
    O --> T
    T --> L["Step 2: Llama 3.2 3B in 4-bit on the T4"]
    L --> M["Minutes streamed back, rendered as Markdown"]
```

### 5.2 Setup: GPU, installs, imports

First connect the Colab to a T4 GPU, and use "View resources" (top right) to confirm you actually have one. The lecturer's own memory was already nearly full from earlier runs, so keep an eye on it.

*One-line preview: CUDA is NVIDIA's software layer that lets Python code run on its GPUs.*

> [!warning]
> Mid-run you may see: "Runtime error: CUDA is required but not available for bitsandbytes. Please consider installing [...]". This is super-misleading. Do not change package versions. It usually means Google swapped out your Colab runtime (perhaps because Colab was busy). The fix: Kernel menu, "Disconnect and delete runtime"; reload the Colab fresh; Edit menu, "Clear All Outputs"; connect to a new T4; confirm the GPU under "View resources"; rerun all cells top down, starting with the pip installs.

Install cell:

```python
!pip install -q --upgrade bitsandbytes accelerate transformers==4.57.6
```

1. `bitsandbytes` gives us 4-bit quantized model loading later.
2. `accelerate` helps place models on the GPU.
3. `transformers` is pinned to the version the course uses.

Imports cell:

```python
import os

import requests
import torch
from IPython.display import Markdown, display, update_display
from openai import OpenAI
from huggingface_hub import login
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TextStreamer,
    BitsAndBytesConfig,
)
from google.colab import drive, userdata
```

1. Standard helpers and PyTorch.
2. IPython display helpers for rendering Markdown in the notebook.
3. The OpenAI client for the frontier transcription option.
4. Hugging Face login, plus the tokenizer, model, streamer, and quantization classes.
5. Colab's `drive` (mounting Google Drive) and `userdata` (secrets).

Constants cell:

```python
LLAMA = "meta-llama/Llama-3.2-3B-Instruct"
```

1. This is the open-source model that will write the minutes.
2. You need permission for this model on Hugging Face. If you do not have it, the lecturer says Llama 3.1, Qwen, or Gemma are fine substitutes.

### 5.3 Google Drive (optional) and the audio file

Mount cell:

```python
drive.mount("/content/drive")
audio_filename = "/content/drive/MyDrive/llms/denver_extract.mp3"
```

1. Running this pops up a permission flow: say yes to everything. You click yes twice, and on one screen you must scroll down to authorize Colab to access your Drive.
2. Once mounted, your Drive appears in the Colab file browser. The lecturer puts the file in a folder called `llms` named `denver_extract.mp3`, which is exactly the path above. If you put it elsewhere, change the path to match.

> [!note]
> A student worried this gives Google the ability to read his Drive. The lecturer points out the logical flaw: it is Google's Drive in the first place. What you are authorizing is *this notebook* to access it, i.e. you are confirming you trust the code not to be malicious. The code here is vanilla and readable (the lecturer jokes that despite clearly being a super devious person, there is nothing suspicious in it). If you have any concerns, mounting is entirely optional.

File-browser facts from the lecture:

- The files button is in the sidebar, underneath the keys (secrets) button. It shows the cloud box's own filesystem.
- Every fresh runtime comes with a `sample_data` folder; when you disconnect and delete the runtime, everything you added is wiped.
- Alternative to Drive: press the upload button and upload `denver_extract.mp3` from your local disk. Then use `/content/denver_extract.mp3` as the path.

Hugging Face sign-in cell:

```python
hf_token = userdata.get("HF_TOKEN")
login(hf_token, add_to_git_credential=True)
```

1. Read the `HF_TOKEN` secret from Colab's secrets store.
2. Log in to the Hugging Face Hub so the Whisper and Llama downloads work.

Open-the-file cell:

```python
audio_file = open(audio_filename, "rb")
```

1. Open the audio in binary mode for the OpenAI transcription call later.
2. If this errors, the file name or location is wrong: check where you actually put the file.

### 5.4 Step 1, option 1: Whisper pipeline

The open-source route, and good pipeline practice: name a task, name a model, call it.

```python
from transformers import pipeline

pipe = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-medium.en",
    dtype=torch.float16,
    device="cuda",
    return_timestamps=True,
)
result = pipe(audio_filename)
transcription = result["text"]
print(transcription)
open_source_transcription = transcription
```

1. Build an automatic-speech-recognition pipeline around Whisper, OpenAI's open speech-to-text model. The `.en` variant is English-only; drop the `.en` if you want multilingual.
2. Run it on the GPU in half precision.
3. Feed it the audio file path; it returns the transcript text.
4. Print it, then keep it as `open_source_transcription` so we can compare with the OpenAI result.

**Output:** `... merging of two rivers, the kind we've seen recently in politics in the world ... a very big issue ...`

Practical notes from the run:

- The first run also downloads the model weights, so it takes longer; later runs are faster.
- On the lecturer's T4 the transcription itself took about two minutes.
- The lecturer's system RAM was already very full from earlier runs; watch your resources.

> [!warning]
> Older examples pass `torch_dtype` to the pipeline. That is deprecated; the current spelling is `dtype`, which is what this notebook uses.

### 5.5 Step 1, option 2: OpenAI transcription

The frontier route. First set up the secret in Colab's keys panel.

> [!warning]
> The secret must be named exactly `OPENAI_API_KEY` (not `OPEN_API_KEY`), with your key as the value, and the toggle enabled for the notebook. Otherwise the lookup fails.

```python
AUDIO_MODEL = "gpt-4o-mini-transcribe"
openai_api_key = userdata.get("OPENAI_API_KEY")
openai = OpenAI(api_key=openai_api_key)
transcription = openai.audio.transcriptions.create(
    model=AUDIO_MODEL,
    file=audio_file,
    response_format="text",
)
print(transcription)
```

1. Pick the transcription model.
2. Read the key from secrets and create the OpenAI client.
3. Send the opened audio file and ask for plain text back.
4. Print the transcript. This overwrites `transcription`, which is why we saved the Whisper one separately.

**Output:** `... the same meeting text as Whisper, with small punctuation differences ...`

Compare the two runs (results from the lecture):

| | Whisper pipeline | OpenAI transcription |
| --- | --- | --- |
| Cost | Free | Roughly $0.015–$0.03 for the extract (the lecturer ran it once or twice and saw $0.03 total) |
| Time | About 2 minutes | About 27 seconds |
| Quality | Very similar text | Very similar text; e.g. a full stop where Whisper had a comma |
| Length | One transcript came out slightly longer | The other slightly shorter |

The lecturer noticed the length difference and wondered aloud whether some max-tokens-style setting would capture the full text. Otherwise the two are close enough that you can simply pick either route; the point was practice with both pipelines and the OpenAI API.

> [!tip]
> On cost: check the latest pricing if you care, and if spend worries you, keep a spending cap on your API key. The whole project can be run completely free with the Whisper route.

Display cell:

```python
display(Markdown(open_source_transcription))
print("\n\n")
display(Markdown(transcription))
```

1. Render the Whisper transcript as Markdown.
2. Print a gap.
3. Render the OpenAI transcript underneath, so you can eyeball the differences.

**Output:** `Two rendered transcripts of the same meeting, nearly identical apart from small punctuation differences.`

Step 1 is done: speech to text. Between this, text-to-speech, and image generation elsewhere in the course, the lecturer notes we are covering lots of modalities.

### 5.6 Step 2: minutes from Llama 3.2 3B

Prompts cell:

```python
system_message = """
You produce minutes of meetings from transcripts, with summary, key discussion points,
takeaways and action items with owners, in markdown format without code blocks.
"""

user_prompt = f"""
Below is an extract transcript of a Denver council meeting.
Please write minutes in markdown without code blocks, including:
a summary with attendees, location and date
discussion points
takeaways
action items with owners
Transcription:
{transcription}
"""

messages = [
    {"role": "system", "content": system_message},
    {"role": "user", "content": user_prompt},
]
```

1. The system message sets the job and the output format: minutes with summary, discussion points, takeaways, and action items with owners, in Markdown without code blocks.
2. The user prompt repeats the required sections and appends the transcript under a clear `Transcription:` label (added for clarity).
3. Package both as chat messages.

> [!tip]
> The system and user prompts repeat each other, and that is deliberate. Repetition is never a problem: saying things a couple of times biases the model to adhere to the task and stay aligned with what you want.

Quantization cell:

```python
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
)
```

1. Load the model's weights in 4 bits instead of the usual precision, so a 3B model fits comfortably on the T4.
2. NF4 is the 4-bit type: 16 possible values mapped onto a floating-point space following the normal distribution (worth looking up if curious).
3. Double quantization squeezes the quantization data itself; computation happens in bfloat16.

Tokenizer and inputs cell:

```python
tokenizer = AutoTokenizer.from_pretrained(LLAMA)
tokenizer.pad_token = tokenizer.eos_token
inputs = tokenizer.apply_chat_template(messages, return_tensors="pt").to("cuda")
streamer = TextStreamer(tokenizer)
```

1. Load the tokenizer that matches the model.
2. Set the pad token to the EOS token. Yes, again: "how could you forget this?" It is the recurring ritual of open-source inference.
3. `apply_chat_template` turns the role messages into one token sequence with the model's special tokens slotted in; `return_tensors="pt"` gives PyTorch tensors; `.to("cuda")` moves them to the GPU.
4. Create a `TextStreamer` so generated tokens print live as they are produced.

*One-line preview: the EOS (end-of-sequence) token is the special marker a model uses to signal the end of a generation.*

Model and generate cell:

```python
model = AutoModelForCausalLM.from_pretrained(
    LLAMA,
    device_map="auto",
    quantization_config=quant_config,
)
outputs = model.generate(inputs, max_new_tokens=2000, streamer=streamer)
response = tokenizer.decode(outputs[0])
display(Markdown(response))
```

1. Load the causal language model with the 4-bit config, letting `device_map="auto"` place it on the GPU.
2. Generate up to 2000 new tokens, streaming them to the console as they arrive. The streamed output starts with an echo of the input prompt, then the minutes.
3. Decode the full output back to text.
4. Render it as Markdown, because you cannot judge the result until you see it formatted properly.

> [!warning]
> The 3B model is chunky, and the lecturer's GPU memory was very tight on a second run. Watch "View resources" while it loads. If the weights are already downloaded, loading is faster the second time. If you hit the misleading CUDA error, use the runtime-reset recipe in [[#5.2 Setup: GPU, installs, imports]].

**Output:** `... Denver City Council minutes ... Summary: 11 members, location and date ... Councilman Lopez presents Proclamation 1127 for the second annual Indigenous Peoples Day ... takeaways ... action items with owners ... additional notes ...`

### 5.7 Results and the student upgrade

The exchange, paraphrased from the lecture:

> **You:** Below is an extract transcript of a Denver council meeting. Please write minutes in markdown without code blocks, including a summary with attendees, location and date, discussion points, takeaways, and action items with owners. Transcription: ...
> **Assistant:** Minutes headed "Denver City Council": a summary noting 11 members and the location; discussion points including Councilman Lopez presenting Proclamation 1127 in observance of the second annual Indigenous Peoples Day; takeaways; action items with owners; additional notes. (Lopez clearly had a lot to say in this meeting.)

Rendered nicely in Markdown, that is a genuinely usable set of minutes, generated by Llama 3.2 3B. A bigger model would give different results.

Cost recap: everything ran free on the open-source route; the only optional spend was the roughly $0.015–$0.03 OpenAI transcription. This is real commercial functionality, the kind built into Zoom and many other products, and you now know how to build it yourself.

Student contribution: Emad S. built a variation that uses `TextIteratorStreamer` to stream results into a Gradio UI, with background threads for performance. The lecturer shares it in the notebook: https://colab.research.google.com/drive/1Ja5zyniyJo5y8s1LKeCTSkB2xyDPOt6D

*One-line preview: Gradio is a Python library that turns a function into a shareable web UI.*

If you build an interesting twist, send it to the lecturer: PRs are not easy for Colabs, so he adds links to student projects directly in the notebook for others to see.

## 6. Failure cases, gotchas, and experiments

Quick-reference table of everything that can bite you today:

| Symptom | Real cause | Fix |
| --- | --- | --- |
| "CUDA is required but not available for bitsandbytes" | Google swapped your runtime, not a package problem | Disconnect and delete runtime, reload fresh, clear outputs, reconnect a T4, verify resources, rerun top down |
| `open(audio_filename)` fails | Wrong path or file name | Check the Drive folder (`llms/denver_extract.mp3`) or use `/content/denver_extract.mp3` for a manual upload |
| Secret lookup fails | Key name, value, or toggle wrong | Name it exactly `OPENAI_API_KEY` / `HF_TOKEN`, set the value, enable notebook access |
| Llama download refused | No permission for the model | Get access on Hugging Face, or substitute Llama 3.1, Qwen, or Gemma |
| GPU memory errors or crawl | 3B model plus leftover memory from earlier runs | Check "View resources"; reset the runtime if needed |
| Deprecation warning on the pipeline | Old `torch_dtype` spelling | Use `dtype` |
| Transcript slightly shorter than expected | Possible output-length limit | The lecturer's open question: a max-tokens-style setting might capture the full text |
| Uneasy about Drive permissions | Trusting the notebook, not Google | Mounting is optional; use the upload button instead |

Suggested experiments from the lecture:

- Change the visualizer prompt (orange, or anything) and study the probabilities at each step.
- Reimplement the visualizer with Hugging Face model classes; GPT or Claude can help write it.
- Drop the `.en` from Whisper for multilingual transcription.
- Record your own meeting and run the whole pipeline on it.
- Swap the minutes model: Llama 3.1, Qwen, Gemma, or something bigger.
- Wrap the product in a Gradio UI, like Emad's variation, and apply the idea to your own business.

## 7. The assignment: a synthetic data generator

The week closes with an exercise that puts open-source models to the test. Generating synthetic data is one of the core use cases of LLMs, applicable to almost any business area.

Build a synthetic data generator:

- Describe the kind of data you need, how it should be structured, and its purpose: example employee records, product definition guides, whatever you like.
- Make it generate lots of these documents, as datasets you can use in any project.
- Use a variety of models. That is your way of exploring their capabilities, and it gives you diverse outputs and diverse experience.
- Try quantizing and not quantizing; try different shapes and sizes of models.
- Put a Gradio UI on it so you can generate interactively, and maybe share it with people at your company.

> [!tip]
> The real point is practice. Do the open-source recipe enough times and it becomes second nature: you will never think twice about `pad_token = eos_token` or `apply_chat_template` once you have typed them out 30 times. The utility is broad: day job, home projects, any model you build.

The lecturer guarantees this one is useful, and invites you to share what you build.

## 8. Key takeaways

- Inference is a loop: probabilities over the whole vocabulary (about 128,000 tokens), pick one, append, repeat. The typewriter effect is the loop made visible.
- Later tokens tend to be more accurate because they stay consistent with earlier ones; this is also how reasoning models think.
- Temperature is the selection rule in that loop: 0 always takes the top token, higher values sample and add variation. It is not a creativity dial inside the model.
- `top_logprobs` lets you see the runners-up and their probabilities, which is the fastest way to demystify LLMs: they are statistical prediction machines.
- Pipelines are the quick open-source route (task plus model); the tokenizer/model API is the hands-on route. You now have both.
- A real product can mix frontier and open-source: OpenAI or Whisper for speech-to-text, Llama for the writing, streamed and rendered as Markdown.
- 4-bit NF4 quantization via bitsandbytes is what fits a 3B model on a free T4.
- The rote recipe: tokenizer, pad token equals EOS token, `apply_chat_template`, PyTorch tensors, `.to("cuda")`, streamer, generate, decode, display.
- Repetition in prompts is a feature: it biases the model toward your task.
- The week also built intuition for the internals (layers, dimensionality, embeddings, self-attention). You need good intuition, not deep derivations.

## 9. What comes next

Next week tackles perhaps the single most asked question about LLMs: which one is the right one? There are so many, and everyone asks "what is the best LLM?" Week 4 compares LLMs head to head, using code generation as the shared task across a bunch of models.

The week after that is RAG week.

*One-line preview: RAG (retrieval-augmented generation) answers questions using documents fetched at query time.*

The lecturer's send-off: take a good break, refresh, and come back ready.

## 10. Glossary

| Term | Meaning |
| --- | --- |
| Token | A chunk of text; models read and write token sequences, one prediction at a time |
| Vocabulary | All possible tokens; about 128,000 for the model shown in the lecture |
| Inference | Running a trained model to produce output; here, repeated next-token prediction |
| Logprob / top_logprobs | Log-probability of a token; the API can return the top few candidates, which the visualizer converts to probabilities |
| Temperature | The next-token selection rule: 0 takes the top token, higher values sample with more variation |
| Streaming | Receiving tokens as they are generated; the typewriter effect |
| Pipeline | Hugging Face helper: name a task and a model, get a ready-to-call function |
| Whisper | OpenAI's open speech-to-text model; the lab uses the English-only medium variant |
| Speech-to-text (ASR) | Turning audio into a transcript; the reverse of text-to-speech |
| Frontier model | A hosted, closed model called through an API (here, OpenAI transcription) |
| Open-source model | Weights you download and run yourself (Whisper, Llama) |
| Quantization | Storing weights in fewer bits to save memory; the lab uses 4-bit |
| NF4 | The 4-bit type used here: 16 values spread over a float range following the normal distribution |
| bitsandbytes | The library providing the 4-bit loading used in the lab |
| Tokenizer | Converts text to token ids and back; each model has its own |
| Pad token | Filler token; the lab sets it to the EOS token |
| EOS token | End-of-sequence marker (one-line preview in section 5.6) |
| Chat template | The model's format for turning role messages into one token sequence with special tokens |
| TextStreamer / TextIteratorStreamer | Helpers that surface generated tokens live; the iterator version feeds a Gradio UI in Emad's variant |
| CUDA | NVIDIA's GPU computing layer (one-line preview in section 5.2) |
| T4 | The free/low-cost Colab GPU used for the lab |
| Colab | Google's hosted notebook environment with optional GPU |
| Gradio | Python library for quick web UIs (one-line preview in section 5.7) |
| Synthetic data | Model-generated datasets for testing and building products |
| MeetingBank | The Hugging Face dataset of Denver City Council meetings and audio used here |
| Markdown | Lightweight text formatting; the notebook renders the minutes with it |
| RAG | Retrieval-augmented generation (one-line preview in section 9); the week after next |