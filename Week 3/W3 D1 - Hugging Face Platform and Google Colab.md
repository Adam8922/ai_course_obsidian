---
title: "Hugging Face and Google Colab - Week 3 Day 1 Explained"
aliases:
  - "Week 3 Day 1 Explained"
  - "Hugging Face and Colab Day 1"
  - "HuggingFace_Colab_Day1_Explained"
tags:
  - ai-course
  - week-3
  - hugging-face
  - google-colab
  - gpu
  - open-source
  - diffusion
  - text-to-speech
---

# Hugging Face and Google Colab - Week 3 Day 1 Explained

> [!summary] Summary
> Two platforms, one day. Hugging Face is really two different things: a website (the hub) full of models, datasets and hosted apps, and a set of open source Python libraries that let you run and change models yourself. Google Colab is a notebook in your browser that actually executes on a Google machine, including a free Tesla T4 GPU. The lab logs Colab in to Hugging Face, generates three pop-art images and one spoken audio clip on the free T4, then repeats the coolest image on a rented A100 and works out what it cost.

## Map of this note

- [[#1. What today is]]
- [[#2. Hugging Face part one - the platform]]
- [[#3. Touring the hub]]
  - [[#3.1 Models]]
  - [[#3.2 Datasets]]
  - [[#3.3 Spaces]]
- [[#4. Exercise - create your free Hugging Face account]]
- [[#5. Hugging Face part two - the open source libraries]]
- [[#6. Ollama versus the Hugging Face libraries]]
- [[#7. The six libraries you will use]]
- [[#8. Google Colab - what it is]]
- [[#9. Why GPUs matter]]
- [[#10. Runtimes, pricing and renting versus buying]]
- [[#11. Opening the notebook and connecting to a T4]]
- [[#12. The lab, cell by cell]]
  - [[#12.1 Warm-up cells from the lecture]]
  - [[#12.2 Pin the library versions]]
  - [[#12.3 Check the GPU]]
  - [[#12.4 Create the Hugging Face access token]]
  - [[#12.5 Store the token as a Colab secret]]
  - [[#12.6 Log in to Hugging Face]]
  - [[#12.7 Image one - SDXL Turbo]]
  - [[#12.8 Restart the kernel]]
  - [[#12.9 Image two - SDXL base]]
  - [[#12.10 Restart the kernel again]]
  - [[#12.11 Image three - base plus refiner]]
  - [[#12.12 Restart the kernel once more]]
  - [[#12.13 Audio - SpeechT5 text to speech]]
  - [[#12.14 Switch to an A100]]
  - [[#12.15 Check the A100]]
  - [[#12.16 Request access to the gated model]]
  - [[#12.17 Image four - FLUX.1-schnell and the cost estimate]]
  - [[#12.18 Shut the paid kernel down]]
  - [[#12.19 Results at a glance]]
- [[#13. Failure cases, gotchas and experiments]]
- [[#14. Key takeaways]]
- [[#15. What comes next]]
- [[#16. Glossary]]

## 1. What today is

The goals of the day: understand what Hugging Face actually is (both halves of it), get an account and an access token, get comfortable in Google Colab, and run real open source models on a cloud GPU with your own hands.

The lecturer opens with a dentist analogy. He has just been to the dentist, and this week may feel a bit like that trip: there is hard work ahead, we are going under the hood into technical, gory detail, but he promises to make it fun. Today is the friendly part: setup plus very tangible demos.

Concretely, by the end of the day you will have:

- browsed models, datasets and Spaces on the Hugging Face hub;
- created a free Hugging Face account and a Write access token;
- connected a Colab notebook to a free Tesla T4 GPU and logged it in to Hugging Face;
- generated three images with diffusion models and one audio clip with a text-to-speech model;
- optionally rented an A100 for a few cents and generated a fourth, much better image.

> [!note]
> The lab uses Hugging Face "pipelines" without explaining their internals. The lecturer deliberately keeps it hand-wavy today because the point is to feel the GPU working; pipelines themselves are tomorrow's topic.

## 2. Hugging Face part one - the platform

Hugging Face is a New York City based startup. It started out as something like a chatbot, had a funny history, then fell into the open source world and became absolutely ubiquitous as the people behind open source transformers and open source models. You cannot escape it.

The lecturer insists on two separate slides for the two things Hugging Face is, because they are that different. This section is the platform: the website you sign up for.

```mermaid
flowchart TD
    HF["Hugging Face"] --> P["The platform, also called the hub"]
    HF --> L["The open source libraries"]
    P --> M["Models"]
    P --> D["Datasets"]
    P --> S["Spaces, hosted apps"]
    L --> C["Python code you run yourself"]
```

The platform is basically a repo host: GitHub, but for data science. It has three main areas.

| Area | What it is | Scale mentioned in the lecture |
| --- | --- | --- |
| Models | Open source models you can download, like GitHub for models | 800,000 a year ago; 2,134,255 when he checked minutes before recording |
| Datasets | GitHub for datasets, information people share | 200,000 last year; about half a million now |
| Spaces | Hosted apps, running software other people can use | Lots of community apps, including the lecturer's own |

On datasets: before Hugging Face, Kaggle was the place everyone went. Kaggle is still a big deal with lots of great datasets, but for generative AI and transformers, people converge on Hugging Face.

On Spaces: think Vercel or Heroku, but smaller and shaped for data scientists. Gradio apps are especially easy to host. You remember `share=True` in Gradio, which hosts on Gradio's own servers, but it was janky: it uses HTTP tunnelling, and various corporate networks get very cross with you for doing it. Spaces are the robust alternative, and `gradio deploy` pushes your Gradio app up to become a Hugging Face Space automatically.

## 3. Touring the hub

The lecturer walks the site while logged out, so this is exactly what anyone can see: a login screen and the three main nav items, plus a lot of other things Hugging Face does.

### 3.1 Models

Click Models and you get the two-million-and-something list. Finding anything means filtering, because there are so many.

| Filter or control | How the lecturer uses it |
| --- | --- |
| Task | Start here. Text generation is the most common gen AI task; he clicks text-to-image and text-to-video as examples |
| Library | Most models are PyTorch, but other libraries appear too |
| Language | For non-English models |
| License | Different open source licence types |
| Number of parameters | For example, only models under 12 billion parameters |
| Sort | Trending, most likes, most downloads, recently updated. He usually picks most likes or most downloads as good indicators |

Model names read as `provider/model-name`: the first word is the company, account or Hugging Face ID, the second is the model itself. This whole collection is what people mean by "the hub".

### 3.2 Datasets

Same idea, around 500,000 of them, filterable by kind and size, plus search by name and type.

The lecturer's live example is finance. He misspells it first, then finds Yahoo finance data, finance tasks, math finance and finance complaints datasets. Searching "equities" returns nothing, so he tries "stock" and gets stock market tweets, stock tweets sentiment and Airbnb stock prices.

Opening one shows the dataset card: this one describes the historic stock price of Airbnb, an American company, and lets you look at the actual data. It is also on Kaggle. Many datasets are parts of somebody's project used to train a model, which is one reason a dataset trends or becomes popular.

### 3.3 Spaces

Spaces are running AI apps you can interact with. The lecturer has a couple himself, and you have already used one: Outsmart, the game from the other day, is deployed as a Hugging Face Space.

If you run your own Space you can embed it in your own website, which is exactly what he has done with Outsmart. Spaces can be Gradio apps, Streamlit apps, or anything that fits in a Docker container. Signed in, the "New space" button gets you deploying your own.

*One-line preview: a Docker container is a packaged app bundled with everything it needs to run.*

## 4. Exercise - create your free Hugging Face account

Do this now if you have not already; the lecturer jokes you would be the only AI engineer in the making on the planet without one.

1. Go to huggingface.co and click Sign up.
2. Pass the human security check.
3. Fill in your details.

> [!important]
> Stay on the free plan. Do not get the Pro plan. Everything in this course is done on the free plan.

## 5. Hugging Face part two - the open source libraries

Completely different from the website, though related. Hugging Face also publishes open source libraries that implement open source transformer models on top of deep neural network frameworks: PyTorch, TensorFlow and Jax. PyTorch is the most popular and the one the course uses most.

The workflow is: import some Python code, download some weights, and run the model yourself in JupyterLab, in Cursor, or as we are about to do, on Google Colab.

In the early days one of the models you could run this way was Llama from Meta; now almost any open source model you can imagine runs through Hugging Face libraries.

## 6. Ollama versus the Hugging Face libraries

The lecturer repeats this comparison because it is the thing people muddle. Ollama, which was used earlier for running a model locally, is a software product. Hugging Face libraries are code you own.

| | Ollama | Hugging Face libraries |
| --- | --- | --- |
| What you get | An application, pre-baked and fast | The actual Python code |
| Model format | Efficient packaged model files such as Gemma and Llama | Weights plus the model's Python implementation |
| How it runs | Efficient C++ locally, listening on a port | Your own Python process, wherever you run it |
| Interface | OpenAI-compatible endpoint, so OpenAI libraries just connect | Direct Python calls |
| Step through the code | No | Yes |
| Change tokens, swap out layers | No | Yes |
| Fine-tune | No | Yes |

*One-line preview: GGUF is the single packaged model file that Ollama loads and runs.*

Think of Ollama as fast, packaged, pre-baked software, and Hugging Face as getting the keys to the engine.

## 7. The six libraries you will use

| Library | What it does | When it shows up |
| --- | --- | --- |
| `huggingface_hub` | Connects your code to the hub: log in, download models and datasets | Today |
| `datasets` | Turns a downloaded dataset into an object; extremely efficient manipulation of vast amounts of data | Soon |
| `transformers` | The iconic one at the heart of Hugging Face: get a model, run it, train it, do anything with it | All course |
| `peft` | Parameter Efficient Fine Tuning, so you need not tweak all 8 billion weights; uses the LoRA technique | Week 7 |
| `trl` | Transformer Reinforcement Learning, another training library | Later |
| `accelerate` | Distributes models across multiple GPUs | Later |

> [!note]
> The naming is genuinely confusing: the platform is called the hub, and one of the libraries is called `huggingface_hub` because it is the library that connects to that hub. The bottom row of the table is the advanced set: distributed training and fine tuning.

*One-line preview: LoRA is the parameter-efficient fine-tuning technique that PEFT implements.*

## 8. Google Colab - what it is

A notebook is the interface with cells of code you run one at a time, a very experimental way of interacting with code. Colab is that notebook in a browser tab, except the code executes on one of Google's machines in the cloud. You point Chrome at a Google URL, effectively remote into a box, press run, and see results immediately as if it were local.

Why it is lovely:

- Collaboration, as the name suggests. Google brought collaborative documents to the mainstream with Docs and Sheets, and Colab brings the same mentality to notebooks. You do not quite see each other's changes in the same live way, but it is almost as good: both people add code and run things.
- It is a different mindset from a repo where you check in and merge. It suits the experimental notebook mindset.
- It integrates with other Google services. Later this week Google Drive gets pulled in so your Drive files are available too.
- Above all, it gives you access to high-end GPUs.

```mermaid
flowchart LR
    B["Your browser notebook"] -->|"run cell"| R["Google cloud runtime"]
    R --> K["Python kernel"]
    K --> G["GPU"]
    G -->|"results and images"| B
```

## 9. Why GPUs matter

Models are billions of numbers. Predicting the most likely next token means multiplying those numbers repeatedly by the input token sets in the clever arrangement known as the transformer architecture. That is enormous amounts of multiplying and adding: matrix math, linear algebra. The calculations are independent, so they can all run in parallel, very efficiently, but they all have to run.

The lecturer's analogy: back in the early 2000s, scientists were sitting around saying what we really need is specialised custom hardware for fast matrix calculations. Meanwhile the other people in the room were playing Doom or Quake on PCs whose graphics cards were hammering away at polygon calculations, which is also efficient matrix maths, drawing screens 60 times a second. Graphics cards were already custom hardware for parallel multiply-and-add. That hardware turned out to be perfect for the AI of the time and the AI of today. Lucky Nvidia.

The catch is memory. A GPU has its own RAM, separate from your computer's, as gamers know. You need enough to fit the whole model, and considerably more if you are training.

- Apple Silicon people are spoilt: unified memory means CPU and GPU share the same memory, which is amazing.
- On a PC you must buy a graphics card with enough memory. Good ones cost thousands of dollars, around $6,000 for a strong one.

Which is the constraint that Colab solves: rent the GPU in the cloud instead.

## 10. Runtimes, pricing and renting versus buying

A runtime is Colab's name for the instance you connect to in the cloud, including the Python process (the kernel) running there.

| Runtime | GPU memory | Cost | Notes |
| --- | --- | --- | --- |
| CPU | none | free | Plain compute, like your own box but in the cloud, fine for everyday tasks |
| T4 (Tesla T4) | 15GB | free | The typical lower-spec but still mighty GPU; what the course uses for GPU work |
| A100 | 40GB | paid | Higher spec, plus a high-RAM option |

The pricing the lecturer quotes: $9.99 buys 100 compute units, and an A100 burns 5.37 compute units per hour as of October 2025 for him. So $1 is about 10 units and an hour is roughly $0.50. He had guessed "a couple of dollars" earlier and corrects himself on camera: it is about a Big Mac an hour.

| Buying a GPU box | Renting on Colab |
| --- | --- |
| Many thousands of dollars up front | Cents per hour, only while alive |
| Yours forever, including when idle | Pay only for the minutes you keep it running |
| GPUs go obsolete quickly and you are stuck with it | You get whatever is on offer, so you stay current |

His verdict: it is like leasing versus buying a car, and whenever someone says they want to buy a big GPU box he asks "really?", because you can have as many A100s as you want for a fraction of that.

> [!warning]
> Free means best efforts. Google can bump you off at any point, and paid plans last longer. You are trading reliability for free compute.

## 11. Opening the notebook and connecting to a T4

People constantly ask where the Colab link is. It is in the week 3 day 1 notebook in the repo, in the README, and in the class resources. As the lecturer puts it, you would have to look up at the ceiling to miss it.

You need a Google account (a basic Gmail one). It is free, do not pay anything to get in. First visit, log in, and you land on the Week 3 Day 1 Colab notebook, which looks just like the Python notebooks you already know.

The UI tour, in order:

1. **Share**, top right, works like any Google doc: share with another Gmail user. The course copy is read-only, so first do File, Save a copy in Drive, then share your copy if you want.
2. **Connect** and the **T4** dropdown, top right. Until you connect, the code is static and cannot do anything.
3. Open the dropdown and choose **Change runtime type**: CPU (free), T4 (default, free), A100 and other boxes (paid account required), plus a high-RAM toggle. The lecturer stays on the free T4, not high-RAM, everything else default, then Save.
4. **Connect to a hosted runtime T4**. It says connecting, then a green tick, and a green T4 appears bottom right. Those are your cues that you are live on a cloud T4.
5. Dropdown, **View resources**, to see the health of the remote box.

| Resource | What the lecturer's T4 box shows |
| --- | --- |
| System RAM | 12GB |
| GPU RAM | 15GB |
| Disk | 235GB |

Keep an eye on the GPU number in particular: if you fill it up, things go wrong and you will see it here.

The Runtime menu has two very different reset options.

| Option | What it clears | Do you re-run pip installs |
| --- | --- | --- |
| Restart session | The Python kernel and all memory, back to zero | No, packages remain installed and disk is unchanged |
| Disconnect and delete runtime | Everything, the whole box | Yes, it is like connecting for the first time |

> [!warning]
> Every time you leave Colab your data is gone. The box is completely fresh each time, nothing is cached, so keep anything you care about in Drive or your repo.

| Benefits | Downsides |
| --- | --- |
| Free T4 access | Google can bump you off at any point, most quickly when no code is running |
| Easy sharing and real collaboration | You must pip install every single time on a new box |
| Everyone gets identical hardware and software, so environment differences vanish | Latency; it is not as interactive as your own machine |

> [!tip]
> Because everyone's T4 Colab is identical, the best way to debug something with the lecturer is to put it in a Colab and share it. It removes all the "is it an environment problem" noise.

> [!important]
> Survival guide, straight from the notebook and the lecture: connect first and check View resources; always run the pip installs and ignore pip dependency errors; if things go awry, Runtime, Disconnect and delete runtime, reconnect, then run every cell from the top. Sometimes Google silently downgrades you to a CPU-only box, things mysteriously stop working, and that is the reason.

## 12. The lab, cell by cell

*Outputs below are abbreviated; exact wording, download logs, timings and images vary from run to run.*

### 12.1 Warm-up cells from the lecture

These are throwaway demos the lecturer types live, not saved cells in the notebook.

```python
2 + 2
```

1. Press the "+ Code" button, type `2 + 2`, hold Shift and press Enter.
2. Congratulations: you just used a Tesla T4 in the cloud for this important operation.
3. He follows it with a silly cell that prints `bananas`, just to prove the loop works.
4. Then `import gradio as gr` runs with no install at all: a lot of packages, Gradio included, come preinstalled on the box. It is exactly as slow as on his machine.
5. The stop button interrupts a cell at any point if it is taking too long.

> [!note]
> Shell commands need an exclamation mark. `pip install requests` alone is not Python; `!pip install requests` tells the notebook to run it as an underlying shell command.

### 12.2 Pin the library versions

```python
!pip install -q --upgrade transformers==4.56.2 diffusers==0.32.2
```

1. The notebook's header says "no pip installs today", but this one was added after the video was recorded.
2. The reason: Hugging Face made a breaking change, so the versions are pinned.
3. Run it first, every time you get a fresh box, and ignore any dependency-conflict complaints.

### 12.3 Check the GPU

```python
gpu_info = !nvidia-smi
gpu_info = "\n".join(gpu_info)

if gpu_info.find("failed") >= 0:
    print("Not connected to a GPU")
else:
    print(gpu_info)

if gpu_info.find("Tesla T4") >= 0:
    print("Success - Connected to a T4")
else:
    print("NOT CONNECTED TO A T4")
```

1. `!nvidia-smi` is a shell command that reports the GPU; the `!` runs it outside Python.
2. The result comes back as a list of lines, joined into one string.
3. If the text contains "failed", there is no GPU attached.
4. Otherwise print the whole report, then check specifically for "Tesla T4".
5. The report shows a Tesla T4 with 15GB, matching the View resources panel exactly. Code and Colab tell a consistent story, which is the point of doing this.

**Output:** `Tesla T4 ... 15GB ... Success - Connected to a T4`

### 12.4 Create the Hugging Face access token

The fiddly part, done once. Exercise steps:

1. Go to Hugging Face, click your avatar, then your profile, then Settings.
2. Open Access Tokens and press Create new token.
3. Click the word **Write** for the token type. Not "fine-grained", Write.
4. Give it any token name you like, for example "My HF Token"; the name is only for your reference.
5. Press Create token, copy the value, and keep a record of it. It starts `hf_`.

> [!important]
> Write permissions matter twice: they let you download models from any repo you are allowed to, and in later weeks you push your own models. Without Write you will hit trouble later.

### 12.5 Store the token as a Colab secret

Colab has no `.env` file, because the filesystem is out in the cloud, so Secrets are the equivalent.

1. Click the key icon in the left panel to open Secrets.
2. Name: `HF_TOKEN`.
3. Value: paste the whole `hf_...` token exactly, no spaces and nothing random at the start or end.
4. Turn the notebook access switch ON so this notebook can read it.

> [!tip]
> Secrets belong to your Google account, not to the notebook. Share the notebook and nobody gets your secrets, and every Colab you open while logged in can read them. It is like a `.env` file that follows you around, for you only.

### 12.6 Log in to Hugging Face

```python
from huggingface_hub import login
from google.colab import userdata

hf_token = userdata.get("HF_TOKEN")
login(hf_token, add_to_git_credential=True)
```

1. `userdata` is the code-side view of the Secrets panel; `get("HF_TOKEN")` fetches the value you stored.
2. `login` comes from `huggingface_hub`, the first of the six libraries: the one that talks to the hub.
3. It logs this cloud runtime in to your Hugging Face account.
4. If the key, the permissions and the paste are all correct, you get a green tick. You repeat this on each Colab.

**Output:** `... green tick, this runtime is logged in to Hugging Face`

```mermaid
flowchart LR
    T["HF token, Write type"] --> S["Colab secret HF_TOKEN"]
    S --> U["userdata.get"]
    U --> L["huggingface_hub login"]
    L --> H["Hub downloads models and datasets"]
```

### 12.7 Image one - SDXL Turbo

```python
import torch
from IPython.display import display
from diffusers import AutoPipelineForText2Image

pipe = AutoPipelineForText2Image.from_pretrained(
    "stabilityai/sdxl-turbo",
    torch_dtype=torch.float16,
    variant="fp16",
)
pipe.to("cuda")

prompt = "A class of students learning AI engineering in a vibrant pop-art style"
image = pipe(
    prompt=prompt,
    num_inference_steps=4,
    guidance_scale=0.0,
).images[0]
display(image)
```

1. This is not a transformer. It is a diffusion model from Stability, the kind that is good at generating images, loaded through the `diffusers` library.
2. `from_pretrained` downloads the model from the hub; `pipe.to("cuda")` moves it onto the GPU.
3. Watch the resource panel: most of the wall-clock time is downloading, because a clean box caches nothing. One file is almost 1.4GB and the model is around 5GB in total. System RAM climbs while GPU memory barely moves.
4. Once loaded, it slams over to the GPU and the generation runs there, taking GPU RAM to about 8.5GB.
5. The prompt asks for a class of students learning AI engineering in a vibrant pop-art style, and `display` shows the returned picture.

The lecturer's hand-wavy explanation of diffusion: you start with a picture that matches a description, then gradually dissolve it away into white noise over many steps. Training runs that in reverse: start with fuzz plus a prompt and iterate towards the full picture. The number of inference steps is how many of those noise-to-picture steps you run at generation time, and this very small turbo model needs only a handful.

```mermaid
flowchart LR
    N["White noise"] --> S1["Denoising step"]
    P["Prompt"] --> S1
    S1 --> S2["More steps"]
    S2 --> I["Finished picture"]
```

**Output:** `... downloading model files ... a colourful pop-art class of students, GPU RAM about 8.5GB`

His verdict: colourful and poppy, not like the amazing London, Paris and New York pictures from the paid image APIs, but it is free, and every line of the Python that made it ran on your box. That feels very tangible.

### 12.8 Restart the kernel

```python
import IPython

IPython.Application.instance().kernel.do_shutdown(True)
```

1. This does in code what Runtime, Restart session does in the menu.
2. It warns you the kernel is gone, says the session crashed and is automatically restarting.
3. Memory, including GPU memory, drops back to zero, which is exactly what you want before loading a different model.
4. Pip packages stay installed, so no re-installing.

**Output:** `Your session crashed ... automatically restarting`

```mermaid
flowchart TD
    A["Load a model"] --> B["Generate"]
    B --> C["Restart the kernel"]
    C --> D["GPU memory back to zero"]
    D --> A
```

### 12.9 Image two - SDXL base

```python
import torch
from IPython.display import display
from diffusers import DiffusionPipeline

pipe = DiffusionPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    torch_dtype=torch.float16,
    use_safetensors=True,
    variant="fp16",
)
pipe.to("cuda")

prompt = (
    "A class of data scientists learning AI engineering "
    "in a vibrant high-energy pop-art style"
)
image = pipe(prompt=prompt, num_inference_steps=30).images[0]
display(image)
```

1. Another Stability model, the bigger SDXL base, loaded the same way and pushed to the GPU.
2. This time the run uses 30 denoising steps and produces a bigger image.
3. Manage expectations: the lecturer is explicit that the quality is not significantly better than the turbo one. Image generation consumes a lot of power and this is a tiny box for it.
4. The 30 iterations run pretty fast on the T4, and GPU RAM climbs to 12.7GB.

**Output:** `... 30/30 steps ... a bigger, busier pop-art class image with some surreal AI artifacts, GPU RAM 12.7GB`

### 12.10 Restart the kernel again

```python
import IPython

IPython.Application.instance().kernel.do_shutdown(True)
```

1. Same reset, back to a blank slate and zero GPU memory.
2. Notice in the resource panel how close to the ceiling the last model got.

### 12.11 Image three - base plus refiner

```python
import torch
from IPython.display import display
from diffusers import DiffusionPipeline

base = DiffusionPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    torch_dtype=torch.float16,
    variant="fp16",
    use_safetensors=True,
)
base.to("cuda")

refiner = DiffusionPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-refiner-1.0",
    text_encoder_2=base.text_encoder_2,
    vae=base.vae,
    torch_dtype=torch.float16,
    use_safetensors=True,
    variant="fp16",
)
refiner.to("cuda")

# How many steps, and what fraction runs on each expert (80/20)
n_steps = 40
high_noise_frac = 0.8

prompt = (
    "A class of data scientists learning AI engineering "
    "in a vibrant high-energy pop-art style"
)

# Run both experts
image = base(
    prompt=prompt,
    num_inference_steps=n_steps,
    denoising_end=high_noise_frac,
    output_type="latent",
).images

image = refiner(
    prompt=prompt,
    num_inference_steps=n_steps,
    denoising_start=high_noise_frac,
    image=image,
).images[0]

display(image)
```

1. Load the same base model, then a second model, the refiner, as a second "expert".
2. The refiner reuses the base's `text_encoder_2` and `vae` rather than loading its own copies.
3. Both go to the GPU. The steps are split 80/20 between the two experts.
4. The base runs the first 80% of the denoising and hands over its intermediate result instead of a finished picture.
5. The refiner picks up at that same point and does the last 20%, making the image just that little bit better.
6. The lecturer expected this to run out of memory on a T4 and had an A100 ready as the fallback. It actually completed on the free T4, only just squeezing into memory.

*One-line preview: `output_type="latent"` means the base hands over its half-denoised internal representation rather than a viewable image.*

```mermaid
flowchart LR
    P["Prompt"] --> B["Base expert, first 80 percent of steps"]
    B --> L["Latent handover"]
    L --> R["Refiner expert, last 20 percent of steps"]
    R --> I["Final image"]
```

**Output:** `A clearly better pop-art class image, still with artifacts, GPU RAM almost at the 15GB ceiling`

### 12.12 Restart the kernel once more

```python
import IPython

IPython.Application.instance().kernel.do_shutdown(True)
```

1. The lecturer does this one from the Runtime menu instead, to show both routes.
2. Same effect: everything back down to zero, ready for the audio model.

### 12.13 Audio - SpeechT5 text to speech

```python
!pip install --upgrade datasets==3.6.0
```

```python
import torch
import soundfile as sf
from IPython.display import Audio
from datasets import load_dataset
from transformers import pipeline

synthesiser = pipeline(
    "text-to-speech",
    "microsoft/speecht5_tts",
    device="cuda",
)

embeddings_dataset = load_dataset(
    "matthijs/cmu-arctic-xvectors",
    split="validation",
    trust_remote_code=True,
)
speaker_embedding = torch.tensor(
    embeddings_dataset[7306]["xvector"]
).unsqueeze(0)

speech = synthesiser(
    "Hi to an artificial intelligence engineer, on the way to mastery!",
    forward_params={"speaker_embeddings": speaker_embedding},
)
Audio(speech["audio"], rate=speech["sampling_rate"])
```

1. Run the pip install first. The lecturer added it after recording because the cell does not work properly without it.
2. Now we are back on `transformers`, the main library, not `diffusers`, and not text generation but text to speech.
3. The model is Microsoft's SpeechT5 TTS, a free one, where the earlier text-to-speech demo used a paid service.
4. `load_dataset` pulls a dataset of speaker embeddings through the `datasets` library, taking the validation split.
5. One row is picked out and turned into a tensor to choose the voice.
6. The synthesiser speaks the line, and `Audio` renders a player at the sample rate the model returns.
7. Most of the wait is the one-time download from the hub. If the model were already in memory, you would only run the fast part.

*One-line preview: the xvector is a speaker-voice embedding, so choosing row 7306 chooses which voice speaks.*

**Output:** `An audio player: "Hi to an artificial intelligence engineer, on the way to mastery!"`

> [!note]
> That is the free-tier lab complete: three images with `diffusers` and one audio clip with `transformers`, all on a free cloud T4.

### 12.14 Switch to an A100

The notebook flags the remaining cells as A100-only. They will not work on a free T4; this part is the lecturer showing off what a small paid budget buys.

1. Runtime, Change runtime type, A100.
2. Disconnect and delete runtime, confirm, Save.
3. Reconnect. He moved so fast that Colab made him tick "I'm not a robot".
4. View resources now shows 40GB of GPU RAM, which is enormous.
5. Pricing recap from the notebook: $9.99 for 100 compute units, an A100 at 5.37 units per hour as of October 2025 for him, so roughly $0.50 an hour.

Then restart the kernel once more before the paid run, as in the previous cells.

### 12.15 Check the A100

```python
gpu_info = !nvidia-smi
gpu_info = "\n".join(gpu_info)

if gpu_info.find("failed") >= 0:
    print("Not connected to a GPU")
else:
    print(gpu_info)

if gpu_info.find("A100") >= 0:
    print("Success - Connected to an NVIDIA A100")
else:
    print("NOT CONNECTED TO AN A100")
```

1. Exactly the same GPU check as before, with the name swapped to A100.
2. It confirms you really are on the paid box before you spend money on it.

**Output:** `NVIDIA A100 ... 40GB ... Success - Connected to an NVIDIA A100`

### 12.16 Request access to the gated model

An extra manual step, credited in the notebook to Chris C. for the pointer.

1. Visit `https://huggingface.co/black-forest-labs/FLUX.1-schnell` while logged in to Hugging Face.
2. Near the top there is a section to request access to this gated model; you may only need to agree to the terms of service.
3. Once approved it changes to "You have been granted access to this model".
4. Only then will the next cell work, otherwise you get an error that you have not been granted access to the gated model.

### 12.17 Image four - FLUX.1-schnell and the cost estimate

```python
import torch
from datetime import datetime
from IPython.display import display
from diffusers import FluxPipeline

start = datetime.now()

pipe = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-schnell",
    torch_dtype=torch.bfloat16,
).to("cuda")

generator = torch.Generator(device="cuda").manual_seed(0)

prompt = (
    "A class of data scientists learning AI engineering "
    "in a vibrant high-energy pop-art style"
)

# Generate the image using the GPU
image = pipe(
    prompt,
    guidance_scale=0.0,
    num_inference_steps=4,
    max_sequence_length=256,
    generator=generator,
).images[0]
display(image)

stop = datetime.now()

# Cost estimate
seconds = (stop - start).total_seconds()
units_per_hour = 5.37
estimated_units = (5.37 / 3600) * seconds
estimated_cost = estimated_units * (9.99 / 100)
print(
    f"This took {seconds:.1f} seconds "
    f"and cost an estimated ${estimated_cost:.3f}"
)
```

1. This is Black Forest Labs' FLUX.1, the image model people love to talk about. It comes in three sizes, schnell, dev and pro, and the notebook uses schnell, the smallest and cheapest, to keep the paid time short.
2. `start` timestamps the moment before the download so the timing covers everything.
3. The pipeline loads the model straight onto the GPU, then a seeded generator makes the run repeatable.
4. The same pop-art prompt runs in only four inference steps, again through a pipeline, the easy pre-baked way to use Hugging Face code.
5. It downloads a lot of files first, then the A100 does the work, ending at 36.8GB of the 40GB available.
6. `stop` timestamps the end; the cost estimate converts elapsed seconds into compute units at 5.37 per hour, then into dollars at $9.99 per 100 units.
7. In the lecture the whole thing took roughly 240 seconds and printed about $0.04, which is strikingly similar to what the paid image API cost earlier.

**Output:** `A vibrant pop-art class of aspiring AI engineers, then: This took ~240 seconds and cost an estimated $0.04`

His verdict: this one genuinely looks like a vibrant pop-art image of a bunch of aspiring AI engineers. Free open source model, rented hardware, great result.

### 12.18 Shut the paid kernel down

> [!warning]
> Here is the catch: you pay for all the time the kernel is active, not just while it is calculating. That $0.04 image keeps costing money while the A100 sits idle.

1. Runtime, Disconnect and delete runtime when you are finished.
2. Or open Manage sessions to see every session you have running.
3. Terminate the ones you are done with. Always shut down a paid kernel.

### 12.19 Results at a glance

| Run | Model | Hardware | Steps | GPU RAM observed | Outcome |
| --- | --- | --- | --- | --- | --- |
| Image 1 | SDXL Turbo | free T4 | 4 | about 8.5GB | Colourful, poppy, rough around the edges |
| Image 2 | SDXL base | free T4 | 30 | 12.7GB | Bigger, busier, not significantly better; some artifacts |
| Image 3 | SDXL base + refiner | free T4 | 40, split 80/20 | almost the full 15GB | Definitely a step better, still artifacts; only just fitted |
| Audio | Microsoft SpeechT5 TTS | free T4 | n/a | n/a | Spoken greeting, played inline |
| Image 4 | FLUX.1-schnell | paid A100 | 4 | 36.8GB of 40GB | Best image by far; about 240s and about $0.04 |

## 13. Failure cases, gotchas and experiments

| Symptom or risk | What is actually happening | What to do |
| --- | --- | --- |
| Things suddenly stop working, no GPU found | Google bumped you off the free box, sometimes silently onto a CPU-only runtime | Check View resources or re-run the GPU check; disconnect and delete, reconnect a T4, run from the top |
| Out of memory on the GPU | Too much loaded at once; the base plus refiner pair only just fits a T4 | Restart the session between models and watch the GPU meter |
| Error that you have not been granted access to the gated model | FLUX.1-schnell is gated | Request access on the model page, agree the terms, wait for "You have been granted access to this model" |
| Login problems, or trouble in later weeks | Token created without Write, or pasted with stray spaces | Recreate with Write, not fine-grained; paste exactly; keep the notebook access switch on |
| Secret not found | Wrong name, or notebook access off | Name it exactly `HF_TOKEN` and enable access |
| Import errors or a breaking change | Fresh box, plus the Hugging Face change the notebook mentions | Run both pip installs, `transformers==4.56.2 diffusers==0.32.2` and `datasets==3.6.0`, and ignore dependency errors |
| Text-to-speech cell misbehaves | The datasets upgrade was added after the video | Run that pip install first |
| Cannot edit or run the shared notebook | You are on the read-only course copy | File, Save a copy in Drive |
| All your files vanished | Colab wipes the box every time you leave | Re-run from the top; keep real work in Drive or the repo |
| A surprise bill | The paid kernel bills while idle | Disconnect and delete runtime, and terminate sessions in Manage sessions |
| Feels sluggish, not like local coding | Cloud latency, plus big downloads on a cache-free box | Normal; use the stop button to interrupt a cell |
| Corporate network complains about a Gradio share link | `share=True` uses HTTP tunnelling | Deploy as a Hugging Face Space with `gradio deploy` instead |

Things the lecturer suggests trying:

- Run every T4 cell yourself. It is free, so there is no reason not to.
- Change the prompts. He explicitly says you may prompt it better and get something crazier or more fun than his pop-art class.
- Optionally splash out the tiny amount for the A100 and do the FLUX run too, then shut it down.
- If you get stuck on a defect, put it in a Colab and share it with the lecturer, so you are both on identical hardware and software.
- Practise the hub filters: a task, a parameter ceiling like under 12 billion, sorted by most likes or most downloads.
- Deploy one of your Gradio apps as a Space with `gradio deploy`.

## 14. Key takeaways

- Hugging Face is two things: the hub (models, datasets, Spaces) and the open source libraries. The `huggingface_hub` library is the bridge between them.
- The hub has grown enormously: roughly 800,000 to over 2.1 million models, and 200,000 to about 500,000 datasets in a year.
- Spaces are the robust way to host Gradio, Streamlit or Docker apps, and can be embedded in your own site.
- Ollama is pre-baked software you cannot open; Hugging Face libraries are Python you can step through, modify and fine-tune.
- Colab is a browser notebook executing on a Google box, with a free 15GB Tesla T4 and paid options like a 40GB A100 at roughly $0.50 an hour.
- GPUs are parallel matrix-math machines, which is why gaming hardware ended up running AI; GPU memory is the real constraint.
- Restart session clears the kernel and memory but keeps packages; disconnect and delete wipes everything, including your files.
- Colab secrets replace `.env`, are tied to your Google account, and follow you to every notebook. Use a Write token named `HF_TOKEN`.
- You generated images with a diffusion model and audio with a transformer, all on free hardware, and the paid A100 run cost about the same as a paid image API call.
- Idle paid kernels still cost money. Shut them down.

## 15. What comes next

Tomorrow is the two different flavours of Hugging Face API: the easy pre-baked pipelines versus the harder, hands-on way. The lecturer will dig into pipelines properly and use them for a batch of AI tasks, including generating text, images and audio. Later in the week Google Drive gets mounted into Colab too.

## 16. Glossary

| Term | Meaning in this day |
| --- | --- |
| Hugging Face platform / the hub | The website: repos of models, datasets and hosted Spaces, like GitHub for data science |
| Model repo | A downloadable open source model, named `provider/model-name` |
| Dataset | A shared collection of data on the hub, described by a dataset card |
| Space | A hosted, running app on Hugging Face; Gradio, Streamlit or any Docker container |
| `gradio deploy` | Command that pushes a Gradio app up to become a Space |
| Gradio `share=True` | Quick public link via HTTP tunnelling; janky and disliked by corporate networks |
| Kaggle | The older home of datasets, still big, but gen AI work converges on Hugging Face |
| `huggingface_hub` | Library that connects your code to the hub: login, downloads |
| `datasets` | Library that represents datasets as objects and manipulates vast data efficiently |
| `transformers` | The core library for getting, running and training models |
| `diffusers` | The library used in the lab for image generation |
| `peft` | Parameter Efficient Fine Tuning, so you need not tweak every weight |
| LoRA | The efficient fine-tuning technique PEFT uses |
| `trl` | Transformer Reinforcement Learning library |
| `accelerate` | Library for distributing models across multiple GPUs |
| PyTorch / TensorFlow / Jax | Deep neural network frameworks; PyTorch is the most popular and the course default |
| Ollama | Pre-baked local application that runs packaged models and exposes an OpenAI-compatible endpoint |
| GGUF | The packaged single-file model format Ollama loads |
| Weights | The model's numbers, downloaded from the hub |
| Colab | Google's browser notebook that runs on a cloud machine |
| Runtime | The cloud instance you connect to, including its Python kernel |
| Kernel | The Python process behind the notebook; restarting it clears memory |
| Restart session | Clears kernel and memory, keeps installed packages and disk |
| Disconnect and delete runtime | Wipes the whole box; pip installs and files must be redone |
| View resources | Colab panel showing system RAM, GPU RAM and disk |
| Secrets / `userdata` | Colab's account-level replacement for a `.env` file, read in code with `userdata.get` |
| `HF_TOKEN` | The secret name holding your Hugging Face access token |
| Write token | Token type needed for downloads from any allowed repo and for pushing models later |
| Gated model | A model needing an access request or terms agreement before download |
| T4 | The free Tesla T4 GPU runtime with 15GB of GPU RAM |
| A100 | The paid NVIDIA runtime with 40GB of GPU RAM |
| Compute units | Colab's paid currency: $9.99 per 100 units, A100 at 5.37 units per hour |
| GPU RAM | The graphics card's own memory, which must fit the model, and more for training |
| Unified memory | Apple Silicon's shared CPU and GPU memory |
| `nvidia-smi` | Shell command that reports the attached GPU |
| `cuda` | The device the notebook moves models to so they run on the GPU |
| Pipeline | The easy, pre-baked way to load a model and run a task in a few lines |
| Diffusion model | Image generator trained to reverse noise: start from fuzz plus a prompt and iterate to a picture |
| Inference steps | How many noise-to-picture steps a generation run takes |
| Base and refiner | Two experts splitting the steps 80/20, the refiner polishing the last fifth |
| Latent output | The base model's intermediate representation, handed to the refiner instead of a finished image |
| SDXL Turbo | Stability's very small, fast image model used for the first picture |
| SDXL base / refiner | Stability's larger image model and its polishing partner |
| FLUX.1-schnell | Black Forest Labs' smallest image model, gated, run on the A100 |
| SpeechT5 TTS | Microsoft's free text-to-speech model |
| xvector / speaker embedding | The voice vector that decides which voice speaks |
| Outsmart | The lecturer's game, deployed as a Space and embedded in his website |