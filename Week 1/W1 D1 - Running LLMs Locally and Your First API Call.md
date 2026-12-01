---
title: "Day 1 - Run a Local LLM and Build Your First Frontier LLM Project"
aliases:
  - "Day 1 Explained"
  - "First Frontier LLM Project"
  - "Week 1 Day 1"
tags:
  - llm-engineering
  - week-1
  - day-1
  - ollama
  - openai
  - environment-setup
  - summarization
---

> [!summary]
> Day 1 is two things back to back: first you run an open-source LLM on your own laptop with Ollama, then you build the course environment (Cursor + uv + an OpenAI key in `.env`) and ship a tiny product that fetches a web page and returns a summary written by a frontier model.

## Map of this note

- [[#1. What today is]]
- [[#2. Instant gratification with Ollama]]
- [[#3. The lecturer and where to get help]]
- [[#4. The five setup steps]]
- [[#5. Step 1 on Windows]]
- [[#6. Step 1 on Mac]]
- [[#7. Step 2 with uv]]
- [[#8. Steps 3 and 4 with OpenAI and the .env file]]
- [[#9. Step 5 extensions, kernel and notebooks]]
- [[#10. The lab, cell by cell]]
- [[#11. Limits of the scraper and the scraping exercise]]
- [[#12. Business value and your own exercise]]
- [[#13. Sharing your code]]
- [[#14. Failure cases and fixes]]
- [[#15. Key takeaways]]
- [[#16. What comes next]]
- [[#17. Glossary]]

---

## 1. What today is

The lecturer opens by saying this is the start of an eight-week adventure, whether you are brand new to programming, an experienced engineer, or a returning student here for the refreshed material.

Then he refuses to do the usual objectives-and-structure walkthrough: "Except we won't. I'm lying. That's not my jam." His courses start with action, so within the first minutes you are talking to an LLM.

Goals for the day:

- Run an open-source model locally on your own machine and feel the difference from cloud chat apps.
- Get a working development environment that will carry you through the whole course.
- Make your first API call to a frontier model from code.
- Understand the system prompt versus the user prompt.
- Build the day's project: a new kind of web browser. You give it a URL, it gives you back a summary. The Reader's Digest of the internet.
- Adapt that summarization idea to a small commercial problem of your own.

> [!note]
> Most people have used ChatGPT, Claude or Gemini in a browser. Today you also run a model that someone else built, installed on your own computer, which the lecturer argues is a much more exciting proposition than renting one in the cloud.

---

## 2. Instant gratification with Ollama

### 2.1 Start with the repo and the README

Open a fresh browser window and go to `github.com/ed-donner/llm_engineering`, the course repo, also linked in the course resources.

Scroll down and you see the README. It holds everything: links, setup instructions, and the "Instant gratification" section you are about to follow.

> [!important]
> The README is constantly updated, so it may look different from the video. Documentation first, always: it is the most current source of truth.

### 2.2 Install and launch Ollama

Go to `ollama.com`. The name is an homage to Llama, one of the first open source models, from Meta. Ollama runs a model on your computer in a fast, packaged, efficient way, and it works the same on PC, Mac and Linux.

1. Press Download and choose your system.
2. Open the download. On a Mac, drag it into Applications. On a PC, install it the usual way.
3. Launch it from Applications, its icon, or the Start menu.
4. Ollama's own little chat UI pops up. Close it with the X button, because you are going to talk to Ollama from a command prompt instead.

Open a command line:

| System | How to open it |
| --- | --- |
| Mac | Finder, Applications, Utilities, double-click Terminal |
| PC | Start menu, type PowerShell |
| Linux | "You know exactly what to do" |

Sanity checks in that terminal:

- Type `ollama` and you should get a help screen of things you can do. If not, check the README.
- Type `ollama serve` and it should complain `address already in use`. That is good news: it means Ollama is already running because you launched the app. If it tells you it started instead, that is fine too.

```mermaid
flowchart LR
    A["ollama.com"] --> B["Download for your OS"]
    B --> C["Install and launch"]
    C --> D["Close the Ollama chat UI"]
    D --> E["Open Terminal or PowerShell"]
    E --> F["ollama run model"]
    F --> G["Chat with a local LLM"]
```

### 2.3 First model: Gemma 3 at 270M

```bash
ollama run gemma3:270m
```

Gemma is Google's freely available small cousin of Gemini, its flagship model. `gemma3` is the version; after the colon you pick the size. `270m` means 270 million parameters, which sounds huge but is tiny, since models are usually measured in billions.

*Preview (one line, beyond today): parameters are the learned numbers inside a model, and more of them generally means more capability and more memory needed.*

The download takes seconds if cached, a couple of minutes on a slower connection. When a prompt cursor appears, the model is running on your machine. Keep expectations low: it is a very small model.

> **You:** Hi there, my first message to an AI on my computer.
> **Assistant:** Hi there. How can I help you today?
> **You:** My name is Ed.
> **Assistant:** That's great, I'm Ed.

The lecturer's reaction: "No, that's my name." A tiny model, a tiny mistake, and a good reason to try something bigger.

Press Control+D to exit the conversation. On a Mac that is Control, not Command.

### 2.4 Browsing models, then Phi-3

On `ollama.com`, the Models navigation lists the open source models you can run. Gemma 3 comes in a whole slew of sizes: plain `gemma3` (latest) is a 3.3 GB download, while `gemma3:270m` is far smaller. Try larger ones if your drive can hold them and see how the conversation gets more robust.

The lecturer picks Phi-3 from Microsoft:

```bash
ollama run phi3
```

You need about 2.2 GB free on your drive and a fast enough machine. First run downloads for a few minutes.

> **You:** Hi there.
> **Assistant:** Hello, how can I assist you today?
> **You:** Tell me a fun fact.
> **Assistant:** Did you know the Eiffel Tower in Paris is not as steady on its legs as people think? Parts of it can sway up to six feet.
> **You:** Tell me another.
> **Assistant:** The world record for eating the most hot dogs in an hour is held by Joey Chestnut.

As a New Yorker, the lecturer notes that hot dog record happens every year. Different models and different runs will give you different fun facts. Control+D again to stop.

### 2.5 The big one: GPT-OSS, and a Spanish tutor

This step is optional. You need at least 16 GB of RAM and roughly 20 GB of free drive space, and it will really hammer your computer.

```bash
ollama run gpt-oss:20b
```

GPT-OSS is OpenAI's open source model. This is the 20 billion parameter version, many times bigger than Phi-3, which the lecturer describes as itself about 16 times bigger than Gemma 3 at 270M.

Notice that it prints its thought process first, in a different grey colour, and only then gives the final answer. Those thinking-type models get discussed properly later.

> **You:** Hi, I'm trying to learn Spanish. I'm a total beginner. Please have a conversation with me as my Spanish tutor.
> **Assistant:** Hola, soy tu tutor de español. (It greets you and invites you to reply.)
> **You:** Hola, me llamo Ed.
> **Assistant:** ¿De dónde eres?

It walks you through a beginner conversation, gradually. The lecturer's point: this is the kind of functionality you would find in a commercial app like Duolingo, and you are getting real value from an open source model running locally, right off the bat, even with his terrible Spanish accent.

| Model | Maker | Rough size | Notes from the session |
| --- | --- | --- | --- |
| `gemma3:270m` | Google | 270M parameters | Tiny, fast, got confused about whose name was whose |
| `gemma3` (latest) | Google | 3.3 GB download | Same family, much bigger, more robust conversation |
| `phi3` | Microsoft | 2.2 GB download | Coherent chat, fun facts on demand |
| `gpt-oss:20b` | OpenAI | 20B parameters, ~20 GB disk, 16 GB RAM | Shows thinking text, then answers; usable as a Spanish tutor |

> [!tip]
> Go down the rabbit hole. Try several models and sizes, compare how much more intelligently the larger ones interact with you, and enjoy harnessing an LLM locally.

---

## 3. The lecturer and where to get help

The lecturer is Ed Donner, co-founder and CTO of the AI startup Nebula (`nebula.io`). He spent most of his career at J.P. Morgan, starting in London, then Tokyo, then New York, most recently as a managing director running a technology team of about 300 software engineers and scientists. Before Nebula he founded and sold an AI startup; he shows the Times Square billboard from acquisition day, with a tiny photo of himself in the corner as proof.

He lives about a block from Times Square, behind the Hard Rock Cafe guitar. He also shows a photo of himself in front of a plane he flew, with a warning: his talent for LLMs is only surpassed by his lack of hand-eye coordination, so if you see him in the cockpit, look for a parachute. Online courses about LLMs are his sweet spot.

Since 2024 he has made Udemy courses, now taken by more than a quarter of a million people.

Getting help, in his recommended order:

1. The documentation. About 60% of the questions he receives are answered directly in the docs, so it is the fastest route.
2. The troubleshooting notebook in the `setup` folder, which ends with a diagnostics script that prints useful debug info.
3. An LLM such as ChatGPT or Claude, which are genuinely good at diagnosing problems.
4. The lecturer himself: through the platform, `ed@edwarddonner.com`, or LinkedIn.

> [!warning]
> Always verify what an LLM tells you to do. It is good at finding problems, but do not just fall naturally into doing whatever it says.

> [!tip]
> He loves LinkedIn connections: send an invite and he will accept, no "tell me where we met" gatekeeping. Tag him in posts about your progress or projects and he will weigh in and amplify them to the wider community, sometimes a few days later. It is really him, though he occasionally copy-pastes answers.

| Resource | Link |
| --- | --- |
| Course repo | `github.com/ed-donner/llm_engineering` |
| Course resources page | https://edwarddonner.com/2024-11-13/llm-engineering-resources/ |
| Cursor looks different, new splash screen | https://edwarddonner.com/avatar?q=54 |
| Can I use Gemini or free models instead of OpenAI | https://edwarddonner.com/avatar?q=8 |
| Can I take this course with no programming background | https://edwarddonner.com/avatar?q=2 |
| What job can I get after this course | https://edwarddonner.com/avatar?q=3 |
| How the courses fit together | https://edwarddonner.com/curriculum |
| LinkedIn | https://www.linkedin.com/in/eddonner/ |
| YouTube | https://youtube.com/@edward.donner |
| X | https://x.com/edwarddonner |

---

## 4. The five setup steps

Now the drama. Setting up an environment for groundbreaking data science work is not easy, and the lecturer estimates about 80% of all the questions he gets relate to this part of Day 1. Patience required, and it will be fine.

| Step | What it is | Notes |
| --- | --- | --- |
| 1 | Clone the repo, install Cursor, open the project | The only OS-dependent step |
| 2 | Install uv and build the Python environment | Fast, bulletproof, easy |
| 3 | Create an OpenAI API key | Optional, needs $5 up front |
| 4 | Put the key in a `.env` file | Optional, and full of traps |
| 5 | "There is no step five" | You just get started |

```mermaid
flowchart TD
    A["1. Clone repo and open in Cursor"] --> B["2. uv sync builds .venv"]
    B --> C["3. OpenAI API key"]
    C --> D["4. .env in the project root"]
    D --> E["5. Open week1/day1.ipynb and run it"]
```

uv is the alternative to Anaconda: it manages your Python version and every dependency, and it has taken the community by storm because it is bulletproof, easy and fast. Normally you pick two of those three; here you get all three.

> [!note]
> Steps 3 and 4 are optional. You can use free models throughout the course, such as Gemini or Llama, and there are detailed instructions plus a worked example lab. The lecturer still strongly recommends an OpenAI account so you can use the most powerful models.

The video order is: PC setup, then Mac setup (Linux users follow the Mac instructions), then everyone reconvenes to build the first project.

---

## 5. Step 1 on Windows

The lecturer's first job out of college was at IBM, "the PC company", so PC people are his people.

Start with the PC setup instructions linked from the README. At the very top are the gotchas, with ways to test whether you have the problem and exactly how to fix it:

- VPNs running.
- The Windows 260-character path limit, which he calls really nasty.

Open PowerShell from the Start menu.

> [!tip]
> You can right-click PowerShell and choose "Run as administrator" for extra powers. If you ever hit a permissions problem, that is the first thing to try.

Check git:

```bash
git
```

If you get a usage/help report, git is installed. If not, follow the README to the git-for-Windows site, download, install, then restart your computer or at least open a new PowerShell.

> [!note]
> git and GitHub are not the same thing. The `guides` folder in the repo has a guide explaining what each one is and how they differ, plus a guide on using the command line if files, folders and directories are new to you.

Create a home for your projects and clone:

```bash
mkdir projects
cd projects
ls
git clone <the HTTPS URL you copied from GitHub>
ls
cd llm_engineering
ls
```

To get that URL: on the repo page press the green Code button, make sure HTTPS is selected, and press the copy-to-clipboard icon. Cloning takes a few seconds and pulls the entire repository onto your machine.

Now install Cursor from `cursor.com`, "the best way to code with AI" as it claims. Download for Windows, run the installer, accept the prompts, create an account, then launch it from the Start menu or desktop icon.

> [!note]
> Cursor has a free two-week trial and then a paid plan, at least as of recording. You do not have to pay: without a plan you simply lose the AI autocomplete, and it still works as an IDE. Cursor is a fork of VS Code, so VS Code looks basically identical, and Windsurf or PyCharm are fine too.

If Cursor does not show the start screen, use File, then New Window. Press Open Project and navigate to `C:\Users\<you>\projects`, double-click `llm_engineering` so you are looking at its contents, then press Select Folder.

> [!warning]
> A "project" in Cursor is the top-level folder, the project root. Open the wrong folder and everything is confusing. Confirm you are right by seeing the week folders on the left and `LLM_ENGINEERING` in block capitals at the top left.

---

## 6. Step 1 on Mac

The lecturer is a Mac person through and through, has owned Macs since he was a teenager, and retracts everything nice he just said about PCs.

Follow the Mac setup instructions in the repo. The gotchas at the top include making sure you have the latest Mac tools installed, and there are troubleshooting tips throughout.

Open Terminal from Finder, Applications, Utilities, then:

```bash
git --version
cd
pwd
mkdir projects
cd projects
pwd
git clone <the HTTPS URL you copied from GitHub>
ls
cd llm_engineering
ls
```

`git --version` shows your version, or prompts you to install git if it is missing. `pwd` prints where you are, normally `/Users/<your name>`.

> [!warning]
> Do not put the project in an iCloud-synced folder such as Documents or Desktop. Those folders replicate to iCloud, which causes problems with repos and slows things down, and it is unnecessary because the repo is already replicated to GitHub. Keep it in your home directory.

Install Cursor with Download for Mac OS, answer the setup questions, pick the defaults, create an account and use the free trial. Launch from Applications, the desktop icon or the tray; File, then New Window if the start screen is not showing.

Open Project, go to `projects`, double-click `llm_engineering`, then press Open. Check for the week1 to week8 folders and `LLM_ENGINEERING` in block capitals. If the AI chat pane is showing, drag it away to the right.

Step 1 is now complete on both platforms, and the remaining steps are identical for everyone.

---

## 7. Step 2 with uv

Two Cursor housekeeping items first:

- If the file list is missing, View, then Explorer.
- `README.md` opens as raw markdown. Right-click it and choose Open Preview to see it formatted. Everything that was on GitHub, including all the guides, is now local.

uv has become the standard for this kind of work; it is used for MCP and by CrewAI, and it guarantees everyone is on the same Python version with the same dependencies.

*Preview (one line, beyond today): MCP is a standard way of connecting models to external tools, and CrewAI is a framework for multiple agents working together.*

### 7.1 Terminals inside Cursor

| Action | How |
| --- | --- |
| Open a terminal | View, then Terminal, or Control + backtick |
| Open another terminal | The plus button, or Shift + Control + backtick |
| Close a terminal | Type `exit`, or press its X |

The backtick sits next to the number 1 key, and it is Control, not Command, on a Mac. You can have several terminals running at once.

### 7.2 Install, update, sync

```bash
uv --version
uv self update
uv sync
```

If `uv --version` errors, install it from `docs.astral.sh/uv/getting-started/installation` (Astral is the company behind uv, and its documentation is first class). Copy the install command for your OS and paste it into the Cursor terminal. On Windows, if the first command does not work, winget is the recommended second approach.

*Preview (one line, beyond today): winget is the package manager built into Windows.*

> [!warning]
> After installing uv, open a new terminal so it picks up the environment variable change. If it still is not detected, restart your machine; if it still fails after that, try one of the other installation methods.

> [!warning]
> On a Mac, permission errors or complaints about your bash profile usually mean you previously installed things with `sudo`, leaving profile files with permissions that are too high. It is a standard, very fixable Mac issue with instructions in the docs.

`uv self update` puts you on the latest release; in the lecture he moves from 0.8.15 to 0.8.22.

`uv sync` is the two-word command that builds everything. It creates the `.venv` folder, a virtual environment containing every package the course depends on.

*Preview (one line, beyond today): a virtual environment is a self-contained folder holding its own Python interpreter and packages, isolated from the rest of your machine.*

| | Anaconda (previous course version) | uv |
| --- | --- | --- |
| Reputation | Bulletproof, powerful | Bulletproof, easy, fast |
| Time to build the full environment | Up to an hour, sometimes more | Minutes, under 10 even on a first download |
| Why | | Written in Rust |

*Preview (one line, beyond today): Rust is a systems programming language prized for speed, which is where uv's performance comes from.*

Step 2 complete: you have a full-spec environment.

---

## 8. Steps 3 and 4 with OpenAI and the .env file

### 8.1 The API is not ChatGPT

| | ChatGPT | The OpenAI API |
| --- | --- | --- |
| What it is | The chat product you use in a browser | Direct programmatic access to the models |
| Payment | Subscription, around $20 a month and a higher tier | Pay as you go, from a credit balance |
| Where | chatgpt.com | platform.openai.com |

> [!note]
> Paying for one does not give you the other. The Technical Foundations guide in the `guides` folder explains this distinction, along with endpoints, APIs and environment variables, from an AI engineer's point of view.

### 8.2 Account and billing

Sign up at `platform.openai.com` with Google, Microsoft, Apple or email. Some international users may need to press something like "create organization" first. Signing up is free.

Then Settings, then Billing:

- OpenAI is pay as you go: you put money down and draw it down. You will typically spend fractions of a cent per project in this course.
- Start at zero credit balance, press Add to credit balance, enter an amount, choose a payment method. $5 is the minimum; you do not need $10. The credit lasts a year.
- Keep auto-recharge off. Do not press Enable auto recharge unless you are in production and know exactly what you are doing.
- Come back and check your spend regularly.

> [!tip]
> Pay-as-you-go means you pay up front, so surprises are unlikely as long as you only top up small amounts. The lecturer prefers this to services like AWS that bill you afterwards.

> [!warning]
> You need a valid payment method or OpenAI throws errors. When students' payments are declined, it is almost always the card issuer refusing an international charge, not OpenAI refusing the money. Check your bank settings; if you are still stuck, OpenAI support is responsive.

### 8.3 Create the key

Still in Settings, under the Organization heading, go to API keys, then Create new secret key:

| Field | Choose |
| --- | --- |
| Owned by | You, not a service account |
| Name | Something memorable, like `llm-engineering-key` |
| Project | Default project |
| Permissions | All |

> [!warning]
> Do not get clever with the project or permissions. Extra constraints cause errors later.

Press Create secret key and the key appears. It is like a password: change one character and it will not work. Press Copy, and paste it straight into Cursor. Do not paste it somewhere else first and re-copy it, which risks mangling it. You do not even need to press Done yet. The lecturer deletes his demo key immediately afterwards.

### 8.4 The .env file

In Cursor, right-click the blank space below the file list and choose New File.

```text
OPENAI_API_KEY=sk-proj-...your key...
```

| Rule | Why it matters |
| --- | --- |
| The file is named exactly `.env` | Not `.env.txt`, not `env`, not `.env` plus your name |
| It sits in the project root | Top level, alongside the other top-level files, inside no folder |
| The variable is `OPENAI_API_KEY` | Block capitals, exact spelling; not `OPEN_API_KEY` |
| No stray spaces or blank characters around the key | Paste it pristine |
| Save the file | Command+S on Mac, Control+S on PC, or File then Save |

> [!warning]
> The lecturer gets over a thousand emails every few weeks from people who mistyped these names, and hundreds from people who never saved the file. A white blob next to the filename means unsaved, which means the file is effectively empty as far as your computer is concerned.

> [!note]
> After saving, a small stop sign appears next to `.env`. That is good news: Cursor is disabling AI features for that file so your secret is never sent off to an AI service. Look for that stop sign on anything containing secrets.

That is the hardest part of the whole course done.

---

## 9. Step 5 extensions, kernel and notebooks

Cursor may offer to install the recommended extensions; say yes. Otherwise, View, then Extensions:

| Extension | Publisher | Notes |
| --- | --- | --- |
| Python | ms-python (Microsoft) or Anysphere | Anysphere makes Cursor; either one works. Handles syntax colouring and checking |
| Jupyter | ms-toolsai (Microsoft) | Around 4 million downloads; enables the notebook work |

Then View, then Explorer, open `week1`, and click `day1.ipynb`, which stands for IPython Notebook.

Finally, press Select Kernel at the top right, choose Python Environments (rather than Existing Jupyter Server), and pick the entry that looks like `.venv (Python 3.12.x) .venv/bin/python`, marked Recommended with a star. It points at the `.venv` folder uv just built.

> [!important]
> The kernel is the Python process running behind the notebook. You must set it for every notebook. If `.venv` is not offered, go to `setup/troubleshooting.ipynb`.

Notebooks, also called labs, mix formatted text and code. Each piece is a cell: click into it and press Shift+Return to run it. Run every cell, from the top, in order.

| Guide or folder | What it covers |
| --- | --- |
| `guides` | Command line, git and GitHub, technical foundations, notebooks, Python foundations, alternative models |
| `setup/troubleshooting.ipynb` | Step-by-step diagnosis, ending in a diagnostics script |
| `solutions/day1_with_ollama.ipynb` | The full Day 1 project using free local models |
| `community-contributions` | Student variations, including Selenium and Playwright versions |
| `scraper.py` | The website fetching utility used today |

> [!important] How the lecturer teaches
> He does not type code while you watch. He runs the labs and gives you intuition, and asks you to execute them yourself after watching the lecture, add print statements to see what is happening, then invent your own variations and showcase them on GitHub. If you prefer typing along, delete a cell and retype it, or start an empty notebook.

> [!note] The labs are a living resource
> He pushes updates regularly, sometimes several times a week, so the code is not identical to the videos. Nothing is removed, only better explanations and extra models added, such as DeepSeek. Treat it as an interactive book, and watch the Announcements section of Udemy or turn on email notifications.

> [!tip]
> If this is old hat, put the video on 2x and rattle through the early labs. It gets much deeper as the weeks progress.

---

## 10. The lab, cell by cell

*Outputs below are abbreviated, and the exact wording will vary every time you run a cell.*

The project: give the code a URL, it scrapes the page, asks a frontier model for a summary, and displays it nicely.

```mermaid
flowchart LR
    A["URL"] --> B["fetch_website_contents"]
    B --> C["system prompt + user prompt"]
    C --> D["openai.chat.completions.create"]
    D --> E["response.choices[0].message.content"]
    E --> F["display Markdown"]
```

### 10.1 Imports

```python
import os

from dotenv import load_dotenv
from IPython.display import Markdown, display
from openai import OpenAI

from scraper import fetch_website_contents
```

Step by step:

1. `os` reads environment variables.
2. `load_dotenv` reads your `.env` file into the process.
3. `Markdown` and `display` render formatted output inside the notebook.
4. `OpenAI` is the client object for the API.
5. `fetch_website_contents` is the lecturer's own utility from `scraper.py`.

No output is expected, just a tick showing the cell ran. If it hangs or errors, your kernel is not set correctly: the top right should show Python 3.12.x pointing at your local `.venv`. Any other import problem goes to the troubleshooting notebook.

### 10.2 Load the key and check it

```python
load_dotenv(override=True)
api_key = os.getenv('OPENAI_API_KEY')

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
elif api_key.strip() != api_key:
    print(
        "An API key was found, but it looks like it might have space or tab "
        "characters at the start or end - please remove them - see "
        "troubleshooting notebook"
    )
else:
    print("API key found and looks good so far!")
```

**Output:** `API key found and looks good so far!`

Step by step:

1. `load_dotenv(override=True)` loads `.env`, overriding anything already set.
2. `os.getenv` pulls out the key.
3. Three checks follow: is it there, does it start correctly, does it have stray whitespace.
4. If any check fails, the printed message tells you which problem you have.

> [!warning]
> A `NameError` here almost always means you have not run every cell from the top down. The Python Foundations guide has a bulletproof way to find and fix all NameErrors; after that, use the troubleshooting notebook.

> [!note]
> Costs should be minimal and you control them at every point. Ollama is the free alternative, covered on Day 2, with a complete solution in `solutions/day1_with_ollama.ipynb` and a README section called "Free Alternative to Paid APIs".

> [!warning] Models get retired
> The notebook warns that AI companies retire older models every few months, so the models in the lab may be newer than the ones in the video and your results will look different. If a model ever stops working, pick a similar model from that company's latest line-up.

### 10.3 The messages list

```python
message = "Hello, GPT! This is my first ever message to you! Hi!"
messages = [{"role": "user", "content": message}]
messages
```

**Output:** `[{'role': 'user', 'content': 'Hello, GPT! This is my first ever message to you! Hi!'}]`

Step by step:

1. `message` is just a string.
2. The API does not take a bare string. It takes a Python list containing dictionaries.
3. Each dictionary has two keys: `role` and `content`.
4. Here there is one dictionary, with role `user` and the message as content. Why "user" becomes clear shortly.

### 10.4 First call to a frontier model

```python
openai = OpenAI()
response = openai.chat.completions.create(
    model="gpt-6-luna",
    reasoning_effort="none",
    messages=messages
)
response.choices[0].message.content
```

**Output:** `'Hi there! Nice to meet you, and welcome. Thanks for saying hi. I can help with questions, explanations, writing, brainstorming, planning, learning and coding. What would you like to do today? ...'`

Step by step:

1. `OpenAI()` creates the client instance, using the key from your environment.
2. `openai.chat.completions.create(...)` is the Chat Completions API. The lecturer's promise: it looks like nonsense now and you will eventually dream it.
3. You pass the model name and the messages list.
4. The reply comes back in a structure; the text you want is at `response.choices[0].message.content`.
5. This call goes out to the cloud, which is why it takes a moment.

A very verbose answer to a very short greeting, and your first LLM call from code.

### 10.5 Fetch a website

```python
ed = fetch_website_contents("https://edwarddonner.com")
print(ed)
```

**Output:** `... (a long dump of the text content of the page) ...`

Step by step:

1. The function lives in `scraper.py` and uses BeautifulSoup.
2. It performs a server-side scrape: it fetches the page, it does not render it in a browser.
3. It returns the page's text, which lands in the variable `ed`.
4. Nothing here involves AI yet. This is plain web fetching.

*Preview (one line, beyond today): BeautifulSoup is a Python library for pulling text and structure out of HTML.*

This is not a web scraping course, so the lecturer does not walk through the implementation, but you are welcome to read and reuse it.

### 10.6 System prompt and user prompt

Models expect instructions in a particular shape:

| | System prompt | User prompt |
| --- | --- | --- |
| Job | Sets the task, the tone, the context, the output format | The actual message to reply to |
| Who writes it | You, the engineer | The end user, or you on their behalf |
| Analogy from the lecture | Setting the scene and framing the situation | The conversation starter |

*Preview (one line, beyond today): RAG is a technique for supplying retrieved information to a model, often through the prompt, covered later in the course.*

```python
system_prompt = """
You are a snarky assistant that analyzes the contents of a website,
and provides a short, snarky, humorous summary, ignoring text that might be navigation related.
Respond in markdown. Do not wrap the markdown in a code block - respond just with the markdown.
"""
```

Step by step:

1. It assigns a persona: snarky.
2. It assigns the task: analyse the site and give a short humorous summary.
3. It tells the model what to ignore: navigation text.
4. It fixes the output format: markdown.
5. The final sentence, "do not wrap the markdown in a code block", is a small trick that stops the model adding extra wrapping around the answer. Not critical, but the results look better.

The notebook suggests experimenting with the last sentence, for example changing it to "Respond in markdown in Spanish."

```python
user_prompt_prefix = """
Here are the contents of a website.
Provide a short summary of this website.
If it includes news or announcements, then summarize these too.
"""
```

Step by step:

1. It tells the model what it is about to receive.
2. It states the request.
3. It adds a conditional instruction about news and announcements.
4. It is a prefix: the scraped website text gets appended after it. The lecturer suggests adding an extra blank line so the site content sits clearly underneath.

### 10.7 The message structure, and a 2 + 2 demo

The API expects a list of dictionaries, and many other providers share this structure:

```text
[
    {"role": "system", "content": "system message goes here"},
    {"role": "user", "content": "user message goes here"}
]
```

```python
messages = [
    {"role": "system", "content": "You are a helpful assistant"},
    {"role": "user", "content": "What is 2 + 2?"}
]
response = openai.chat.completions.create(
    model="gpt-6-luna",
    reasoning_effort="none",
    messages=messages
)
response.choices[0].message.content
```

**Output:** `'2 + 2 equals 4.'`

Step by step:

1. Two dictionaries this time: system first, user second.
2. The system message sets a bland, helpful persona.
3. The user message asks the trivial question.
4. Same call, same extraction of the content.

Now change only the system message and run it again:

```python
messages = [
    {"role": "system", "content": "You are a snarky assistant"},
    {"role": "user", "content": "What is 2 + 2?"}
]
```

**Output:** `'Oh, finally a math question. Two plus two equals four. Groundbreaking.'`

Same question, same answer, completely different character. That is the whole lesson.

> [!tip] Suggested experiment
> Rewrite that system prompt several times: an assistant that talks like a cowboy, like a pirate, in pig Latin, or in another language. Watch how the tone, character and mission change while the user prompt stays identical.

### 10.8 Building messages with a function

```python
def messages_for(website):
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt_prefix + website}
    ]


messages_for(ed)
```

**Output:** `[{'role': 'system', 'content': '\nYou are a snarky assistant ...'}, {'role': 'user', 'content': '\nHere are the contents of a website. ... (full page text) ...'}]`

Step by step:

1. The function takes the scraped website text.
2. It returns the same list-of-dictionaries shape you have been typing by hand.
3. The system dictionary uses the `system_prompt` defined earlier.
4. The user dictionary concatenates the prefix with the website contents.
5. Calling it with `ed` shows the full payload, including the whole page.

### 10.9 summarize

```python
def summarize(url):
    website = fetch_website_contents(url)
    response = openai.chat.completions.create(
        model="gpt-6-luna",
        reasoning_effort="none",
        messages=messages_for(website)
    )
    return response.choices[0].message.content


summarize("https://edwarddonner.com")
```

**Output:** `"Edward Donner's nerdy playground: your friendly neighborhood code monkey, obsessed with playing DJ badly and stalking Hacker News ... latest news, as if you were dying to know ..."`

Step by step:

1. Pass in a URL.
2. Scrape it with the utility.
3. Build the messages with `messages_for`.
4. Call the Chat Completions API.
5. Return the text of the first choice.

The result is correct but hard to read, because it arrives as one long unformatted line.

### 10.10 display_summary

```python
def display_summary(url):
    summary = summarize(url)
    display(Markdown(summary))


display_summary("https://edwarddonner.com")
```

**Output:** `Edward Donner's nerdy playground ... (the same summary, rendered as formatted markdown) ...`

Step by step:

1. Call `summarize` for the URL.
2. Wrap the returned text in `Markdown`.
3. `display` renders it elegantly inside the notebook.

That is the finished product: URL in, readable summary out, using a frontier model in the cloud authenticated by the key in your `.env`.

### 10.11 More websites

```python
display_summary("https://cnn.com")
```

**Output:** `Welcome to CNN, your daily dose of global chaos, celebrity heartbreak and government shenanigans in one place ... trying to escape world wars, hurricanes and political drama? Too bad, it is all front and center ...`

```python
display_summary("https://anthropic.com")
```

Step by step:

1. Same function, different URL.
2. The scraper collects the whole news homepage, so the model summarises the news of the day as well as the site.
3. Because the system prompt is still snarky, you get a comedy version of the headlines rather than a neutral briefing.

| Input | What came back in the lecture |
| --- | --- |
| edwarddonner.com, helpful system prompt | A straight summary: the personal and professional homepage of Edward Donner, a coder and AI enthusiast, with Nebula, projects, interests, posts and how to reach him |
| edwarddonner.com, snarky system prompt | The nerdy playground version, with jokes about DJ-ing and Hacker News |
| cnn.com, snarky system prompt | A snarky roundup of the day's news |
| anthropic.com | Also called in the notebook, same pipeline |
| openai.com | Fails, because the site is rendered with JavaScript |

> [!tip]
> Keep swapping the system prompt and the URLs. A helpful persona gives you a briefing; a snarky one gives you satire; a translation instruction gives you the page in French or Spanish. One line of prompt changes the product.

---

## 11. Limits of the scraper and the scraping exercise

> [!warning]
> This simplistic approach only works on sites that can be scraped server-side. Pages rendered with JavaScript, such as React apps, will not show up. Sites protected by CloudFront and similar may return 403 errors, a gotcha credited to student Andy J.

`display_summary("https://openai.com")` is the demonstration failure: OpenAI's site is fancy and JavaScript-driven, so the fetch returns nothing useful.

The extra exercise, for people who enjoy this sort of thing:

1. Use Selenium, Playwright or a similar browser automation framework. Selenium runs a browser behind the scenes, renders the page, and lets you query it.
2. Implement an alternative version of the scraping functions, either in `scraper.py` or in a separate module.
3. Look in `community-contributions` for existing student versions, including a Selenium implementation and a Playwright one.
4. If Selenium is new to you, read up on installing it, and ask an LLM to help.

Many websites still work perfectly with the simple version, so this is an enhancement, not a blocker.

---

## 12. Business value and your own exercise

> [!note] Business value
> You have just called the cloud API of a frontier model, a leading model at the frontier of AI, for the first time. The application is summarization, a classic Gen AI use case, and it applies to any vertical: news, financial performance, a resume turned into a cover letter. The applications are limitless, so think about how to prototype it in your own business.

The notebook's framing throughout: the exercises are fun, with jokes and LLMs arguing with each other, but the point is skills you can apply at work today.

Your exercise: build your own simple commercial example, staying with summarization. The suggested idea is to take the contents of an email and suggest a short, appropriate subject line, the kind of feature that would ship inside a commercial email tool.

```python
# Step 1: Create your prompts
system_prompt = "something here"
user_prompt = """
    Lots of text
    Can be pasted here
"""

# Step 2: Make the messages list
messages = []  # fill this in

# Step 3: Call OpenAI
# response =

# Step 4: print the result
# print(
```

Step by step, what to fill in:

1. Replace `system_prompt` with a description of the task, for example an assistant that writes short email subject lines.
2. Paste the email body, or whatever text you are working on, into `user_prompt`.
3. Build `messages` as a list of two dictionaries: `{"role": "system", "content": system_prompt}` and `{"role": "user", "content": user_prompt}`.
4. Uncomment step 3 and complete it as `response = openai.chat.completions.create(...)`, passing the model and `messages`, exactly as in the cells above.
5. Uncomment step 4 and print `response.choices[0].message.content`.

> [!tip]
> Cursor will try to autocomplete this for you. Try typing it yourself first, then use the AI help if you are stuck; using AI tools is not cheating in the least. Copy and paste from the earlier cells if you need the pattern. If you get stuck today, do not worry: you will do this so many times over the coming weeks that it becomes second nature.

Other student directions mentioned for inspiration: translating pages, and calling the Yahoo Finance API to summarise stock movements. Take it somewhere personal, at a pain point you actually want to fix.

---

## 13. Sharing your code

The lecturer would love you to share your variations so he can share them with others, and so prospective clients and employers can see your skills. Student work already sits in `community-contributions`.

Submit a Pull Request. If git is new to you, guide 3 in the `guides` folder gives complete instructions, also at https://edwarddonner.com/pr, with detailed steps at https://chatgpt.com/share/6873c22b-2a1c-8012-bc9a-debdcf7c835b.

Checklist before submitting:

- Your PR only contains changes in `community-contributions`, unless discussed beforehand.
- All notebook outputs are cleared.
- Less than 2,000 lines of code in total, and not too many files.
- No unnecessary test files, no overly wordy README, no `.env.example`, no emojis or other LLM artifacts.

---

## 14. Failure cases and fixes

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| Imports cell errors or just sits there | Kernel not set to `.venv` | Select Kernel, Python Environments, the starred recommended `.venv` |
| `NameError` | Cells not run top to bottom | Run every cell in order; see the Python Foundations guide |
| "No API key was found" | `.env` missing, misnamed, in the wrong folder, or unsaved | Exactly `.env`, project root, saved |
| Key does not start correctly | Wrong key type or a typo | Recreate the secret key with Default project and All permissions |
| Warning about spaces or tabs | Stray whitespace around the pasted key | Remove leading and trailing characters |
| `uv` not recognised after install | Environment variable not picked up | Open a new terminal, then restart, then try another install method |
| Mac permission or bash profile errors | Past `sudo` installs | Follow the documented fix for profile permissions |
| Payment declined at OpenAI | Card issuer blocking an international charge | Adjust bank settings, or contact OpenAI support |
| Windows path errors during setup | The 260-character limit, or a VPN | Use the tests and fixes at the top of the PC setup instructions |
| Permission denied in PowerShell | Insufficient rights | Right-click, Run as administrator |
| Empty or missing page content | JavaScript-rendered site, such as openai.com | Use Selenium or Playwright |
| 403 from a website | CloudFront or similar protection | Try a different site, or a browser-based scraper |
| Cursor looks nothing like the video | New splash screen, or wrong folder opened | File, New Window; Open Project on the project root |

---

## 15. Key takeaways

- You ran open source LLMs locally with Ollama, from a 270M-parameter tiddler up to a 20B thinking model, and saw size change capability.
- You built a full working environment: repo cloned, Cursor open on the project root, uv-built `.venv`, key in `.env`, kernel selected.
- The Chat Completions call is a list of dictionaries with `role` and `content`, and the answer lives at `response.choices[0].message.content`.
- The system prompt sets task, tone and format; the user prompt is the message to answer. Changing one line of the system prompt changes the entire product.
- Summarization is a genuinely commercial use case, and you built a working URL-to-summary tool with it.
- Documentation first, troubleshooting notebook second, an LLM third, the lecturer always. Verify AI advice rather than following it blindly.
- The lecturer's own summary of the day: environment built, first request made, maybe a commercial variation and a PR, and you are 2.5% of the way along the path to mastery.

> [!important]
> Do not just watch. Run the cells, add print statements, change the prompts, and make the code yours.

---

## 16. What comes next

Day 2 is deliberately gentler, after the biggest day of the course:

- The steps between now and being a master of LLM engineering, and how to set yourself up for success.
- A tour of the top frontier models and how they compare.
- A deeper dig into Ollama and running models locally, repeating today's project with Ollama instead of OpenAI, which is the path for anyone who did not want to pay for an API key.

---

## 17. Glossary

| Term | Meaning as used today |
| --- | --- |
| LLM | Large language model, the kind of AI behind ChatGPT, Claude and Gemini |
| Frontier model | A leading model at the frontier of AI, the latest and strongest available |
| Open source model | A model made freely available to run yourself, such as Gemma, Phi-3, GPT-OSS or Llama |
| Ollama | Tool that downloads and runs models locally; named after Meta's Llama |
| Parameters | Preview: the learned numbers inside a model; 270m means 270 million of them |
| Thinking model | A model that shows its reasoning text, in grey, before the final answer |
| Repo | Repository, the folder of course code hosted on GitHub |
| Clone | Copying a remote repo onto your own machine with `git clone` |
| git vs GitHub | git is the local version control tool; GitHub is the hosting site. Covered in the guides |
| Project root | The top-level folder you open in Cursor, here `llm_engineering` |
| Cursor | The IDE used in the course, a fork of VS Code with optional paid AI features |
| IDE | Development environment where you write and run code |
| uv | Fast Python environment and dependency manager from Astral, written in Rust |
| `uv sync` | The command that builds the full environment |
| `.venv` | The virtual environment folder holding Python and all the packages |
| Anaconda | The powerful but slower package manager used in the previous course version |
| Kernel | The Python process running behind a notebook; set it per notebook |
| Notebook / lab | An `.ipynb` file mixing formatted text and runnable code |
| Cell | One runnable piece of a notebook; Shift+Return runs it |
| `.env` | A file in the project root holding secrets as environment variables |
| API key | The secret string that links your code to your OpenAI account and billing |
| Pay as you go | Credit balance you top up and draw down, with auto-recharge off |
| Chat Completions API | `openai.chat.completions.create(...)`, the call used all day |
| Messages | The list of dictionaries, each with `role` and `content`, sent to the model |
| System prompt | Sets the task, tone, context and output format |
| User prompt | The message the model should reply to |
| Markdown | A type of formatted text; the notebook renders it with `display(Markdown(...))` |
| Scraping | Fetching a page's contents; today's version is server-side only, no rendering |
| BeautifulSoup | Preview: the Python library `scraper.py` uses to extract text from HTML |
| Selenium / Playwright | Browser automation tools that render a page so JavaScript sites can be scraped |
| RAG | Preview: retrieval augmented generation, supplying retrieved information to a model, covered later |
| MCP / CrewAI | Preview: a standard for connecting models to tools, and a multi-agent framework; both use uv |
| PR | Pull request, how you contribute your variations back to the repo |