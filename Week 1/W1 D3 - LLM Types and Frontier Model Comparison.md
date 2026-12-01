---
title: "Frontier Models, Reasoning and Agentic Tools — Day 3 Explained"
aliases:
  - "Day 3 Explained"
  - "Week 1 Day 3"
  - "Frontier Models Day 3"
tags:
  - ai-course
  - week-1
  - day-3
  - frontier-models
  - reasoning-models
  - agentic-ai
---

# Frontier Models, Reasoning and Agentic Tools — Day 3 Explained

> [!summary]
> Day 3 swaps the lab for demos: the three breeds of LLM (base, chat, reasoning) plus hybrids, the "Wait" budget-forcing trick, an honest look at strengths and failure modes, a hands-on comparison of ChatGPT, Claude, Gemini, Grok and DeepSeek, agentic features (Deep Research, Agent Mode, Claude Code), and Outsmart — a game where four LLMs scheme against each other.

## Map of this note
- [[#1. What today is]]
- [[#2. The three breeds of LLM]]
- [[#3. Budget forcing and the s1 paper]]
- [[#4. Which breed to use and when]]
- [[#5. The frontier labs, models and chat products]]
- [[#6. Where frontier models shine]]
- [[#7. Where they struggle]]
- [[#8. ChatGPT in the browser]]
- [[#9. The rivals take the same tests]]
- [[#10. Beyond chat — Deep Research, images and Agent Mode]]
- [[#11. Claude Code solves the Day 2 challenge]]
- [[#12. Outsmart — LLMs scheming against each other]]
- [[#13. Key takeaways]]
- [[#14. What comes next]]
- [[#15. Glossary]]

## 1. What today is

One of the rare days with no lab — the lecturer promises something better: hands-on demos. The goals of the day:

- Compare a bunch of frontier models side by side.
- Know the difference between chat models and reasoning models (and base and hybrid models too).
- Appreciate what these models do well and where they struggle.

## 2. The three breeds of LLM

Three breeds, reflecting what each was trained to do.

### Base models — pure next-token prediction
A base model takes a sequence of information and predicts what comes next. That is all it does. You rarely meet them in the wild; we will work with our own later in the course.

The analogy: predictive text on your phone. Type "hello there", then keep pressing the suggested next word. Each word you pick joins the sequence, and it predicts the most likely next word again. That is a base model in your pocket.

Before ChatGPT arrived in 2022, models like GPT-3 were base models. To force answers, people used a Q/A pattern in the prompt:

```text
Q: a question
A: its answer
Q: another question
A: its answer
Q: your real question
A:
```

The trailing "A:" nudged the model into question-answering mode.

### Chat models (a.k.a. instruct models)
OpenAI's brainwave: train further on data structured as message, response, message, response. The construct:

- **System prompt** — one overall piece of information describing the whole chat.
- **User prompt** — the human's message.
- **Assistant reply** — then user, assistant, and so on.

Training a model this way is making a chat (instruct) variant. The particular technique that got from GPT to ChatGPT was **RLHF — reinforcement learning from human feedback**.

### Chain of thought — the bridge to reasoning
A prompt-engineering trick: end your request with "please think step by step". The model proceeds methodically, and the sequence it predicts is more likely to solve the problem. It seems super hokey, but it kind of works.

That gave the next brainwave: train on many examples that show step-by-step thinking followed by a conclusion.

### Reasoning models (thinking models)
A chat model trained to output its thinking steps first, then give the answer — like the OpenAI open-source model's visible thinking in the Day 1 instant-gratification demo.

### Hybrid models
Really a variation on the reasoning model that decides how much to think. A simple "hi there" gets almost no reasoning; a puzzle gets a lot. Gemini 2.5 Pro and GPT-5 are hybrids. The latest open-source releases offer both a hybrid and separate chat/reasoning variants, so you can select a pure chat mode if you want one.

```mermaid
flowchart LR
    A["Base model"] -->|"Instruction-style training plus RLHF"| B["Chat model"]
    B -->|"Train on step-by-step thinking examples"| C["Reasoning model"]
    C -->|"Adjustable thinking effort"| D["Hybrid model"]
```

## 3. Budget forcing and the s1 paper

The amount a reasoning model thinks is its **reasoning budget** or **reasoning effort**. **Budget forcing** means making it think longer — and the tricks are remarkably hacky.

The **s1 paper** (a discovery from January 2025): to extend a thinking trace, there is no complex calculus. You just append the word **"Wait"**. The model continues with the most likely words after "Wait" — "Wait, I should rethink this, am I sure?" — and reflects, challenges itself, and weighs whether its arguments still hold. Inserting "Wait" periodically while it predicts tokens produced better outcomes.

The lecturer's reaction: surely it must be more sophisticated than that? It is not — read the paper (link in the course resources).

```mermaid
flowchart LR
    T["Thinking trace"] --> W["Append the word Wait"]
    W --> R["Model re-examines its own reasoning"]
    R --> A["Better answer"]
```

Generally, reasoning models with a high budget perform better across almost all benchmarks. Benchmarks and leaderboards get their own treatment in Week 4.

## 4. Which breed to use and when

Why not always use a reasoning model? Because each breed wins somewhere.

| Breed | Best at | Trade-offs | Reach for it when |
|---|---|---|---|
| Base | Being retrained for a new skill or a different construct | No chat or reasoning structure built in | Teaching a model something new (later in the course) — you do not want to be locked into a chat or reasoning construct |
| Chat | Interactive conversation; fast and cheap (no thinking tokens); possibly more fluid creative writing | Weaker at puzzles and intelligence-style tests | Live chat, drafting emails and content; costs covered later |
| Reasoning | Problem solving, puzzles, higher scores on intelligence-related tests | Slower and costlier — it must produce the whole reasoning trace | Hard problems, when you do not mind wasting a bit of time and money |

> [!note]
> The "chat models are more creative" claim is anecdotal — the lecturer flags it with a question mark. Reasoning models can overthink and produce cold, analytical prose; chat models tend to produce more fluid content. There are no good metrics; try it yourself and see if you agree.

## 5. The frontier labs, models and chat products

Terminology: "foundation model" is used very similarly to "frontier model". In theory a foundation model is a major building block that other companies replicate, but there are no crisp definitions — the terms are used interchangeably.

| Lab | Models | Chat product | Notes |
|---|---|---|---|
| OpenAI | GPT-5 (hybrid; replaces the o-series pure reasoners and the prior GPT series); GPT-4.1 (pure chat); gpt-oss (open source) | ChatGPT | The lecturer still loves GPT-4.1: much faster and more interactive than GPT-5 even at minimum reasoning |
| Anthropic | Claude in three sizes — Haiku, Sonnet, Opus; Sonnet 4.5 was the latest at recording | claude.ai | The course mostly uses Sonnet, the middle size |
| Google | Gemini 2.5 (Pro is a hybrid) | Gemini (once branded Gemini Advanced) | The lecturer expects Gemini 3 by the time you watch |
| xAI | Grok (Grok 4, plus Grok 4 Fast) | Grok | Elon Musk's AI arm, which now also owns the company formerly known as Twitter. Grok with a K — not Groq with a Q |
| DeepSeek | DeepSeek models — all open-sourced, including the biggest | DeepSeek | The odd one out: a Chinese company that open-sourced everything |

OpenAI also joined the open-source party with gpt-oss (used at the very start of the course) — perhaps provoked by DeepSeek.

*Preview — Groq (with a Q) is a cloud platform for running models very fast; it gets its own day later.*

> [!note]
> Versions move fast: Claude 4.5 came out "yesterday" for the lecturer, and there may already be a Claude 5 or Gemini 3 for you. Always use the latest model and compare it with what the lecture shows.

## 6. Where frontier models shine

- **Synthesizing information** — like the web-page summarizer we built: detailed, structured, well-researched answers with summaries; ask for pros and cons and you get a remarkable, balanced write-up.
- **Generating content** — emails, presentations, project plans; the lecturer uses it to build a skeleton for new initiatives and bounce ideas around.
- **Coding** — writing code agentically: build, test, fix, iterate in loops, as if multiple activities run concurrently. A year ago the lecturer showed a chart of Stack Overflow's daily visitors falling; today it is barely mentioned — engineers put questions into ChatGPT or Claude instead. Both have fixed hair-pulling bugs quickly, clearly, and with exact instructions (sometimes they cannot, but often they can).

## 7. Where they struggle

The lecturer is upbeat but not captured by the hype — he hits these limitations daily.

- **Uneven expertise**: above PhD level in some scientific fields, real knowledge gaps in others.
- **Knowledge cutoff**: training stops at a date, with limited knowledge beyond it. Example: Gemini "fixing" your code swaps GPT-4.1 for GPT-3.5 Turbo and angrily insists your model "does not exist" — a two-years-outdated suggestion delivered with total confidence.
- **Web search is scaffolding, not the model**: search inside ChatGPT is extra code built by AI engineers; the LLM itself still has its cutoff and knows nothing beyond it.
- **Confident mistakes**: models are trained for plausibility — predicting the most likely next token and sounding confident. It is almost surprising they are right as often as they are; when they hallucinate, they do so with conviction.

> [!warning]
> The junior-developer trap: people assumed LLMs would help juniors level up most. In practice they help seniors most — a senior can watch, correct and challenge the output. Juniors get real help (as with Cursor) but can be confidently led astray.

### The student story — a concrete failure
A student sent pages of broken code. The root cause was tiny: they were calling an open-source model through Hugging Face and had typed the **base** variant's name instead of the **instruct** variant. Base models do not expect a system prompt and user prompt, so it failed.

The LLM "helping" them never stepped back. It concluded the model must be taught to accept chat input, and generated pages of sophisticated code manufacturing special tokens and chat machinery. The junior saw progress and went along with it; the lecturer received pages of hokey code and struggled to understand the intent. The real fix was one corrected model name.

*Preview — Hugging Face is a hub and Python library for running open-source models directly by name.*

The lesson: LLMs jump to conclusions, apply band-aids and push forward rather than challenging the whole situation — especially on coding tasks.

> [!important]
> Treat an LLM like a tireless junior analyst: it performs best under supervision. Your job is to check its work, keep it on rails, and challenge it before it runs off on a crazy tangent.

## 8. ChatGPT in the browser

The course is mostly about APIs and local open-source models, but today we experiment with the chat UIs first. Six probes on GPT-5:

**1. "How do I decide if a business problem is suitable for an LLM solution?"** (Not everything is.) The answer: define the problem clearly; structured vs unstructured input; ambiguity and open-endedness (LLM strengths); business value vs risk; data availability; operational fit; a quick litmus test. Coherent, structured, balanced with headings and sub-bullets — the kind of question LLMs are fantastic at.

**2. Self-comparison** — "What are you best at, what do you find challenging, and which LLMs complement you?"

- Best at: teaching and structured explanations; tool-assisted answers (tools next week); personalization and memory (a feature built into the ChatGPT product, aware of your context); synthesis across domains.
- Challenging: highly fresh information (cutoff; relies on web search); mathematical precision in long derivations; deep subjective or personal matters (frameworks, not a replacement for experts in medicine, law or therapy); extremely long ambiguous reasoning chains — the lecturer actually thinks they are pretty good at this, but the context window bites.
- Complements: Claude — long-context reasoning and a gentle, human-like conversational style; Gemini — real-time multimodal reasoning; Mistral's Mixtral — lightweight, fast, efficient; Cohere — on the old list, no longer quoted as often, reputed accuracy; specialized fine-tuned models that outperform GPT.

*Preview — the context window is the limit on how much text a model can consider at once; it is tomorrow's topic.*

**3. "What does it feel like to be jealous?"** A layered cocktail of fear, insecurity, anger and longing: physically a tightness or heaviness in the chest, a rush of heat, restlessness, an adrenaline spike; emotionally fear of loss, resentment, shame or guilt; mentally obsessive thinking; overall "a storm of vulnerability and competitiveness".

> [!note]
> Caveat: articles like this probably exist in its training data. Future labs stretch models with questions definitely outside training knowledge — and the answers are just as impressive. Exercise: invent the hardest, most human, wisdom-requiring question you can and try it on GPT-5.

**4. "How many rainbows does it take to jump from Hawaii to 17?"** An influencer once got a silly, nonsensical answer from early GPT — a famous rough edge. GPT-5 responds charmingly: rainbows are not a unit of distance, so it offers metaphorical readings and asks what you meant. Remarkable how times have changed.

**5. "How many times does the letter A appear in this sentence?"** Answer: 4, counting the standalone letter A itself. Old chat models struggled because they see **tokens** (chunks of letters), not letters — tokens are tomorrow's topic. GPT-5 and the other top frontier models now handle it easily.

**6. The meta test — "How many words are there in your answer to this question?"** Self-referential: it must count the words of its own answer. GPT-5 replies: **"One."** A beautiful answer.

## 9. The rivals take the same tests

This meta question used to be the lecturer's standard way of testing models.

### Claude (claude.ai, Sonnet 4.5)
The same self-comparison question: older Claudes refused, because alignment training treated debating other models as off-limits — now it answers.

- Strengths: nuanced reasoning, long-form writing, code generation and debugging, ethical reasoning (thinking through edge cases and explaining its reasoning).
- Challenges: highly specialized domains, real-time information, extremely long context (Claude Code users know the performance degradation as context fills), multimodal tasks.
- An immediate gaffe: it cites GPT-4 as OpenAI's model — outdated, since GPT-5 is current and GPT-4.1 came before it — proving its own real-time weakness. It also mentions Perplexity, first and foremost a search engine, strong at real-time search (the lecturer had it on his list and took it off).

Creative probe: **"Describe the color blue to someone who has never been able to see."** Claude connects it to temperature (the cool side of color, shade on a hot day, cold water on skin), emotions, space, sound and metaphor. Sensational, poetic, rich — one of Claude's greatest strengths is this evocative style. Exercise: run it yourself.

### The word-count meta test — results

| Model | Mode | Result | Notes |
|---|---|---|---|
| GPT-5 | Default | Correct | Answered "One." |
| Claude Sonnet 4.5 | Default | Wrong | Miscounted its own answer; it usually gets this right — a data point of one |
| Claude Opus 4.1 | Default | Wrong, twice | Opus is Anthropic's biggest model despite the smaller version number; claimed counts did not match its actual words |
| Claude Opus 4.1 | Extended thinking on | Correct | Declared ten words and counted 1 to 10 correctly |
| Gemini 2.5 Pro | Thinking visible | Wrong | Recognized it as a meta question and generated visible thought tokens, but the wordy answer failed the count — the lecturer counted 25 words |
| Grok 4 Fast | Fast variant (picked by accident) | Correct | Counted 1 to 7; Grok 4 is incredibly powerful — even the Fast variant solved it. Exercise: try more questions on Grok 4 |
| DeepSeek | DeepThink off | Wrong | Never realized it could just say "One"; spiralled into a thought loop, decided its answer contained two words, then output the single word "two" |

> [!note]
> One run is one data point — you would probably get different results on some of these, so rerun them yourself. DeepSeek remains a super-powerful model despite this stumble; it overthought itself into a loop on this very hard test.

## 10. Beyond chat — Deep Research, images and Agent Mode

Chat products do more than chat. The lecturer pays $200 a month for top-tier ChatGPT (and the same for Anthropic), which allows 250 Deep Research runs a month — and for him it was October 1, so the whole allowance lay ahead.

### Deep Research
The feature: the LLM goes off, does work on your behalf, and comes back later with an answer. The prompt: research the greatest commercial impact of gen AI and agentic AI; summarize the most successful commercial applications, with revenue ascribed to each solution and the particular innovations used.

The flow: press the plus button, select Deep Research, press play. It first asks **clarifying questions** — only public companies? (any); a particular industry? (follow the greatest revenue); global? (yes); include earlier work? (no, ideally all in 2025). Then it runs for several minutes up to half an hour or an hour, making multiple LLM calls and building a source list on the right (12 sources and counting).

This is the course's first example of **agentic AI**. There is an eerie sense of autonomy — something out there working and sweating on your behalf, like a junior analyst doing robust, high-quality research.

The report arrives in markdown, thorough but tech-focused:

| Company | Claim to fame in the report |
|---|---|
| OpenAI | Ranked number one |
| Anthropic | Frontier lab |
| Midjourney | Image generation |
| Runway | Video generation |
| ElevenLabs | Voice |
| Microsoft Copilot and GitHub Copilot | Productivity and coding |
| Cursor | Agentic coding |

It missed direct business use cases like Harvey (legal) — and the lecturer jokes that a company called Nebula sadly did not get surfaced and "we should correct that". It quotes sources such as TechCrunch with links so you can validate the claims, and ends with a comprehensive summary.

### Image generation
While the research runs, a new chat: "draw an image showing how many rainbows it takes to jump from Hawaii to 17". It produces two pictures — quite literal; the prior model, DALL-E 3, was more imaginative, and more prompting would help. Image generation from GPT, Midjourney and the rest is familiar territory.

### Agent Mode
The task: find a restaurant in NYC with availability tonight at 9 p.m., serving British food, with banoffee pie on the menu.

The banoffee pie aside: it is the lecturer's favourite dessert, the Brits' big secret — a nation not known for its culinary skills, with this one glorious exception.

What happens: "setting up my desktop" — a real browser window opens behind the scenes. It hits a browser-cookies problem and gets through it, finds **Jones Wood Foundry**, a British pub on the Upper East Side, checks the menu, then opens **Resy**, the restaurant reservation system. The mouse moves by itself ("it is not me, I promise"), confirms a 9 p.m. table for four, and double- and triple-checks via web search that banoffee pie really is on the menu.

```mermaid
flowchart TD
    P["Task: NYC, 9 p.m., British food, banoffee pie"] --> D["Spins up a virtual desktop and browser"]
    D --> S["Searches and finds Jones Wood Foundry"]
    S --> M["Checks the menu for banoffee pie"]
    M --> R["Checks Resy for a 9 p.m. table for four"]
    R --> O["Reports back and offers to book"]
```

The final answer: the address, the link, confirmed availability — and the punchline: "If you'd like, I can go ahead and book the 9 p.m. reservation for four under your name." A true assistant working behind the scenes.

## 11. Claude Code solves the Day 2 challenge

Back in Cursor, in the llm_engineering folder, typing `claude` in the terminal launches **Claude Code** (powered by Claude Sonnet 4.5). The prompt: read day1 and day2 .ipynb in the week1 directory, then write a solution to the Day 2 challenge as a Python module, solution.py, in week1, runnable with uv.

*Preview — uv is a fast Python package manager and runner.*

It reads both notebooks, thinks, proposes solution.py (the lecturer approves), and writes a website summarizer using Llama instead of OpenAI: the correct Llama base URL and model, the snarky-assistant system prompt, the right messages and summarize call.

Run it in a new terminal: `cd week1`, then `uv run solution.py`. It prompts for a URL; enter https://edwarddonner.com — and out comes "a website full of egotistical ramblings from the founder Edward Donner", produced by Llama 3.2 running locally via Ollama.

*Preview — Ollama is a tool for running open-source models locally on your computer.*

```mermaid
flowchart TD
    N["Read day1.ipynb and day2.ipynb"] --> U["Understand the Ollama setup and the challenge"]
    U --> W["Write solution.py"]
    W --> X["uv run solution.py"]
    X --> L["Local Llama 3.2 returns a snarky summary"]
```

It understood the setup and the challenge and shipped working code in one step — the thing you built by hand yesterday. If you are kicking yourself, fair enough.

The course is about building tools like these, not using end tools; links to all of them are in the resources. The lecturer loves Claude Code, and Cursor's agents are great too.

**The lecturer's bottom line**: every frontier model is insanely strong at nuance and synthesis. Claude is many people's favourite (his too — "I don't know why"); GPT-5 is probably the most powerful model on the planet. As capabilities converge, price and speed matter more and more — later weeks trade off intelligence against price to find the sweet spot for your business, with leaderboards to guide you.

## 12. Outsmart — LLMs scheming against each other

No lab, so the next best thing: a game the lecturer built, live on edwarddonner.com, with readable source code online. Outsmart is an ugly game of cleverness where LLMs try to outwit each other.

**Rules**: four players — Alex, Blake, Charlie, Drew (named for A, B, C, D). Each starts with 12 coins. Every turn, they first exchange messages with all other players — diplomacy, scheming, negotiation — then choose to take one coin from one player and give one coin to another. **Alliance**: if two players gang up on the same victim and give coins to each other, that is a special move — they win extra coins and take extra from the victim. The models reveal their inner thoughts and their messages to us.

| Player | Live website (cheap, fast models) | Local demo (powerful, slow models) |
|---|---|---|
| Alex | GPT-4o | gpt-oss-120b — open source, run on Groq in the cloud because his computer is not big enough |
| Blake | Claude 3 Sonnet | GPT-5 |
| Charlie | Gemini 2 Flash | Grok 4 |
| Drew | A small DeepSeek distill of Llama 70B | Claude Sonnet 4.5 |

The local run: press Run Game and all four think in parallel. GPT-5 gets no thinking-budget cap, so it takes the longest; gpt-oss on Groq is very fast. The game used to move quickly with small models — the live arena uses them so visitors' games run faster (about 4 or 5 games played a day).

It is built as a **Streamlit** app, written to be easy to read; the course uses Streamlit throughout, and **Gradio** comes later for other UIs (the lecturer loves it, and other projects on his site use it).

*Preview — Streamlit and Gradio are Python frameworks for building web UIs.*

**Turn 1**: a chart on the right tracks each player's coins per move. Alex (gpt-oss-120b) takes the early lead. Each model explains its strategy — for example, "form an alliance with Drew by giving him a coin and taking from Charlie; if he reciprocates we both get extra; keep the others neutral". Claude: "the first turn is about establishing trust and exploring alliance opportunities." The inner-thoughts box shows the actual messages and schemes. Alex and Drew show green (allied); Charlie (Grok 4) is being ganged up on.

> [!tip]
> Making a model articulate its strategy forces extra reasoning — a great trick for getting the most out of models and putting them in reasoning mode.

**Turn 2**: Blake (GPT-5) heads into the lead with 15 coins; Alex drops one. Blake and Charlie are now allied; Charlie is in the worst position, while Drew (Claude Sonnet 4.5) is the one being ganged up on and is in trouble.

```mermaid
flowchart TD
    M["Exchange messages with all players"] --> C["Choose whom to take from and give to"]
    C --> A["Alliance check: same victim, coins to each other"]
    A --> U["Update coins and reveal inner thoughts"]
    U --> M
```

Why watch: real insight into the models' characteristics, thinking styles, problem solving and how they interact. It is addictive — but the lecturer cruelly cuts away like a cheap soap opera: the winner is revealed tomorrow.

## 13. Key takeaways

- Four flavours: base predicts the next token, chat converses, reasoning thinks first, hybrids decide how much to think.
- Hokey tricks genuinely work: "think step by step", and budget forcing by appending "Wait" (the s1 paper). More reasoning usually means better benchmarks — at the cost of speed and money.
- Pick the breed for the job: chat for interactive and creative work, reasoning for puzzles, base for retraining a new skill.
- Frontier models are stunning at synthesis, content and code — and confidently wrong past their knowledge cutoff; web search is scaffolding, not model knowledge.
- Supervise LLMs like a tireless junior analyst. Seniors benefit most; juniors risk being led astray — remember the wrong-model-name saga.
- The word-count meta test separated the field: GPT-5 and Grok 4 Fast nailed it, Opus needed extended thinking, Gemini and DeepSeek overthought and missed.
- Agentic features — Deep Research, Agent Mode, Claude Code — already do real multi-step work on your behalf; this course builds such tools rather than just using them.
- As capabilities converge, price and speed become the differentiators.
- You are 7.5% of the way to mastery.

## 14. What comes next

Tomorrow: the crazy rise of the transformer architecture, intuition for agentic AI, context engineering and agent loops, plus the foundations — tokens, context windows, parameters and API costs. Also pending: the identity of the Outsmart winner.

## 15. Glossary

| Term | Meaning |
|---|---|
| Base model | An LLM that only predicts the next token in a sequence; like phone predictive text |
| Chat (instruct) model | A model trained on message-response data with system and user prompts |
| Reasoning (thinking) model | A model trained to output thinking steps before its answer |
| Hybrid model | A reasoning model that decides how much to think based on the question |
| System prompt | The overall instruction describing the whole chat |
| User prompt | The human's message in the chat construct |
| RLHF | Reinforcement learning from human feedback; the technique behind ChatGPT |
| Chain of thought | Prompting trick: ask the model to think step by step |
| Reasoning budget / effort | How much thinking a reasoning model does |
| Budget forcing | Making a model think longer, e.g. by appending "Wait" to its trace |
| s1 | The January 2025 paper behind the "Wait" budget-forcing trick |
| Frontier / foundation model | The big lab models; terms used interchangeably, no crisp definitions |
| Knowledge cutoff | The date training data stops; no knowledge beyond it without tools |
| Hallucination | A confident, plausible-sounding but wrong output |
| Tokens | Chunks of letters — what actually gets passed into the LLM (tomorrow's topic) |
| Context window | The limit on how much text a model can consider (tomorrow's topic) |
| Agentic AI | Multiple LLM calls doing work on your behalf, like Deep Research |
| Deep Research | ChatGPT feature: clarifying questions, then long multi-source research |
| Agent Mode | ChatGPT feature: drives a real browser to carry out tasks |
| Extended thinking / DeepThink | Anthropic's and DeepSeek's toggles for reasoning mode |
| Groq | Fast model-running platform, spelled with a Q; covered later |
| Ollama | Runs open-source models locally |
| Hugging Face | Hub and library for calling open-source models by name |
| uv | Tool used to run the Python solution module |
| Streamlit / Gradio | Python web-UI frameworks used in the course |
| Claude Code | Anthropic's agentic coding tool, launched with `claude` in a terminal |
| gpt-oss | OpenAI's open-source model; the 120B variant played Alex locally |
| Alliance (Outsmart) | Two players ganging up on one victim while giving coins to each other, earning extra |