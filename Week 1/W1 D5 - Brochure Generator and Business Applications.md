---
title: "Week 1, Day 5 — The Company Brochure Generator"
aliases:
  - Day 5 Explained
  - Company Brochure Generator
  - Week 1 Day 5
tags:
  - llm-engineering
  - week1
  - day5
  - openai
  - chat-completions
  - prompting
  - json-mode
  - streaming
  - agentic-workflow
---

# Week 1, Day 5 — The Company Brochure Generator

> [!summary]
> Give it a company name and a website, get back a short sales brochure for prospective clients, investors and recruits. Two chained LLM calls do the work: the first picks the relevant links and answers in JSON, the second reads those pages and writes markdown — optionally streamed back token by token.

## Map of this note

- [[#1. What today is]]
- [[#2. The business challenge]]
- [[#3. Why build a product if ChatGPT can do it]]
- [[#4. Lab setup]]
- [[#5. The raw links and the two hard problems]]
- [[#6. Designing the link prompts]]
- [[#7. The first LLM call]]
- [[#8. Progress prints and the Hugging Face run]]
- [[#9. Fetching the landing page and every relevant page]]
- [[#10. Designing the brochure prompts]]
- [[#11. The second LLM call]]
- [[#12. Streaming the brochure]]
- [[#13. The humorous brochure and hallucination]]
- [[#14. Gotchas and failure cases]]
- [[#15. Business applications]]
- [[#16. Exercises and challenges]]
- [[#17. Resources and a request from the lecturer]]
- [[#18. Key takeaways]]
- [[#19. What comes next]]
- [[#20. Glossary]]

---

## 1. What today is

The lecturer calls this "showtime" — the roll-up-your-sleeves-and-get-coding day. It takes the Day 1 website summarizer and turns it into a small commercial product.

By the end of the day you should be able to:

- Write code confidently against the OpenAI **Chat Completions API**.
- Use **one-shot prompting** (a fancy name for "give it an example").
- Get **JSON** back using a response format, and **markdown** back for documents.
- **Stream** results with the familiar typewriter animation.
- Chain **two LLM calls** into a working brochure generator in a matter of minutes.
- Apply the same pattern to your own commercial problems.

---

## 2. The business challenge

Input: a company name and their primary website. Output: a short brochure aimed at prospective clients, investors and potential recruits.

It sounds like summarizing a web page, but it is more than that. The product pulls **multiple** pages: it takes the landing page, finds links on it that are relevant to the company, follows those links, and synthesizes everything together.

You could package this up and sell it as your own brochure generator.

```mermaid
flowchart TD
    A["Company name and website URL"] --> B["Scrape the landing page"]
    A --> C["Scrape every link on the page"]
    C --> D["LLM call 1 - choose relevant links, answer in JSON"]
    D --> E["Scrape each relevant page"]
    B --> F["Assemble one big block of markdown text"]
    E --> F
    F --> G["Truncate to 5000 characters"]
    G --> H["LLM call 2 - write the brochure in markdown"]
    H --> I["Display it, or stream it token by token"]
```

| | Call 1 | Call 2 |
|---|---|---|
| Job | Decide which links matter | Write the brochure |
| Input | List of links from the page | Landing page plus relevant pages |
| Output | JSON | Markdown |
| Prompt pair | `link_system_prompt` + `get_links_user_prompt` | `brochure_system_prompt` + `get_brochure_user_prompt` |
| Why an LLM | Nuanced relevance judgement | Synthesis and tone |

> [!important]
> The interesting idea is **compounding** LLM calls: the result of one call becomes the input to the next, and that is where the commercial value comes from. The lecturer flags this as a first hint of agentic workflows.

---

## 3. Why build a product if ChatGPT can do it

People ask: can't I just give ChatGPT a URL and some instructions? Yes — and it will probably do very well. The lecturer accepts the point, then answers it.

ChatGPT is a **product built on top of GPT**, with a lot of AI engineers at OpenAI building that product. Today we act like those engineers, except our product is focused on brochures rather than on doing anything at all.

The Duolingo analogy: the lecturer uses Duolingo for Spanish lessons (perhaps not going very well). Duolingo has an AI chat feature, and the dark secret is that behind the scenes it is just calling GPT. You could bring up a Llama model and do it yourself — yet he still pays the premium, because it is convenient, carefully crafted, the prompts have been worked on and the information is there. Duolingo earns real revenue from it.

| | Asking ChatGPT | Building the product |
|---|---|---|
| Scope | Anything | Brochures only |
| Prompts | Written ad hoc each time | Crafted, tested, reused |
| Data gathering | Whatever the chat does | Your scraping and link selection |
| Audience | Generic | Clients, investors, recruits |
| Value | Convenience for you | Something you can package and sell |

> [!note]
> "GPT wrapper" is the term people use for functionality built around ChatGPT. Today's project might qualify — and that is a great starting point. Being reproducible with prompts does not diminish the commercial value of business logic wrapped around an API call.

---

## 4. Lab setup

*Outputs below are abbreviated, and the model's wording varies from run to run.*

Open the week 1, day 5 notebook in Cursor. Click the kernel selector at the top right and pick the course environment kernel. Run cells with Shift+Enter.

```python
import os
import json

from dotenv import load_dotenv
from IPython.display import Markdown, display, update_display
from openai import OpenAI

from scraper import fetch_website_links, fetch_website_contents
```

Step by step:

1. `os` reads environment variables; `json` converts JSON text into Python dictionaries.
2. `load_dotenv` pulls secrets out of a `.env` file.
3. `Markdown`, `display`, `update_display` render notebook output — `update_display` is what makes streaming possible.
4. `OpenAI` is the Python client library.
5. `scraper` is the lecturer's small helper module with the two fetching functions.

> [!warning]
> If any import fails, it almost always means the wrong kernel is selected — you need the activated course environment.

```python
load_dotenv(override=True)
api_key = os.getenv('OPENAI_API_KEY')

if api_key and api_key.startswith('sk-proj-') and len(api_key) > 10:
    print("API key looks good so far")
else:
    print("There might be a problem with your API key? Please visit the troubleshooting notebook!")

MODEL = 'gpt-6-luna'
openai = OpenAI()
```

Step by step:

1. Load the `.env`, overriding anything already set.
2. Read `OPENAI_API_KEY`.
3. Sanity-check it exists, starts with the expected prefix and is longer than 10 characters. This is a shape check, not a validity check.
4. Set the model constant used by the calls.
5. Create the client instance — the lecturer scrolls back up later to confirm this line exists, because every call depends on it.

**Output:** `API key looks good so far`

The scraper module does plain parsing with **BeautifulSoup**, a very popular library. `fetch_website_contents` was seen on Day 1; `fetch_website_links` is new and returns every link on a page.

> [!note]
> This is not a scraping course, so you do not need to understand the internals. Both functions fetch the page separately, which the lecturer knows is inefficient — it is deliberate, to keep the helpers simple so scraping does not distract from the AI. There is also a truncation on the web request to keep costs sensible.

---

## 5. The raw links and the two hard problems

```python
links = fetch_website_links("https://edwarddonner.com")
links
```

Step by step:

1. Fetch the page.
2. Return every link found on it. No AI involved yet.

The result is a long list: home page, blog posts, LinkedIn, Facebook, Nebula — plus off-site links such as Y Combinator and Hacker News.

Two problems:

| Problem | Detail | Difficulty |
|---|---|---|
| Irrelevant links | Y Combinator, Hacker News and similar are not about this company | Very hard to code — needs understanding of what a link *represents* |
| Relative links | Some pages use `/about` instead of a full URL | Doable but clunkier than you would imagine |

Relevance is the nuanced part: a LinkedIn page is off-platform but still relevant; a Hacker News link is not. The lecturer notes that as of about four years ago this simply was not possible — now it is a tiny call away.

> [!tip]
> The same technique — parse information, interpret it in an almost human-like way, reconstruct it — works for resumes, restaurant reviews, or anything needing nuanced understanding and categorization.

---

## 6. Designing the link prompts

Always start with the prompts: what input sequence will make the model generate the tokens most likely to achieve the task?

```python
link_system_prompt = """
You are provided with a list of links found on a webpage.
You are able to decide which of the links would be most relevant to include in a brochure about the company,
such as links to an About page, or a Company page, or Careers/Jobs pages.
You should respond in JSON as in this example:
{
    "links": [
        {"type": "about page", "url": "https://full.url/goes/here/about"},
        {"type": "careers page", "url": "https://another.full.url/careers"}
    ]
}
"""
```

Step by step:

1. Tell the model what it is given: a list of links.
2. Tell it the judgement to make: which links belong in a company brochure.
3. Give concrete categories: About, Company, Careers/Jobs.
4. Show the exact answer shape as an example — a `links` list where each entry has a `type` and a `url`.

The schema is invented for this task. A human-readable `type` per link is something you could never realistically code by hand.

Why JSON? The lecturer's explanation is about training data:

| Data the model has seen masses of | Consequence |
|---|---|
| Natural language | It understands your instructions |
| Markdown (websites converted; basically shorthand for HTML) | It knows and loves generating markdown |
| JSON | Structured input and output feels coherent and familiar |

The old approach — "reply with the first bullet containing X, the second bullet containing Y" — is hokey. JSON expresses the structure directly.

| Technique | What you provide |
|---|---|
| One-shot | One example of a good answer |
| Multi-shot | Several examples; strictly, question + good answer pairs, though several answers alone works similarly |
| Counter-example | An example of what *not* to do |

*Preview: "Structured Outputs", covered in Week 8, forces the reply to satisfy a declared schema; today we only show an example.*

```python
def get_links_user_prompt(url):
    user_prompt = f"""
Here is the list of links on the website {url} -
Please decide which of these are relevant web links for a brochure about the company,
respond with the full https URL in JSON format.
Do not include Terms of Service, Privacy, email links.
Links (some might be relative links):
"""
    links = fetch_website_links(url)
    user_prompt += "\n".join(links)
    return user_prompt
```

Step by step:

1. The system prompt is a constant because it never changes; the user prompt is a function because it depends on the URL.
2. State the task and the site.
3. Ask for **full https URLs** — this is how relative links get fixed.
4. Exclude Terms of Service, Privacy and email links — a counter-example, added because the model kept including them.
5. Fetch the links and append them one per line.

> [!important]
> The lecturer calls this the most important lesson of the course: good results come from **experimenting and iterating**. Be a data scientist as well as an engineer. If it returns privacy policies, add "do not include privacy policies", then refine again.

```python
print(get_links_user_prompt("https://edwarddonner.com"))
```

Still no AI here — this only builds a string.

**Output:** `Here is the list of links on the website https://edwarddonner.com - ... Do not include Terms of Service, Privacy, email links. Links (some might be relative links): ...`

---

## 7. The first LLM call

```python
def select_relevant_links(url):
    response = openai.chat.completions.create(
        model=MODEL,
        reasoning_effort="none",
        messages=[
            {"role": "system", "content": link_system_prompt},
            {"role": "user", "content": get_links_user_prompt(url)}
        ],
        response_format={"type": "json_object"}
    )
    result = response.choices[0].message.content
    links = json.loads(result)
    return links
```

Step by step:

1. Use the client instance created at the top; `chat.completions.create` posts to that endpoint.
2. Pass the model.
3. Pass `messages`: a list of dictionaries, system first, then user.
4. Pass `response_format` to request a JSON object.
5. Dig out the text with `response.choices[0].message.content`.
6. `json.loads` turns that JSON-shaped string into a Python dictionary.
7. Return the dictionary.

The aside the lecturer jokingly tells experts to cover their ears for: JSON mode does something sneaky at **inference time**. The model does not predict "the next token" — it predicts a probability distribution over every possible next token, and we normally pick the highest-probability one or sample from it. Because inference happens token by token, the API can constrain which tokens are selectable so that invalid JSON can never be produced.

```mermaid
flowchart LR
    A["Model scores every possible next token"] --> B["JSON mode constrains the selection"]
    B --> C["Only tokens keeping the JSON well-formed can be picked"]
    C --> D["Well-formed JSON text"]
    D --> E["json.loads turns it into a Python dict"]
```

> [!note]
> The model does not technically "know" what you mean when you write "you must respond in JSON" in English. The guarantee comes from a technical constraint applied during generation, not from obedience.

```python
select_relevant_links("https://edwarddonner.com")
```

**Output:** `{'links': [{'type': 'home page', ...}, {'type': 'about page', ...}, {'type': 'blog post', ...}, ...]}`

The exchange, in plain terms:

> **You:** Here are the links found on this page. Decide which belong in a company brochure and answer in JSON like the example.
> **You:** Here is the list of links on https://edwarddonner.com. Full https URLs, JSON, no Terms of Service, Privacy or email links.
> **Assistant:** A `links` list containing the home page, an about page, blog posts, LinkedIn, Facebook and Nebula — each with a type and a full URL.

It kept LinkedIn, Facebook and Nebula, and dropped the Hacker News link because that is not about the company. That nuance is not easy stuff to code.

---

## 8. Progress prints and the Hugging Face run

```python
def select_relevant_links(url):
    print(f"Selecting relevant links for {url} by calling {MODEL}")
    response = openai.chat.completions.create(
        model=MODEL,
        reasoning_effort="none",
        messages=[
            {"role": "system", "content": link_system_prompt},
            {"role": "user", "content": get_links_user_prompt(url)}
        ],
        response_format={"type": "json_object"}
    )
    result = response.choices[0].message.content
    links = json.loads(result)
    print(f"Found {len(links['links'])} relevant links")
    return links
```

Step by step:

1. Identical logic to the previous version.
2. A print at the top announces what is happening.
3. A print at the end reports how many links were chosen.
4. This matters because the call is slow — roughly 20 to 30 seconds, sometimes longer — and you want to see progress in later, bigger functions.

```python
select_relevant_links("https://edwarddonner.com")
```

```python
select_relevant_links("https://huggingface.co")
```

Hugging Face is the open source hub and library used heavily later in the course.

**Output:** `Selecting relevant links for https://huggingface.co by calling gpt-6-luna ... Found 3 relevant links ... brand page, careers page, company page`

Out of many links on that site, it sub-selected three.

---

## 9. Fetching the landing page and every relevant page

```python
def fetch_page_and_all_relevant_links(url):
    contents = fetch_website_contents(url)
    relevant_links = select_relevant_links(url)
    result = f"## Landing Page:\n\n{contents}\n## Relevant Links:\n"
    for link in relevant_links['links']:
        result += f"\n\n### Link: {link['type']}\n"
        result += fetch_website_contents(link["url"])
    return result
```

Step by step:

1. Scrape the landing page text.
2. Call the LLM-backed link selector — wrapped so it looks like an ordinary Python function.
3. Start a markdown document with a `## Landing Page` heading and the contents.
4. Add a `## Relevant Links` heading.
5. Loop the chosen links, adding a `### Link: type` heading and that page's contents.
6. Return one big block of text. Two hashes is a level-two markdown heading, three is level three.

> [!note]
> This is the hint of agentic workflows: stitching LLM calls together with Python code, where a call to a model is packaged up as if it were just a function.

```python
print(fetch_page_and_all_relevant_links("https://huggingface.co"))
```

**Output:** `Selecting relevant links ... Found 11 relevant links ... ## Landing Page: ... ## Relevant Links: ### Link: discord community ...`

Eleven links this time, not three — the count varies between runs. Displaying it in a scrollable element lets you page through each link's contents.

---

## 10. Designing the brochure prompts

```python
brochure_system_prompt = """
You are an assistant that analyzes the contents of several relevant pages from a company website
and creates a short brochure about the company for prospective customers, investors and recruits.
Respond in markdown without code blocks.
Include details of company culture, customers and careers/jobs if you have the information.
"""

# Or uncomment the lines below for a more humorous brochure - this demonstrates how easy it is to incorporate 'tone':
# brochure_system_prompt = """
# You are an assistant that analyzes the contents of several relevant pages from a company website
# and creates a short, humorous, entertaining, witty brochure about the company for prospective customers, investors and recruits.
# Respond in markdown without code blocks.
# Include details of company culture, customers and careers/jobs if you have the information.
# """
```

Step by step:

1. Define the role: analyze several pages of a company site.
2. Define the deliverable and the audience: a short brochure for customers, investors and recruits.
3. "Markdown without code blocks" stops it wrapping the answer in ticks.
4. Ask for culture, customers and careers **if the information is there** — an explicit guard against padding.
5. The commented variant only adds tone words, which shows how cheaply tone can be changed.

```python
def get_brochure_user_prompt(company_name, url):
    user_prompt = f"""
You are looking at a company called: {company_name}
Here are the contents of its landing page and other relevant pages;
use this information to build a short brochure of the company in markdown without code blocks.\n\n
"""
    user_prompt += fetch_page_and_all_relevant_links(url)
    user_prompt = user_prompt[:5_000]  # Truncate if more than 5,000 characters
    return user_prompt
```

Step by step:

1. Name the company.
2. Explain what the following material is and what to do with it.
3. Append everything gathered by the previous function.
4. Truncate to 5,000 characters so big websites do not eat your API budget.

```python
get_brochure_user_prompt("HuggingFace", "https://huggingface.co")
```

**Output:** `Selecting relevant links ... Found 7 relevant links ... 'You are looking at a company called: HuggingFace ... ## Landing Page: ...'`

Seven links on this run — again, different each time.

---

## 11. The second LLM call

```python
def create_brochure(company_name, url):
    response = openai.chat.completions.create(
        model="gpt-6-luna",
        reasoning_effort="none",
        messages=[
            {"role": "system", "content": brochure_system_prompt},
            {"role": "user", "content": get_brochure_user_prompt(company_name, url)}
        ],
    )
    result = response.choices[0].message.content
    display(Markdown(result))
```

Step by step:

1. Same API shape as before: model plus messages.
2. No response format this time — we want prose, not JSON.
3. System prompt is the brochure instruction; user prompt is built by the function above, which triggers the link-selection call inside it.
4. Pull out the content and render it as markdown in the notebook.

> [!note]
> The lecturer's Cursor autocomplete keeps completing his lines, and he presses Tab ("so sue me"), then deliberately types the result line himself. The reason it predicts him so well is not magic: he had already rehearsed the recording, so the tool has seen this code and even these variable names before.

```python
create_brochure("HuggingFace", "https://huggingface.co")
```

**Output:** `Selecting relevant links ... Found 13 relevant links ... # Hugging Face ... What we offer ... Company culture ... Careers at Hugging Face ... Get started today`

The exchange, paraphrased:

> **You:** Analyze these company pages and write a short brochure for prospective customers, investors and recruits. Markdown, no code blocks. Include culture, customers and careers if available.
> **You:** The company is HuggingFace. Here are its landing page and relevant pages.
> **Assistant:** Hugging Face — the AI community building the future. What we offer: the Hub, datasets, Spaces and a community that is much more than a platform, thriving and fast growing. Company culture. Careers at Hugging Face, with a link. Why choose Hugging Face. Get started today: your home for collaboration, innovation and advancing machine learning together.

Because we chose the system prompt, the user prompt and the links, the output is specialized for exactly the audience we specified.

---

## 12. Streaming the brochure

LLMs generate content token by token anyway, so why not print it token by token? Adding `stream=True` changes what comes back: not a response object, but an iterable stream of chunks.

```python
def stream_brochure(company_name, url):
    stream = openai.chat.completions.create(
        model="gpt-6-luna",
        reasoning_effort="none",
        messages=[
            {"role": "system", "content": brochure_system_prompt},
            {"role": "user", "content": get_brochure_user_prompt(company_name, url)}
        ],
        stream=True
    )
    response = ""
    display_handle = display(Markdown(""), display_id=True)
    for chunk in stream:
        response += chunk.choices[0].delta.content or ''
        update_display(Markdown(response), display_id=display_handle.display_id)
```

Step by step:

1. Same call, plus `stream=True` (it defaults to False).
2. Start an empty accumulated response string.
3. Display empty markdown with `display_id=True` to get a handle you can update — this is why the code is wordier than a plain print loop.
4. Iterate the stream; each chunk arrives as it is formed.
5. Read `chunk.choices[0].delta.content` — the *delta* is just the new piece for this chunk, unlike `message.content` which is the whole reply. The `or ''` handles empty pieces.
6. Append and re-render the accumulated markdown into the same display handle.

```mermaid
flowchart TD
    A["Create the completion with streaming on"] --> B["Iterable stream object"]
    B --> C["Next chunk arrives"]
    C --> D["Read the delta content of the chunk"]
    D --> E["Append to the response string"]
    E --> F["Update the displayed markdown"]
    F --> C
```

| | Non-streaming | Streaming |
|---|---|---|
| Returned object | Response | Iterable stream |
| Text location | `choices[0].message.content` | `choices[0].delta.content` |
| Rendering | `display(Markdown(result))` once | `update_display` on every chunk |
| Experience | Wait, then everything | Typewriter animation |

```python
stream_brochure("HuggingFace", "https://huggingface.co")
```

**Output:** `Selecting relevant links ... Found ... relevant links ... streaming brochure: company culture, customers, community ... Empowering the next generation of machine learning for a better open future`

> **You:** Same brochure instructions and page contents as before.
> **Assistant:** The brochure arrives piece by piece, covering culture, customers and community, and closing on empowering the next generation of machine learning for a better open future.

> [!tip]
> Streaming is not only user experience. It shows you what the model is actually doing: emitting one token, feeding it back in, generating the next — flowing back over a streaming connection.

---

## 13. The humorous brochure and hallucination

Uncomment the humorous system prompt (and comment out the plain one), then run the streaming call again.

```python
# Try changing the system prompt to the humorous version when you make the Brochure for Hugging Face:
stream_brochure("HuggingFace", "https://huggingface.co")
```

**Output:** `Selecting relevant links ... Found 14 relevant links ... Our motto: keep it open, keep it ethical, keep it hugging ... What's cooking in the AI kitchen? ... Geek out with us ...`

> **You:** Write a short, humorous, entertaining, witty brochure for customers, investors and recruits, in markdown without code blocks.
> **You:** The company is HuggingFace, with its landing page and relevant pages.
> **Assistant:** Our motto: keep it open, keep it ethical, keep it hugging. What's cooking in the AI kitchen? Customers and culture. Careers: geek out with us. Open source at heart, with a heart symbol. Ethical AI advocates, casual tea drinkers and serious problem solvers. Always learning, always sharing, always growing. Ready to join the AI Hug circle?

> [!note]
> You do not re-run the function definitions after editing the prompt cell, because notebook variables are effectively global. That is poor practice for production software, but in exploration mode it is acceptable and encouraged — it makes experimentation fast.

> [!warning]
> There is obvious hallucination here: that motto is not Hugging Face's, and much of the copy is invented. But we asked it to imagine a humorous take consistent with the company's vibe. Judge it against the objective: if you want joyful brochures, this may be a great result; if not, go back to the prompts and iterate until the output matches your goal.

---

## 14. Gotchas and failure cases

| Symptom | Cause | What to do |
|---|---|---|
| Imports fail | Wrong kernel or environment not activated | Select the course kernel at the top right |
| "There might be a problem with your API key?" | Key missing, wrong prefix or too short | Check `.env`, then the troubleshooting notebook |
| Terms of Service, Privacy or email links appear | The model judged them relevant | Add explicit exclusions and iterate |
| Links like `/about` break the scrape | Relative URLs | The prompt asks for full https URLs |
| Nothing happens for 20 to 30 seconds | The link-selection call runs first | Keep the progress prints; expect variable waits |
| Brochure stops mid-sentence | User prompt truncated at 5,000 characters | Raise the limit knowingly, at higher cost |
| Answer wrapped in code fences | Markdown habits | "Without code blocks" in both prompts |
| Editing the prompt seems to do nothing | The prompt cell was not re-run | Re-run the prompt cell, then the call |
| Big sites feel slow and costly | Each relevant page is fetched, and pages are fetched twice by the helpers | Known, deliberate simplification for teaching |

Link counts for the same site across the lecture's runs:

| Run | Relevant links found |
|---|---|
| `select_relevant_links` on Hugging Face | 3 (brand, careers, company) |
| `fetch_page_and_all_relevant_links` | 11 |
| `get_brochure_user_prompt` | 7 |
| `create_brochure` | 13 |
| Humorous `stream_brochure` | 14 |

> [!important]
> The variation is normal, not a bug. Expect different link selections, different wording and different lengths on every run.

---

## 15. Business applications

The pattern is: collect data, understand it, synthesize it, generate an output consistent with an objective. It is simplistic here, but it is a springboard, and content generation is one of the very most common use cases in any vertical.

Examples the lecturer gives:

- Marketing content and blog posts.
- A product tutorial generated from a spec.
- Personalized email content.

> [!note]
> This is arguably the first example of agentic AI design patterns in the course, because multiple LLM calls are combined. There is more in Week 2, and a full return to it in Week 8 with an autonomous agent solution.

---

## 16. Exercises and challenges

**1. Tweak the brochure generator.** Wear the data scientist hat: try different prompts, add more examples (multi-shot), try different styles and tones.

**2. Add a third LLM call.** For example, translate the brochure into Spanish or a language of your choice, so you end up with two brochures — the original and the translation.

```mermaid
flowchart LR
    A["Call 1 - choose relevant links"] --> B["Call 2 - write the brochure"]
    B --> C["Call 3 - translate the brochure"]
    C --> D["Two brochures - original and translation"]
```

**3. Apply it to your own problem.** Find a business or personal pain point that involves distilling information, synthesizing it and producing output, and build a proof-of-concept prototype in the notebook.

**4. The week 1 EXERCISE notebook.** Build a tool where you type a technical question and the model explains it — your own AI tutor for the rest of the course. Hints are in the notebook, and a solution exists if you need it, though the lecturer says you do not.

- Use OpenAI and Ollama, or Ollama alone if you are not using OpenAI.
- Try different local models, such as Llama 3.2, Qwen or DeepSeek, and compare answers.
- When it answers well, add that answer as an example. When it answers badly, add it as a counter-example with what is wrong about it.
- More examples means multi-shot prompting, and the outputs improve as a direct result.
- Keep honing it around your background — what you already know and what you do not — so it becomes a genuinely personalized tutor that no other tool can match, because you control the prompts.

**5. Share it.** Look through the community-contributions folder at what other students built, add your own, and open a pull request following the guides so the lecturer can merge it.

> [!warning]
> Keep your changes inside community-contributions, clear the notebook outputs so the file stays tight, and include a good explanation of what you did for other students.

> [!tip]
> Resist jumping straight to Python modules. Embrace the notebook and the scientist mindset: experiment, explore, tweak, shape. It feels hacky at first and does not come naturally to people used to an IDE, but it is the mindset that gets the best out of AI.

---

## 17. Resources and a request from the lecturer

- Course resources: the LLM engineering resources page on edwarddonner.com.
- LinkedIn: the lecturer loves connecting with students.
- X/Twitter: @edwarddonner.
- Email: ed@edwarddonner.com for problems or ideas.

The request: rating the course on Udemy makes a massive difference, because ratings are one of the main ways Udemy decides whether to show the course to others. You can wait until you have seen more if you prefer.

---

## 18. Key takeaways

- Start every task by designing the prompts: what input makes the desired output most likely?
- One-shot prompting is just showing an example; multi-shot is showing several; counter-examples show what to avoid.
- Models are fluent in natural language, markdown and JSON — use JSON for structure and markdown for documents.
- A response format constrains generation at inference time so the JSON is always well-formed; `json.loads` then gives you a dictionary.
- Nuanced judgement (is this link relevant?) used to be impossible to code and is now a small API call.
- Wrapping an LLM call in a Python function, then feeding its result into the next call, is the seed of agentic design.
- Streaming is a small change with a big experience payoff, and it mirrors token-by-token generation.
- Truncation protects your budget; prints protect your patience.
- Hallucination is only a problem relative to your objective — define the objective, then iterate.
- Experimentation and iteration are the core skill; being reproducible in ChatGPT does not cancel the commercial value of a focused product.

---

## 19. What comes next

Week 2 raises the level: working across the frontier APIs for OpenAI, Anthropic and Gemini (the OpenAI client library can reach the others), first steps toward agents by calling tools, and a multi-modal customer support agent with a chat UI built with Gradio.

*Preview: Gradio is the UI library used to build that chat interface.*

Week 8 returns to Structured Outputs and a fully autonomous agent solution.

---

## 20. Glossary

| Term | Meaning |
|---|---|
| Chat Completions API | The OpenAI endpoint called with a model and a list of role/content messages |
| System prompt | Standing instructions defining role, task and output format |
| User prompt | The per-request message, here built by a function from the URL |
| One-shot prompting | Including one example of a good answer in the prompt |
| Multi-shot prompting | Including several examples, ideally question and answer pairs |
| Counter-example | Showing what a bad answer looks like and forbidding it |
| JSON | Structured text format models know well; parsed into Python dicts with `json.loads` |
| JSON mode / response format | Requesting a JSON object, enforced during token selection |
| Structured Outputs | Later technique that forces a reply to satisfy a declared schema |
| Markdown | Lightweight formatting, basically shorthand for HTML; `##` is a level-two heading |
| Token | The unit of text the model generates one at a time |
| Inference | The generation process, scoring possible next tokens step by step |
| Probability distribution | The model's scored options for the next token, not a single answer |
| Streaming | Receiving the reply as it is generated instead of all at once |
| Chunk | One piece of a streamed reply |
| Delta | The new content inside a chunk, as opposed to the whole message |
| Display handle | The notebook object that lets you update rendered markdown in place |
| Scraper | Helper module that fetches page contents and links |
| BeautifulSoup | The popular parsing library used by the scraper |
| Relative URL | A link like `/about` that must be turned into a full https URL |
| Kernel | The Python environment the notebook runs against |
| GPT wrapper | functionality built around a model API, with business logic on top |
| Vertical AI product | A focused product for one job, like Duolingo's AI chat |
| Agentic workflow | Stitching multiple LLM calls together with code |
| Hallucination | Invented content; acceptable or not depending on the objective |
| Truncation | Cutting the prompt to a character limit to control cost |
| Notebook globals | Variables shared across cells, handy for experiments, poor for production |
| Ollama | The local model runner used in the course, also reachable via the OpenAI client library |
| Pull request | The contribution mechanism for adding your work to community-contributions |