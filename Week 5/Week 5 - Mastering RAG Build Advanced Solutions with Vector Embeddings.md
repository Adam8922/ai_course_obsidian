
Up: [[AI Engineer Core Track]]

- [[W5 D1 - RAG Fundamentals and Vector Embeddings]]
- [[W5 D2 - Chunking Chroma and Visualizing Embeddings]]
- [[W5 D3 - Building a Complete RAG Pipeline]]
- [[W5 D4 - RAG Evaluation]]
- [[W5 D5 - Advanced RAG Techniques]]

---
# Week 5 Revision: RAG from Zero to Pro

> [!abstract] One-paragraph version
> **RAG** = before the LLM answers, *retrieve* relevant text from a knowledge base and *put it in the prompt*. The "big idea" is retrieving **by meaning** (vector embeddings + vector store) instead of by exact words. Day 1 = the ideas. Day 2 = chunks, vectors, Chroma. Day 3 = full pipeline with LangChain. Day 4 = **evals** (prove it works). Day 5 = advanced techniques (semantic chunking, reranking, query rewriting, expansion) → **MRR 0.73 → 0.91**, accuracy **3.99 → 4.62**.

## Map

- [[#The week in one picture]]
- [[#Day 1 - RAG fundamentals and embeddings]]
- [[#Day 2 - Chunking, Chroma, visualizing]]
- [[#Day 3 - A complete RAG pipeline]]
- [[#Day 4 - Evaluating RAG]]
- [[#Day 5 - Advanced RAG]]
- [[#Cross-week cheat sheet]]
- [[#Gotchas and traps]]
- [[#Self-test]]

---

## The week in one picture

```mermaid
flowchart LR
    D1["Day 1<br>Ideas: small idea vs big idea"] --> D2["Day 2<br>Chunk, embed, store in Chroma"]
    D2 --> D3["Day 3<br>Full pipeline plus Gradio"]
    D3 --> D4["Day 4<br>Evals: MRR and LLM judge"]
    D4 --> D5["Day 5<br>Pro: rerank, rewrite, expand"]
```

**The one pipeline you must be able to draw from memory:**

```mermaid
flowchart TD
    subgraph ING["INGESTION - done beforehand"]
        KB["Knowledge base docs"] --> CH["Split into chunks"]
        CH --> EN1["Encoder: text to vector"]
        EN1 --> VS[("Vector store - Chroma")]
    end
    subgraph ANS["ANSWERING - at question time"]
        Q["User question"] --> EN2["SAME encoder"]
        EN2 --> QV["Question vector"]
        QV -->|"nearest vectors"| VS
        VS -->|"chunk TEXT, not vectors"| P["Prompt: instructions + context + question"]
        Q --> P
        P --> LLM["Autoregressive LLM"]
        LLM --> A["Answer"]
    end
```

> [!important] Two things people always confuse
> 1. **Encoder ≠ answering LLM.** The encoder only helps *find* text. The LLM only ever receives **natural language**, never vectors.
> 2. **Encoder ≠ vector store.** The encoder *creates* vectors. The store (Chroma) *stores and searches* them, it never creates them.

---

## Day 1 - RAG fundamentals and embeddings

### The small idea
Put relevant info in the prompt. Extends what you already did (multi-shot, tools, extra context).
- **Retrieval** = look up. **Augmented** = prompt is enriched. **Generation** = LLM writes the answer.
- Works because LLMs produce tokens consistent with their input; with the data in the prompt, they use it.
- The database of info = **knowledge base**.
- RAG vs **fine-tuning**: RAG is quick, cheap, low barrier. Fine-tuning = train the model more (harder, slower).

### Project: Insurellm
Fictional insurance-tech company. Goal: an **AI knowledge worker**, **accurate** and **low cost**. Knowledge base = 4 folders of synthetic (LLM-generated) markdown: `company / contracts / employees / products`.

> [!warning] Lesson: always check LLM-generated data
> Synthetic HR records were all gushing ("exceeds expectations") because LLMs are tuned to be positive. Fix = correct the prompt. Observe, check, correct.

### Toy RAG (keyword lookup): crucial code

```python
# knowledge base as dict: last-name / product-name -> document text
knowledge[name.lower()] = f.read()

# retrieval = exact word match
def get_relevant_context(message):
    text = "".join(ch for ch in message if ch.isalpha() or ch.isspace())
    words = text.lower().split()
    return [knowledge[word] for word in words if word in knowledge]

# build the system message = fixed prefix + retrieved context
system_message = SYSTEM_PREFIX + additional_context(message)
messages = [{"role": "system", "content": system_message}] + history + [{"role": "user", "content": message}]
```

### Why the toy is brittle

| Query | Result | Type |
|---|---|---|
| `Who is Avery?` | nothing found | **False negative** (only last names are keys) |
| `Who is Alex Lancaster?` | returns Avery Lancaster | **False positive** ("lancaster" matched) |

> [!bug] History trap when testing
> In the same chat, "Who is Avery?" still works because the **history** already contains the info. Always test RAG in a **fresh chat**.

### Two kinds of LLM

| | Autoregressive | Autoencoding |
|---|---|---|
| Also called | "LLM" | Encoder, embedding model |
| Output | **Next token**, one at a time, appended and repeated | **One output** reflecting the whole input |
| Examples | GPT, Claude, Gemini | BERT, OpenAI embeddings, all-MiniLM-L6-v2 |
| Used for | Generating text | Classification, **vectors for meaning** |

### Vectors vs tokens

> [!important] Tokens are inputs. Vectors are outputs.
> `text → tokenizer → tokens (simple numbers) → encoder model → vector (meaning)`

- **Vector embedding** = list of numbers (hundreds to thousands of dimensions) = a point in space.
- **Way 1:** close points = similar meaning, even with different words ("NY to London ticket price" ≈ "JFK to Heathrow flight cost").
- **Way 2 (word2vec):** meaning arithmetic: `king − man + woman ≈ queen`, `Paris − France + England ≈ London`.
- "Close" is measured with **cosine similarity** (compares direction, not straight-line distance).

### The big idea

```mermaid
flowchart LR
    S1["Small idea:<br>match exact words"] -->|"fails on Heathrow vs London"| B1["Big idea:<br>match by meaning using vectors"]
```

Only the **retrieval step** changes. Build prompt + call LLM stays identical.

> [!note] RAG is a hack, and that is fine
> You *guess* which chunks matter using an encoder. It is **empirical**: lots of trial and error, a "zoo of hacks".

---

## Day 2 - Chunking, Chroma, visualizing

### LangChain: pros and cons

| Good | Bad |
|---|---|
| Quick to glue LLMs, RAG, tools | Less needed now (providers share OpenAI-compatible endpoints) |
| Big enterprise adoption | Heavyweight, steep learning curve, many separate packages |
| Version **1.0** (Oct 2025) is a big overhaul | Some legacy feel (HumanMessage/AIMessage classes) |

Lighter alternative: **LiteLLM**. Ecosystem: **LangGraph** (agent graphs), **LangSmith** (observability).

### Why chunk
One vector per whole document = a question rarely matches it. One vector per **chunk** = best chance a fragment answers the question. **Chunking is trial and error, there is no single rule.**

```mermaid
flowchart LR
    D["76 docs"] --> C["413 chunks"]
    C --> E["Encoder"]
    E --> V["413 vectors"]
    V --> S["Chroma in vector_db"]
    S --> M["t-SNE 2D / 3D map"]
```

### Crucial code

```python
# load docs, tag each with its folder name
doc.metadata["doc_type"] = doc_type          # company / contracts / employees / products

# chunk
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = text_splitter.split_documents(documents)     # 76 docs -> 413 chunks (size 800 -> 532)

# encoder (swap this line to change the embedding model)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
# embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

# create vectors AND store them
vectorstore = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=db_name)

# inspect
collection = vectorstore._collection
collection.count()                                    # 413
len(collection.get(limit=1, include=["embeddings"])["embeddings"][0])   # 384 dims

# visualize: 384D -> 2D/3D
tsne = TSNE(n_components=2, random_state=42)          # n_components=3 for 3D
reduced_vectors = tsne.fit_transform(vectors)
```

- **Recursive splitter** tries: double blank line → single blank line → sentence ends/spaces.
- **Overlap** stops an answer being chopped in half at a boundary.
- **Metadata** (`doc_type`, `source`) travels with each chunk.
- Whole KB ≈ 300k chars ≈ 64k tokens (would fit a context window). **RAG is about scale**: imagine 100x bigger.

### Encoders vs vector stores

| | Encoder | Vector store |
|---|---|---|
| Job | Text → vector | Store vectors, find nearest fast |
| Creates vectors? | **Yes** | **Never** |
| Examples | text-embedding-3-small/large, Gemini Embedding, all-MiniLM-L6-v2, BERT | **Chroma**, FAISS (in-memory, Meta), Pinecone, Weaviate, Postgres, Mongo, Elasticsearch |
| Choice is about | **Which gives best results** (test it!) | Infrastructure: cost, scale, backups, security |

> [!tip] Where to spend energy
> Focus on the **encoder**. The vector store is an infra call.

### Encoder comparison (same 413 chunks)

| Encoder | Dimensions | Map result |
|---|---|---|
| all-MiniLM-L6-v2 (HF, open source) | **384** | Some separation by doc type |
| text-embedding-3-small | **1,536** | Much cleaner separation |
| text-embedding-3-large | **3,072** | Cleanest |

> [!note] More dimensions ≠ the whole story
> A better transformer captures meaning better; higher dimensionality gives it more room. Dimensions are set by the **encoder, not Chroma**. In t-SNE the **axes mean nothing**, only closeness does. The encoder never saw the doc types, yet same-type chunks clustered.

---

## Day 3 - A complete RAG pipeline

### LangChain's two key abstractions
Both respond to **`invoke`** (anything invokable = a "runnable").

| Object | Wraps | `invoke("Who is Avery?")` returns |
|---|---|---|
| **Retriever** | Chroma + embedding model | 4 `Document` chunks (no answer) |
| **LLM** (`ChatOpenAI`) | A chat model, swappable (`ChatAnthropic`, `ChatOllama`) | Generic answer, no company knowledge |

RAG = combine them.

### RAG in ~5 lines: crucial code

```python
# connect to the EXISTING db with the SAME embedding model that built it
vectorstore = Chroma(persist_directory=DB_NAME, embedding_function=embeddings)
retriever = vectorstore.as_retriever()
llm = ChatOpenAI(temperature=0, model_name=MODEL)

SYSTEM_PROMPT_TEMPLATE = """... Use the given context ... If you don't know, say so.
Context:
{context}"""

def answer_question(question, history):
    docs = retriever.invoke(question)                                   # 1 retrieve
    context = "\n\n".join(doc.page_content for doc in docs)             # 2 join chunk texts
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(context=context)      # 3 fill template
    response = llm.invoke([SystemMessage(content=system_prompt),
                           HumanMessage(content=question)])             # 4 call LLM
    return response.content                                             # 5 text out

gr.ChatInterface(answer_question).launch()       # Gradio passes (message, history)
```

Vector matching gives **fuzzy matching**: "Averi", "Markellm" typos still find the right chunks.

> [!warning] Same embedding model for ingestion AND query
> Mismatch = dimension-mismatch stack trace (e.g. 3,072 vs 384). Change the model name in **both** `ingest.py` and `answer.py`, then **re-ingest**.

### Temperature sidebar

| Temp | Next-token choice | Effect |
|---|---|---|
| 0 | Always the most probable | Most predictable (common for RAG) |
| 1 | Sampled by probability | More variety |
| up to 2 | Likes unlikely tokens | Odd/strange output |

- Temperature ≠ "creativity" (just different, sometimes odd, word choices).
- Temp 0 ≠ guaranteed reproducible (add a **random seed**, still not 100%).
- Want creativity? Use the **system prompt + examples**, not temperature.

### From notebook to modules

```mermaid
flowchart LR
    I["ingest.py"] -->|"writes vectors"| DB[("Chroma vector_db")]
    U["app.py: Gradio UI"] -->|"question + history"| A["answer.py"]
    A -->|"fetch_context"| DB
    A -->|"answer_question"| L["LLM"]
```

**Contract:** any replacement implementation just provides `fetch_context` + `answer_question` (+ consistent encoder). `k = 5` chunks in `answer.py`. Run: `uv run ingest.py`, then `uv run app.py`.

### Two hitches (and fixes)

| Problem | Why | Fix |
|---|---|---|
| Follow-up "her salary?" fails | **LLMs are stateless**, history not passed | `convert_to_messages(history)` and pass it to `llm.invoke` |
| Lookup text for retrieval | Latest message only loses the subject ("she" = who?) | **Combined question** from everything the user said |

### Limits found (whack-a-mole)

| Test | Outcome | Lesson |
|---|---|---|
| Notebook UI, "her salary?" | Wrong person (Samantha Green) | Needs history + better lookup |
| Innovator of the Year | Right person, **first name only** | A chunk can lose context (name sits at top of the doc) |
| Switch topic after Avery | "I don't know" | Combined question **drags old topics** along |

> [!quote] RAG is a conjuring trick
> It *looks* like an expert on the whole KB, but at any moment it only has a few retrieved chunks in the prompt. Fix one problem, another appears. → Day 4: measure scientifically.

---

## Day 4 - Evaluating RAG

### Why evals
RAG is a hack with **probablys everywhere**: empirical, surprise failures, whack-a-mole, "tyranny of RAG" (great ideas sometimes do nothing; throwaway ones sometimes win). Cure: **evals**. Pick a **North Star metric**, iterate until it rises.

**Chunk size dilemma**

| Too big | Too small |
|---|---|
| Many topics in one chunk, question matches poorly | Loses heading/name ("Maxine" but no "Thompson") |

### The 3-step recipe

```mermaid
flowchart LR
    G["1 Golden test set<br>150 questions"] --> R["2 Measure retrieval"]
    G --> A["3 Measure answers"]
    R --> X["Change ONE thing"]
    A --> X
    X --> RE["Re-run, compare numbers"]
    RE --> X
```

**Golden test row** (JSONL = one JSON object per line):

| Field | Example |
|---|---|
| question | Who won the prestigious IOTY award in 2023? |
| keywords | Maxine, Thompson, IOTY |
| reference_answer | Maxine Thompson won the prestigious inaugural Innovator of the Year award in 2023. |
| category | direct fact |

> [!important] The real asset is the test set
> Not the dashboard, not the framework. Use **real user questions** if possible, and keep adding (especially when you find failures) so you don't overfit. Aligning evals with **business goals** is the hard part.

### Measurement layers

| | Retrieval metrics | Answer quality | End-user feedback |
|---|---|---|---|
| Iteration speed | Fastest | Slower | Slowest |
| Closeness to business goal | Lower | Higher | Highest |
| Traceability | Easy | Harder | Hardest |

### Metrics

| Metric | Answers | Notes |
|---|---|---|
| **MRR** | How high is the **first** relevant chunk? | 1/rank, averaged. Rank 1 = 1, rank 2 = 1/2, rank 3 = 1/3. **Focus on this one.** |
| **nDCG** | How well are **all** relevant chunks pushed to the top? | Log discount, normalized so perfect = 1 |
| **Keyword coverage** | % of expected keywords found in retrieved chunks | Recall-style |
| **Recall@K** | Relevant chunks found in top K ÷ total relevant | Slide version was really **Hit Rate** |
| **Precision** | % of retrieved chunks that are relevant | Less important for RAG |

> [!note] Recall beats precision in RAG
> LLMs tolerate some irrelevant text as long as the relevant text is also there.

### Test categories (7)
direct fact (70), temporal (20), spanning (20), comparative, numerical, relationship, holistic.
**Hardest = spanning, holistic, relationship** (answer not in one chunk). Numerical did best in baseline.

### Crucial code

```python
class TestQuestion(BaseModel):                    # Pydantic = schema as a Python class
    question: str; keywords: list[str]; reference_answer: str; category: str

tests = test.load_tests()                         # 150 TestQuestion objects

evaluate_retrieval(example)                       # MRR, nDCG, keyword coverage - no LLM call, fast
eval, answer, chunks = evaluate_answer(example)   # runs RAG + LLM judge

class AnswerEval(BaseModel):                      # judge's STRUCTURED OUTPUT
    feedback: str; accuracy: int; completeness: int; relevance: int

response = completion(model=JUDGE, messages=messages, response_format=AnswerEval)
```

### LLM as a judge

| Dimension | Asks |
|---|---|
| **accuracy** | Is it right? |
| **completeness** | Is all the needed info there? ("Maxine" alone is not complete) |
| **relevance** | Is everything in it relevant? (penalizes extra waffle) |

Judge prompt says: *only give 5/5 for perfect answers.* **Structured outputs** = force JSON matching a Pydantic class via `response_format`. Use a stronger judge if you can; **keep the judge constant** across experiments.

### Baseline and experiments

**Baseline:** MRR **0.7298**, nDCG 0.7387, keyword coverage 83.8%, accuracy **3.99**, completeness 3.85, relevance 4.57.

> [!important] Change one thing at a time, keep the context budget equal
> Smaller chunk ⇒ raise K so chunk size × K ≈ 5,000 chars.

| Experiment | Setup | Vectors | MRR |
|---|---|---|---|
| Baseline | 1000 chars, K=5, MiniLM | ~400 | 0.7298 |
| Bigger chunks | 1667, K=3 | ~235 | 0.7475 |
| Markdown splitter | MarkdownTextSplitter, K=3 | 109 | 0.738 |
| **Smaller chunks** | **500, K=10** | 970 | **0.7604** |
| OpenAI small embeddings | on the 500 setup | 970 | 0.7849 |
| **OpenAI large embeddings** | on the 500 setup | 970 | **0.7903** |

Surprises: fancier splitter did **not** beat smaller chunks; the biggest encoder won.

**Start → end (Day 4):** MRR 0.7298 → 0.7903 · keyword coverage 83.8% → 92.5% · accuracy 3.99 → 4.21 · completeness 3.85 → 4.05 · relevance 4.57 → 4.71.

> [!warning] Workflow gotchas
> After editing `ingest.py` → run `uv run ingest.py` → **restart** the evaluator app (otherwise stale vectors). OpenAI embeddings: create the object **after** `load_dotenv`.

---

## Day 5 - Advanced RAG

> [!important] Theme
> Every technique is an **experiment, not an architecture**. "Which technique applies to me?" has no answer in advance. Pick one with a **hypothesis** about a specific failure, then **measure**.

### The 10 techniques

| # | Technique | Idea | Built? |
|---|---|---|---|
| 1 | Chunking R&D | Try splitters/params | reused |
| 2 | Encoder selection | Best embedding model on *your* test set | reused |
| 3 | **Prompt work** | Strong fixed context (company info, date, history) | yes |
| 4 | **Document pre-processing** (+ semantic chunking) | LLM rewrites/splits docs before storing | yes |
| 5 | **Query rewriting** | LLM rewrites question (with history) for search | yes |
| 6 | **Query expansion** | Search with several queries | yes |
| 7 | **Reranking** | LLM reorders retrieved chunks | yes |
| 8 | **Hierarchical RAG** | Summary layers for questions spanning many docs | challenge |
| 9 | **GraphRAG** | Pull in related chunks (1-2 hops) via metadata/graph DB | no |
| 10 | **Agentic RAG** | LLM with tools decides how to retrieve, loops | challenge |

```mermaid
flowchart LR
    subgraph INGEST["Before the store"]
        D["Docs"] --> P["4 Pre-process + semantic chunk"] --> E["2 Encoder"] --> V[("Vector store")]
    end
    subgraph QUERY["At question time"]
        Q["Question"] --> R["5 Rewrite"] --> X["6 Expand"] --> S["Vector search"] --> RR["7 Rerank"] --> L["LLM with prompt from 3"]
    end
    V --> S
```

**Side notes:** images → caption with a model then embed the text. PDFs/Word → convert to markdown with **ordinary Python libraries**, *not* an LLM (that's abuse of an LLM). Agentic RAG is powerful but less repeatable.

> [!quote] "RAG is dead?" No.
> Big context windows don't remove the need to cut irrelevant context (and KBs can be far bigger). Agents that search data are just **RAG by another name**.

### Lab: no LangChain, native code

**Data classes (structured outputs):**

```python
class Chunk(BaseModel):
    headline: str       # short heading likely to be surfaced in a query
    summary: str        # few sentences answering common questions
    original_text: str  # exact original text

    def as_result(self, document):   # embedded text = headline + summary + original
        return Result(page_content=self.headline + "\n\n" + self.summary + "\n\n" + self.original_text,
                      metadata={"source": document["source"], "type": document["type"]})

class Chunks(BaseModel):
    chunks: list[Chunk]
```

**Step 1-3 pipeline:**

```mermaid
flowchart LR
    A["Fetch docs"] --> B["LLM splits each doc into chunks"]
    B --> C["headline + summary + original text"]
    C --> D["Embed"]
    D --> E["Chroma"]
    E --> F["t-SNE sanity check"]
```

```python
# LLM-based semantic chunking
how_many = (len(document["text"]) // AVERAGE_CHUNK_SIZE) + 1   # hint, else LLM makes only 2-3 chunks
# prompt asks: cover ENTIRE doc, ~25% overlap, headline + summary + original text

response = completion(model=MODEL, messages=messages, response_format=Chunks)   # structured output
doc_as_chunks = Chunks.model_validate_json(response.choices[0].message.content).chunks

# embed with OpenAI, store with raw Chroma (encoder and DB now clearly SEPARATE steps)
chroma = PersistentClient(path=DB_NAME)
emb = openai.embeddings.create(model=embedding_model, input=texts).data
collection.add(ids=ids, embeddings=vectors, documents=texts, metadatas=metas)
```

Result: ~400 chunks, clean clusters. Always **visualize** to sanity-check.

**Retrieval + reranking:**

```python
def fetch_context_unranked(question):
    query = openai.embeddings.create(model=embedding_model, input=[question]).data[0].embedding
    results = collection.query(query_embeddings=[query], n_results=RETRIEVAL_K)
    ...

class RankOrder(BaseModel):
    order: list[int]       # chunk ids, most to least relevant

# rerank: LLM only orders chunks (does NOT answer); IDs start at 1
order = RankOrder.model_validate_json(reply).order
return [chunks[i - 1] for i in order]
```

> [!success] The Manchester test
> "Who went to Manchester University?" The answer was buried in Jessica Liu's HR record. Day 3 pipeline: "I don't know". Semantic chunks: found at index **4** (fifth). After **reranking**: index **0**.

**Query rewriting:**

```python
def rewrite_query(question, history=[]):
    # prompt: "respond ONLY with a VERY short, specific knowledge-base query; don't mention company name"
    ...
```

> [!bug] Rewriting can backfire
> The rewriter likes to add the company name ("Who from Insurellm..."), diluting the search with generic docs. Prompt tuning only reduces it.

**Fix = query expansion (in the production module):**

```mermaid
flowchart TD
    Q["Original question"] --> RW["Rewrite query"]
    Q --> F1["Fetch 20 for ORIGINAL"]
    RW --> F2["Fetch 20 for REWRITTEN"]
    F1 --> MG["Merge + drop duplicates"]
    F2 --> MG
    MG --> RR["Rerank against the ORIGINAL question"]
    Q --> RR
    RR --> TOP["Keep top 10"]
    TOP --> ANS["Answer"]
```

Original keeps details, rewritten adds recall, reranker sorts it. Then **truncate** to the top 10 so junk doesn't reach the final LLM. Next experiment: rewriter returns **N** queries.

**Final answer function (tiny, no LangChain):**

```python
def answer_question(question, history=[]):
    chunks = fetch_context(question)                       # rewrite + expand + rerank + truncate
    messages = make_rag_messages(question, history, chunks)  # system prompt (with sources) + history + question
    response = completion(model=MODEL, messages=messages)
    return response.choices[0].message.content, chunks
```

System prompt tip: tell the model it **will be evaluated on accuracy, relevance and completeness** (repetition in prompts is fine).

### Production touches
- **Drop-in package** `pro_implementation` with the **same function signatures** → UI and evaluator work by changing `implementation` to `pro_implementation` (4 characters), so the comparison stays fair.
- **tenacity** = retry with **exponential backoff** (rate limits).
- **Multiprocessing Pool** for ingestion (~10x faster, ~1m20s vs ~10 min). Too many workers → rate-limit errors, so start with ~3.
- Cost: roughly $0.50 per full run.

### Final results

| Metric | Start (Day 4 baseline) | Advanced RAG |
|---|---|---|
| **MRR** | 0.7298 | **0.9116** |
| nDCG | 0.7387 | **0.9025** |
| Keyword coverage | 83.8% | **96%** |
| **Accuracy** | 3.99 | **4.62** |
| Completeness | 3.85 | **4.35** |
| Relevance | 4.57 | **4.84** |

Still weak: **holistic** questions (→ hierarchical RAG), and numerical dipped.

### Challenges
1. **Mandatory:** beat the lecturer's numbers (more expansion queries, other chunking, prompt changes, hierarchical RAG, other LLMs/encoders).
2. **Agentic RAG:** beginner = add a keyword/file-search **tool**; proper = LLM with vector-lookup tool + **evaluator loop** that retries until top marks.
3. **Stretch:** build a **private knowledge worker** over your own files with open-source models, and visualize your vector store.

---

## Cross-week cheat sheet

### Progress of the RAG system

```mermaid
flowchart TD
    A["Day 1: dict keyword lookup<br>brittle"] --> B["Day 2: chunks + vectors in Chroma"]
    B --> C["Day 3: retriever + LLM, history, combined question"]
    C --> D["Day 4: evals, tuned chunk size and encoder<br>MRR 0.73 to 0.79"]
    D --> E["Day 5: LLM chunking, rewrite, expand, rerank<br>MRR 0.91"]
```

### Numbers to remember

| Item | Value |
|---|---|
| Knowledge base | 76 files, ~300k chars, ~64k tokens |
| Chunks (1000/200 splitter) | 413 (size 800 → 532, size 500 → 970) |
| Dimensions | MiniLM **384** · 3-small **1,536** · 3-large **3,072** |
| Golden test set | 150 questions, 7 categories |
| Baseline | MRR 0.7298 · accuracy 3.99 |
| Best Day 4 | MRR 0.7903 · accuracy 4.21 |
| Advanced (Day 5) | MRR 0.9116 · accuracy 4.62 |

### Concept quick reference

| Term | One-liner |
|---|---|
| RAG | Retrieve relevant chunks, put in prompt, LLM answers |
| Embedding / vector | List of numbers; nearby = similar meaning |
| Cosine similarity | Direction-based closeness measure |
| Chunk / overlap | Document fragment / shared text between neighbours |
| Vector store | Fast nearest-vector search (Chroma) |
| `invoke` | Common LangChain call on retriever, LLM, tools |
| Stateless LLM | Must pass history every call |
| Temperature | 0 = most likely token; not "creativity" |
| Golden set | Questions + keywords + reference answers |
| MRR | Mean of 1/rank of first relevant chunk |
| LLM judge | LLM scores answer vs reference (accuracy, completeness, relevance) |
| Structured outputs | `response_format=PydanticClass` forces JSON schema |
| Semantic chunking | LLM splits by meaning, adds headline + summary |
| Reranking | LLM reorders retrieved chunks |
| Query rewriting / expansion | Better search query / several queries |
| Hierarchical RAG | Summary layers for cross-document questions |
| GraphRAG | Follow related chunks via relationships |
| Agentic RAG | LLM + tools decides how to retrieve |

---

## Gotchas and traps

- [ ] **Same encoder** for ingestion and queries, or you get a dimension error. Change the model in **both** files and **re-ingest**.
- [ ] **Test in a fresh chat**, history can hide retrieval failures.
- [ ] LLMs are **stateless**: pass history; decide what text to use for the lookup.
- [ ] Encoder creates vectors; **Chroma just stores** them. The dimension count belongs to the encoder.
- [ ] t-SNE axes are meaningless; only closeness matters.
- [ ] **Change one variable at a time**; keep context budget constant (chunk size × K).
- [ ] Restart the evaluator after re-ingesting.
- [ ] Don't change the **judge** model mid-comparison.
- [ ] A fancier splitter (markdown) is **not automatically better**.
- [ ] Query rewriting can add noise → use **expansion** and rerank against the **original** question.
- [ ] Spanning / holistic / relationship questions are RAG's Achilles heel.
- [ ] Never use an LLM to convert PDF → markdown; use normal libraries.
- [ ] Results vary a little run to run (LLM parts); don't cherry-pick.

---

## Self-test

> [!question]- What is the "small idea" of RAG?
> Look up relevant info in a knowledge base and put it in the prompt so the LLM can answer with expertise.

> [!question]- Why is keyword lookup brittle? Give both failure types.
> False negatives (first name finds nothing) and false positives ("Alex Lancaster" returns Avery's record).

> [!question]- Autoregressive vs autoencoding LLM?
> Autoregressive predicts the next token one at a time; autoencoding maps a whole input to one output (e.g. a vector).

> [!question]- What does the answering LLM receive: vectors or text?
> **Natural-language text** (question + retrieved chunks). Vectors are only used for the search.

> [!question]- Encoder vs vector store, which creates vectors and which should you spend effort on?
> The encoder creates them and deserves the experimentation; the store is an infrastructure choice.

> [!question]- Why chunk, and why overlap?
> A question usually matches a fragment, not a whole doc; overlap avoids splitting an answer in half.

> [!question]- What happens if the query embedding model differs from the ingestion model?
> Dimension mismatch error; use the same model and re-ingest after changing.

> [!question]- Why isn't temperature "creativity"?
> It only changes how the next token is sampled (0 = most likely); for creativity use prompting. Even temp 0 is not fully reproducible.

> [!question]- Why did "Who won Innovator of the Year?" answer only "Maxine"?
> The chunk with the award lacked the full name, which sits at the top of the HR doc (chunking loses context).

> [!question]- Define MRR with an example.
> Average of 1/rank of the first relevant chunk. First hit at rank 1 → 1, at rank 2 → 0.5, at rank 3 → 0.33.

> [!question]- Recall@K vs Hit Rate?
> Recall@K = relevant chunks found in top K ÷ total relevant. Hit Rate = share of tests with at least one relevant chunk in top K.

> [!question]- What three things does the LLM judge score?
> Accuracy, completeness, relevance (plus written feedback), returned as structured output.

> [!question]- Which chunk setting won on Day 4, and which encoder?
> 500-char chunks with K=10, and text-embedding-3-large (MRR 0.7903).

> [!question]- What does semantic chunking produce per chunk?
> A headline, a summary and the exact original text, embedded together.

> [!question]- Why retrieve 20 chunks but keep only 10?
> Retrieve generously for recall, let the reranker sort them, then truncate so junk doesn't pollute the final prompt.

> [!question]- Why can query rewriting hurt, and what is the fix?
> It adds noise (e.g. the company name) that dilutes the search. Fix: query expansion, merge original + rewritten results, dedupe, rerank against the original question.

> [!question]- Which question types are RAG's Achilles heel, and which technique targets them?
> Spanning and holistic questions; hierarchical RAG (summary layers) is the proposed fix.

> [!question]- Is RAG dead?
> No. Bigger context windows don't remove the need to select relevant context, and agents that search data are still doing RAG.

---

> [!success] End-of-week to-do
> - [ ] Re-run the evaluator and note your own MRR / accuracy
> - [ ] Beat MRR 0.91 and accuracy 4.62 (mandatory challenge)
> - [ ] Try N-query expansion and a hierarchical summary doc
> - [ ] Stretch: private knowledge worker over your own files
