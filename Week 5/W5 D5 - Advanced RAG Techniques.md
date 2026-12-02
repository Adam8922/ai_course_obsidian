---
title: "RAG Day 5 Explained: Going Pro with Advanced RAG"
aliases:
  - RAG Day 5
  - Week 5 Day 5
  - Advanced RAG
  - Pro Day
tags:
  - ai-course
  - week-5
  - day-5
  - rag
  - advanced-rag
  - reranking
  - query-rewriting
  - semantic-chunking
  - evals
lab: https://colab.research.google.com/drive/1R3LMZMtZEoVhvFlEE84aEolOCre_qBHs#scrollTo=7e9f5f1d
---

# RAG Day 5 Explained: Going Pro with Advanced RAG

> [!summary]
> Day 5 upgrades a basic RAG pipeline into an advanced one. The lecturer walks through ten RAG techniques (and insists they are experiments, not magic), then builds document pre-processing with semantic chunking, reranking and query rewriting without LangChain, adds query expansion in a production-style module, and proves the gain with evals: MRR goes from 0.73 to 0.91 and judged accuracy from 3.99 to 4.62.

## Map of this note

- [[#1. What today is]]
- [[#2. Metrics refresher: how we will judge today's work]]
- [[#3. The zoo of advanced RAG techniques]]
- [[#4. Lab: advanced RAG without LangChain]]
  - [[#4.1 Setup and goals]]
  - [[#4.2 Result and Chunk: the data classes]]
  - [[#4.3 Step 1: fetch the documents]]
  - [[#4.4 Step 2: let an LLM make the chunks]]
  - [[#4.5 Step 3: save the embeddings in Chroma]]
  - [[#4.6 Visualize the vector store]]
  - [[#4.7 Reranking]]
  - [[#4.8 The Manchester trap]]
  - [[#4.9 Fetch context, system prompt and messages]]
  - [[#4.10 Query rewriting]]
  - [[#4.11 The full answer_question function]]
  - [[#4.12 Failure case: when query rewriting hurts]]
- [[#5. From notebook to production modules]]
- [[#6. Moment of truth: the chat UI]]
- [[#7. Moment of truth: the evaluation]]
- [[#8. The challenges and the end-of-week assignment]]
- [[#9. Key takeaways]]
- [[#10. What comes next]]
- [[#11. Glossary]]

---

## 1. What today is

The lecturer calls today "pro day" and "expert day": the day RAG gets real. The goals:

- Learn a set of advanced RAG techniques that squeeze more value out of retrieval and give better outcomes.
- Experiment hands-on with pre-processing, reranking and a few other techniques.
- Build the whole thing natively, with no LangChain, to see that it takes only a little more code and gives you maximum flexibility.
- Deliver an advanced RAG pipeline with provably strong results, where "provably" means measured with the same evals as before.

> [!important]
> The theme of the day is that every technique is an experiment. You do not pick one because a blog post says so; you pick it because your metrics improve.

---

## 2. Metrics refresher: how we will judge today's work

Before going pro, the lecturer re-explains the two ideas everything else rests on.

### 2.1 RAG in one picture

The user asks a question. Instead of sending it straight to the LLM, we look it up in a knowledge base first. The lookup is a fuzzy search: an embedding model (also called an encoder) turns the question into a vector, and we find documents whose vectors sit close to it. Documents are broken into chunks beforehand, each chunk likely to match a question. The most relevant chunks are pushed into the prompt, and the LLM answers.

```mermaid
flowchart LR
    Q["User question"] --> E["Encoder turns question into a vector"]
    KB["Documents split into chunks, stored as vectors"] --> S["Find chunks with nearby vectors"]
    E --> S
    S --> P["Put the top chunks into the prompt"]
    P --> A["LLM writes the answer"]
```

### 2.2 Why evals matter

Working with LLMs can feel like voodoo: guesswork and hand-waving. The way to make it scientific is robust metrics plus experiments. The recipe the lecturer repeats:

1. Curate a perfect test set of golden questions with reference answers.
2. Measure how well you retrieve documents (retrieval metrics).
3. Measure the quality of the answers themselves, using an LLM as a judge.
4. Change one thing, re-run, compare.

### 2.3 The metrics

| Metric | What it measures | The lecturer's explanation |
|---|---|---|
| **MRR** (mean reciprocal rank) | Where the first relevant chunk lands | If the first chunk is always a hit, MRR is 1. Second place scores 1/2, third 1/3, fourth 1/4, averaged over all tests. The go-to metric: tangible and easy to explain. |
| **nDCG** (normalized discounted cumulative gain) | How well good chunks are distributed among those you surfaced | Say you surface ten chunks and three are good. If they sit at positions 1, 2 and 3, nDCG is 1. The further down they sit, the lower the score, with a log in the denominator so the penalty is gentle. "Normalized" means you divide by the best possible score, so a perfect result is always 1. |
| **Recall** | How often a hit appears in the top k | Run 100 tests; if in 50 of them something in the top 3 is a hit, recall is 50 percent. It is about the proportion of tests. |
| **Precision** | How many of the k retrieved chunks are good | It is about the chunks themselves, and it penalizes you for surfacing irrelevant content. |
| **Keyword coverage** | How often important keywords show up in what you retrieve | A similar concept to recall, and great for the kind of testing done in this course. |
| **LLM as a judge** | Quality of the final answers | Another LLM scores each answer. Done the day before; used again today. |

> [!note]
> In RAG, recall matters more than precision. LLMs do not mind much if you hand them some irrelevant text as long as the relevant text is also there. It is still better not to waste context window on junk, but that is the lesser concern.

---

## 3. The zoo of advanced RAG techniques

### 3.1 A cottage industry, or "pseudoscience"

As RAG took off, a cottage industry of techniques appeared, with lots of scientific-sounding names. The lecturer sees them as formalized versions of something very hacky and experimental: try this, try that, work around the whack-a-mole where fixing one failure exposes another.

Students often ask which technique applies to them. The lecturer says plainly that this is a bad question, because there are no magic answers. Different data sets and business cases do better with different techniques.

> [!important]
> The only answer is: set your metrics, set your evals, run experiments, and find out. There is no shortcut for experiments. These are not real architectures; they are things to try.

The lecturer also recommends working in an informed way. Usually something is going wrong (a bad answer). You pick a technique with a hypothesis about why it will fix that problem, then measure.

### 3.2 The ten techniques at a glance

| # | Technique | One-line idea | Acts on | Built today? |
|---|---|---|---|---|
| 1 | Chunking R&D | Try different splitters and parameters | Ingest | Reused from the day before (chunk size) and extended with LLM chunking |
| 2 | Encoder selection | Pick the best embedding model for your test set | Ingest and query | Reused from the day before |
| 3 | Prompt work | Strong fixed context and instructions | Final prompt | Yes (system prompt) |
| 4 | Document pre-processing | Rewrite documents before storing them (includes semantic chunking) | Ingest | Yes |
| 5 | Query rewriting | Rewrite the question before searching | Query | Yes |
| 6 | Query expansion | Search with several queries, not one | Query | Yes (in the module) |
| 7 | Reranking | Have an LLM reorder retrieved chunks | After retrieval | Yes |
| 8 | Hierarchical RAG | Add summary layers for questions that span many documents | Ingest and query | No (a challenge) |
| 9 | GraphRAG | Pull in related chunks via relationships | Retrieval | No |
| 10 | Agentic RAG | Let an LLM decide how to retrieve, with tools | Whole flow | No (a challenge) |

```mermaid
flowchart LR
    subgraph INGEST["Before the vector store"]
        D["Documents"] --> P["4. Pre-process and semantic chunk"]
        P --> C["1. Chunking experiments"]
        C --> E["2. Encoder choice"]
        E --> V["Vector store"]
        H["8. Hierarchical summary documents"] --> V
    end
    subgraph QUERY["At question time"]
        Q["User question"] --> R["5. Query rewriting"]
        R --> X["6. Query expansion"]
        X --> S["Vector search"]
        S --> G["9. Follow related chunks"]
        G --> RR["7. Reranking"]
        RR --> L["LLM answer using the prompt from 3"]
    end
    V --> S
    A["10. Agent decides which steps to run, and in what order"] -.-> QUERY
```

### 3.3 Technique 1: chunking R&D

Experiment with different chunking strategies. LangChain, for example, ships many text splitters (also called chunkers) with different parameters. Changing which splitter you use, and tuning its parameters, is a terrific thing to try.

Do it with a hypothesis: find a problem with your RAG process, change the chunking to fix it, and measure.

### 3.4 Technique 2: encoder selection

Choose the best encoder model based on your test set and your business objective. The lecturer adds two practical sub-topics.

**Images in the knowledge base**

- Some encoders map images and text into one consistent vector space; you will find them in the sentence-transformers documentation and on Hugging Face.
- The lecturer finds them hit and miss.
- The "boring" alternative: first use a model to write a caption for the image, phrased so a question is likely to match it, then vectorize that text.
- It depends on the use case, and the lecturer says not to trust his opinion: try it and see.

**PDFs and Word documents**

- Some models claim to encode PDFs directly, but the lecturer does not recommend it: a PDF is a binary object not designed for that.
- Instead, convert the PDF to markdown (models have seen plenty of markdown) and vectorize that.
- Do not use an LLM to convert PDF to markdown. That is "a horrible abuse" of LLMs.
- Use ordinary Python: plenty of libraries parse PDFs. Converting between file formats is a solved problem, and you do not need artificial intelligence for it.
- After converting with software, you may then run the text through an LLM to make it better for querying, and vectorize that.

### 3.5 Technique 3: working on your prompts

It sounds too obvious to be called advanced, but it makes a big difference and people forget it while chasing complicated approaches.

- RAG is about providing relevant context. Some context is static and can go into every prompt: basic information about the company, for instance.
- Spending a few hundred extra tokens each time is not a material cost if it gives you good context.
- Build a good fixed context, include things like the current date, relevant context and conversation history, and work on all of it properly.

### 3.6 Technique 4: document pre-processing (and semantic chunking)

Before putting documents into the vector store, rewrite them so they suit the store.

Example from the lecturer: a table of ticket prices between locations is just numbers. Vectorized as is, it matches questions poorly. If an LLM first rewrites it as text formatted for querying, the vector will match real questions.

**Semantic chunking** is chunking by meaning rather than by arbitrary breaks. The document is divided into chunks that reflect, say, the different stages of someone's career or the different facets of a product. LangChain's experimental package has a semantic chunker, but the easier route is to do it as part of pre-processing: pass the document to an LLM, ask for meaningful chunks so that each question relates to one or two chunks, and have it rewrite them in the best form for a knowledge base.

Techniques 1 and 4 combined are a "pro technique", sometimes called document rewriting. This is what the lab builds.

### 3.7 Technique 5: query rewriting

The flip side of document pre-processing, also called query pre-processing. The user's question may not be ideal for a lookup. It may be a follow-up that only makes sense with the earlier conversation. Combining the two cleverly is hard to do with code but easy for an LLM.

Call an LLM: "The user has asked this question; rewrite it to be most suitable for querying a knowledge base", and pass in the history so it can reflect the context. Document pre-processing and query rewriting are, in the lecturer's words, a powerful pair.

### 3.8 Technique 6: query expansion

Do not ask the model to write one query; ask it for several. For example, three different RAG queries, collecting similar documents for each. Super common.

### 3.9 Technique 7: reranking

After retrieval (especially with query expansion) you may hold many chunks: k per query times n queries. Reranking reorders them from most to least relevant to the question.

The LLM is told it is not responsible for answering; someone else will do that. Its only job is to order the chunks. Afterwards you can chop off the least important ones before sending the rest to the LLM that writes the answer. This avoids polluting the context with tons of chunks and is "super popular".

### 3.10 Technique 8: hierarchical RAG

RAG's Achilles heel is questions that span many documents. A pretty simple hack: summarize your knowledge base at several levels of roll-up, such as a summary of all products and a summary of all employees. At question time, search the summaries first for coarse-grained information, then drill down to the fine-grained chunks.

Example from the lecturer: an employee summary document listing every employee and salary lets the system answer "how many employees earn under X?". Without it, the answer would need chunks from a huge part of the knowledge base, which is impossible.

> [!warning]
> It is hand-wavy and hacky. You roll up in one way, but someone may ask something that cuts across it, such as "how many documents start with the letter A?". It is always whack-a-mole: a question spans documents, you have no answer, so you invent a new summary document to slip in.

### 3.11 Technique 9: GraphRAG

It sounds fancy but the idea is simple: documents and chunks are often related to each other. An employee has a boss, who is another employee. If your chunk metadata records related chunks (other chunks in the same document, the boss's chunk, and so on), then when you retrieve one chunk you can also put its related chunks, one or two hops away, into the context.

Taking it further, graph databases such as Neo4j store information as nodes with edges. You find the chunk closest to the vector, then include its neighbors in the graph.

> [!note]
> It is trendy but tends to work well only in specific situations with many relationships in the data. The lecturer argues that most of the time metadata can handle it, so the need for a graph database is not huge. One to watch and potentially experiment with.

### 3.12 Technique 10: agentic RAG

The classic flow (question, vector lookup, stuff into context, call the LLM) is described as "a bit 2024". The agentic way is to let the LLM make decisions. Call an LLM and give it tools, such as:

- a vector lookup based on a query,
- a SQL tool to run SQL on a database,
- a string lookup across the files,
- an API call, for example for ticket prices.

Then say: here is a user question, go and figure it out. It can come up with its own queries, make lookups, and loop until it is satisfied.

In large part this is the same as the earlier steps (query rewriting, query expansion, reranking), but the LLM decides which to run and in which order, and it can keep going if results are poor.

| Upside | Downside |
|---|---|
| Can answer questions that fixed pipelines cannot, because it keeps working until it stops making tool calls | Less predictable and harder to repeat |
| Flexible, many retrieval tools possible | You can put metrics around it, but it may do well today and badly tomorrow: weaker repeatability and robustness, as with most autonomous approaches |

The lecturer points to his agentic course for more, including a graph-based memory alongside a vector-based memory in its last week.

### 3.13 "RAG is dead"? Long live RAG

The lecturer addresses the meme from two directions.

1. **"Context windows are so big now that you can put the whole knowledge base in."** The lecturer calls that nonsense. Knowledge bases can be far bigger (week eight has a monstrously large one). Running many LLM calls over it and another to judge would be inefficient. A vector search alone could throw out 90 percent easily. However big windows get, removing irrelevant context stays important.
2. **"Agents have replaced it."** An agent that digs into the data using any of these techniques is just RAG by another name. It is still vector- or encoder-based retrieval (or a graph database) used to augment generation. It is still retrieval augmented generation.

His verdict: "Long live RAG."

---

## 4. Lab: advanced RAG without LangChain

*Outputs below are abbreviated, and the wording of model replies varies from run to run.*

The plan: build the pro version of the pipeline natively, then (in section 5) copy the lab's logic into a pro version of the `implementation` folder, which has `ingest.py` and `answer.py`.

### 4.1 Setup and goals

The notebook opens with four goals:

1. No LangChain. Native code for maximum flexibility.
2. Use an LLM to divide documents into chunks in a sensible way.
3. Use the best chunk size and encoder from the day before.
4. Also have the LLM rewrite chunks in the way that is most useful (document pre-processing).

```python
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from chromadb import PersistentClient
from dotenv import load_dotenv
from litellm import completion
from openai import OpenAI
from pydantic import BaseModel, Field
from sklearn.manifold import TSNE
from tqdm import tqdm


load_dotenv(override=True)

MODEL = "openai/gpt-6-luna"

DB_NAME = "preprocessed_db"
collection_name = "docs"
embedding_model = "text-embedding-3-large"
KNOWLEDGE_BASE_PATH = Path("knowledge-base")
AVERAGE_CHUNK_SIZE = 500

openai = OpenAI()
```

Step by step:

1. **Imports.** There is not a single LangChain import. Chroma is used directly: `chromadb` and its one class `PersistentClient`, which is a saved database on disk. LiteLLM's `completion` makes the LLM calls. Pydantic defines structured objects. `tqdm` gives progress bars. NumPy, scikit-learn's `TSNE` and Plotly are for visualization.
2. **`load_dotenv(override=True)`** loads your keys from the environment file.
3. **Constants.** `MODEL` is the LLM used for chunking, reranking, rewriting and answering. `DB_NAME` and `collection_name` name the Chroma database and its collection. `embedding_model` is the encoder. `KNOWLEDGE_BASE_PATH` is the folder of documents. `AVERAGE_CHUNK_SIZE` is the target chunk size, set to 500 (the best from the day before).
4. **`openai = OpenAI()`** creates the client used for embeddings.

> [!tip]
> Cost. Across a couple of full runs the lecturer spent about half a dollar; running it several times could reach a dollar. That is cheap but meaningful. It is entirely optional: you can use open-source models throughout, and guide 9 explains how. You can also swap the embedding model for an open-source one.

### 4.2 Result and Chunk: the data classes

```python
# Inspired by LangChain's Document - let's have something similar
class Result(BaseModel):
    page_content: str
    metadata: dict
```

`Result` mimics LangChain's `Document`, with the same two fields. The lecturer deliberately avoids the name `Document` to prevent confusion between "theirs" and "mine". Because the fields match, everything else (including the eval code) can stay exactly the same.

```python
# A class to perfectly represent a chunk
class Chunk(BaseModel):
    headline: str = Field(
        description=(
            "A brief heading for this chunk, typically a few words, "
            "that is most likely to be surfaced in a query"
        )
    )
    summary: str = Field(
        description=(
            "A few sentences summarizing the content of this chunk "
            "to answer common questions"
        )
    )
    original_text: str = Field(
        description=(
            "The original text of this chunk from the provided document, "
            "exactly as is, not changed in any way"
        )
    )

    def as_result(self, document):
        metadata = {"source": document["source"], "type": document["type"]}
        return Result(
            page_content=(
                self.headline + "\n\n" + self.summary + "\n\n" + self.original_text
            ),
            metadata=metadata,
        )


class Chunks(BaseModel):
    chunks: list[Chunk]
```

Step by step:

1. `Chunk` is a Pydantic `BaseModel`, a class that represents an object in a structured, meaningful way. It has three fields: a **headline** (a short heading), a **summary** (a few sentences) and the **original text** (kept exactly as in the document).
2. Each `Field(description=...)` explains the field to the LLM. These descriptions steer what the model writes.
3. `as_result` converts a chunk into a `Result`. The text that will be embedded is the headline, then the summary, then the original text, joined by blank lines. The metadata records the source file and the document type.
4. `Chunks` is just a list of `Chunk`. It will be the schema the LLM must respond with.

### 4.3 Step 1: fetch the documents

The notebook splits the job into three steps:

1. Fetch documents from the knowledge base, like LangChain did.
2. Call an LLM to turn documents into chunks.
3. Store the chunks in Chroma.

```python
def fetch_documents():
    """A homemade version of the LangChain DirectoryLoader"""

    documents = []

    for folder in KNOWLEDGE_BASE_PATH.iterdir():
        doc_type = folder.name
        for file in folder.rglob("*.md"):
            with open(file, "r", encoding="utf-8") as f:
                documents.append(
                    {
                        "type": doc_type,
                        "source": file.as_posix(),
                        "text": f.read(),
                    }
                )

    print(f"Loaded {len(documents)} documents")
    return documents
```

```python
documents = fetch_documents()
```

**Output:** `Loaded 76 documents`

Step by step:

1. Loop over each folder inside the knowledge base. The folder name becomes the document type.
2. Inside each folder, search recursively for every `.md` file.
3. Read each file and store a dictionary with its type, its source path and its text.
4. Print and return the list.

The lecturer notes it is slightly shorter than the LangChain `DirectoryLoader` version (you can open them side by side to check) and says LangChain's real power is not in loading but in its splitters and everything else around them. Here we make our own splitting.

### 4.4 Step 2: let an LLM make the chunks

```python
def make_prompt(document):
    how_many = (len(document["text"]) // AVERAGE_CHUNK_SIZE) + 1
    return f"""
You take a document and you split the document into overlapping chunks for a KnowledgeBase.

The document is from the shared drive of a company called Insurellm.
The document is of type: {document["type"]}
The document has been retrieved from: {document["source"]}

A chatbot will use these chunks to answer questions about the company.
You should divide up the document as you see fit, being sure that the entire document is returned in the chunks - don't leave anything out.
This document should probably be split into {how_many} chunks, but you can have more or less as appropriate.
There should be overlap between the chunks as appropriate; typically about 25% overlap or about 50 words, so you have the same text in multiple chunks for best retrieval results.

For each chunk, you should provide a headline, a summary, and the original text of the chunk.
Together your chunks should represent the entire document with overlap.

Here is the document:

{document["text"]}

Respond with the chunks.
"""
```

Step by step:

1. `how_many` is a hint for the number of chunks: the document length divided by the average chunk size, plus one.
2. The prompt tells the LLM it is splitting a document into **overlapping** chunks for a knowledge base, names the company (Insurellm), and passes the document type and source.
3. It explains the purpose (a chatbot will answer questions with these chunks), demands the **entire** document be covered with nothing left out, and asks for about 25 percent overlap (roughly 50 words) so the same text appears in several chunks.
4. Each chunk must have a headline, a summary and the original text.
5. The document text is pasted in and the prompt ends with "Respond with the chunks."

> [!warning]
> The chunk-count hint came from experimentation. Without it, the model quite often splits a document into only two or three chunks. If you want more, you have to tell it.

```python
print(make_prompt(documents[0]))
```

**Output:** `You take a document and you split the document into overlapping chunks for a KnowledgeBase. ... Here is the document: ... Respond with the chunks.`

```python
def make_messages(document):
    return [
        {"role": "user", "content": make_prompt(document)},
    ]
```

```python
make_messages(documents[0])
```

**Output:** `[{'role': 'user', 'content': 'You take a document and you split ... Respond with the chunks.'}]`

`make_messages` wraps the prompt in the standard list-of-dictionaries message format, with a single user message.

```python
def process_document(document):
    messages = make_messages(document)
    response = completion(
        model=MODEL,
        extra_body={"reasoning_effort": "none"},
        messages=messages,
        response_format=Chunks,
    )
    reply = response.choices[0].message.content
    doc_as_chunks = Chunks.model_validate_json(reply).chunks
    return [chunk.as_result(document) for chunk in doc_as_chunks]
```

Step by step:

1. Build the messages for this document.
2. Call LiteLLM's `completion`, which works like OpenAI's chat completions `create` but lets you pass any model.
3. `response_format=Chunks` turns on **structured outputs**: the model is forced to reply with JSON that fits the `Chunks` schema (a list of headline, summary and original text).
4. Read the reply text, which is JSON, and parse it into `Chunks` objects with `model_validate_json`.
5. Convert each chunk into a `Result` with `as_result`, so it looks like a LangChain document.

The lecturer notes he is planting seeds about structured outputs here; they come back in week eight and probably week six.

```python
process_document(documents[0])
```

**Output:** `[Result(page_content='<headline> ... <summary> ... <original text> ...', metadata={'source': ..., 'type': ...}), ...]` (four results for the first document)

```python
def create_chunks(documents):
    chunks = []
    for doc in tqdm(documents):
        chunks.extend(process_document(doc))
    return chunks
```

```python
chunks = create_chunks(documents)
```

**Output:** `A progress bar ticking through the 76 documents, taking almost ten minutes`

Step by step:

1. Start an empty list.
2. Loop over the documents. Wrapping the list in `tqdm` is the only change from a plain loop: it prints a progress bar automatically. You will see `tqdm` all over data science and Hugging Face code.
3. Each document is turned into several chunks and `extend` accumulates them all in one flat list.

```python
print(len(chunks))
```

**Output:** `400`

> [!note]
> The lecturer got exactly 400 chunks, but says he has run it a few times and does not always get precisely 400. The count varies from run to run.

The lecturer calls it "easy, if a bit slow". The ingest module (section 5) uses a multiprocessing `Pool` to run this in parallel; if you hit a rate limit error you can turn that off in the code.

### 4.5 Step 3: save the embeddings in Chroma

```python
def create_embeddings(chunks):
    chroma = PersistentClient(path=DB_NAME)
    if collection_name in [c.name for c in chroma.list_collections()]:
        chroma.delete_collection(collection_name)

    texts = [chunk.page_content for chunk in chunks]
    emb = openai.embeddings.create(model=embedding_model, input=texts).data
    vectors = [e.embedding for e in emb]

    collection = chroma.get_or_create_collection(collection_name)

    ids = [str(i) for i in range(len(chunks))]
    metas = [chunk.metadata for chunk in chunks]

    collection.add(
        ids=ids, embeddings=vectors, documents=texts, metadatas=metas
    )
    print(f"Vectorstore created with {collection.count()} documents")
```

```python
create_embeddings(chunks)
```

**Output:** `Vectorstore created with 400 documents`

Step by step:

1. Open the persistent Chroma database. If a collection with this name already exists, delete it so you start fresh.
2. Collect the text of every chunk (headline, summary and original text together).
3. Call the OpenAI embeddings API to turn the texts into vectors, and pull out the vectors.
4. Create the collection.
5. Give each chunk a string ID (its index) and gather its metadata.
6. Add vectors, texts and metadata to the collection in one call, then print the count.

The lecturer points out the difference from the LangChain version: the encoder (OpenAI embeddings) and the database (Chroma) are now clearly separate steps, rather than glued together by LangChain.

### 4.6 Visualize the vector store

The notebook heading says "Nothing more to do here... right?" and then "Wait! Didja think I'd forget??" The lecturer's point: we do not actually know the 400 vectors are in Chroma and sensible unless we visualize them.

```python
chroma = PersistentClient(path=DB_NAME)
collection = chroma.get_or_create_collection(collection_name)
result = collection.get(include=["embeddings", "documents", "metadatas"])
vectors = np.array(result["embeddings"])
documents = result["documents"]
metadatas = result["metadatas"]
doc_types = [metadata["type"] for metadata in metadatas]
colors = [
    ["blue", "green", "red", "orange"][
        ["products", "employees", "contracts", "company"].index(t)
    ]
    for t in doc_types
]
```

Step by step:

1. Reopen the saved database and fetch everything: embeddings, documents and metadata.
2. Turn the embeddings into a NumPy array.
3. Read each chunk's document type from its metadata.
4. Map each type to a colour: products blue, employees green, contracts red, company orange.

```python
tsne = TSNE(n_components=2, random_state=42)
reduced_vectors = tsne.fit_transform(vectors)

# Create the 2D scatter plot
fig = go.Figure(
    data=[
        go.Scatter(
            x=reduced_vectors[:, 0],
            y=reduced_vectors[:, 1],
            mode="markers",
            marker=dict(size=5, color=colors, opacity=0.8),
            text=[
                f"Type: {t}<br>Text: {d[:100]}..."
                for t, d in zip(doc_types, documents)
            ],
            hoverinfo="text",
        )
    ]
)

fig.update_layout(
    title="2D Chroma Vector Store Visualization",
    scene=dict(xaxis_title="x", yaxis_title="y"),
    width=800,
    height=600,
    margin=dict(r=20, b=10, l=10, t=40),
)

fig.show()
```

**Output:** `An interactive 2D scatter plot, one dot per chunk, coloured by document type, with clear clusters`

*Preview (not from the lecture): t-SNE squeezes high-dimensional vectors down to two or three dimensions so that similar items land near each other on a plot.*

The lecturer spells it out as t-distributed stochastic neighbor embedding. Step by step:

1. `TSNE(n_components=2)` reduces each vector to two numbers.
2. A Plotly scatter plots one dot per chunk, coloured by type.
3. Hovering shows the type and the first 100 characters of the chunk.

What the lecturer sees: nice clusters per colour. Products and contracts seem to sit near each other, and the "features and capabilities" part of the contracts drifts over towards the products. Still, everything is cleanly separated, and visually this looks like a good improvement over the previous day's store.

```python
tsne = TSNE(n_components=3, random_state=42)
reduced_vectors = tsne.fit_transform(vectors)

# Create the 3D scatter plot
fig = go.Figure(
    data=[
        go.Scatter3d(
            x=reduced_vectors[:, 0],
            y=reduced_vectors[:, 1],
            z=reduced_vectors[:, 2],
            mode="markers",
            marker=dict(size=5, color=colors, opacity=0.8),
            text=[
                f"Type: {t}<br>Text: {d[:100]}..."
                for t, d in zip(doc_types, documents)
            ],
            hoverinfo="text",
        )
    ]
)

fig.update_layout(
    title="3D Chroma Vector Store Visualization",
    scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z"),
    width=900,
    height=700,
    margin=dict(r=10, b=10, l=10, t=40),
)

fig.show()
```

**Output:** `An interactive 3D scatter plot you can swivel around`

This is the same idea in three dimensions. The lecturer says you could leave him swivelling for an hour. The key difference from before is what each of the 400 dots means: not a document sliced at arbitrary places, but a chunk an LLM chose to carve out, with a written summary attached.

> [!tip]
> Always look at your vector store. A plot is a quick sanity check that the data you stored is organised the way you expect.

```mermaid
flowchart LR
    A["Fetch documents from knowledge-base"] --> B["LLM splits each document into chunks"]
    B --> C["Each chunk: headline, summary, original text"]
    C --> D["Embed every chunk"]
    D --> E["Store vectors, texts and metadata in Chroma"]
    E --> F["Visualize with t-SNE"]
```

### 4.7 Reranking

The notebook now moves to the query side, with two techniques: **reranking** (reorder the retrieved results) and **query rewriting**.

```python
class RankOrder(BaseModel):
    order: list[int] = Field(
        description=(
            "The order of relevance of chunks, "
            "from most relevant to least relevant, by chunk id number"
        )
    )
```

`RankOrder` is another Pydantic object: simply a list of integers, the chunk IDs ordered from most to least relevant. It is the structured-output schema for the reranking call.

```python
def rerank(question, chunks):
    system_prompt = """
You are a document re-ranker.
You are provided with a question and a list of relevant chunks of text from a query of a knowledge base.
The chunks are provided in the order they were retrieved; this should be approximately ordered by relevance, but you may be able to improve on that.
You must rank order the provided chunks by relevance to the question, with the most relevant chunk first.
Reply only with the list of ranked chunk ids, nothing else. Include all the chunk ids you are provided with, reranked.
"""
    user_prompt = (
        f"The user has asked the following question:\n\n{question}\n\n"
        "Order all the chunks of text by relevance to the question, "
        "from most relevant to least relevant. "
        "Include all the chunk ids you are provided with, reranked.\n\n"
    )
    user_prompt += "Here are the chunks:\n\n"
    for index, chunk in enumerate(chunks):
        user_prompt += f"# CHUNK ID: {index + 1}:\n\n{chunk.page_content}\n\n"
    user_prompt += "Reply only with the list of ranked chunk ids, nothing else."
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    response = completion(
        model=MODEL,
        extra_body={"reasoning_effort": "none"},
        messages=messages,
        response_format=RankOrder,
    )
    reply = response.choices[0].message.content
    order = RankOrder.model_validate_json(reply).order
    print(order)
    return [chunks[i - 1] for i in order]
```

Step by step:

1. **System prompt.** The model is a document re-ranker. It is given a question and chunks listed in retrieval order, which is roughly ordered by relevance, but it may do better. It must rank them most relevant first and reply only with the list of chunk IDs, including all of them.
2. **User prompt.** It restates the question and the task, then lists every chunk with a numbered header: `# CHUNK ID: 1`, `# CHUNK ID: 2`, and so on (IDs start at 1), followed by the chunk text. It ends by repeating "reply only with the list of ranked chunk ids".
3. **The call.** `response_format=RankOrder` forces the reply into JSON with a list of integers. This is structured outputs again.
4. **Parse.** Convert the reply into a `RankOrder` and read its `order`. The function prints it so you can watch the new order.
5. **Reorder.** Because IDs start at 1 but Python lists start at 0, `chunks[i - 1]` fetches each chunk in the new order.

The lecturer notes that the last line could be written as a plain loop with `append`, which is the same thing the editor suggested, or as a neat list comprehension (as here). NumPy users could do it with an even fancier slice.

Next, the retrieval function, without LangChain's retriever:

```python
RETRIEVAL_K = 10


def fetch_context_unranked(question):
    response = openai.embeddings.create(model=embedding_model, input=[question])
    query = response.data[0].embedding
    results = collection.query(query_embeddings=[query], n_results=RETRIEVAL_K)
    chunks = []
    for result in zip(results["documents"][0], results["metadatas"][0]):
        chunks.append(Result(page_content=result[0], metadata=result[1]))
    return chunks
```

Step by step:

1. **Embed the question** with the encoder.
2. **Query Chroma** for the `RETRIEVAL_K` nearest chunks.
3. **Collect** each returned document together with its metadata into `Result` objects and return them.

With LangChain you called `retriever.invoke` and it did everything, so it was never clear which embedding model or which Chroma was involved. Here every step is explicit.

```python
question = "Who won the IIOTY award?"
chunks = fetch_context_unranked(question)
```

```python
for chunk in chunks:
    print(chunk.page_content[:15] + "...")
```

**Output:** `Ten lines, each the first 15 characters of a retrieved chunk followed by "..."`

The lecturer notes the retrieved chunks come from a bunch of different documents, all related to the question.

```python
reranked = rerank(question, chunks)
```

**Output:** `A list of chunk ids: chunk 1 stays first while chunk 2 drops right to the end`

```python
for chunk in reranked:
    print(chunk.page_content[:15] + "...")
```

**Output:** `The same ten chunk openings in the new order: the career-advancement chunk is still first and an "other HR notes" chunk has moved up to second`

The lecturer's reading: the top two are probably the chunks that mention the IIOTY award. Maxine won it.

### 4.8 The Manchester trap

The lecturer planted a nasty question. Jessica Liu has a detail "deep down in her HR record": she went to the University of Manchester. The question is "Who went to Manchester University?", and the notebook retrieves 20 chunks instead of 10.

```python
question = "Who went to Manchester University?"
RETRIEVAL_K = 20
chunks = fetch_context_unranked(question)
for index, c in enumerate(chunks):
    if "manchester" in c.page_content.lower():
        print(index)
```

**Output:** `4`

Step by step:

1. Ask the question and raise `RETRIEVAL_K` to 20.
2. Retrieve the chunks without reranking.
3. Print the index of every chunk containing the word "manchester".

The relevant chunk comes back at index 4, which means the fifth chunk down (indexes start at zero). Thanks to semantic chunking it does come back, but it is quite far down. With the previous day's version it would not get it right at all: the lecturer says that version simply answers "I don't know" (he suggests trying it if you still have it running).

```python
reranked = rerank(question, chunks)
```

```python
for index, c in enumerate(reranked):
    if "manchester" in c.page_content.lower():
        print(index)
```

**Output:** `0`

```python
reranked[0].page_content
```

**Output:** `'... Jessica Liu ... computer science degree from the University of Manchester ...'`

After reranking, the Manchester chunk jumps from fifth to first. The top chunk is about Jessica Liu, who is described as going to the University of Manchester. The reranker sifted through all 20 chunks and pushed the relevant one to the top.

### 4.9 Fetch context, system prompt and messages

```python
def fetch_context(question):
    chunks = fetch_context_unranked(question)
    return rerank(question, chunks)
```

`fetch_context` simply takes the unranked retrieval and reranks it. It is designed to look like the `fetch_context` from the LangChain version.

```python
SYSTEM_PROMPT = """
You are a knowledgeable, friendly assistant representing the company Insurellm.
You are chatting with a user about Insurellm.
Your answer will be evaluated for accuracy, relevance and completeness, so make sure it only answers the question and fully answers it.
If you don't know the answer, say so.
For context, here are specific extracts from the Knowledge Base that might be directly relevant to the user's question:
{context}

With this context, please answer the user's question. Be accurate, relevant and complete.
"""
```

The lecturer says he is taking his own advice from technique 3 (improve your prompts). The prompt tells the model it will be evaluated for accuracy, relevance and completeness, which should make it focus on all three dimensions. It repeats itself at the end ("be accurate, relevant and complete") because there is no harm in being repetitive in system prompts, "as well as in courses". `{context}` is a placeholder the code fills in.

```python
# In the context, include the source of the chunk
def make_rag_messages(question, history, chunks):
    context = "\n\n".join(
        f"Extract from {chunk.metadata['source']}:\n{chunk.page_content}"
        for chunk in chunks
    )
    system_prompt = SYSTEM_PROMPT.format(context=context)
    return (
        [{"role": "system", "content": system_prompt}]
        + history
        + [{"role": "user", "content": question}]
    )
```

Step by step:

1. Join all the chunks into one context string, each labelled with its source file.
2. Fill `{context}` in the system prompt.
3. Return the messages: the system prompt, then the conversation history, then the user's question.

The format is very close to what the LangChain version used.

### 4.10 Query rewriting

```python
def rewrite_query(question, history=[]):
    """Rewrite the user's question to be a more specific question that is more likely to surface relevant content in the Knowledge Base."""
    message = f"""
You are in a conversation with a user, answering questions about the company Insurellm.
You are about to look up information in a Knowledge Base to answer the user's question.

This is the history of your conversation so far with the user:
{history}

And this is the user's current question:
{question}

Respond only with a single, refined question that you will use to search the Knowledge Base.
It should be a VERY short specific question most likely to surface content. Focus on the question details.
Don't mention the company name unless it's a general question about the company.
IMPORTANT: Respond ONLY with the knowledgebase query, nothing else.
"""
    response = completion(
        model=MODEL,
        extra_body={"reasoning_effort": "none"},
        messages=[{"role": "system", "content": message}],
    )
    return response.choices[0].message.content
```

Step by step:

1. The prompt explains the situation: a conversation about the company, about to search the knowledge base.
2. It includes the conversation history and the current question.
3. It asks for a single, refined, VERY short question that focuses on the details, and tells the model not to mention the company name unless the question is general.
4. It stresses, in capitals, to respond only with the query.
5. The call has no structured outputs this time: just a normal completion, and the function returns the text.

> [!warning]
> Prompt tuning was needed. The lecturer had to iterate several times because the model kept wanting to say more, or to ask follow-up questions, which is not the point. The "don't mention the company name" line was added to stop it injecting the company name, and even so it still happens sometimes. Experiment with each prompt separately.

```python
rewrite_query("Who won the IIOTY award?", [])
```

**Output:** `'Who was the recipient of the IIOTY award?'`

The rewrite is nearly the same as the original (it only changed "won" to "recipient"). The lecturer says sometimes it does better, particularly when there is history to take into account.

### 4.11 The full answer_question function

```python
def answer_question(
    question: str, history: list[dict] = []
) -> tuple[str, list]:
    """
    Answer a question using RAG and return the answer and the retrieved context
    """
    query = rewrite_query(question, history)
    print(query)
    chunks = fetch_context(query)
    messages = make_rag_messages(question, history, chunks)
    response = completion(
        model=MODEL,
        extra_body={"reasoning_effort": "none"},
        messages=messages,
    )
    return response.choices[0].message.content, chunks
```

Step by step:

1. Rewrite the user's question using the history, and print the rewritten query.
2. Fetch context for the rewritten query: retrieve, then rerank.
3. Build the RAG messages from the **original** question, the history and the chunks.
4. Call the LLM and return both the answer and the chunks (so a UI can show what was retrieved).

The lecturer stresses how short this is. With LangChain it took 7 or 8 lines; natively it is: rewrite the query, get the chunks, get the messages, call the LLM, return. No hundreds of lines of RAG machinery.

```mermaid
flowchart LR
    Q["Question and history"] --> R["Rewrite query"]
    R --> F["Embed query, fetch K chunks from Chroma"]
    F --> K["LLM reranks the chunks"]
    K --> M["Build messages: system prompt with context, history, question"]
    M --> A["LLM answers"]
```

```python
answer_question("Who won the IIOTY award?", [])
```

**Output:** `("Maxine Thompson won the IIOTY award in 2023.", [ ...the retrieved, reranked chunks... ])`

The lecturer notes the reply happens to be accurate, complete (it gives the full name) and relevant (no spurious extras), and that the reranking surfaced all the relevant context.

```python
answer_question("Who went to Manchester University?", [])
```

**Output:** `("Jessica Liu attended the University of Manchester.", [ ...chunks... ])`

It works nicely, and before this day's changes it did not.

> [!note]
> The lecturer adds that once reranking has done its job you need not pass all the chunks to the final LLM: the bottom ones are likely less relevant, so you can chop the list at some point and be more efficient. That is one of the good things about reranking, and the module version does exactly this.

### 4.12 Failure case: when query rewriting hurts

The lecturer is candid: this does not always work. At first the Manchester question failed, and to his disappointment the cause was **query rewriting**.

- The rewriter likes to add the company name, producing something like "Who from Insurellm...".
- That adds words which dilute the RAG retrieval. The search then surfaces tons of generic company documents instead of Jessica's document.
- Jessica's chunk can sit so far down that even the reranker does not lift it back up.
- The "don't mention the company name unless..." instruction reduced it but did not eliminate it.

> [!important]
> Rewriting a query can add noise as well as remove it. Rewriting improves some numbers and worsens others, which is why you measure. The fix comes in the next section: do not throw away the original query.

---

## 5. From notebook to production modules

The lecturer duplicated the `implementation` folder (which has `ingest.py` and `answer.py`) into a new folder called `pro_implementation`. The two modules are drop-in replacements: the UI and the evaluator should work exactly as they are, just importing a different package.

### 5.1 ingest.py

It is the notebook code copied and pasted, with a few comments the lecturer grouchily added and a couple of changes.

| Change | What it does | Notes |
|---|---|---|
| **tenacity** decorator | If the function raises an exception, retry it with an exponential backoff (waiting longer each time) | Used to survive rate limit errors. The lecturer admits it should check specifically for a rate limit error and otherwise raise differently; he left it simple and invites you to improve it. |
| **Multiprocessing pool** | Sends documents to a pool of separate Python processes that work in parallel instead of looping one by one | A `workers` variable sets how aggressive it is. |

The pool experiment:

- The lecturer sets workers to 10 ("I might regret doing that"). There is a long pause at first because all ten run at the same time; then as each finishes, it is handed the next document.
- It finished in one minute 20 seconds, about ten times faster than the serial run.
- It produced 534 chunks, more than the 400 from the notebook. The lecturer says he had lowered the average chunk size (the transcript says from 500 to 100) because the LLM tends to prefer big chunks and he wanted to force a few more.
- He then sets the default back down: five, and finally suggests you start on three, and pump it up if you want it faster and are happy to hammer your machine harder.
- Alternatives: concurrent futures, or async code (which the agentic course covers, and which is even better but a bit longer).
- Total cost is around half a dollar, but keep an eye on costs because they can change.

> [!warning]
> A pool that is too aggressive can trigger rate limit errors. If you get them, lower the worker count (or turn the pool off, as the notebook note says).

### 5.2 answer.py

Again a copy of the notebook with small changes:

1. **Model change.** The lecturer switches the answer module to an open-source model published by OpenAI, run through a hosted provider (Groq in the lecture). If you have no account there, an OpenRouter account works, or you can uncomment the line that uses a small OpenAI model instead. Results are similar; the open-source model does a bit better.
2. **tenacity** on the reranking and the query rewriting, for the same backoff reason.
3. **Same system prompt** as the notebook.
4. **Retrieve k, keep the top ten.** It retrieves k chunks (20) but, after reranking, keeps only the top ten, a "nice little trick" so irrelevant context does not reach the final LLM. Why retrieve 20 rather than 10? For the reason in the next point.
5. **Query expansion.** Instead of replacing the query, use both.

The query-expansion logic in `fetch_context`:

1. Rewrite the question.
2. Fetch 20 unranked chunks for the **original** question.
3. Fetch 20 unranked chunks for the **rewritten** question.
4. Merge the two lists and drop duplicates. They often surface the same chunks, and identical chunks would be very confusing for the reranker. The lecturer calls his merge function "slightly janky" and thinks there is a more Pythonic way.
5. Rerank the merged pool against the **original** question, not the rewritten one, because the goal is to answer what the user really asked.
6. Truncate to the final K (ten).

```mermaid
flowchart TD
    Q["Original question"] --> RW["Rewrite query"]
    Q --> F1["Fetch 20 chunks for the original question"]
    RW --> F2["Fetch 20 chunks for the rewritten question"]
    F1 --> MG["Merge and drop duplicates"]
    F2 --> MG
    MG --> RR["Rerank against the original question"]
    Q --> RR
    RR --> TOP["Keep the top 10"]
    TOP --> ANS["Build messages and answer"]
```

This is the fix for the failure in section 4.12. Query rewriting used to hurt on some questions; with expansion you get the best of both. The original query keeps the specific details, the rewritten one adds recall, and the reranker sorts it out.

`answer_question` stays tiny: fetch the context for the question, make the RAG messages from the question, history and chunks, call the LLM, return the response.

**What the module now combines:** document rewriting (pre-processing), semantic chunking, query rewriting, reranking and query expansion.

> [!tip]
> Experiment: make the rewriter return a list of N queries rather than one, run a lookup for each, and rerank the complete pool. The lecturer says it would be "easy peasy", just a couple of extra lines, and super powerful: expanding to N queries instead of two.

---

## 6. Moment of truth: the chat UI

*Chat replies are paraphrased from the lecturer's demo.*

The lecturer opens `app.py`, the Gradio UI built earlier (with Claude's help, he says). Near the top is a line importing `answer_question` from the `implementation` package. Since the pro module exposes the same function, he changes only the package name and runs it. The interface looks exactly the same, and nothing else changed.

> **You:** Who is Avery?
>
> **Assistant:** Avery Lancaster is the co-founder and chief executive officer of Insurellm, followed by a table of key facts about her. In short, she is a visionary entrepreneur who founded Insurellm and has steered its growth and culture as CEO ever since.

Things the lecturer points out:

- Behind the scenes it does a query rewrite and a lookup before answering.
- The elegant table is the open-source model's doing: it loves generating structured markdown. A smaller OpenAI model might not format it as nicely.
- On the right, ten chunks are displayed, all relevant to Avery. They are semantically chunked: each carries a meaningful piece, a rewritten summary at the top, and the little heading added for context.

> **You:** Who won the IIOTY award?
>
> **Assistant:** The IIOTY award for 2023 was won by Maxine Thompson, a senior data engineer. No other employees are listed as recipients.

The Maxine Thompson chunks appear on the right, and the answer is nicely formatted.

> **You:** Who went to Manchester University?
>
> **Assistant:** Jessica Liu studied at the University of Manchester. (It also notes that the record says University of Manchester, plus some extra notes.)

There is a long pause while it thinks (query rewriting and reranking both run). The top relevant context shown is the chunk about Jessica Liu holding a computer science degree from the University of Manchester. The previous version could not answer this hard question; the reranking pushed the right chunk to the top.

> [!tip]
> Your turn: use the UI to ask hard questions. The conversation history is maintained, because the rewriting step receives the whole conversation and uses it.

---

## 7. Moment of truth: the evaluation

### 7.1 Changing one import

The evaluation package has `evaluator.py`, which runs all the evaluations. The methodology does not change. The only edit: at the top, import from `pro_implementation` instead of `implementation`. `answer_question` and `fetch_context` have unchanged function signatures, so it works out of the box. That is four characters: `pro_`.

> [!important]
> Keep the judge model and the evaluation exactly the same. Changing the judge at the same time could mix up the comparison, so the lecturer is careful to keep it identical.

### 7.2 Running it

- Run the evaluator from the week 5 folder.
- The lecturer runs it one test at a time and suggests you go and get a coffee. You can update it to use a pool, but with a provider like Groq you will get lots of rate limit errors if you are not careful. Running one by one is the safest route.
- Before starting he lists his earlier dashboard screenshots, which are the baseline to compare against. (The red, yellow and green colours are just thresholds he set, around 4 and 4.5 for the judge scores.)

### 7.3 The results

Retrieval metrics, from the first run to today:

| Stage | MRR | nDCG | Keyword coverage |
|---|---|---|---|
| First run | 0.7298 | 0.7387 | 83.8% |
| Biggest chunk sizes | 0.7475 | not stated | not stated |
| Better (large) embedding model | 0.7903 | not stated | not stated |
| **Advanced RAG (today)** | **0.9116** | **0.9025** | **96%** |

Answer-quality scores from the LLM judge:

| Score | Before | Today |
|---|---|---|
| Accuracy (the most important stat) | 3.99 (4.21 with the better encoder) | **4.62** |
| Relevance | 4.57 | **4.84** |
| Third judge score (completeness, by elimination; the transcript does not name it) | 3.85 | **4.35** |

What the lecturer says about them:

- Retrieval is green across the board. MRR went from 0.73 to 0.91, which means that nine times out of ten the first chunk contains the content needed.
- Accuracy rose from 3.99 to 4.62: "fantastic".
- The third score is the only one still in the yellow. Possible reasons: some questions do not have enough answers, or the numerical category did not score well.
- Numbers vary slightly every run. This run was on the lower end of what he normally gets. "No cherry picking."
- Numerical was one of the strongest categories before and now scores poorly, which he finds odd. Holistic questions are still weak (the one hierarchical RAG should fix).

> [!important]
> The learning point is not the dashboard or the exact numbers. It is that you need some numbers: decide how you will evaluate performance in the way that ties most directly to positive business outcomes, build the golden test set, generate the evals, then iterate. That is what produced this jump in a couple of days.

---

## 8. The challenges and the end-of-week assignment

### 8.1 Mandatory challenge: beat the lecturer's numbers

The results are the product of a few hours of work. The lecturer invites you to beat them. "There is no magic trick; the trick is work": iterate, measure, iterate, measure.

Ideas to try:

- More query expansion (for example N queries instead of two).
- Different chunking strategies.
- Changing the prompts. Simple, but "makes so much difference".
- Look at the numerical category, which may be an easy win.
- Hierarchical RAG to fix the holistic category: make summary documents, run a query over them and put the results in the prompt.
- Different LLMs, and different encoders (there are lots of great open-source encoders).

### 8.2 The agentic RAG challenge

The lecturer has built a little version himself but is not sharing it yet.

**Beginner version (using week 2 tools)**

- Add a tool to the final LLM call that can search all the files for a keyword.
- Write a simple utility that scans all documents for a string and, if found, returns the whole document to the LLM.
- The lecturer tried this: it improved things, but not massively. Still worth trying.

**Proper agentic version (for those who took the agentic course)**

- Change the whole flow: instead of retrieving then calling the LLM, call the LLM and give it a tool for vector lookup (MCP makes it easy) plus a file lookup and other ways to query the documents, so it can handle every question category.
- Add an evaluator step: once the answer is generated, score it. If it does not get top marks for accuracy, completeness and relevance, send it back ("you scored poorly on relevance, try again") and loop until it cracks it.
- Such a system could take long to run but should score five out of five in all categories.
- With a truly agentic solution you will not have retrieval stats, because retrieval is interactive rather than a fixed step.

```mermaid
flowchart TD
    Q["Question"] --> AG["LLM with tools: vector lookup, file search"]
    AG --> ANS["Draft answer"]
    ANS --> EV["Evaluator scores accuracy, completeness, relevance"]
    EV -->|"below top marks"| AG
    EV -->|"top marks"| OUT["Final answer"]
```

*Preview (not from the lecture): MCP (Model Context Protocol) is a standard way of plugging tools and data sources into an LLM.*

If you have not taken the agentic course, do not worry about the super-advanced agentic part; play with everything else, such as hierarchical RAG, other LLMs and other encoders.

### 8.3 End-of-week assignment: your own knowledge worker (stretch challenge)

Apply what you learned to a different field by building a different knowledge worker.

- **For your business.** This is a prototypical business use case of generative AI.
- **A private knowledge worker over your own data.** Organise the files on your Google Drive or local drive, bring them into a vector store, and ask questions about documents you wrote and information you gathered over the years.
- **Use open-source models.** Everything runs on your computer, costs nothing, and stays private because nothing goes to the cloud.
- **Make it conversational,** with expert knowledge of everything across your documents, even more than you remember.
- **Go further.** Google Workspace has APIs to read your emails and Google Docs (use read-only mode to avoid unexpected behaviour). You can do the same with Microsoft Office. Then you could respond to emails with a full knowledge of everything you have already sent.
- **Visualize** the vector store of the sum total of your information.

The mandatory challenge is beating his RAG numbers; this one is the stretch.

---

## 9. Key takeaways

1. The named RAG techniques are experiments, not architectures. Set metrics, build evals, run experiments. There is no shortcut and "which technique applies to me?" has no answer in advance.
2. Document pre-processing plus semantic chunking: let an LLM split documents by meaning and give each chunk a headline, a summary and its original text. This lifted retrieval so that a buried fact (Jessica Liu and Manchester) became findable.
3. Reranking: retrieve generously (20), let an LLM reorder, keep the best (10). The Manchester chunk jumped from fifth to first.
4. Query rewriting can backfire by diluting the search with extra words. Fix it with query expansion: search with both the original and the rewritten query, merge, drop duplicates, rerank against the original.
5. Plain prompts matter: tell the model it will be judged on accuracy, relevance and completeness, and include fixed context.
6. LangChain is optional. Doing RAG natively takes a little more code but gives full flexibility, and `answer_question` is only a few lines.
7. Make the pro modules drop-in replacements with identical function signatures, so the UI and evaluator work with a four-character import change and the comparison stays fair.
8. Visualize your vector store to check what you stored.
9. Make ingestion robust and quick: retries with exponential backoff and a multiprocessing pool, with the worker count tuned to your rate limits.
10. Measurement proves progress: MRR 0.73 to 0.91, nDCG 0.74 to 0.90, keyword coverage 83.8 percent to 96 percent, accuracy 3.99 to 4.62.
11. Hierarchical RAG, GraphRAG and agentic RAG are the next experiments; weak categories (holistic, numerical) show where to aim.
12. RAG is not dead: bigger context windows and agents still depend on retrieval of relevant context.

---

## 10. What comes next

- **Finish week five:** complete the challenge (beat the lecturer's RAG numbers) and the stretch assignment (a personal or business knowledge worker). Week five is done, which puts you at 62.5 percent of the way through the course, according to the lecturer.
- **Week six:** the capstone project begins. It starts with a week of traditional data science, "in a very juicy way", building towards running with LLMs, frontier models and fine-tuning LLMs.
- **Weeks seven and eight:** the capstone continues across the whole spectrum of machine learning, deep learning and LLMs as you try to solve one problem. Week eight is where the monstrously large knowledge base appears.
- The lecturer's advice: get some rest, complete the assignments, get some rest.

---

## 11. Glossary

| Term | Meaning |
|---|---|
| **RAG** | Retrieval augmented generation: look up relevant context first, then have the LLM answer using it. |
| **Chunk** | A piece of a document that is stored and retrieved on its own. |
| **Encoder / embedding model** | Turns text into a vector so similar meanings land close together. |
| **Vector store (Chroma)** | The database holding vectors, texts and metadata; Chroma is used directly today. |
| **PersistentClient** | The Chroma class that saves the database on disk. |
| **Overlap** | The same text deliberately appearing in neighbouring chunks (about 25 percent or 50 words here). |
| **Document pre-processing** | Rewriting documents with an LLM before storing them; also called document rewriting. |
| **Semantic chunking** | Splitting by meaning rather than at arbitrary breaks. |
| **Query rewriting** | Having an LLM turn the user's question (plus history) into a better search query; also called query pre-processing. |
| **Query expansion** | Searching with several queries (for example original plus rewritten) and combining the results. |
| **Reranking** | Having an LLM reorder retrieved chunks from most to least relevant. |
| **Final K** | How many reranked chunks you keep for the final answer (ten here). |
| **Hierarchical RAG** | Summary layers of the knowledge base searched first, to help with questions that span many documents. |
| **GraphRAG** | Retrieval that also pulls in related chunks, one or two hops away, via metadata or a graph database. |
| **Graph database (Neo4j)** | A database storing nodes and edges, suited to data full of relationships. |
| **Agentic RAG** | An LLM with tools that decides how, and how often, to retrieve. |
| **Structured outputs** | Forcing the LLM to reply as JSON that fits a schema, via `response_format`. |
| **Pydantic BaseModel** | The class used to define structured objects such as `Chunk`, `Chunks` and `RankOrder`. |
| **LiteLLM `completion`** | A shorthand for chat completions that accepts any model. |
| **tenacity** | A decorator that retries a failing function with exponential backoff. |
| **Exponential backoff** | Waiting longer and longer between retries. |
| **Multiprocessing pool** | A set of separate Python processes sharing out the work in parallel. |
| **tqdm** | Wraps a loop to show a progress bar. |
| **t-SNE** | A technique for reducing vectors to two or three dimensions so they can be plotted. |
| **Golden test set** | Curated questions with reference answers used for evals. |
| **MRR** | Average of 1 divided by the rank of the first relevant chunk. |
| **nDCG** | A rank-aware score of how well relevant chunks are placed, normalized so perfect is 1. |
| **Recall / precision** | Proportion of tests with a hit in the top k, versus the proportion of retrieved chunks that are good. |
| **Keyword coverage** | How often the important keywords appear in retrieved context. |
| **LLM as a judge** | Using a second LLM to score the quality of answers. |
| **Gradio** | The UI library behind `app.py`. |