---
title: "RAG Day 3 Explained"
aliases:
  - Week 5 Day 3
  - Building a Complete RAG Pipeline
  - RAG with LangChain and Chroma
tags:
  - course-notes
  - rag
  - langchain
  - chroma
  - gradio
lab: https://colab.research.google.com/drive/1aHti4URmNpTqt23zaRLfwm00nCwkWtgz
---

# RAG Day 3 Explained: A Complete RAG Pipeline with LangChain, Chroma and Gradio

> [!summary]
> Today the lecturer finishes RAG. The documents are already chunked and stored as vectors in Chroma, so now we connect a **retriever** and an **LLM** with LangChain and answer questions about the company InsureLLM in about five lines of code. Then we put a Gradio chat window on top, turn the notebook into proper Python modules, and watch the pipeline succeed and fail. The big lesson: RAG is simple to build, but it is hit and miss, and fixing one problem can create another.

## Map of this note

- [[#1. What today is]]
- [[#2. The big idea of RAG]]
- [[#3. Encoder versus vector store]]
- [[#4. LangChain and its two key abstractions]]
- [[#5. Lab: the notebook, cell by cell]]
  - [[#5.1 Imports]]
  - [[#5.2 Constants]]
  - [[#5.3 Connect to Chroma with the same embeddings]]
  - [[#5.4 Create the retriever and the LLM]]
  - [[#5.5 Sidebar on temperature]]
  - [[#5.6 Calling invoke on each object]]
  - [[#5.7 Put it together with a system prompt and answer_question]]
  - [[#5.8 Test the pipeline]]
  - [[#5.9 Add a chat interface with Gradio]]
  - [[#5.10 Closing the notebook]]
- [[#6. From notebook to Python modules]]
  - [[#6.1 Why modules and why a package]]
  - [[#6.2 ingest.py and running it]]
  - [[#6.3 answer.py]]
  - [[#6.4 Hitch one, conversation history]]
  - [[#6.5 Hitch two, the combined question]]
- [[#7. Running the app and finding its limits]]
  - [[#7.1 The naive notebook UI breaks]]
  - [[#7.2 The module app works with history]]
  - [[#7.3 The missing full name]]
  - [[#7.4 Changing topic breaks retrieval]]
  - [[#7.5 RAG is hit and miss]]
- [[#8. Your mission before tomorrow]]
- [[#9. Key takeaways]]
- [[#10. What comes next]]
- [[#11. Glossary]]

---

## 1. What today is

Yesterday's work was the first half of RAG: take documents, cut them into chunks, turn chunks into vectors and store them in Chroma. Today the lecturer completes the picture, and promises it will be "remarkably simple".

By the end of the day you will be able to:

- Use LangChain to build a complete RAG pipeline.
- Deliver an expert question answerer for InsureLLM that uses RAG.
- Run a Gradio app that answers with expertise **and** shows the source chunks the expertise came from.
- Move the notebook code into production-style Python modules.
- Spot the rough edges of a first RAG system, which is the setup for tomorrow.

---

## 2. The big idea of RAG

The lecturer deliberately repeats the big idea one more time. Repetition helps, and some people still hold misconceptions about RAG, so the foundations matter.

Here is the idea at question time:

1. The user asks a question and it arrives at our code.
2. We could try a SQL query or a plain text search, but that would miss important material.
3. The better trick uses a different kind of LLM from the usual autoregressive ones. It is sometimes called an **encoder** or an **embedding model**, and it turns the question into a **vector**.
4. Earlier, every document was indexed in a database by its own vector. That database is especially quick at finding the vectors closest to the one we pass in.
5. The closest documents are retrieved as **relevant context**.
6. The context is put into the prompt to the LLM, and the LLM's answer comes back.

```mermaid
flowchart TD
    Q["User asks a question"] --> E["Embedding model turns the question into a vector"]
    E --> S["Vector store finds the closest document vectors"]
    S --> C["Relevant chunks become the context"]
    C --> P["Prompt: instructions plus context plus question"]
    Q --> P
    P --> L["LLM writes the answer"]
    L --> A["Answer back to the user"]
```

The lecturer also repeats how the vectors got into the database in the first place:

```mermaid
flowchart LR
    K["Knowledge base: four folders of documents"] --> T["Split into chunks: size 1000, overlap 200"]
    T --> M["Embedding model turns each chunk into a vector"]
    M --> C["Store the vectors in Chroma"]
```

| Half of RAG | What happens | Where it lives |
|---|---|---|
| Ingestion | Read documents, split into chunks, embed, store | Done yesterday, repeated later today by `ingest.py` |
| Answering | Embed the question, retrieve chunks, build the prompt, call the LLM | Built today |

A few details of the chunking step:

- The splitter is the recursive character text splitter. It looks for two empty lines first, then one empty line, then spaces.
- Chunk size is 1000 characters with 200 characters of overlap.
- The lecturer calls this a "very hacky" process of simply slicing up the text.

---

## 3. Encoder versus vector store

Two separate decisions hide inside a RAG system, and the lecturer wants you to keep them apart.

| Choice | Its job | Examples the lecturer named |
|---|---|---|
| Encoder (embedding model) | Turns text into vectors | OpenAI `text-embedding-3-small` and `text-embedding-3-large`; Gemini embeddings (not looked at, but described as great); Hugging Face `all-MiniLM-L6-v2` (the first one used) |
| Vector store | Holds the vectors and retrieves close ones quickly | Chroma (open source), Qdrant, FAISS, Pinecone, and many more |

Some notes on the vector store side:

- Paid options are more scalable and resilient, but "you get what you pay for" cuts both ways: you have to pay.
- Mainstream databases also support vectors.
- Choosing a store is an infrastructure decision: cost, support structure and performance.
- Some stores have advanced features. For example, Elastic can filter very quickly at the same time as it looks for the nearest vectors.

> [!note] Two independent decisions
> Pick the vector store for infrastructure reasons. Pick the encoder separately, so that it produces the right kind of vectors for your problem. The lecturer says more about choosing encoders tomorrow.

---

## 4. LangChain and its two key abstractions

LangChain is used for today's pipeline because this is where it first shone: it made building a RAG pipeline so easy that it became very popular.

> [!note] LangChain is optional
> RAG does not need LangChain. Doing it by hand, the manual brute-force way the lecturer shows in week eight, is only a couple of lines more.

Today uses two LangChain abstractions:

| Abstraction | What it is | Why it is handy |
|---|---|---|
| **LLM** | An object wrapping a chat model | You can swap OpenAI, Anthropic, Llama and others in and out, and it responds the same way. The lecturer met it earlier when comparing LangChain with LiteLLM. |
| **Retriever** | An object wrapping Chroma and the embedding model together | You ask it for documents similar to a question and it does the lookup |

Both respond to the same method: `invoke`.

```mermaid
flowchart LR
    Q["Question"] -->|"invoke"| R["Retriever: embedding model plus Chroma"]
    R --> D["Matching chunks"]
    P["Messages"] -->|"invoke"| L["LLM wrapper, for example ChatOpenAI"]
    L --> T["Reply"]
```

A few extra facts about `invoke`:

- Many other LangChain objects respond to it too, for example tools.
- In LangChain, anything you can call `invoke` on is called a **runnable**. That term was very visible in the previous version, but it is less prominent in LangChain 1.0, which is the version used today.
- Other common methods exist, such as `stream` and an async invoke. They are not used today.

---

## 5. Lab: the notebook, cell by cell

*Outputs below are abbreviated, and the exact wording of chat replies will vary from run to run.*

The notebook builds an expert question answerer for InsureLLM as a LangChain 1.0 implementation of a RAG pipeline. It uses the vector store from last time.

The lecturer reran yesterday's ingestion with the original, weaker Hugging Face encoder (`all-MiniLM-L6-v2`), because he does not know which one you ended up using. You can stick with whatever you have, or go back and redo it. Just keep it consistent (see 5.3).

### 5.1 Imports

```python
# Environment
from dotenv import load_dotenv

# LangChain: LLM wrapper, vector store, messages, embeddings
from langchain_openai import ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_huggingface import HuggingFaceEmbeddings

# UI
import gradio as gr
```

Step by step:

1. `load_dotenv` is used in the next cell to load your environment variables.
2. `ChatOpenAI` is the **LLM abstraction** from section 4. It is one of the LLMs you can create, and it responds to `invoke`.
3. `Chroma` is the vector-store abstraction from last time.
4. `SystemMessage` and `HumanMessage` are the message types we will use to talk to the LLM.
5. `HuggingFaceEmbeddings` is the embedding model.
6. `gradio` gives us the chat window later.

The imports take a few seconds because there is a lot to import.

**Swapping the LLM.** The lecturer demonstrates that `ChatOpenAI` is replaceable. Typing a different import, such as `ChatOllama` from the LangChain Ollama package or `ChatAnthropic` from the LangChain Anthropic package, and swapping that name in place of `ChatOpenAI` "will just work".

That swappability is the promise of LangChain. LiteLLM offers something similar, but LangChain is more heavyweight: it is a completely separate package to install and import.

### 5.2 Constants

```python
MODEL = "gpt-6-luna"
DB_NAME = "vector_db"

load_dotenv(override=True)
```

Step by step:

1. `MODEL` holds the name of the chat model.
2. `DB_NAME` is the folder where the Chroma vectors are stored (`vector_db`).
3. `load_dotenv(override=True)` loads the environment variables from your `.env` file.

### 5.3 Connect to Chroma with the same embeddings

```python
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma(
    persist_directory=DB_NAME,
    embedding_function=embeddings,
)
```

Step by step:

1. Create the embeddings object for `all-MiniLM-L6-v2`. This must be the same model that built the database.
2. Open the existing Chroma database in the `vector_db` directory, and tell it which embedding model to use for queries.

> [!warning] Use the same embedding model as the one that built the database
> When you ask a question, it is turned into a vector with the model you pass here. If the database holds vectors from a different model, the sizes do not match. The lecturer's example: OpenAI vectors of roughly 3,000 dimensions in the database versus a few hundred dimensions from Hugging Face (384 in today's ingestion run).
>
> The result is an ugly stack trace about mismatched dimensions. The fix is to be consistent. If you used the OpenAI embeddings, import and use the OpenAI embeddings object here instead. Otherwise, recreate your database with the model you want.

### 5.4 Create the retriever and the LLM

```python
retriever = vectorstore.as_retriever()
llm = ChatOpenAI(
    temperature=0,
    model_name=MODEL,
    reasoning_effort="none",
)
```

Step by step:

1. `vectorstore.as_retriever()` packages the Chroma store into a **retriever**, an object you can call `invoke` on to perform a RAG lookup.
2. `ChatOpenAI(...)` creates the **LLM** object. You pass in the model name and a `temperature`.
3. These are the two big LangChain objects of the day. Neither knows about the other yet.

What is that `temperature`? The lecturer takes a sidebar to explain it properly.

### 5.5 Sidebar on temperature

Temperature is an input to all the LLMs. It controls how much variety there is in the output, in other words how different the answer will be each time you call the model.

**What it actually does.** An LLM does not directly spit out the next token. It produces a probability for every possible next token, and even very unlikely tokens get some small probability. Temperature controls how we pick from those probabilities at each step.

| Temperature | How the next token is chosen | Effect |
|---|---|---|
| 0 | Always the token with the highest probability | Most predictable and reliable |
| 1 | Sampled in proportion to the probabilities: a token with 10% probability is picked about 10% of the time, and one with 1% about 1 time in 100 | More variety |
| Up to 2 (the OpenAI range is 0 to 2) | Even more willingness to pick unlikely tokens | Odd word choices, and quite strange answers near the top |

> [!warning] Temperature is not "creativity"
> Some people call higher temperature "more creative". The lecturer says that is not wrong but misleading. Higher temperature means different, and sometimes odd, word choices. It does not necessarily mean more creative output.

**Two extra notes**

> [!note] Temperature 0 is not a guarantee of reproducibility
> Random numbers are involved in running LLMs. You can set a **random seed** so the random numbers are the same each time, and the course does this in weeks 6 to 8. Even then it is not guaranteed, because the labs change their frontier models, and because performance optimisations run many calculations in parallel in ways that cannot always be made identical.
>
> With temperature 0 plus a random seed, you are pretty likely to get the same answer every time.

> [!tip] Want creativity? Use the system prompt, not temperature
> To get more creative output, instruct the model to be creative and give it examples of what creative means to you. To get different answers, tell it the prior answers it gave and ask for something different. Temperature can do some of this, but in the lecturer's experience it is less reliable than prompting.

For RAG, a temperature of 0 is common because you want a stronger guarantee of reliability. Values around 0.5 to 0.7 are also typical. Today's notebook uses 0.

### 5.6 Calling invoke on each object

The lecturer promised both objects respond to `invoke`, so now we prove it.

```python
retriever.invoke("Who is Avery?")
```

**Output:** `[Document(id='...', metadata={...}, page_content='...'), ... four Document objects in total]`

Before running it, ask yourself what a retriever should do with that question. It should retrieve relevant context.

What came back: four `Document` objects, the same kind of object met yesterday. Each has an id, metadata including where the chunk came from, and page content. They are the four chunks closest to the question.

What happened inside `invoke`:

1. The question "Who is Avery?" was turned into a vector by the retriever's encoder, the `all-MiniLM-L6-v2` model set up earlier.
2. Chroma found the closest vectors.
3. The matching documents were located and returned.

```python
llm.invoke("Who is Avery?")
```

**Output:** `A generic answer: "Avery" is a given name used for both males and females, and may also refer to ... (nothing about InsureLLM)`

Think first about what this will print. It is not an answer about Avery Lancaster, because this LLM is only an abstraction around a model. It is not connected to the retriever and knows nothing about our documents. This is the same as calling a plain chat model with the question. There is definitely no RAG here.

| Object | Question sent | What you get |
|---|---|---|
| `retriever` | "Who is Avery?" | Four relevant chunks, no answer |
| `llm` | "Who is Avery?" | A generic answer, no company knowledge |

So we have two LangChain objects, each invokable, and what is left is to put them together. That combination is RAG.

### 5.7 Put it together with a system prompt and answer_question

```python
SYSTEM_PROMPT_TEMPLATE = """
You are a knowledgeable, friendly assistant representing the company Insurellm.
You are chatting with a user about Insurellm.
If relevant, use the given context to answer any question.
If you don't know the answer, say so.
Context:
{context}
"""
```

Step by step:

1. This is just a constant describing our system prompt.
2. It tells the LLM it represents the company and is chatting with a user about it.
3. It says to use the given context if relevant, and to say so when it does not know the answer.
4. `{context}` is a placeholder that will be replaced with the chunks found by the retriever.

The lecturer notes that some of this used to be packaged for you in the previous version of LangChain. In LangChain 1 the idiomatic way is to write it yourself, which he prefers because nothing is hidden.

```python
def answer_question(question: str, history):
    docs = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(context=context)
    response = llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=question),
        ]
    )
    return response.content
```

This is "RAG in five lines". Step by step:

1. `retriever.invoke(question)` returns the relevant chunks.
2. The chunk texts are joined with an empty line between each into one `context` string.
3. `.format(context=context)` swaps that text into the template, giving a system prompt with the retrieved documents inside it.
4. `llm.invoke(...)` is called with a **system message** (the system prompt) and a **human message** (the question). LangChain uses a list of message objects here rather than the list of dicts you may be used to.
5. `response.content` is LangChain's idiomatic way of plucking the text out of the response.

The function also accepts a `history` argument that it ignores for now. You may have guessed why it is there; section 5.9 reveals it.

```mermaid
flowchart TD
    A["question"] --> B["retriever.invoke: get the chunks"]
    B --> C["Join chunk texts with blank lines: context"]
    C --> D["Fill the system prompt template"]
    D --> E["llm.invoke with SystemMessage and HumanMessage"]
    A --> E
    E --> F["Return response.content"]
```

The LangChain-specific parts are just the nice packaging around `invoke` and the system and human message objects. Doing it yourself would be the same recipe: build the system prompt, query Chroma, then make a plain chat call with the system prompt and the user message. That would be about ten lines instead of five. In the lecturer's words, RAG is just not that difficult.

### 5.8 Test the pipeline

```python
answer_question("Who is Averi Lancaster?", [])
```

**Output:** `It notes there might be a typo in the name and says you may be referring to Avery Lancaster, then ...`

The lecturer tries several questions in turn:

| Question | What came back |
|---|---|
| Who is Avery? | Avery Lancaster is the co-founder and chief executive officer of InsureLLM, with the company since its founding. This is a real, grounded answer. |
| Who is Lancaster? | It copes with the last name alone, and resolves it to Avery Lancaster. |
| Who is Avery Lancaster? (spelled wrongly) | It notes there may be a typo and suggests Avery Lancaster. |

> [!important] This is real RAG
> The retrieval found chunks, the chunks went into the system prompt, and the LLM answered from them. Five lines of code.

**Why the typo works: fuzzy matching.** The vector for the misspelled name sits close to the vector for the correctly spelled name, even though the words differ. Compare this with the "nasty hack" from two days earlier, which just searched for the word Lancaster. The vector approach copes with first names, last names and typos.

**Suggested experiment.** Go to town with it: try different questions and different misspellings, and get a sense for what works and what does not. Remember this relies on `all-MiniLM-L6-v2` being fairly good at this kind of matching. If you are using the OpenAI embeddings, results should be even better.

### 5.9 Add a chat interface with Gradio

```python
gr.ChatInterface(answer_question).launch()
```

**Output:** `A chat window opens; asking a question returns a grounded answer.`

This is why `history` was in the signature. Gradio's chat function takes the message and the history. There is nothing magic about the name "chat", so any function that accepts a question and the history can be passed to `ChatInterface` as the callback.

For anyone not used to Gradio, the lecturer shows a quick proof. Temporarily make the function return `"bananas"`. Launch the interface, say "hi there", and the reply is "bananas". Ask "Who is Avery?" and the reply is still "bananas". Then put the real body back and launch again.

A chat with the real function:

> **You:** Who is Avery?
>
> **Assistant:** Avery Lancaster is the co-founder and chief executive officer of InsureLLM ... *(paraphrased)*
>
> **You:** What is Markellm? *(spelled wrongly on purpose)*
>
> **Assistant:** Markellm is InsureLLM's innovative insurance marketplace ... *(paraphrased)*

The second question was misspelled deliberately. The vector store handled the typo and looked up the proper product name, the same fuzzy matching seen above.

### 5.10 Closing the notebook

The notebook ends with the lecturer's grin: *Admit it, you thought RAG would be more complicated than that.*

In a nutshell, through a graphical user interface we have seen RAG take a question, turn it into a vector, look it up in Chroma, find the relevant context, put that into the system prompt, send it to an LLM and get back an answer that shows expertise. All in five lines, courtesy of LangChain.

---

## 6. From notebook to Python modules

The notebook is the experimenter's hat. At some point you take that hat off and put on the engineer's hat to build something ready for production, which means Python modules. The lecturer has already turned the notebook code into modules for you to read, and that is how you would do it yourself too.

### 6.1 Why modules and why a package

The modules sit together in one directory called `implementation`, a Python package. The reason is that later this week the lecturer will improve on this RAG and want a different implementation. You will also be asked to write your own and make it even better. One directory of swappable implementations makes that easy.

```mermaid
flowchart LR
    I["ingest.py"] -->|"writes vectors"| DB["Chroma in vector_db"]
    U["app.py: Gradio UI"] -->|"question and history"| A["answer.py"]
    A -->|"fetch_context"| DB
    A -->|"answer_question"| L["LLM"]
```

| File | Where | Job |
|---|---|---|
| `ingest.py` | `implementation/` | Read the knowledge base, split into chunks, embed, store in Chroma. It is yesterday's proper ingestion lab, tidied up. |
| `answer.py` | `implementation/` | Two functions the outside world can call: `fetch_context` and `answer_question` |
| `app.py` | `week5/`, the parent directory | A Gradio UI that calls `answer.py`. You can swap in a different implementation and keep the same UI. |

> [!important] The contract between the pieces
> A replacement implementation only has to provide `fetch_context` and `answer_question`, and use a consistent encoder. Everything else keeps working.

### 6.2 ingest.py and running it

`ingest.py` is the same logic as yesterday's proper lab with a little tidying. In order, it does the following:

| Step | What it does |
|---|---|
| Paths | Works out the right paths to the database and the knowledge base |
| Embeddings | Creates the Hugging Face embeddings |
| `fetch_documents` | Loads the documents using LangChain's loading code |
| `create_chunks` | Splits with the recursive character text splitter: chunk size 1000, overlap 200 characters |
| `create_embeddings` | Deletes Chroma if it already exists, then creates it from the chunks, the embeddings and the directory name, and prints the vector count with its dimensions |

When you run the file, it fetches the documents, creates the chunks and creates the embeddings. Because the vector store is rebuilt each time, the file can be part of a data pipeline: run automatically when a new file arrives, or by a scheduled job that runs it every hour.

*Preview (not from the lecture): a cron job is a task the computer runs automatically on a schedule.*

To run it, open a terminal in Cursor (Control+Shift+backtick, or the View menu then Terminal):

```bash
cd week5
cd implementation
ls                  # shows ingest.py and answer.py
uv run ingest.py
```

*Preview (not from the lecture): `uv run file.py` runs a Python file in the project's managed environment.*

**Output:** `... 413 vectors with 384 dimensions in the vector store, then "ingestion complete"`

That is a successful ingest run.

### 6.3 answer.py

`answer.py` is the same code as the lab notebook, with some changes. It has:

- The same imports, and a slightly fancier, platform-independent way of locating the vector database.
- The same embedding model, `all-MiniLM-L6-v2`. The model name appears in **two places**, in `ingest.py` and in `answer.py`, so changing the model means changing both.
- A separate setting for how many chunks are retrieved and included in the prompt. In the notebook the default gave four. Here it is set to five (`k` = 5), which is why you will see five chunks in the UI later.
- The same system prompt.
- The same vector store, retriever and LLM, the two key objects you can call `invoke` on.
- `fetch_context(question)`, which calls `retriever.invoke` on the question, passing in `k` so that five chunks come back.
- `answer_question(question, history)`, the big one. It is a bit longer than five lines, because it fixes two problems of the naive Gradio app.

> [!warning] Changing the encoder means more than one edit
> Change the model name in both modules, and re-run ingestion so the stored vectors match (see the warning in 5.3).

### 6.4 Hitch one, conversation history

The naive notebook version completely ignores history. If you ask "Who is Avery?" and then "And what did she do before?", it cannot answer, because every message is a brand-new conversation.

> [!important] An LLM is stateless
> Nothing is remembered between calls. If you do not pass in the history, the model does not have it, just as in the earlier example where telling the model your name and then asking who you are did not work.

The fix in `answer_question`:

1. Gradio passes the history as the normal list of dicts in the OpenAI format.
2. LangChain prefers its own message objects, such as a human message and an AI message.
3. The `convert_to_messages` function, imported from LangChain, converts the OpenAI-style messages into LangChain-style ones.
4. `llm.invoke` is then called with the system message plus the converted conversation.

If this is not clear, add some `print` statements, run it a few times, and you will see exactly what the converted messages look like.

### 6.5 Hitch two, the combined question

There is a second, subtler problem: what text should be used to look up context? The lecturer shows a small helper in `answer.py` for this, which builds a **combined question**.

| Strategy | Idea |
|---|---|
| Latest message only | Look up context using only the most recent user message |
| Whole conversation | Look up context using everything said so far |
| Each question separately | Look up context for each user question individually and gather it all |

There is no right answer. It depends on the use case and the scenario.

The lecturer's first version used only the latest message, and it failed. Ask "Who is Avery?" and it answers. Then ask "And what did she do before?". Even though the LLM sees the full history, the lookup is run on "what did she do before", which does not say who "she" is, so there is no relevant context.

The improved version fetches context based on **everything the user has said so far**, packaged into a combined question. LangChain used to do something like this behind the scenes, which gave less control. The lecturer prefers having it in our hands.

Again, `print` statements will show you what the combined question looks like.

**Exercise.** There is a nicer way to build the lookup text, perhaps based mostly on the most recent message and partly on the history. Think about what it might be. The lecturer says it will be revisited later in the week.

---

## 7. Running the app and finding its limits

### 7.1 The naive notebook UI breaks

Before the new interface, the lecturer shows a less polished one: the five-line notebook version with its Gradio UI.

> **You:** Who is Avery?
>
> **Assistant:** A good answer about Avery Lancaster, from a normal RAG lookup. *(paraphrased)*
>
> **You:** How much is her salary?
>
> **Assistant:** Samantha Green's current salary is 70,000. *(wrong person)*

Two things went wrong, which are exactly the two hitches from sections 6.4 and 6.5:

| Problem | Why it happened | The fix in the modules |
|---|---|---|
| History not passed to the LLM | The model has no idea "her" means Avery | Convert and pass the history |
| Lookup uses only "How much is her salary?" | The retrieval picks a random salary document, and the first one happens to be Samantha Green's: a red herring | Look up context using the combination of the user's messages, so Avery appears |

### 7.2 The module app works with history

From the `week5` directory:

```bash
uv run app.py
```

After a short pause while Gradio starts, a new window opens: the InsureLLM expert assistant.

- The conversation is on the left.
- The retrieved context appears on the right, along with each chunk's source.
- **White text** is what was actually given to the LLM.
- **Orange text** is a note of the metadata showing where it came from. It was **not** given to the LLM.
- There are five chunks, because `k` is 5.

> **You:** Who is Avery?
>
> **Assistant:** A good answer about Avery Lancaster. *(paraphrased)*
>
> **You:** And what is her salary?
>
> **Assistant:** States Avery Lancaster's current salary, which appears in the second retrieved chunk. *(paraphrased)*

The right-hand context for the second question is still all about Avery, and the chat was sent with the history. This is RAG with history and with a context lookup that understands the conversation.

### 7.3 The missing full name

Next the lecturer finds one employee's HR record in the knowledge base: Maxine Thompson, who was the inaugural Innovator of the Year in 2023, receiving a prestigious award. It is a challenging case for retrieval.

> **You:** Who won the prestigious Innovator of the Year award?
>
> **Assistant:** Maxine was recognised ... *(paraphrased)*

The answer is right, and the right-hand side shows the chunk mentioning the award within her promotion. But the answer says only "Maxine", not "Maxine Thompson".

> [!warning] A chunk can answer the question yet miss crucial context
> The chunk that was found mentions the award nicely, but the full name sits at the top of the HR document, not in that chunk. The result is an okay but not perfect answer. This is a nasty little problem with chunking.

### 7.4 Changing topic breaks retrieval

Start a new conversation and chat about Avery first, then switch topic.

> **You:** Who is Avery?
>
> **Assistant:** A good answer about Avery. *(paraphrased)*
>
> **You:** And what did Avery do before?
>
> **Assistant:** Before founding InsureLLM she worked as a senior product manager ... *(paraphrased)*
>
> **You:** Who won the prestigious Innovator of the Year award?
>
> **Assistant:** It does not know. *(paraphrased)*

Strangely, the same question that worked before now fails. The right-hand side shows why: the lookup is still returning chunks about Avery.

```mermaid
flowchart LR
    A["Turn 1: Who is Avery?"] --> C["Combined question"]
    B["Turn 2: What did Avery do before?"] --> C
    D["Turn 3: Who won the award?"] --> C
    C --> R["Retrieval is dominated by Avery"]
    R --> X["The award chunk is not found"]
```

> [!warning] Fixing one problem created another
> Combining all the user's messages made follow-up questions work. But it also drags old topics along, so when the conversation changes subject, the lookup is still dredging up the earlier context. There are many ways to fix this, and some are better than others. The next couple of days work on problems like this.

### 7.5 RAG is hit and miss

| Test | Result | Lesson |
|---|---|---|
| Who is Avery? | Good | Basic RAG works |
| How much is her salary (notebook version) | Wrong person | Needs history and a better lookup |
| Who is Avery, then her salary (module app) | Good | Combined lookup fixes follow-ups |
| Who won the Innovator of the Year award | Right person, first name only | Chunks can lose context from elsewhere in the document |
| Switch topic after talking about Avery | No answer | The combined lookup drags old topics along |

The lecturer's overall message: RAG is a very experimental, quite hacky approach to looking up relevant context, and it can frequently go wrong. You can find examples where it works brilliantly, but it is easy to knock off track.

The right way to approach it is to treat each problem as a new problem to solve. It is like whack-a-mole: you find a problem and fix it, then find another. Sometimes fixing one causes another, as happened with the history change. A lot of RAG is getting after these puzzles and making the system better through a series of techniques. There is also a way to do this more scientifically, which is tomorrow's topic.

---

## 8. Your mission before tomorrow

Bring up the user interface yourself and hunt for the rough edges.

```bash
cd implementation
uv run ingest.py      # populates the vector store
cd ..
uv run app.py         # launches the UI from the week5 directory
```

Then experiment:

1. Find what it is good at and what it is bad at.
2. Look at the chunks on the right. Understand why those chunks are being surfaced.
3. Try to get really great examples of RAG showing deep expertise about information buried in the documents.
4. Try to find cases where it foolishly cannot answer something that is clearly in the documents.
5. Keep a list of the blind spots and rough edges. The next days will go after them.

Other suggestions from today:

- Try typos in names and products, as in the notebook.
- Add `print` statements to see the converted history and the combined question.
- Think about a better way to build the lookup text than the combined question.
- You can also try swapping in a different LLM class (see 5.1), or choose to redo ingestion with the OpenAI embeddings, as long as you stay consistent.

The lecturer adds a celebration: you have built a RAG product. If you are a wine drinker, that deserves a nice glass, maybe even champagne.

---

## 9. Key takeaways

- RAG is: embed the question, retrieve the closest chunks from the vector store, put them into the prompt, and let the LLM answer.
- Choosing an encoder and choosing a vector store are two separate decisions.
- LangChain's two key abstractions are the LLM and the retriever. Both respond to `invoke`.
- Using the same embedding model for ingestion and for queries is mandatory. A mismatch produces a dimension error.
- Temperature controls how the next token is picked. 0 always takes the most likely one. It is not creativity, and it does not guarantee reproducibility. For creativity, use the system prompt.
- The core pipeline is five lines: retrieve, join the chunk texts, format the system prompt, invoke the LLM, return the content.
- Vector matching gives fuzzy matching: misspelled names and products still find the right chunks.
- LLMs are stateless, so history must be passed in. LangChain's `convert_to_messages` converts Gradio's OpenAI-style history.
- What text you use for the lookup is a design choice with no single right answer. Using only the latest message loses the subject, and using everything drags old topics along.
- Chunks can answer a question while missing context from the rest of the document, such as a full name.
- Implementations live in a swappable package: `ingest.py` and `answer.py` (with `fetch_context` and `answer_question`) plus `app.py` for the UI.
- RAG is a conjuring trick. It looks like an expert on the whole knowledge base, but at any moment it only has a few chunks, found by vector similarity, in the prompt. It is quite easy to build, but it has rough edges, and tackling them is like whack-a-mole.

---

## 10. What comes next

Tomorrow the lecturer gets more disciplined:

- You will learn the importance of **evaluations** (evals): measuring how effective your RAG system is.
- You will experiment with encoders and chunking strategies.
- You will use metrics to gauge how much difference each change makes, and to decide between solutions.

The rough edges you collect today (the missing full name, the topic-switch failure and anything else you find) are the list of problems that gets fixed as the RAG gets better and better, starting tomorrow. The lecturer also says better ways of building the lookup will be discussed later in the week.

---

## 11. Glossary

| Term | Meaning |
|---|---|
| RAG | Retrieval-augmented generation: retrieve relevant chunks, put them in the prompt, and let the LLM answer from them |
| Encoder / embedding model | A different kind of LLM from the usual autoregressive ones that turns text into a vector |
| Vector | A list of numbers representing a piece of text, which the vector store can compare for closeness |
| Dimensions | The length of a vector. Hugging Face `all-MiniLM-L6-v2` gives 384, as the ingest run prints |
| Chunk | A slice of a document stored as its own vector (size 1000 characters in this course) |
| Chunk overlap | The characters shared between neighbouring chunks (200) |
| Knowledge base | The four folders of company documents that get ingested |
| Vector store | A database that is quick at finding vectors close to a given one |
| Chroma | The open-source vector store used here |
| Retriever | LangChain's abstraction wrapping the vector store and the embedding model |
| LLM abstraction | A LangChain object wrapping a chat model, such as `ChatOpenAI`, that can be swapped for another provider |
| `invoke` | The common LangChain method for running a retriever, an LLM and many other objects |
| Runnable | LangChain's name for anything you can `invoke`. Less prominent in LangChain 1.0 |
| `Document` | The LangChain object a retriever returns: an id, metadata and page content |
| `SystemMessage` / `HumanMessage` | LangChain message objects used instead of a list of dicts |
| System prompt template | The instruction text with a `{context}` placeholder |
| Context | The retrieved chunk texts, joined with blank lines, placed into the system prompt |
| `response.content` | How you pluck the text out of an LLM response in LangChain |
| Temperature | A setting for how the next token is picked: 0 takes the most likely one, higher allows more variety |
| Random seed | A setting that makes the random numbers repeat. Used with temperature 0 to improve reproducibility |
| Fuzzy matching | Finding the right chunk despite typos, because the vectors are close |
| Semantic search | Searching by meaning using vector similarity rather than keywords |
| `gr.ChatInterface` | Gradio's chat UI, which calls your function with the message and the history |
| History | The list of earlier messages Gradio passes to your function |
| Stateless | An LLM remembers nothing between calls, so you must pass the history |
| `convert_to_messages` | LangChain function that turns OpenAI-style messages into LangChain messages |
| Combined question | The text built from everything the user has said so far, used for the context lookup |
| `k` | How many chunks the retriever returns (5 in `answer.py`) |
| `ingest.py` | Module that reads, chunks, embeds and stores the knowledge base |
| `answer.py` | Module providing `fetch_context` and `answer_question` |
| `app.py` | The Gradio UI that calls `answer.py` |
| Evals | Evaluations that measure how well a RAG system works. The topic for tomorrow |