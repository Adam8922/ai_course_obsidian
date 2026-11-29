---
title: "RAG Day 2 Explained: Vectors, Chunks, Chroma and Embedding Models"
aliases:
  - RAG Day 2
  - Week 5 Day 2
  - Vectors for RAG
tags:
  - ai-course
  - rag
  - langchain
  - chroma
  - embeddings
  - week-5
lab: https://colab.research.google.com/drive/1KFPxk-T6ygzn3Np0najUHNM9WtAZ16fd?hl=en-US
---

# RAG Day 2 Explained: Vectors, Chunks, Chroma and Embedding Models

> [!summary]
> Day 2 is vectors day. We split the Insurellm knowledge base into chunks, turn each chunk into a vector with an encoder model, store the vectors in Chroma, and then look at them as 2D and 3D maps. Three lessons to remember: chunking is trial and error, the encoder (not the database) creates the vectors, and swapping the encoder changes how cleanly the data separates by meaning.

## Map of this note

- [[#1. What today is]] - the goals and the three parts of the day
- [[#2. The big idea, restated]] - fuzzy search with vectors
- [[#3. LangChain, the good and the bad]] - pros, cons and the wider ecosystem
- [[#4. Lab Part A, divide the documents into chunks]] - why we chunk, loading, splitters, chunk size
- [[#5. Encoders versus vector stores]] - two different things, popular choices, what to worry about
- [[#6. Lab Part B, make vectors and store them in Chroma]] - the first vector store
- [[#7. Lab Part C, visualize the vectors]] - t-SNE in 2D and 3D
- [[#8. Experiment, swap the encoder]] - small and large OpenAI encoders compared
- [[#9. Key takeaways]]
- [[#10. What comes next]]
- [[#11. Glossary]]

## 1. What today is

The lecturer opens by saying this is the day they have been looking forward to for some time: the day of vectors for RAG. Today goes deeper on LangChain, then looks at actual vectors, puts them in Chroma and visualizes them.

The project is unchanged. It is an expert knowledge worker for Insurellm, an insurance tech company: a question-answering agent for its employees that must be accurate while the solution stays low cost. RAG (Retrieval Augmented Generation) is what the project uses to get that accuracy.

By the end of today you should be able to:

- explain LangChain, the good and the bad
- work with popular encoders, also known as embedding models
- divide documents into chunks
- turn chunks into vectors
- put those vectors in a vector store

All of that happens in one day.

| Part | What we do | Tools |
| --- | --- | --- |
| A | Divide the documents into chunks | LangChain document loaders and text splitters |
| B | Encode the chunks into vectors and put them in Chroma | An encoder model and Chroma |
| C | Visualize the vectors | t-SNE and Plotly |

```mermaid
flowchart LR
    D["Documents"] --> C["Chunks"]
    C --> E["Encoder model"]
    E --> V["Vectors"]
    V --> S["Chroma vector store"]
    S --> M["2D and 3D maps"]
```

## 2. The big idea, restated

The big idea of RAG is to use vectors for a kind of semantic search: a fuzzy search that finds relevant content. Today that idea replaces the simplistic lookup built the day before.

That earlier version took the user's question, broke it into words, and checked whether the knowledge base had anything about those words. The lecturer calls it janky, because you may miss important information. What you really want is a fuzzy search on the text.

The fuzzy version works like this:

1. The user asks a question.
2. An encoding LLM creates a vector that represents the meaning of the question.
3. That vector is looked up in a vector database, which is quick at finding information similar to the vector you pass in.
4. The matching information is collected.
5. It is passed in the prompt to the LLM.
6. The answer that comes back is based on that relevant context.

```mermaid
flowchart TD
    Q["User asks a question"] --> E["Encoder turns the question into a vector"]
    E --> V["Vector database finds similar information"]
    V --> C["Collect the relevant context"]
    C --> P["Pass the context in the prompt to the LLM"]
    P --> A["Answer based on that context"]
```

Today builds the part that makes this lookup possible: documents into chunks, chunks into vectors, vectors into a vector store.

## 3. LangChain, the good and the bad

### 3.1 What LangChain is

LangChain is an open-source framework, launched in October 2022 by Harrison Chase, who later formed a company around it. It is a common framework, sometimes called an abstraction layer. It lets you interface with many different models and stitch them together, for example into the RAG pipelines we build this week.

The lecturer's way of putting it: a layer that lets you glue together, or chain together, different LLMs to accomplish a business task.

A new version was released very recently, in October 2025. It is a significant overhaul that includes repackaging much of LangChain, so there is effectively a pre-1.0 and a post-1.0 LangChain. The course works with 1.0.

### 3.2 The good

| Pro | Why it matters |
| --- | --- |
| Quick to glue LLMs together | Assistants, RAG and summarization tasks get to market much faster |
| Robust tools out of the box | Using tools is very quick to set up |
| Enterprise adoption | It took off in a big way during 2023, so many enterprise projects use it. It is good resume material and you will come across it often |

### 3.3 The bad

| Con | Why |
| --- | --- |
| Less needed than it used to be | When LangChain arrived (2022 to 2023), calling OpenAI, Anthropic and Gemini yourself was quite different for each, so a unifying layer was badly needed. Now every provider has an OpenAI-compatible endpoint, so you can use the OpenAI Python client and just switch the base URL, which is plain configuration. Tools and prompt templates have also converged on common patterns |
| It became heavyweight | It started as a fairly lightweight abstraction layer but has grown and grown. There is a lot of terminology and many concepts, and even its own language, LCEL, which has not really taken off (though some people use it). The learning curve is steep |
| It can feel like a legacy product | Some of it is left over from a prior age, such as the human message and AI message classes. In most people's minds those have been replaced by the simple list of dicts we know from OpenAI |

The lecturer also points to lighter options. LiteLLM, met earlier in the course, is very lightweight: you can switch between models with a tiny learning curve, whereas LangChain is a lot more to sign up for.

| | LangChain | LiteLLM |
| --- | --- | --- |
| Weight | Heavyweight | Very lightweight |
| Learning curve | Big | Tiny |
| Packages | Many separate packages | One package; import it and use any LLM |

### 3.4 The wider ecosystem

LangChain is part of the LangChain company, which has other offerings:

- **LangGraph** is something very different. It connects agents together in a dependency graph, and the lecturer covers it in their agent course.
- **LangSmith** is an observability platform.
- There are other products as well, so a big ecosystem is built around LangChain.

> [!note] A candid verdict
> The lecturer wants you to get a balanced picture and then judge for yourself over the next few days. You will see the best of LangChain: a RAG pipeline in a couple of lines of code. You may also see some rough edges, such as the learning curve and the extra terminology. There is a lot to like, and a couple of things to watch out for.

## 4. Lab Part A, divide the documents into chunks

*Outputs below are abbreviated, and the exact wording varies from run to run.*

### 4.1 Why split documents at all

The lecture picks up in the notebook for Week 5, Day 2. (A side note from the lecturer: this is their first time in Cursor version 2, which can flip between the editor and agents, with several agents running at once.)

The knowledge base holds all sorts of information: employee HR records, product material, contracts and company documents. A user's question will usually relate to just one part of one document.

If we built one vector for a whole document, a question would be much less likely to match it directly. So the aim is to split each document into fragments at just the right granularity, so that one fragment can address a few different questions.

| Approach | What a question has to match | Effect |
| --- | --- | --- |
| One vector per whole document | An entire document with many topics mixed together | Much less likely to match directly |
| One vector per chunk | A small fragment of the document | The best chance that one fragment answers the question |

> [!important] Chunking is experimental
> Figuring out how to divide documents into chunks is one part of RAG that is super experimental and full of trial and error. There is no one rule to get chunking right, as the experiments below show.

### 4.2 Imports

There are a ton of imports today, and many of them are LangChain related.

```python
# Standard library
import glob
import os

# Third-party
import numpy as np
import plotly.graph_objects as go
import tiktoken
from dotenv import load_dotenv
from sklearn.manifold import TSNE

# LangChain
from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
```

Step by step:

1. `glob` and `os` help us walk through the directory structure and read paths.
2. `numpy` holds the vectors as an array later on.
3. `tiktoken` counts the tokens in the knowledge base.
4. `load_dotenv` reads the `.env` file with our keys.
5. `TSNE` (from scikit-learn) and `plotly` squeeze the vectors down and draw them in Part C.
6. The LangChain imports each come from a different package, listed below.

| Package | What it gives us |
| --- | --- |
| `langchain_openai` | All the LangChain classes related to OpenAI (here `OpenAIEmbeddings`) |
| `langchain_chroma` | The classes for Chroma, the database we use |
| `langchain_huggingface` | The Hugging Face classes (here `HuggingFaceEmbeddings`) |
| `langchain_community` | The document loaders, which load documents from disk. This package is a bit like community contributions, where people add open-source work |
| `langchain_text_splitters` | The part of LangChain responsible for turning documents into chunks |

> [!note] LangChain is many packages
> LangChain is split into several packages that you pip install separately, and they typically have different sets of dependencies. Compare LiteLLM, which was one package: import it and use any LLM. The many packages are another sign of how heavyweight LangChain is.

> [!warning] Slow imports
> Running this import cell takes a fair bit of time, because there is such a lot going on.

### 4.3 Setup

```python
# price is a factor for our company, so we're going to use a low cost model

MODEL = "gpt-6-luna"
db_name = "vector_db"

load_dotenv(override=True)
openai_api_key = os.getenv('OPENAI_API_KEY')

if openai_api_key:
    print(f"OpenAI API Key exists and begins {openai_api_key[:8]}")
else:
    print("OpenAI API Key not set")
```

Step by step:

1. `MODEL` is the low-cost model chosen for the project. Price matters to the company, and the lecturer wants something cheap and fast. Today it only appears in the token-count message.
2. `db_name` is the name of the folder where our vector database will live. It is called `vector_db`.
3. `load_dotenv(override=True)` loads the variables from the `.env` file.
4. `os.getenv('OPENAI_API_KEY')` reads the key.
5. The `if` / `else` checks that the key exists and prints only its first 8 characters. The lecturer confirms the key is there and all is good.

### 4.4 How big is the knowledge base

Before using any LangChain code, the lecturer wants to look at the documents themselves. First, the character count.

```python
# How many characters in all the documents?

knowledge_base_path = "knowledge-base/**/*.md"
files = glob.glob(knowledge_base_path, recursive=True)
print(f"Found {len(files)} files in the knowledge base")

entire_knowledge_base = ""

for file_path in files:
    with open(file_path, 'r', encoding='utf-8') as f:
        entire_knowledge_base += f.read()
        entire_knowledge_base += "\n\n"

print(f"Total characters in knowledge base: {len(entire_knowledge_base):,}")
```

Step by step:

1. The pattern `knowledge-base/**/*.md` with `recursive=True` matches every markdown file in every subfolder of the knowledge base.
2. `glob.glob` returns the list of paths, and the first print says how many files there are.
3. We start with an empty string called `entire_knowledge_base`.
4. For each file we open it as UTF-8, read it, and add its text to the string, followed by a blank line.
5. The last print shows the total number of characters, with thousands separators.

**Output:** `Found 76 files in the knowledge base | Total characters in knowledge base: ~300,000`

Next, the token count.

```python
# How many tokens in all the documents?

# gpt-6-luna isn't in tiktoken yet, so we use the encoding of recent OpenAI models
encoding = tiktoken.get_encoding("o200k_base")
tokens = encoding.encode(entire_knowledge_base)
token_count = len(tokens)
print(f"Total tokens for {MODEL}: {token_count:,}")
```

Step by step:

1. `tiktoken.get_encoding("o200k_base")` loads the encoding used to count tokens.
2. `encoding.encode(...)` turns the whole knowledge base into a list of tokens.
3. `len(tokens)` is the token count, which we print.

**Output:** `Total tokens for gpt-6-luna: ~64,000`

| Measure | Value |
| --- | --- |
| Files | 76 |
| Characters | About 300,000 |
| Tokens | Almost 64,000 |

Almost 64,000 tokens would fit in the context window of any major model. The lecturer points out that you could literally put the entire knowledge base into a call to OpenAI. It would get more pricey every time you call it with that whole context, a bit like putting all of Hamlet in every single time, but it could be done.

> [!important] The point of RAG is scale
> Imagine this data were 10 times bigger, or 100 times bigger. You would very quickly reach a point where you could not do it. The idea of RAG is to scale and support massive knowledge bases while still getting high-quality answers from the LLM. Later in the course the lecturer builds a knowledge base with 400,000 documents, and their AI in production course goes bigger still. Today's example is medium scale, so picture it going up by two orders of magnitude.

### 4.5 Loading documents into LangChain

Now for some LangChain code. We load the documents and turn each one into a LangChain object called a `Document`.

```python
# Load in everything in the knowledgebase using LangChain's loaders

folders = glob.glob("knowledge-base/*")

documents = []
for folder in folders:
    doc_type = os.path.basename(folder)
    loader = DirectoryLoader(
        folder,
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={'encoding': 'utf-8'},
    )
    folder_docs = loader.load()
    for doc in folder_docs:
        doc.metadata["doc_type"] = doc_type
        documents.append(doc)

print(f"Loaded {len(documents)} documents")
```

It looks like a lot of code, but not much is happening.

1. `glob.glob("knowledge-base/*")` lists the folders inside the knowledge base. There are four: company, contracts, employees and products.
2. `documents` starts as an empty list.
3. For each folder, `doc_type` is the name of the directory, found with `os.path.basename`.
4. `DirectoryLoader` is a LangChain community class that takes a whole directory and loads everything in it. Here it takes the markdown files in all nested subfolders (`glob="**/*.md"`), reads each with `TextLoader`, and uses the `utf-8` encoding, which makes sure it works on PCs as well as Macs.
5. `loader.load()` returns the folder's documents.
6. For each document we set `doc.metadata["doc_type"]` to the folder name, then add it to the list.
7. The print shows how many documents were loaded.

**Output:** `Loaded 76 documents`

This is not much more sophisticated than the day before, when we loaded documents as plain strings. But each one is now a LangChain `Document`, and you can inspect one.

```python
documents[1]
```

The lecturer's example is a product document. It is a LangChain object called a `Document`.

**Output:** `Document(metadata={'source': '...', 'doc_type': 'products'}, page_content='...')`

| Field | Meaning |
| --- | --- |
| `metadata['source']` | Where the document came from |
| `metadata['doc_type']` | The label we added ourselves. For a product document it is the word `products` |
| `page_content` | The complete contents of that page |

> [!tip] Look inside
> Check these fields out yourself and go through the documents list to get a sense of what we just loaded.

### 4.6 Text splitters and overlap

Splitting a document into chunks is again very experimental and empirical: you try different things. LangChain has several text splitter classes that break a document into smaller pieces.

| Splitter | How it works |
| --- | --- |
| `CharacterTextSplitter` | The simplest one. It does what it says on the tin and chops the text up by characters |
| `RecursiveCharacterTextSplitter` | Sounds fancy but is not. It tries a hierarchy of split points so it breaks where it thinks there is a natural break in the document |

The recursive splitter first tries to split wherever there are a couple of empty lines between sections. If it needs to, it then tries a single empty line, then the ends of sentences and similar points (the lecturer also describes this last step as splitting on spaces).

```mermaid
flowchart TD
    D["A document"] --> A["Split on double blank lines"]
    A --> B["Still too big? Split on single blank lines"]
    B --> C["Still too big? Split on sentence ends and spaces"]
    C --> K["Chunks of roughly the chunk size"]
```

You tell it roughly how many characters you want in each chunk, and how much overlap you want between neighbouring chunks.

Why overlap? A question might be answered by one paragraph. If we just split the document, the answer could land in the middle of a split and be chopped in half. With overlap, that is less likely, and it is often the case that a question maps nicely to at least one chunk.

> [!note] How do we know a strategy works best?
> The process is trial and error: experiment with different chunking strategies and see which works best. The natural next question is what "works best" even means. The lecturer calls that an excellent thought, says fear not, and promises to cover it later in the week, as one of the most essential aspects of a RAG workflow.

### 4.7 Chunking the documents

```python
# Divide into chunks using the RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)
chunks = text_splitter.split_documents(documents)

print(f"Divided into {len(chunks)} chunks")
print(f"First chunk:\n\n{chunks[0]}")
```

Step by step:

1. We create the splitter with `chunk_size=1000` and `chunk_overlap=200`: chunks of about 1,000 characters, with a 200-character overlap between neighbours.
2. `split_documents(documents)` splits every document into chunks.
3. We print how many chunks we got, and the first one.

**Output:** `Divided into 413 chunks | First chunk: ...a piece of a product summary...`

Our 76 documents became 413 chunks. The first one is just a chunk of a product summary, a fragment of the full document.

Each chunk carries the metadata of the document it came from. That is how the `doc_type` label travels along, and Part C uses it to colour the points.

Now look at another one.

```python
chunks[100]
```

**Output:** `Document(metadata={'source': '...', 'doc_type': '...'}, page_content='7 Business Continuity ...')`

Chunk 100 comes out of one of the source documents and begins at a section on business continuity (item seven). Again it is just a fragment of a document.

### 4.8 Experiment with chunk size

| `chunk_size` | Chunks produced |
| --- | --- |
| 1000 | 413 |
| 800 | 532 |

Change the chunk size down to 800 and you end up with more chunks, because each one is smaller. Then put it back to 1000, which is what the rest of the day uses.

Things the lecturer asks you to do:

- Try it out and get a sense of what chunk overlap looks like.
- Convince yourself there is nothing very clever going on. It is basically just dividing up the documents, and different chunk sizes give different numbers of chunks.
- Go through the chunks and satisfy yourself that they do make up the documents.
- Look up the other kinds of text splitter if you want to go deeper into turning documents into useful chunks.

That is the first quick look at LangChain and at its document splitters. The lecturer now puts the notebook aside and changes topic.

## 5. Encoders versus vector stores

The lecturer changes topic to encoders, or embedding models, which were introduced the day before. These are models that are good at taking text and turning it into a set of numbers. You can think of the result as a vector: a location in space, sometimes known as a vector embedding.

### 5.1 Encoders and vector databases are two different things

The lecturer wants to distinguish these two steps very carefully, and says it is a recurring theme today.

1. **Turning text into a vector** uses an encoder.
2. **Storing that vector** happens in a vector database, such as Chroma.

A vector database is a particular type of database that is very quick at queries. These are not SQL queries in the way you may know them. They ask which piece of data has a vector closest to this one, so vector databases are quick at vector-based retrieval. That is their whole point.

But they do not come up with the vectors. The vector is not created by Chroma. It is created by an encoder model, an LLM.

| | Encoder model | Vector database |
| --- | --- | --- |
| Job | Turns text into a vector | Stores vectors and quickly finds the ones closest to a given vector |
| Creates the vectors? | Yes | Never |
| Examples | OpenAI text-embedding-3-small, all-MiniLM-L6-v2 | Chroma, FAISS |
| What to worry about | Which model is best for your problem | Infrastructure: cost, performance, scale |

```mermaid
flowchart LR
    T["Text chunk"] --> E["Encoder model"]
    E --> V["Vector"]
    V --> S["Vector store"]
    Q["Question as a vector"] --> S
    S --> R["Closest chunks"]
```

> [!warning] Easy to confuse
> When we look at the code, it somewhat conflates the two, because you create them at the same time and associate them together. It can get confusing, so keep this in mind: the vector database is where the vectors get stored, but it is not where they are created. They are created by an encoder model.

### 5.2 Popular encoders

| Encoder | Who made it | Notes |
| --- | --- | --- |
| word2vec | Where it all began | Takes a single word and turns it into a vector. It is not used for this purpose today, only for historical reasons. This is the "king minus man plus woman is queen" example mentioned before |
| BERT | Google, 2018 | A transformer encoder so powerful that it is still somewhat used today |
| text-embedding-3-small | OpenAI | A modern OpenAI encoder |
| text-embedding-3-large | OpenAI | The companion to the small one. We will use both at some point |
| Gemini Embedding 001 | Google | Their embedding model, and a very popular one |
| all-MiniLM-L6-v2 | Hugging Face, in the sentence-transformers package | Hugging Face has a ton of open-source encoders. This is the most popular one, the one we use, and one you will come across many, many times |

### 5.3 Popular vector stores

The lecturer gets asked a lot which vector store is best.

| Store | Type | Notes |
| --- | --- | --- |
| Chroma | Open source | Easy to use and free. It is the one we use today |
| FAISS | Open source, from Meta | Stands for Facebook AI Similarity Search, from before the name change. Very popular, but not really a database. It is an in-memory tool that takes vectors and does in-memory vector search |
| Pinecone | Paid | A managed database offering. You pay to scale, and it is very much more powerful |
| Weaviate | Paid | Another popular managed offering like Pinecone |
| Postgres | Mainstream relational database | You can put vectors in it |
| Mongo | Mainstream NoSQL, document-based database | You can put vectors in it |
| Elasticsearch | High-performance search platform | Takes vectors natively. It is what the lecturer uses in their day job, with about 200 million vectors. A search that filters and finds similar vectors takes a couple of seconds, which is blazingly fast |

Paid pure vector databases have become less common in recent years (this whole area is very new). The reason is that mainstream database providers now support vectors natively, so there is less need to adopt a pure vector database like Pinecone. Elasticsearch works like a native search engine that also supports vector similarity.

### 5.4 Which one should you worry about

People often get confused between the encoder and the vector store, and that is why the question about vector stores keeps coming up.

- **The encoder matters most.** Different embedding models perform very differently in different use cases. That needs a lot of experimenting and testing, as we do this week, to find which model works best for your business problem and surfaces the most relevant content.
- **The vector store is an infrastructure choice.** It is like any other database choice: a trade-off between cost and performance, plus your ability to scale, resiliency, backups and security. It can work with whichever encoder you pick.

There are exceptions. High-end platforms can support different kinds of similarity search, such as special performance-optimized searches that only look in certain regions of space. So there is some overlap, but it is relatively light most of the time.

> [!important] Where to spend your energy
> As an AI engineer, focus on the embedding model: how are you creating vectors from text? The database decision is more of an infrastructure call, a trade-off between cost and performance.

## 6. Lab Part B, make vectors and store them in Chroma

Back to the notebook, right where we left off. We have 413 chunks. Now we make vectors from them and store them in Chroma, using the open-source `all-MiniLM-L6-v2` embedding model from Hugging Face.

### 6.1 About the Hugging Face token

In Week 3 you set up a Hugging Face account and got an `HF_TOKEN`. At this point you might want to add it to your `.env` file and run `load_dotenv(override=True)`.

> [!tip] Probably not needed
> The lecturer believes you do not need to be logged in to Hugging Face to use this model, because it is publicly available. If you do get a Hugging Face login error, add the token to your `.env` file and be sure to rerun `load_dotenv(override=True)`. You will need the token for Week 8 anyway, so you may want to set it up regardless.

### 6.2 Create the vectors and the Chroma store

```python
# Pick an embedding model

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
# embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

if os.path.exists(db_name):
    Chroma(
        persist_directory=db_name,
        embedding_function=embeddings,
    ).delete_collection()

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=db_name,
)
print(f"Vectorstore created with {vectorstore._collection.count()} documents")
```

Step by step:

1. `embeddings` is the encoder: a LangChain `HuggingFaceEmbeddings` object for the model `all-MiniLM-L6-v2`. The commented line is an OpenAI alternative that we use in section 8.
2. The `if` checks whether a folder called `vector_db` already exists. The lecturer has one from an earlier run. If it exists, we open it and delete its collection so we start fresh. This lets you run the cell again and again. If the folder does not exist, the next line simply creates it.
3. `Chroma.from_documents(...)` is the line that builds the store. `Chroma` here is a LangChain object that represents the Chroma database: a free, open-source database with SQLite running behind it. It gets created on your computer without any more work from you.
4. We pass in the three things it needs: the chunks (413 of them), the embedding model (the encoder), and the name of the directory where it is stored.
5. The print shows how many items ended up in the store.

**Output:** `Vectorstore created with 413 documents`

```mermaid
flowchart LR
    C["413 chunks"] --> E["Encoder: all-MiniLM-L6-v2"]
    E --> V["413 vectors"]
    V --> S["Chroma, stored in vector_db"]
```

When you run it, all 413 chunks are turned into vectors and put in the store. Open the `vector_db` directory and it is full of SQLite files: in fact a database with 413 chunks in it. If you just ran that, you created your very first vector data store. Congratulations.

> [!warning] Passed together, but not tied together
> You pass the chunks, the encoder and the directory into Chroma in one go, which is exactly why it is easy to conflate the database with the embedding model. But the embedding model is not really associated with Chroma. Any embedding model could be passed in there.

### 6.3 Look inside the store

Now we dig into the store to see what we have.

```python
# Let's investigate the vectors

collection = vectorstore._collection
count = collection.count()

sample_embedding = collection.get(
    limit=1,
    include=["embeddings"],
)["embeddings"][0]
dimensions = len(sample_embedding)
print(
    f"There are {count:,} vectors with {dimensions:,} "
    "dimensions in the vector store"
)
```

Step by step:

1. `collection` is the collection inside the store. A collection is like what we would call a table in a relational database. We only have one.
2. `collection.count()` asks how many items it holds.
3. `collection.get(limit=1, include=["embeddings"])` fetches one object from the store, including its vector.
4. `len(sample_embedding)` is the number of dimensions: how many numbers make up one vector.
5. The print reports both.

**Output:** `There are 413 vectors with 384 dimensions in the vector store`

So there are 413 vectors in Chroma, and 384 numbers are associated with each one.

> [!important] Where the 384 comes from
> Those 384 dimensions are not a feature of Chroma. Chroma can take vectors of any size. It is a feature of the Hugging Face `all-MiniLM-L6-v2` embedding model, which turns text into a 384-dimensional vector. That is where the vectors came from.

## 7. Lab Part C, visualize the vectors

### 7.1 Why visualize

The lecturer is a big believer in visualizing your data and exploring it, and we will do it many times over the next few weeks. Visualizing information held in vectors can be particularly insightful:

- It lets you spot outliers, interesting trends and problematic trends.
- It gives you a real intuition for what it means to have our data represented by vectors.

### 7.2 Prework

First we pull everything we need out of the database.

```python
# Prework

result = collection.get(include=['embeddings', 'documents', 'metadatas'])
vectors = np.array(result['embeddings'])
documents = result['documents']
metadatas = result['metadatas']
doc_types = [metadata['doc_type'] for metadata in metadatas]
colors = [
    ['blue', 'green', 'red', 'orange'][
        ['products', 'employees', 'contracts', 'company'].index(t)
    ]
    for t in doc_types
]
```

Step by step:

1. `collection.get(...)` returns the vectors, the documents (really the chunk texts) and the metadata for every item.
2. `vectors` becomes a numpy array of all the vectors.
3. `documents` is now the list of chunk texts, and `metadatas` the metadata for each one.
4. `doc_types` picks the `doc_type` label out of each chunk's metadata.
5. `colors` gives each point a colour based on its type:

| `doc_type` | Colour |
| --- | --- |
| products | blue |
| employees | green |
| contracts | red |
| company | orange |

### 7.3 Squeezing 384 dimensions into 2

There is a problem, and it is with us humans. We are not very good at seeing anything above three dimensions. We cannot see things in 384 dimensions because we have no idea what that even means.

Luckily, mathematicians have come to put us out of our misery. There are a few techniques, such as PCA, and the one we use, t-SNE.

t-SNE stands for t-distributed stochastic neighbor embedding. You do not need to know what that stands for. What you need to know is that it is a very popular technique for taking higher-dimensional data and projecting it down to, say, two dimensions, so that:

- things that are close together in 2D are likely to be close together in the many-dimensional space
- things that are far apart in 2D are likely to be far apart in the many-dimensional space

It is a statistical technique, and you can read all about it on Wikipedia.

```mermaid
flowchart LR
    A["384-dimensional vectors"] --> T["t-SNE"]
    T --> B["2D points"]
    T --> C["3D points"]
```

### 7.4 The 2D map

```python
# We humans find it easier to visualize things in 2D!
# Reduce the dimensionality of the vectors to 2D using t-SNE
# (t-distributed stochastic neighbor embedding)

tsne = TSNE(n_components=2, random_state=42)
reduced_vectors = tsne.fit_transform(vectors)

# Create the 2D scatter plot
fig = go.Figure(data=[go.Scatter(
    x=reduced_vectors[:, 0],
    y=reduced_vectors[:, 1],
    mode='markers',
    marker=dict(size=5, color=colors, opacity=0.8),
    text=[
        f"Type: {t}<br>Text: {d[:100]}..."
        for t, d in zip(doc_types, documents)
    ],
    hoverinfo='text'
)])

fig.update_layout(
    title='2D Chroma Vector Store Visualization',
    scene=dict(xaxis_title='x', yaxis_title='y'),
    width=800,
    height=600,
    margin=dict(r=20, b=10, l=10, t=40)
)

fig.show()
```

Step by step:

1. `TSNE(n_components=2, random_state=42)` sets up t-SNE to project down to two dimensions. The `random_state` means it should come up with the same answer each time.
2. `fit_transform(vectors)` returns one 2D point for every chunk.
3. `go.Scatter` draws the points as small markers, using the two columns as x and y. The colours come from the `colors` list.
4. The hover text for each point is its type plus the first 100 characters of its chunk, and `hoverinfo='text'` shows just that.
5. `update_layout` sets the title and the size of the figure.
6. `fig.show()` displays it.

**Output:** `Interactive 2D scatter plot: one coloured dot per chunk, hover shows its type and text`

> [!warning] Warnings you can ignore
> You may see warnings, for example a Hugging Face one about threads. Ignore it. Open-source software often throws warnings, and it is worth noting them down in case something goes wrong later. Here it is nothing.

**How to read the plot**

Take a moment to absorb it. It is like a map of our data. Each dot is one chunk, all of the chunks are displayed, and hovering shows the type (for example an employee document) and the chunk's text.

- The x and y axes have no meaning. It is just how the data is distributed.
- What matters is what sits close together, because that should be information that is similar in meaning.
- The encoder only received the text of each chunk. It was never told that some chunks belong to employees, companies, contracts or products. It is interesting that the data separated out quite nicely anyway.

| Group | What the lecturer sees in this map |
| --- | --- |
| Employees | Generally all together in one region |
| Company | Mostly clustered together, but some chunks sit near the employees. Digging in shows that this content is quite employee related |
| Products | A stripe of product data that runs in between some of the sections of the contracts |
| Contracts | Close to chunks with a similar meaning, for example the integration services parts of different contracts sit near each other |

So there is some separation by meaning based on the type of document.

> [!tip] Explore it
> Take some time to look through the map. Examine the chunks, see that chunks with similar meaning sit close to each other, and get a sense of what it means to have this information stored as vectors in Chroma.

> [!important] Stored in Chroma, made by the encoder
> The vectors are stored in Chroma, but they were made by the Hugging Face `all-MiniLM-L6-v2` model. That model built the vectors we are looking at.

### 7.5 The 3D map

We humans can go one step further than 2D, so t-SNE can also project to three dimensions. We just pass `n_components=3` instead of 2.

```python
# Let's try 3D!

tsne = TSNE(n_components=3, random_state=42)
reduced_vectors = tsne.fit_transform(vectors)

# Create the 3D scatter plot
fig = go.Figure(data=[go.Scatter3d(
    x=reduced_vectors[:, 0],
    y=reduced_vectors[:, 1],
    z=reduced_vectors[:, 2],
    mode='markers',
    marker=dict(size=5, color=colors, opacity=0.8),
    text=[
        f"Type: {t}<br>Text: {d[:100]}..."
        for t, d in zip(doc_types, documents)
    ],
    hoverinfo='text'
)])

fig.update_layout(
    title='3D Chroma Vector Store Visualization',
    scene=dict(xaxis_title='x', yaxis_title='y', zaxis_title='z'),
    width=900,
    height=700,
    margin=dict(r=10, b=10, l=10, t=40)
)

fig.show()
```

Step by step:

1. `TSNE(n_components=3, random_state=42)` projects the 384-dimensional vectors down to three dimensions.
2. `go.Scatter3d` draws the points, now with a z value as well.
3. The colours and the hover text are the same as in 2D.
4. The layout adds a title for each of the three axes and makes the figure a little bigger.

**Output:** `Interactive 3D scatter plot of the same ~400 chunks: rotate, zoom and hover`

At first blush the 3D version looks a bit of a mess, and the lecturer admits to preferring the 2D one. But you can hover over points to see their descriptions, rotate the whole space around, and zoom in.

When you do, you see more:

- The blue points (products) sit a bit in the middle of the red ones (contracts), but they form somewhat their own cluster.
- The orange points (company) have their own sort of distribution. They looked closer to the reds in 2D, but in 3D you can see they are distributed differently.

So 2D is a little easier to look at, but 3D lets you explore and investigate much more.

The proper use of this kind of map is to spot anomalies and to see how different documents are grouped by similarity. You can dig in to find mistakes, and it gives clues about how you could use different encoders. It is also great fun, and it gives good intuition for what it means to have these vectors.

> [!important] Chroma stores them, the encoder made them
> We are visualizing the vectors as they are stored in Chroma. They were not created by Chroma. They were created by the Hugging Face sentence-transformers model `all-MiniLM-L6-v2`, which turned our roughly 400 chunks into points in a 384-dimensional space.

## 8. Experiment, swap the encoder

To drive home that the encoder decides where the points sit in space, try a different encoder.

### 8.1 Try the small OpenAI encoder

Go back to the cell where the embedding model is set. Comment out the Hugging Face line and use OpenAI's `text-embedding-3-small`. The rest of the cell stays as it is.

```python
# embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
```

Then rerun, in order:

1. The embedding cell. It deletes the old database and creates a new one from the same 413 chunks.
2. The investigation cell, to check the dimensions.
3. The prework cell, so the plot uses the new vectors.
4. The 2D plot cell.

**Output:** `There are 413 vectors with 1,536 dimensions in the vector store`

Before, the Hugging Face model gave 384 dimensions. Now we get 1,536, because we are using a different embedding model: a paid one, but very cheap from OpenAI.

The lecturer asks you to keep the earlier picture in mind, then run the plot again.

**Output:** `Interactive 2D scatter plot: looks completely different, with the document types clearly apart`

It looks completely different.

> [!warning] Rotation means nothing
> The fact that the whole picture is rotated around means nothing. The x and y coordinates have no meaning. What matters is how well separated the documents are.

What the lecturer sees with the small OpenAI model:

- The employee documents are all the way over to one side, and the contracts are together in another place.
- The products are in quite a different place, except for some documents. Look into those and you find they are about the features of the products. That text is very similar to the parts of the contracts that relate to features.
- The company chunks are all in one strip. A couple of employee records sit in that strip too. They are probably chunks of an employee record that relate to information about the company.

The OpenAI model is really very good at associating meaning.

### 8.2 Try the large OpenAI encoder

Go back to the embedding model cell once more and switch to `text-embedding-3-large`, then rerun the same cells.

```python
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
```

**Output:** `There are 413 vectors with 3,072 dimensions in the vector store`

Each of the 413 chunks now has 3,072 numbers. Compare the small picture with the large one.

**Output:** `Interactive 2D scatter plot: groups even more clearly separated than with the small model`

What the lecturer sees with the large model:

- The employees are over on the left and clearly separate, except for two pieces. Both contain the company name, Insurellm. They are the two fragments of an employee document that seem most about the company as a whole.
- The separation between blue (products) and red (contracts) is even stronger. The smarter model has done an even better job of understanding the different meaning of these chunks.
- Some product text still sits with the contracts. It is the part of the product about functionality, and it belongs with the parts of the contracts about the product, which is why they share the same territory.

| Encoder | Made by | Dimensions | Cost | What the 2D map shows |
| --- | --- | --- | --- | --- |
| all-MiniLM-L6-v2 | Hugging Face | 384 | Open source | Some separation by document type. Employees are together, with a stripe of products among the contracts |
| text-embedding-3-small | OpenAI | 1,536 | Paid, but very cheap | Completely different picture and much better separation. Employees, contracts, products and company each have their own area, except product-feature chunks that sit with contract-feature chunks |
| text-embedding-3-large | OpenAI | 3,072 | Paid | Another step better. Employees clearly apart except two chunks about the company, and the blue and red groups are even more separate |

We stepped up from the small Hugging Face model, to the small OpenAI model (which is still pretty big), to the large OpenAI model with 3,072 dimensions. Each step let the data separate more.

> [!important] More dimensions is not the whole story
> It is tempting to think the large model is better because it has more dimensions. A larger model typically produces embeddings with higher dimensionality, which lets it express things with more degrees of freedom. But that is not always the case, and it does not need to be. What matters is that it is a more advanced transformer that is better at capturing the meaning of the text. Being able to express that meaning in more dimensions gives it more power, so the two are often related. Across the three models we moved from about 400 dimensions, to about 1,500, to about 3,000.

### 8.3 The 3D map with the large encoder

You knew this was coming. Rerun the 3D cell with the large encoder's vectors and compare it with the old 3D plot from the Hugging Face model, which was a bit of a mess.

**Output:** `Interactive 3D scatter plot: still slightly messy, but four blobs separate cleanly when rotated`

It is still a little messy, because 3D plots can be. But maneuver around it and look at how cleanly the four blobs are separated. There is still some overlap between contracts and products. That is expected, because contracts contain some product-related information, as you will see if you dig into the documents.

Generally speaking it gives a good sense of what it means to take the meaning of a document and turn it into a vector in space.

### 8.4 Try it yourself

The lecturer encourages you to experiment:

- Keep working through the maps. Look at points that are close together and satisfy yourself that the content of those chunks is similar.
- Get a sense of what it takes for a model to position some data somewhere in vector space.
- Try different embedding models. You can look them up, use other open-source ones, or try the Gemini one if you have a Gemini account.
- Look at the visualizations for each one. Playing with encoder models is terrific fun, and it builds intuition for how they represent information differently.
- Hunt for anomalies and mistakes in the maps, since they hint at where a different encoder might help.

## 9. Key takeaways

1. **LangChain** is an open-source abstraction layer for gluing LLMs together. It is fast to build with and common in enterprise, but it has become heavyweight and is less needed now that providers share OpenAI-compatible endpoints. The October 2025 release is a major overhaul, and we work with 1.0.
2. **Chunking** splits documents into fragments at the right granularity, so a question can match one fragment instead of a whole document. Overlap makes it less likely that an answer is chopped in half.
3. **There is no one rule for chunking.** It is trial and error, and how to judge a strategy comes later in the week.
4. The **recursive character text splitter** tries double blank lines, then single blank lines, then sentence ends and spaces. With `chunk_size=1000` and `chunk_overlap=200`, our 76 documents became 413 chunks. A chunk size of 800 gives 532.
5. An **encoder** creates vectors, and a **vector store** stores them and finds the closest ones quickly. They are separate things, even though the code passes them in together.
6. **Spend your energy on the encoder.** Different embedding models perform very differently, so test them. The vector store is an infrastructure choice about cost, performance, scale, resiliency, backups and security.
7. **Chroma** is a free, open-source vector database with SQLite behind it, and a collection is like a table. Ours holds 413 vectors, and the 384 dimensions belong to the `all-MiniLM-L6-v2` encoder, not to Chroma.
8. **t-SNE** projects high-dimensional vectors down to 2D or 3D so we can see them. The axes mean nothing, and closeness means similar meaning.
9. The encoder never saw the document types, yet chunks of the same type grouped together. A better encoder separates them even more: 384, then 1,536, then 3,072 dimensions. Better meaning-capture matters more than the dimension count alone.
10. Vectors work like an **index into the data**: text becomes chunks, chunks become vectors, and the vectors go into a vector store.

## 10. What comes next

Tomorrow we build an actual RAG pipeline, using LangChain, and the lecturer says it will be super easy. We will deliver a RAG-based expert question answerer, with a Gradio chatbot app that shows not only the answers but also the documents it used: the references and relevant context surfaced by the RAG pipeline.

Later in the week we also cover how to tell which chunking strategy works best, and keep testing embedding models.

The lecturer's sign-off: at this point you are 55% of the way to being an LLM engineer.

## 11. Glossary

| Term                             | Meaning                                                                                                                                 |
| -------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| Abstraction layer                | A common framework that lets you interface with many models and glue them together. LangChain is one, and LiteLLM is a much lighter one |
| LangChain                        | Open-source framework launched in October 2022 by Harrison Chase. Version 1.0 arrived in October 2025                                   |
| LangGraph                        | A LangChain company product that connects agents together in a dependency graph                                                         |
| LangSmith                        | A LangChain company observability platform                                                                                              |
| Document                         | The LangChain object for a loaded file, with `metadata` and `page_content`                                                              |
| Metadata                         | Information attached to a document. Here: `source` and `doc_type`                                                                       |
| `doc_type`                       | The label we add to each document: company, contracts, employees or products                                                            |
| Chunk                            | A fragment of a document, ready to go into the vector store                                                                             |
| Chunk size                       | Roughly how many characters each chunk should hold (1000 in the lab)                                                                    |
| Chunk overlap                    | How many characters neighbouring chunks share (200 in the lab), so answers are less likely to be chopped in half                        |
| Text splitter                    | A LangChain class that turns documents into chunks                                                                                      |
| `RecursiveCharacterTextSplitter` | A splitter that tries double blank lines first, then single blank lines, then sentence ends and spaces                                  |
| tiktoken                         | The library used to count the tokens in the knowledge base                                                                              |
| Context window                   | How much text a model can take in a call. The whole knowledge base would fit                                                            |
| Semantic search                  | A fuzzy search that finds content by meaning, which is the big idea of RAG                                                              |
| Encoder / embedding model        | A model that turns text into a vector                                                                                                   |
| Vector (embedding)               | A set of numbers that acts as a location in space                                                                                       |
| Dimensions                       | How many numbers are in a vector. Set by the encoder, not the database                                                                  |
| Vector database / vector store   | A database that is quick at finding the vectors closest to a given vector. It stores vectors but never creates them                     |
| Collection                       | Chroma's version of a table                                                                                                             |
| Chroma                           | A free, open-source vector database with SQLite running behind it                                                                       |
| FAISS                            | Facebook AI Similarity Search. In-memory vector search, not really a database                                                           |
| Pinecone, Weaviate               | Paid, managed vector databases                                                                                                          |
| `all-MiniLM-L6-v2`               | The popular open-source Hugging Face encoder used in the lab. 384 dimensions                                                            |
| `text-embedding-3-small`         | OpenAI's small encoder. 1,536 dimensions                                                                                                |
| `text-embedding-3-large`         | OpenAI's large encoder. 3,072 dimensions                                                                                                |
| t-SNE                            | A technique that projects high-dimensional data down to 2D or 3D so that close points stay close and far points stay far                |
| `random_state`                   | The setting that makes t-SNE give the same answer each time                                                                             |
