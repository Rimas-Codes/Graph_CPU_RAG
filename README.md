# GraphRAG: Retrieval-Augmented Generation with Knowledge Graphs

A Python implementation of **Graph Retrieval-Augmented Generation
(GraphRAG)** for asking questions about a collection of PDF documents.

This project combines two ways of finding information:

1.  **Vector retrieval** finds text passages that are semantically
    similar to a question.
2.  **Knowledge-graph retrieval** finds named entities and the
    relationships connecting them.

It also groups related graph entities into **communities** and creates a
short summary for each community. This makes it possible to answer both
focused questions (for example, *"How are method A and dataset B
related?"*) and collection-level questions (for example, *"What are the
main themes across these documents?"*).

The implementation uses `pypdf` for PDF text extraction, Sentence
Transformers for text embeddings, FAISS for similarity search, NetworkX
for graph construction and community detection, and the Groq API with
`openai/gpt-oss-120b` for language-model tasks.

### Quick start

``` bash
pip install sentence-transformers faiss-cpu pypdf numpy requests networkx
export GROQ_API_KEY="your_groq_api_key"        # PowerShell: $env:GROQ_API_KEY="..."
python graph_rag.py --folder "/path/to/your/pdfs"
```

The program builds the knowledge base and then waits for questions. See
[Section 9](#9-run-the-project) for all run options.

------------------------------------------------------------------------

## Table of contents

-   [1. What does this project do?](#1-what-does-this-project-do)
-   [2. GraphRAG explained](#2-graphrag-explained)
-   [3. Architecture overview](#3-architecture-overview)
-   [4. Indexing phase: building the knowledge
    base](#4-indexing-phase-building-the-knowledge-base)
    -   [4.1 PDF discovery and text
        extraction](#41-pdf-discovery-and-text-extraction)
    -   [4.2 Text chunking](#42-text-chunking)
    -   [4.3 Embeddings and the vector
        index](#43-embeddings-and-the-vector-index)
    -   [4.4 Extraction units](#44-extraction-units)
    -   [4.5 Entity and relationship
        extraction](#45-entity-and-relationship-extraction)
    -   [4.6 Entity resolution](#46-entity-resolution)
    -   [4.7 Knowledge-graph
        construction](#47-knowledge-graph-construction)
    -   [4.8 Community detection](#48-community-detection)
    -   [4.9 Community summarisation](#49-community-summarisation)
    -   [4.10 Completed knowledge base](#410-completed-knowledge-base)
-   [5. Query phase: answering
    questions](#5-query-phase-answering-questions)
    -   [5.1 Automatic search-mode
        selection](#51-automatic-search-mode-selection)
    -   [5.2 Local search](#52-local-search)
    -   [5.3 Global search](#53-global-search)
    -   [5.4 Answer generation and
        citations](#54-answer-generation-and-citations)
-   [6. Technologies and libraries](#6-technologies-and-libraries)
-   [7. Installation](#7-installation)
-   [8. Configure the Groq API key](#8-configure-the-groq-api-key)
-   [9. Run the project](#9-run-the-project)
-   [10. Configuration parameters](#10-configuration-parameters)
-   [11. Cache files and generated
    outputs](#11-cache-files-and-generated-outputs)
-   [12. Important technical concepts](#12-important-technical-concepts)
-   [13. Current implementation details and
    limitations](#13-current-implementation-details-and-limitations)
-   [14. Possible extensions](#14-possible-extensions)

------------------------------------------------------------------------

## 1. What does this project do?

Imagine that you have a folder containing dozens or hundreds of research
papers, technical reports, or other PDF documents. You want to ask
questions about the information contained in those documents without
manually opening and searching each file.

A conventional keyword search can find documents containing the same
words as the question, but it may miss related concepts expressed using
different wording. A conventional vector-based RAG system improves this
by searching for passages with similar meaning. However, retrieving
individual passages does not always make it easy to understand how
concepts, methods, organisations, datasets, or other entities are
connected across a document collection.

This project adds a knowledge graph to the retrieval process.

For example, suppose a collection of documents contains statements such
as:

-   Model A was evaluated using Dataset B.
-   Dataset B contains measurements collected from Organisation C.
-   Model A was developed using Method D.

The system can represent these statements as relationships between
entities. It can then use the graph to explore connections around a
relevant entity and retrieve the passages in which those entities
appeared.

The system has three mode settings: two retrieval strategies (local and
global) and an automatic router that chooses between them:

| Mode | Intended use | Main retrieval strategy |
|---|---|---|
| **Local** | Focused questions about particular entities or their relationships | Find relevant entities, explore nearby graph connections, and retrieve linked text passages |
| **Global** | Broad questions about themes or topics across the document collection | Find relevant graph communities, extract useful points from their summaries, and combine those points |
| **Auto** | General use when the user does not want to choose a mode | Apply a simple question-text heuristic to select local or global search |

The final response is generated by a language model using the retrieved
information. The prompts instruct the model to stay within the supplied
evidence and to report when the available context does not answer the
question.

------------------------------------------------------------------------

## 2. GraphRAG explained

**RAG** stands for *Retrieval-Augmented Generation*.

A standard language model generates an answer from the information
available to it in its prompt and learned parameters. In a RAG system,
an external collection of information is searched first. The most
relevant results are then supplied to the language model as context for
generating an answer.

A simplified RAG workflow is:

1.  Prepare a collection of documents.
2.  Convert document text into searchable representations.
3.  Receive a question.
4.  Retrieve relevant passages.
5.  Give those passages and the question to a language model.
6.  Generate an answer grounded in the retrieved context.

**GraphRAG** extends this idea by creating a knowledge graph from the
documents. Instead of relying only on similarity between a question and
text passages, the system can also use the entities and relationships
extracted from the documents.

A knowledge graph is a structured representation of information:

-   **Nodes** represent entities, such as people, organisations,
    methods, models, datasets, metrics, concepts, tools, places, or
    chemicals.
-   **Edges** represent relationships between entities.
-   **Properties or attributes** store additional information about
    nodes or edges.

For example, the sentence:

> Model A was evaluated using Dataset B.

can be represented as a relationship triple:

``` text
(Model A, was evaluated using, Dataset B)
```

This triple contains three parts:

| Part | Meaning | Example |
|---|---|---|
| Subject/source | The entity from which the relationship starts | Model A |
| Predicate/relation | The relationship connecting the entities | was evaluated using |
| Object/target | The entity to which the relationship points | Dataset B |

A collection of these triples forms a graph of connected information.

### Why combine a vector index and a knowledge graph?

They solve related but different retrieval problems.

**Vector search** is useful when the wording of the question differs
from the wording in the documents. It compares semantic representations
of text and retrieves passages that are similar in meaning.

**Graph search** is useful when the answer depends on relationships. It
can start from an entity and follow connections to other entities,
helping retrieve information that may be spread across several passages.

This implementation uses both approaches in local search. Global search
uses the graph's communities and their summaries to identify information
about broader themes.

------------------------------------------------------------------------

## 3. Architecture overview

The project has two main phases.

![GraphRAG architecture: indexing phase and query phase](graphrag_architecture_new.jpg)

*Indexing builds three resources (a chunk vector index, a knowledge graph
and community summaries); the query phase uses them through local or
global search. Auto mode is a router that picks one of the two.*

### Indexing phase

The indexing phase processes the PDF collection and builds the knowledge
base. It is run when `build_graph_kb()` is called.

``` text
PDF folder
   |
   v
PDF discovery and text extraction
   |
   v
Text chunking
   |
   +------------------------------+
   |                              |
   v                              v
Chunk embeddings             Extraction units (3 chunks)
   |                              |
   v                              v
FAISS chunk index          LLM entity/relation extraction
   |                       (cached in triples.jsonl)
   |                              |
   |                              v
   |                       Entity resolution
   |                              |
   |                              v
   |                       Knowledge graph (NetworkX)
   |                              |
   |                              v
   |                       Louvain communities
   |                              |
   |                              v
   |                       Community summaries (LLM, cached)
   |                              |
   |                              v
   |                       Entity-name and summary embeddings
   |                              |
   +--------------+---------------+
                  |
                  v
     GraphRAG knowledge base (in memory)
   chunk index + graph + entity index + summaries
```
<p align="center">
  <img src="Indexing_phase.png"
       alt="GraphRAG Knowledge Base Construction Pipeline"
       width="400">
</p>

The vector index and the graph are complementary structures. The vector
index stores searchable representations of document chunks, while the
graph stores entities and their relationships.

### Query phase

The query phase uses the completed knowledge base to answer a question.

``` text
User question
      |
      v
Mode selection:  local | global | auto
(auto = keyword rule that picks local or global)
      |
      +-----------------------------+
      |                             |
      v                             v
 LOCAL SEARCH                  GLOBAL SEARCH
      |                             |
Find entity seeds             Rank communities
(vector + literal match)      (summary embeddings, top 5)
      |                             |
Expand k hops, collect        Map: LLM extracts scored
graph facts                   points per community
      |                             |
Rank passages                 Reduce: keep top points
(graph score + FAISS)         (falls back to local if empty)
      |                             |
      +--------------+--------------+
                     |
                     v
           LLM answer generation
                     |
                     v
        Final answer with citations
        (local: [1], [2]; global: [C1], [C3])
```

The automatic mode is a routing rule rather than a separate retrieval
algorithm. It selects either the local or global pipeline.

------------------------------------------------------------------------

## 4. Indexing phase: building the knowledge base

The indexing phase converts unstructured PDF documents into three
complementary resources:

1.  A **chunk vector index** for semantic passage retrieval.
2.  A **knowledge graph** containing entities and relationships.
3.  **Community summaries** describing groups of connected entities.

These resources are created before the user asks questions.

### 4.1 PDF discovery and text extraction

The system searches the specified directory recursively for files ending
in `.pdf`. This means PDF files inside nested subfolders are also
included.

The `pypdf` library extracts text from each PDF page. The system
retains:

-   The extracted text.
-   The PDF's relative file path.
-   The original page number.

This metadata is important because it allows retrieved passages to be
associated with their source document and page.

Encrypted PDFs are attempted with an empty password. Files that cannot
be processed are skipped and reported. Pages with no extractable text
are ignored.

**Important:** `pypdf` extracts text from PDFs; it does not perform
Optical Character Recognition (OCR). A scanned PDF that contains only
page images may therefore have no extractable text. Such documents need
an OCR preprocessing step before they can be used effectively.

### 4.2 Text chunking

A PDF can contain many pages and a large amount of text. Sending an
entire document to a language model for every operation would be
inefficient and may exceed the model's context limit.

The system therefore divides extracted page text into smaller pieces
called **chunks**.

The current settings are:

| Parameter | Default | Explanation |
|---|---|---|
| `CHUNK_SIZE` | 200 words | Maximum target size of each chunk |
| `CHUNK_OVERLAP` | 40 words | Number of words shared with the following chunk |

For example, a sequence of 200 words is used for the first chunk. The
next chunk starts 160 words later, so 40 words overlap with the previous
chunk.

``` text
Chunk 1: words   1–200
Chunk 2: words 161–360
Chunk 3: words 321–520
```

**Why use overlap?**

A sentence or explanation may cross a chunk boundary. Without overlap,
the first part of an explanation could appear at the end of one chunk
and the rest at the beginning of another. Overlap reduces the chance
that useful context is lost at these boundaries.

Chunking is performed separately for each extracted page. Each resulting
chunk stores its source PDF and page number.

### 4.3 Embeddings and the vector index

After chunking, the system converts every chunk into a numerical
representation called an **embedding**.

An embedding is a vector: a list of numbers generated by a
machine-learning model. The numbers represent semantic information about
the input text. Texts with similar meanings tend to have vectors that
are close to each other in the embedding space.

This project uses:

``` text
sentence-transformers/all-MiniLM-L6-v2
```

The model is provided through the Sentence Transformers library.

For example, the following two questions use different words but may
have similar meanings:

-   "Which dataset was used to evaluate the model?"
-   "What data was the model tested on?"

Their embeddings may be close because they express a similar request.

#### What is FAISS?

**FAISS** (Facebook AI Similarity Search) is a library for efficient
similarity search over vectors.

The project creates a `faiss.IndexFlatIP` index for the document-chunk
embeddings. `IndexFlatIP` performs an exact search using the inner
product between vectors.

Before insertion, the embeddings are L2-normalised. For normalised
vectors, the inner product is equivalent to **cosine similarity**.

Cosine similarity measures the angle between two vectors and is commonly
used to estimate semantic similarity. A larger value indicates a more
similar direction in the embedding space.

The chunk index is later used to retrieve passages that are semantically
relevant to a question.

**The vector index does not contain the full knowledge graph.** It
stores the chunk embeddings and their index positions. The original
chunk text and its metadata remain in the knowledge-base data structure.

### 4.4 Extraction units

The graph-building process needs to identify entities and relationships
in the text. Rather than making a separate language-model request for
every small chunk, the implementation groups consecutive chunks from the
same PDF into **extraction units**.

The default setting is:

``` python
GROUP_SIZE = 3
```

An extraction unit therefore contains up to three consecutive chunks
from the same PDF.

Grouping reduces the number of language-model calls and gives the
extraction model a little more surrounding context. The grouping does
not combine chunks from different PDF files. Because chunking is done
page by page, an extraction unit can span consecutive pages of the same
PDF.

Each extraction unit retains the IDs of the original chunks that
contributed to it. These IDs are later attached to the graph entities so
that the system can retrieve the original passages associated with an
entity.

### 4.5 Entity and relationship extraction

This is the first major language-model operation in the graph pipeline.

The system sends each extraction unit to the Groq-hosted language model
with instructions to identify:

1.  **Entities:** specific and meaningful items mentioned in the text.
2.  **Relationships:** connections between those entities that are
    explicitly supported by the text.

Examples of entities include:

-   People and organisations.
-   Methods and algorithms.
-   Machine-learning models.
-   Datasets and evaluation metrics.
-   Concepts, tools, places, and chemicals.

Generic words such as "the paper", "results", and "we" are excluded.

The extraction model is instructed to use complete entity names where
possible, avoid pronouns, and use a short verb phrase for each
relationship.

The expected output is JSON:

``` json
{
  "entities": [
    {
      "name": "Model A",
      "type": "machine-learning model"
    },
    {
      "name": "Dataset B",
      "type": "dataset"
    }
  ],
  "relations": [
    {
      "source": "Model A",
      "relation": "was evaluated using",
      "target": "Dataset B"
    }
  ]
}
```

**JSON** (JavaScript Object Notation) is a structured text format used
to represent data as objects, arrays, and key-value pairs. It makes the
language model's output easier for the Python program to parse and
process.

The extraction prompt limits each unit to at most 15 entities and 20
relationships. It also instructs the model not to add facts from outside
the supplied passage.

The code validates and cleans the returned JSON. If the output is
invalid, the extraction is attempted again. Successful extraction
results are stored in a cache so that they do not need to be generated
again on subsequent runs when the cache key still matches. A unit whose
extraction fails is reported, left out of the graph for that run, and not
cached, so it is retried the next time you run the program.

#### What is a relationship triple?

A relationship triple has the structure:

``` text
(source entity, relationship, target entity)
```

For example:

``` text
(Model A, was evaluated using, Dataset B)
(Dataset B, contains measurements from, Organisation C)
(Model A, uses, Method D)
```

These triples are the raw information from which the knowledge graph is
constructed.

### 4.6 Entity resolution

Entity extraction can identify the same real-world item in slightly
different ways.

For example, a document collection might refer to the same organisation
as:

``` text
OpenAI
Open AI
the OpenAI
```

If these names are treated as three separate entities, the graph may
contain duplicate nodes. This can fragment the graph and make
relationships harder to discover.

**Entity resolution** is the process of identifying different mentions
that refer to the same entity and mapping them to one canonical name.

This implementation uses two stages.

#### Stage 1: Normalise entity names

The `norm_name()` function:

-   Converts names to lowercase.
-   Removes leading and trailing whitespace.
-   Replaces repeated whitespace with a single space.
-   Removes leading articles such as "the", "a", and "an".
-   Removes selected punctuation from the beginning and end.

This handles simple formatting differences before semantic comparison.

**Note:** because of this normalisation, canonical entity names are
stored in lowercase (for example `model a`). Graph facts, `graph.json`
and community titles therefore show lowercase names. The examples in
this README use the original capitalisation for readability.

#### Stage 2: Compare entity embeddings

The system then creates embeddings for the normalised entity names using
the same Sentence Transformer model.

FAISS is used to find the nearest neighbours of each name (up to eight
per name). The default similarity threshold is:

``` python
ENTITY_MERGE_THRESHOLD = 0.90
```

Entity names with cosine similarity at or above this threshold are
candidates for merging.

The implementation also checks the digits in entity names. Names with
different digit sets are not merged. This is a useful safeguard for
distinguishing versioned names such as `GPT-3` and `GPT-4`.

#### What is union-find?

The code uses a data structure called **union-find** (also known as
disjoint-set union) to combine entity names into groups.

It supports two main operations:

-   `find`: identifies the representative of a group.
-   `union`: combines two groups into one group.

The merging is transitive. If A is merged with B, and B is merged with
C, all three can end up in the same group.

After grouping, the implementation selects a canonical name. It prefers
the name that appears most frequently; ties are resolved in favour of
the shorter name.

**Why is this important?**

Without entity resolution, the graph might treat "OpenAI" and "Open AI"
as unrelated nodes. After resolution, their extracted relationships can
be connected to the same canonical entity.

The threshold is a configurable heuristic, not a guarantee that two
names refer to the same real-world entity. A threshold that is too low
can merge distinct entities; a threshold that is too high can leave
duplicates.

### 4.7 Knowledge-graph construction

Once the entities have been resolved, the system builds a graph using
**NetworkX**.

NetworkX is a Python library for creating, storing, and analysing
networks made up of nodes and edges.

#### Nodes: entities

Every canonical entity becomes a graph node.

Each node stores:

-   Its canonical entity name.
-   Its entity type, where available.
-   The IDs of the chunks in the extraction unit(s) from which it was
    extracted.

The chunk IDs are particularly important. They connect the structured
graph back to the original document passages.

For example:

``` text
Node: Model A
Type: machine-learning model
Chunk IDs: {3, 4, 5, 12, 13, 14}
```

This tells the retrieval system that the entity `Model A` was extracted
from two extraction units: one covering chunks 3–5 and one covering
chunks 12–14. Every entity inherits the IDs of *all* chunks in its
extraction unit, so the link points to the unit rather than to the exact
chunk containing the mention. With `--group-size 1` the link is exact,
at the cost of more language-model calls.

#### Edges: relationships

An edge connects two entities when the extraction process identifies a
relationship between them.

The graph is created using:

``` python
G = nx.Graph()
```

This is an **undirected graph**: the graph connection itself does not
have a direction. However, each stored relationship record retains its
original `source`, `relation`, and `target` fields.

For example, the graph can contain an edge between `Model A` and
`Dataset B`, while the relationship record preserves:

``` text
source: Model A
relation: was evaluated using
target: Dataset B
```

This distinction matters: the graph uses an undirected connection for
neighbourhood exploration, but the extracted relationship text retains
the semantic direction of the original statement.

#### Edge weights

An edge also stores a `weight`.

In this implementation, the weight is the number of distinct
relationship records stored for that pair of entities. If multiple
relationship descriptions connect the same pair, they are retained in
the edge's `rels` list and the weight is updated accordingly.

A larger weight therefore indicates that more relationship records were
extracted for that entity pair. It should not automatically be
interpreted as a probability, causal strength, or independently verified
confidence score.

#### Why retain chunk IDs in graph nodes?

This is one of the most important design decisions in the project.

A graph relationship is useful for identifying how concepts are
connected, but the language model should still be able to access the
original text that supports the information.

By attaching chunk IDs to graph nodes, the system can move from:

``` text
Entity -> Related entity -> Related entity
```

back to:

``` text
Entity -> Original document chunks -> Source PDF and page
```

This connection allows graph-based retrieval and passage-based retrieval
to work together.

### 4.8 Community detection

Once the graph has been constructed, the next step is to identify groups
of closely connected entities.

These groups are called **communities**.

A community is a set of nodes that are more strongly or densely
connected to one another than they are to the rest of the graph. In a
document knowledge graph, a community may represent a topic, a research
area, a group of related methods, or another recurring theme.

This project uses the **Louvain community-detection algorithm**,
provided by NetworkX.

#### What is the Louvain algorithm?

Louvain is a graph-clustering algorithm designed to find communities in
a network. It works by optimising a measure called **modularity**.

Modularity estimates how strongly a network is divided into communities
by comparing the connections within groups against what would be
expected in a suitable random-network baseline.

In simple terms, the algorithm attempts to place strongly connected
nodes together while separating groups that have relatively fewer
connections between them.

For example, imagine the graph contains:

``` text
Community A:
  Model A
  Dataset A
  Evaluation Metric A

Community B:
  Model B
  Method B
  Research Group B
```

If the entities in each group are more strongly connected to one
another, Louvain may identify them as separate communities.

The algorithm considers the edge weights stored in the graph.

#### Community settings

| Parameter | Default | Explanation |
|---|---|---|
| `MIN_COMMUNITY_SIZE` | 3 | Communities with fewer than three nodes are excluded |
| `LOUVAIN_RESOLUTION` | 1.0 | Controls the granularity of the community partition |
| `seed` | 42 | Fixes the algorithm's random seed (hard-coded in the call, not a named setting) |

The **resolution parameter** controls the size and number of
communities. A higher value generally favours more, smaller communities,
while a lower value generally favours fewer, larger communities.

The implementation sorts the retained communities by size, largest
first.

**Why detect communities?**

A local graph search is useful for exploring a small neighbourhood
around a particular entity. However, a broad question about the overall
document collection may involve many different parts of the graph.

Community detection provides a higher-level organisation of the graph.
Instead of analysing every entity independently, the system can search
summaries of groups of related entities.

This is especially useful for global questions about major themes,
recurring topics, or relationships across a document collection.

### 4.9 Community summarisation

After detecting communities, the system creates a natural-language
summary for each retained community.

For every community, it:

1.  Creates a subgraph containing the community's nodes.
2.  Extracts relationship facts from the edges within that community.
3.  Identifies highly connected entities using node degree.
4.  Sends the key entities and relationship facts to the language model.
5.  Requests a short summary describing the community's theme and how
    its entities relate.

**Node degree** is the number of edges connected to a node. A node with
a high degree has many connections and may be an important entity within
that community.

The system selects up to 40 high-degree entities for the summarisation
prompt and up to 60 relationship facts from the community. The prompt
asks the model to write three to five sentences using only the supplied
information.

A simplified example:

``` text
Entities:
Model A, Dataset B, Method C

Relationships:
Model A --[was evaluated using]--> Dataset B
Model A --[uses]--> Method C
```

A possible community summary could be:

> This community describes Model A and its evaluation. Model A was
> evaluated using Dataset B and uses Method C. The connected entities
> therefore represent a group of related modelling and evaluation
> concepts.

The actual summary depends on the entities and relationships extracted
from the source documents.

Each community record stores:

-   A community ID.
-   Its member nodes.
-   A short title based on highly connected entities.
-   Its generated summary.
-   The source PDF files associated with its nodes.

#### Why summarise communities?

A large graph may contain hundreds or thousands of nodes and
relationships. Sending the entire graph to a language model for every
broad question would be inefficient.

Community summaries compress the main information about each graph
cluster into a smaller text representation. These summaries can then be
searched and processed during global queries.

Community summaries are cached on disk. If summarisation fails, the
implementation creates a simpler fallback summary from the key entity
names and relationship facts.

### 4.10 Completed knowledge base

After community summarisation, the system prepares additional vector
indexes.

It creates:

1.  An embedding for each canonical entity name and a FAISS index for
    entity search.
2.  An embedding for each community summary.
3.  The existing FAISS index for document chunks.

The final in-memory `GraphKB` object contains:

| Component | Purpose |
|---|---|
| `kb` | Original document chunks, chunk vector index, and embedding model |
| `G` | NetworkX knowledge graph |
| `node_names` | List of canonical entity names |
| `node_index` | FAISS index used to search entity-name embeddings |
| `communities` | Community nodes, summaries, titles, and source files |
| `comm_emb` | Embeddings of community summaries |

The graph is also exported to `graph.json`. This JSON file contains node
information, edge information, relationship labels, node degrees, and
community IDs where available. It can be used by external
graph-visualisation tools such as D3 or vis.js.

At this point, the system has prepared the information needed for local
and global search.

------------------------------------------------------------------------

## 5. Query phase: answering questions

Once the knowledge base has been built, the user can ask questions about
the PDF collection.

The project supports three modes: local, global, and auto.

### 5.1 Automatic search-mode selection

When the user selects `auto`, the system examines the question using a
regular-expression rule.

A **regular expression** is a pattern used to search for text. The
project's `GLOBAL_HINTS` pattern looks for terms commonly associated
with broad questions, including:

-   main
-   key
-   major
-   overall
-   overview
-   themes
-   topics
-   summarise / summarize
-   summary
-   across
-   trends
-   corpus
-   collection
-   all documents / papers / files / PDFs

If one of these patterns is found, the system selects global search.
Otherwise, it selects local search.

Examples:

| Question | Likely automatic route |
|---|---|
| "How are Model A and Dataset B related?" | Local |
| "Which method is connected to Model A?" | Local |
| "What are the main themes across the PDFs?" | Global |
| "Summarise the major topics in this collection." | Global |

This is a lightweight heuristic, not a trained intent classifier or an
LLM-based router. It only looks for keywords, so a focused question that
happens to contain a word such as "key" or "main" (for example, *"What
is the key hyperparameter of Model A?"*) is routed to global search. The
choice can be overridden by explicitly selecting `local` or `global`
(`--mode`, or `/l` and `/g` in interactive mode).

### 5.2 Local search

Local search is designed for focused questions about particular entities
and their relationships.

For example:

> How is Model A connected to Dataset B?

The local retrieval pipeline has four main stages.

#### Stage 1: Find entity seeds

The question is converted into an embedding using the Sentence
Transformer model.

The system searches the entity-name FAISS index to find up to six
semantically similar entity names. It keeps vector matches with a
similarity score of at least 0.25.

It also checks whether graph entity names (at least three characters
long) appear literally in the lowercased question. Up to five matching
names, longest first, can be added as additional seeds. If no seed is
found, local search still works using vector retrieval of chunks only.

These starting entities are called **seed entities**.

A seed entity is simply a node from which graph exploration begins.

#### Stage 2: Expand through the graph

The system explores the neighbours of each seed entity.

A **neighbour** is a node connected directly to another node by an edge.

The implementation uses a process called **k-hop expansion**:

-   0 hops: the seed entity itself.
-   1 hop: entities directly connected to the seed.
-   2 hops: entities connected to the first-hop neighbours.
-   And so on.

The default is:

``` python
LOCAL_HOPS = 1
```

At each expansion step, the system considers up to 12 neighbours per
node, prioritising edges with higher weights.

This limit helps prevent highly connected nodes from bringing too much
unrelated information into the retrieval context.

The result is a local subgraph around the seed entities.

#### Stage 3: Extract graph facts

The system collects relationship records from the selected subgraph.

Each relationship is formatted as a readable fact (shown here with
original capitalisation; stored names are lowercase):

``` text
Model A --[was evaluated using]--> Dataset B
Dataset B --[contains measurements from]--> Organisation C
```

These facts provide structured information about how the retrieved
entities are connected.

The system keeps up to 40 graph facts for the query context.

Graph facts help the language model connect concepts across passages.
They are relationship hints extracted during indexing, not independently
verified citations.

#### Stage 4: Retrieve relevant document chunks

The system now combines graph-based relevance with vector-based
relevance.

**Graph-based relevance**

Every entity in the expanded neighbourhood is linked to the chunk IDs in
which it appeared.

Chunks associated with seed entities receive a larger contribution than
chunks associated with more distant entities. The contribution for a
node at graph distance `d` is:

``` text
1 / (1 + d)
```

This gives a contribution of 1.0 at distance zero and 0.5 at distance
one.

Contributions from multiple entities are accumulated for each chunk.

**Vector-based relevance**

The question embedding is also used to search the original chunk FAISS
index. The system retrieves up to five semantically similar chunks.

**Combining the scores**

The two sources of relevance are combined using:

``` text
combined score =
    normalised graph score
    + 2 × vector similarity score
```

The graph score is normalised by the largest graph score among the
graph-linked chunks. Candidate chunks are the union of graph-linked
chunks and vector-retrieved chunks; a chunk found only by vector search
has a graph score of zero, and a chunk found only through the graph has
a vector score of zero.

The system ranks these candidates and selects up to six chunks.

This hybrid strategy is important:

-   Graph retrieval helps find passages associated with connected
    entities.
-   Vector retrieval helps find passages that are semantically relevant
    to the question.
-   Combining them can retrieve useful evidence even when a passage is
    not directly connected to a seed entity in the graph.

The selected chunks retain their source PDF names and page numbers.

#### Stage 5: Generate the local answer

The language model receives:

-   The original question.
-   The retrieved graph facts.
-   The selected numbered text passages.
-   A system prompt instructing it to answer only from the supplied
    context.

The model is instructed to cite passages using identifiers such as `[1]`
and `[2]`.

If the supplied context does not contain the answer, the prompt
instructs the model to return:

``` text
I don't know based on the available information.
```

The graph facts are used to help connect ideas, but the prompt
explicitly tells the model not to cite graph facts as if they were
source passages. Citations refer to the numbered retrieved passages.

### 5.3 Global search

Global search is designed for broad questions about the document
collection.

For example:

> What are the main themes across all the research papers?

A question like this may require information from several different
graph communities rather than a small neighbourhood around one entity.

The global pipeline uses the community summaries created during
indexing. It follows a **map-reduce** strategy.

#### Stage 1: Embed the question

The system converts the question into an embedding using the same
Sentence Transformer model.

#### Stage 2: Rank communities

The question embedding is compared with the stored embeddings of
community summaries using cosine similarity.

The system ranks the communities by similarity and selects up to five:

``` python
GLOBAL_TOP_COMMUNITIES = 5
```

This step narrows the search to communities whose summaries are most
semantically relevant to the question.

#### Stage 3: Map — extract useful points from each community

The **map** stage processes each selected community separately.

For every community, the language model receives:

-   The question.
-   The community summary.

It is instructed to extract points from that summary that help answer
the question.

The expected output is JSON:

``` json
{
  "points": [
    {
      "description": "A relevant point from the community summary",
      "score": 85
    }
  ]
}
```

The score is a language-model-assigned relevance score between 0 and
100. The implementation retains non-empty points with scores of at least
20.

Each retained point is associated with its community ID and source-file
information.

**Why is this called map?**

The same extraction operation is applied independently to each selected
community. Each community produces its own set of potentially useful
points.

#### Stage 4: Reduce — combine the useful points

The **reduce** stage combines the points extracted from the selected
communities.

The system:

1.  Sorts the points by their relevance scores.
2.  Keeps up to 20 points.
3.  Adds community identifiers and source-file names (up to four per
    community) to the context.
4.  Sends the combined points and original question to the language
    model.

The language model is instructed to synthesise an organised answer
covering the relevant themes and to cite the communities it uses, for
example:

``` text
[C1], [C3]
```

These are community citations, not the same as the numbered passage
citations used in local search.

#### What is map-reduce?

Map-reduce is a processing pattern for handling information in smaller
independent pieces before combining the results.

In this project:

-   **Map:** examine each selected community summary and extract
    question-relevant points.
-   **Reduce:** combine and rank those points, then generate one answer
    from the combined context.

This approach is useful for broad questions because the system can
gather information from multiple communities without sending the entire
graph to the language model at once.

#### Global-search fallback

If the graph contains no retained communities, global search falls back
to local search.

It also falls back to local search if no useful points are extracted
from the selected community summaries.

### 5.4 Answer generation and citations

Both retrieval modes use the Groq API to generate the final response.

The configured model is:

``` python
GROQ_MODEL = "openai/gpt-oss-120b"
```

The project uses a low temperature for the language-model calls to
encourage more consistent outputs. Calls made through the shared
`groq_chat()` helper (entity extraction, community summaries and the
global map step) use temperature 0 and request low reasoning effort for
GPT-OSS models. The two final answer calls are sent from the saved JSON
payloads with temperature 0.1 and the model's default reasoning effort.

The two modes use different evidence formats:

| Search mode | Context supplied to the answer model | Citation format |
|---|---|---|
| Local | Graph facts and numbered source passages | `[1]`, `[2]` |
| Global | Relevant points extracted from community summaries | `[C1]`, `[C3]` |

The prompts instruct the model to use only the supplied information and
to return the configured "I don't know" response if the context is
insufficient.

A citation is a reference to retrieved context. It helps identify which
passage or community contributed to the generated response. It should
not be interpreted as a guarantee that the extracted information or
generated answer is correct.

------------------------------------------------------------------------

## 6. Technologies and libraries

| Technology | Role in this project |
|---|---|
| **Python** | Main programming language used to implement the pipeline |
| **pypdf** | Finds and extracts text from PDF pages |
| **Sentence Transformers** | Converts chunks, entity names, community summaries, and questions into embeddings |
| **all-MiniLM-L6-v2** | Pre-trained sentence-embedding model used for semantic representations |
| **FAISS** | Builds vector indexes and performs similarity searches |
| **NumPy** | Stores and manipulates embedding arrays and similarity scores |
| **NetworkX** | Stores the knowledge graph and runs Louvain community detection |
| **Groq API** | Provides access to the language model used for extraction, summarisation, and answer generation |
| **GPT-OSS-120B** | Language model configured for the Groq requests |
| **Requests** | Sends HTTP requests to the Groq API |
| **JSON** | Represents structured extraction results, API payloads, and exported graph data |
| **JSONL** | Stores cached records as one JSON object per line |
| **argparse** | Reads command-line arguments such as the PDF folder and search mode |

------------------------------------------------------------------------

## 7. Installation

### Requirements

The project requires Python 3.9 or newer and the libraries listed below.
NetworkX 2.8 or newer is needed for `louvain_communities`.

Install the dependencies:

``` bash
pip install sentence-transformers faiss-cpu pypdf numpy requests networkx
```

The first run downloads the configured Sentence Transformer model if it
is not already available in the local environment.

> **Note:** `faiss-cpu` installs the CPU version of FAISS. This
> implementation does not require a FAISS GPU index.

### Get the project

Clone the repository:

``` bash
git clone https://github.com/Rimas-Codes/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
```

Place `graph_rag.py` in the project directory and prepare a folder
containing the PDF documents you want to search.

------------------------------------------------------------------------

## 8. Configure the Groq API key

The project uses the Groq API for language-model operations. You need a
Groq API key with access to the configured model.

Set the key as an environment variable.

**macOS / Linux:**

``` bash
export GROQ_API_KEY="your_groq_api_key"
```

**Windows PowerShell:**

``` powershell
$env:GROQ_API_KEY="your_groq_api_key"
```

If the environment variable is not set, the program prompts for the key
when it starts.

Do not commit API keys to GitHub. Keep them in environment variables or
a secure secrets manager.

------------------------------------------------------------------------

## 9. Run the project

### Interactive mode

Start the application with a folder containing PDFs:

``` bash
python graph_rag.py --folder "/path/to/your/pdfs"
```

The program builds the knowledge base and then waits for questions.

You can enter questions directly:

``` text
> How are Model A and Dataset B related?
```

The default mode is `auto`.

### One-shot question

Run one question and exit:

``` bash
python graph_rag.py \
  --folder "/path/to/your/pdfs" \
  -q "How are Model A and Dataset B related?"
```

On Windows PowerShell, put the command on one line or use a backtick
(`` ` ``) instead of `\` for line continuation.

### Force local search

``` bash
python graph_rag.py \
  --folder "/path/to/your/pdfs" \
  -q "How are Model A and Dataset B related?" \
  --mode local
```

### Force global search

``` bash
python graph_rag.py \
  --folder "/path/to/your/pdfs" \
  -q "What are the main themes across the documents?" \
  --mode global
```

### Interactive shortcuts

While the program is running, use:

| Command | Action |
|---|---|
| `/l <question>` | Run local search |
| `/g <question>` | Run global search |
| `/stats` | Display graph and community statistics |
| `quit`, `exit` or `q` | Stop the program |

For example:

``` text
> /l How is Model A connected to Dataset B?
> /g What are the major themes in the collection?
> /stats
```

### Python API usage

The project can also be imported into another Python script or a Jupyter
Notebook:

``` python
from graph_rag import build_graph_kb, ask_graph

# Build the knowledge base from a PDF folder
gkb = build_graph_kb("/path/to/your/pdfs")

# Automatic mode selection
answer = ask_graph(
    gkb,
    "What are the main themes across the documents?"
)

# Explicit local search
answer = ask_graph(
    gkb,
    "How are Model A and Dataset B related?",
    mode="local"
)

# Explicit global search
answer = ask_graph(
    gkb,
    "Summarise the major topics in the collection.",
    mode="global"
)
```

The `gkb` object can be reused for multiple questions in the same Python
process. The indexing function does not need to be called again for
every question.

### Additional command-line options

``` bash
python graph_rag.py --help
```

The script supports:

| Argument | Purpose |
|---|---|
| `--folder` | Folder containing the PDF collection |
| `-q`, `--question` | Ask one question instead of entering interactive mode |
| `--mode` | Select `auto`, `local`, or `global` |
| `--group-size` | Number of consecutive chunks per extraction unit |
| `--cache-dir` | Directory used for extraction and summary caches |
| `--merge-threshold` | Cosine-similarity threshold for entity merging |
| `--sleep` | Optional pause after successful calls made through the shared `groq_chat()` helper |

------------------------------------------------------------------------

## 10. Configuration parameters

The main settings are defined near the top of `graph_rag.py`.

### General

| Parameter | Default | Description |
|---|---|---|
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Groq model used for all language-model calls |
| `GROQ_URL` | `https://api.groq.com/openai/v1/chat/completions` | Groq chat-completions endpoint |
| `CACHE_DIR` | `graphrag_cache` | Directory for cached triples, summaries and `graph.json` (`--cache-dir`) |
| `PAYLOAD_DIR` | `groq_payloads` | Directory for saved final-answer request payloads |
| `PROMPT_VERSION` | `v1` | Part of every cache key; increment it after changing a prompt |

### Document processing and vector retrieval

| Parameter | Default | Description |
|---|---|---|
| `EMBED_MODEL_NAME` | `sentence-transformers/all-MiniLM-L6-v2` | Sentence Transformer model |
| `CHUNK_SIZE` | `200` | Target words per chunk |
| `CHUNK_OVERLAP` | `40` | Shared words between consecutive chunks |
| `TOP_K` | `5` | Maximum vector-retrieved chunks in local search |

### Graph construction

| Parameter | Default | Description |
|---|---|---|
| `GROUP_SIZE` | `3` | Chunks grouped into one extraction unit |
| `ENTITY_MERGE_THRESHOLD` | `0.90` | Minimum cosine similarity considered for entity merging |
| `MIN_COMMUNITY_SIZE` | `3` | Minimum number of nodes retained in a community |
| `LOUVAIN_RESOLUTION` | `1.0` | Louvain community-detection resolution |
| `EXTRACT_MAX_TOKENS` | `3000` | Maximum tokens requested for an extraction response |

### Local search

| Parameter | Default | Description |
|---|---|---|
| `LOCAL_ENTITY_SEEDS` | `6` | Maximum semantic entity matches considered |
| `LOCAL_HOPS` | `1` | Number of graph expansion steps |
| `LOCAL_MAX_NEIGHBORS` | `12` | Maximum neighbours considered per expanded node |
| `LOCAL_MAX_CHUNKS` | `6` | Maximum context chunks returned by local retrieval |
| `LOCAL_MAX_FACTS` | `40` | Maximum graph relationship facts included |

### Global search

| Parameter | Default | Description |
|---|---|---|
| `GLOBAL_TOP_COMMUNITIES` | `5` | Maximum communities selected for global search |
| `GLOBAL_MAX_POINTS` | `20` | Maximum extracted points supplied to final answer generation |

Changing these parameters can affect retrieval coverage, graph size, the
number of language-model calls, response time, and API usage. The
defaults are the settings currently defined in the implementation, not
universally optimal values.

------------------------------------------------------------------------

## 11. Cache files and generated outputs

The project creates two main working directories.

### `graphrag_cache/`

This directory stores intermediate graph-building results:

| File | Contents |
|---|---|
| `triples.jsonl` | Cached entity and relationship extraction results for extraction units |
| `community_summaries.jsonl` | Cached language-model summaries for graph communities |
| `graph.json` | Exported graph nodes, edges, weights, relationship labels, degrees, and community IDs |

**What is JSONL?**

JSONL stands for JSON Lines. It is a file format in which every line is
a separate JSON object.

The cache is append-only. This means successful results can be written
as processing progresses, rather than waiting for the entire indexing
phase to finish. If a run is interrupted, previously cached successful
extractions and summaries can be reused when their cache keys still
match.

The cache keys incorporate the configured model, prompt version, and
relevant input content. If the extraction or summary prompt changes,
increment `PROMPT_VERSION` to avoid reusing results produced with an
earlier prompt.

The PDF text extraction, chunk embeddings, chunk FAISS index, graph,
entity index, and community embeddings are rebuilt in memory when the
knowledge base is constructed. The JSONL files cache the expensive
extraction and community-summary operations; they do not persist the
complete in-memory knowledge base.

### `groq_payloads/`

This directory stores JSON request payloads created for the final local
and global answer-generation calls.

A payload contains the model name, messages, and generation settings
sent to the Groq chat-completions endpoint. This can be useful for
inspecting the context supplied to the answer model.

The helper calls used for extraction, community summarisation, and
global map operations call the shared Groq chat function directly; they
are not all saved in this payload directory.

**Security note:** Request payloads, cached triples and community
summaries may contain text extracted from private or copyrighted
documents. Review the contents before sharing, and keep these
directories (and your PDFs) out of a public repository by adding them to
`.gitignore`:

``` text
graphrag_cache/
groq_payloads/
*.pdf
```

------------------------------------------------------------------------

## 12. Important technical concepts

This section provides a quick glossary of the main technical terms used
throughout the project.

| Term | Plain-language explanation |
|---|---|
| **RAG** | Retrieval-Augmented Generation: search an external information source and provide the results to a language model before it generates an answer. |
| **GraphRAG** | A RAG approach that uses a knowledge graph, and often graph-derived summaries, as part of retrieval. |
| **Knowledge graph** | A network of entities (nodes) connected by meaningful relationships (edges). |
| **Entity** | A specific item mentioned in a document, such as a person, organisation, model, method, dataset, or concept. |
| **Entity extraction** | Identifying entities in text using an information-extraction process. |
| **Relationship extraction** | Identifying how two entities are connected according to the text. |
| **Triple** | A structured statement containing a source entity, a relationship, and a target entity. |
| **Entity resolution** | Identifying different names or mentions that refer to the same entity. |
| **Canonical name** | The chosen standard name used to represent an entity after resolution. |
| **Embedding** | A numerical vector representing the semantic content of text. |
| **Vector** | An ordered list of numerical values. |
| **Vector index** | A data structure that makes it possible to search stored vectors by similarity. |
| **Semantic similarity** | A measure of how similar two pieces of text are in meaning, rather than only in exact wording. |
| **Cosine similarity** | A similarity measure based on the angle between two vectors. |
| **FAISS** | A library for searching large collections of vectors efficiently. |
| **Node** | A vertex in a graph; in this project, it represents an entity. |
| **Edge** | A connection between two graph nodes; in this project, it stores one or more extracted relationships. |
| **Node degree** | The number of edges connected to a node. |
| **Edge weight** | A numerical value attached to an edge; here it counts relationship records for the entity pair. |
| **Neighbour** | A node directly connected to another node. |
| **Subgraph** | A smaller graph made from a selected subset of nodes and their connections. |
| **k-hop expansion** | Exploring graph neighbours for a specified number of steps from starting nodes. |
| **Community** | A group of graph nodes that are more strongly connected within the group than with the rest of the graph. |
| **Community detection** | The process of finding groups of related nodes in a graph. |
| **Louvain algorithm** | A community-detection method that uses modularity optimisation to find graph clusters. |
| **Modularity** | A measure of how strongly a graph is divided into communities compared with a random-network baseline. |
| **Resolution parameter** | A community-detection setting that influences the size and number of detected communities. |
| **Map-reduce** | A processing pattern that analyses separate pieces of information first and then combines their results. |
| **Map stage** | Processes each selected community summary and extracts useful points for a question. |
| **Reduce stage** | Combines and ranks the extracted points before generating the final answer. |
| **LLM** | Large Language Model: a model trained to understand and generate text. |
| **Prompt** | Instructions and context supplied to a language model. |
| **JSON** | A structured text format for representing data. |
| **JSONL** | A file format containing one JSON object on each line. |
| **API** | Application Programming Interface: a defined way for one software application to communicate with another. |
| **Heuristic** | A practical rule used to make a decision; it is not necessarily a learned or guaranteed-optimal method. |
| **OCR** | Optical Character Recognition: technology that converts text in images or scanned pages into machine-readable text. |
| **Citation** | A reference to retrieved source context used to support an answer. |

------------------------------------------------------------------------

## 13. Current implementation details and limitations

The following points describe the current code and are important when
interpreting results.

1.  **PDF text extraction is not OCR.** Scanned image-only PDFs may be
    skipped because they contain no extractable text.
2.  **The knowledge graph depends on LLM extraction.** If an entity or
    relationship is missed during extraction, it will not appear in the
    graph unless it is extracted elsewhere.
3.  **Entity merging is similarity-based.** The 0.90 cosine-similarity
    threshold is a heuristic. Similar names can refer to different
    entities, and different names can refer to the same entity.
4.  **The graph is undirected.** NetworkX stores connections as
    undirected edges, although each relationship record preserves
    source, relation, and target. Graph expansion therefore explores
    connections without enforcing relationship direction.
5.  **Edge weight counts extracted relationship records.** It is not a
    calibrated measure of confidence or causal strength.
6.  **Small communities are filtered out.** Communities with fewer than
    three nodes are not retained for community summarisation and global
    search. Entities in those communities, and entities with no
    relationships, remain available to local search but cannot
    contribute to global search.
7.  **Auto routing is rule-based.** It uses the presence of broad-topic
    keywords rather than a trained classifier or an LLM decision.
8.  **Local and global citations have different granularity.** Local
    citations identify numbered retrieved passages. Global citations
    identify communities used in the answer; they are not page-level
    citations.
9.  **Community summaries are compressed representations.** They are
    useful for broad retrieval, but they may omit details present in the
    original passages.
10. **The knowledge base is rebuilt in memory on each build.** The JSONL
    cache reduces repeated extraction and summarisation calls, but the
    complete graph and vector indexes are not loaded from a persistent
    database.
11. **The graph export is for inspection and visualisation.**
    `graph.json` is not used as the persistent database for query-time
    graph traversal in the current implementation.
12. **Entity-to-chunk links are unit-level.** Each entity is linked to
    every chunk in the extraction unit it came from (up to three chunks
    by default), not only the chunk containing the mention.
13. **Entity names are stored in lowercase.** Canonical names, graph
    facts and `graph.json` use the normalised form.
14. **The global map scores are model-assigned.** The 0–100 relevance
    scores come from the language model and are not calibrated.
15. **Language-model outputs can contain errors.** The prompts constrain
    extraction and answer generation to the supplied text, but they
    cannot guarantee perfect extraction or factual correctness.
    Important answers should be checked against the original documents.

------------------------------------------------------------------------

## 14. Possible extensions

The current implementation provides a foundation that can be extended in
several directions:

-   **OCR integration:** Add an OCR stage for scanned PDFs so image-only
    documents can be indexed.
-   **Persistent vector storage:** Save and reload vector indexes
    instead of rebuilding them on every run.
-   **Persistent graph database:** Store the graph in a graph database
    such as Neo4j for larger collections and more advanced graph
    queries.
-   **Improved entity resolution:** Use additional contextual evidence,
    entity types, aliases, or a dedicated entity-linking model to reduce
    incorrect merges.
-   **Relationship validation:** Add checks against source passages or
    human review to improve the reliability of extracted relationships.
-   **More advanced routing:** Replace the keyword heuristic with an
    LLM-based router or a trained intent classifier.
-   **Richer local retrieval:** Experiment with more graph hops,
    relation-aware traversal, and alternative graph/vector score
    combinations.
-   **Improved community summaries:** Include source references in
    summaries and evaluate summary coverage against the original graph.
-   **Source-level global citations:** Link global community points back
    to the original PDF pages and passages for more precise citations.
-   **Visual graph exploration:** Build an interactive interface using
    the exported `graph.json` file and tools such as D3.js or vis.js.
-   **Evaluation:** Measure retrieval quality, answer faithfulness,
    citation accuracy, latency, and API cost on a representative
    question set.

------------------------------------------------------------------------

## License

This project is released under the **[LICENCE NAME]** licence. See the
[LICENSE](LICENSE) file for details.
