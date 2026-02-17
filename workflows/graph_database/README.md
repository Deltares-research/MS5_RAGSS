# Knowledge Graph Database Creation Workflow

This document describes the complete workflow for creating a knowledge graph database from scientific PDF documents for the MS5_RAGSS project.

## Overview

The workflow consists of 5 main steps that transform PDF documents into a queryable knowledge graph database with embeddings. The process extracts text, metadata, generates embeddings, creates relationships, and filters results to build a comprehensive retrieval system.

---

## Workflow Steps

### Step 1: Convert Documents to Docling Format
**File:** `workflows/graph_database/01_convert_pdfs_to_docling.py`

**Purpose:** Convert PDF documents to Docling format with image descriptions using vision models.

**Key Features:**
- Uses **SmolVLM-256M-Instruct** model for image description
- Specifically identifies geological cross-sections
- Performs OCR on document text
- Exports processed documents as pickle files

**Process:**
1. Scans directory recursively for PDF files
2. Sets up Docling converter with vision model configuration
3. Processes each PDF with image description and OCR
4. Saves each document as a pickle file in `picture_exports/`

**Output:** Pickle files (`.pkl`) containing Docling document objects

---

### Step 2: Extract Metadata and Create Embeddings
**File:** `workflows/graph_database/02_extract_metadata_and_embed.py`

**Purpose:** Extract metadata from documents using LLM and create text embeddings for all chunks.

**Key Features:**
- Extracts document metadata using LLM (title, authors, year, keywords, etc.)
- Generates embeddings using a local version of the **Qwen3-Embedding-8B** model
- Extracts geographical locations using GeoText
- Processes text chunks with type labels and page numbers

**Metadata Extracted:**
- Title
- Authors
- Publication Year
- Publication Type (Journal Article, Conference Paper, Report)
- Geographical Locations (cities, countries)
- Survey Type
- Keywords

**Process:**
1. Loads pickle files from Step 1
2. For each document:
   - Extracts metadata using LLM with temperature=0.1
   - Gets text chunks from Docling document
   - Generates embeddings for each chunk
   - Extracts page numbers and chunk types
3. Saves complete metadata as JSON files

**Output:** JSON files in `output_metadata/` with structure:
```json
{
  "document_name": "...",
  "title": "...",
  "authors": [...],
  "publication_year": "...",
  "publication_type": "...",
  "geographical_location": {"cities": [...], "countries": [...]},
  "keywords": [...],
  "text": [...],
  "type_of_chunk": [...],
  "page_no": [...],
  "vector": [...]
}
```

---

### Step 2b: Convert to Optimized Format (Optional - Recommended for Large Datasets)
**File:** `workflows/graph_database/02b_optional_convert_to_feather.py`

**Purpose:** Convert individual JSON metadata files into a single optimized Parquet or Feather file for **10-100x faster loading** in Step 3.

**Key Features:**
- Batch processing to avoid memory issues
- Creates both Parquet and Feather formats
- Data validation and cleaning
- Benchmarks loading performance

**Why Use This?**
- **Speed**: Loading 1000+ JSON files individually can take minutes; Feather/Parquet loads in seconds
- **Memory**: More efficient memory usage during loading
- **Reliability**: Single file is easier to manage than thousands of JSONs

**Process:**
1. Scans `output_metadata/` directory for JSON files
2. Processes in batches (default: 20 files per batch)
3. Validates all required fields are present
4. Combines into single DataFrame
5. Exports as both Feather (faster) and Parquet (more portable)
6. Benchmarks loading times

**Output:**
- `output_metadata.feather` (preferred - fastest loading)
- `output_metadata.parquet` (alternative - better compression)

**Usage:**
```bash
python workflows/graph_database/02b_optional_convert_to_feather.py
```

**Note:** Step 3 will automatically detect and use these optimized files if they exist. If not found, it falls back to loading individual JSON files.

---

### Step 3: Create Knowledge Graph
**File:** `workflows/graph_database/03_build_knowledge_graph.py`

**Purpose:** Build a NetworkX MultiDiGraph with documents, chunks, vectors, and metadata relationships.

**Key Features:**
- **Smart loading**: Automatically uses Feather/Parquet if available, falls back to JSON
- Creates nodes for Documents, Authors, Keywords, Publication Types, Locations, Chunks, Pages, Survey Types
- Establishes weighted relationships between nodes
- Computes document similarity (relational & embedding-based)
- Generates interactive visualizations

**Graph Structure:**

**Node Types:**
- **Document**: Main document nodes
- **Author**: Author entities
- **Keyword**: Topic keywords
- **PublicationType**: Type of publication
- **Location**: Geographical locations
- **Chunk**: Text chunks from documents
- **Page**: Page number entities
- **SurveyType**: Survey methodology types
- **Vector**: Embedding vectors

**Edge Types & Weights:**
```python
edge_weights = {
    "HAS_AUTHOR": 2.0,
    "HAS_KEYWORD": 1.5,
    "HAS_TYPE": 1.0,
    "LOCATED_IN": 1.5,
    "SURVEY_OF_TYPE": 1.0,
    "CONTAINS_CHUNK": 0.0,
    "ON_PAGE": 0.0,
}
```

**Similarity Computation:**
- **Relational Similarity**: Weighted Jaccard similarity based on shared neighbors
- **Embedding Similarity**: Cosine similarity of averaged chunk embeddings

**Process:**
1. Loads all JSON files from `output_metadata/`
2. Creates MultiDiGraph with all node types
3. Establishes relationships with appropriate weights
4. Computes document-to-document similarity
5. Generates visualizations and analytics
6. Saves graph as pickle file

**Output:**
- NetworkX graph (`.pkl`)
- Similarity database (`.pkl`)
- Visualization files (HTML)
- Analytics plots

---

### Step 4: Export and Filter Embedded Nodes
**File:** `workflows/graph_database/04_filter_and_export_nodes.py`

**Purpose:** Filter out non-content chunks (titles, references, boilerplate) and export clean embedded nodes.

**Key Features:**
- Multi-stage filtering with regex patterns and LLM validation
- Caching system to avoid redundant LLM calls
- Parallel processing support
- Configurable LLM sampling rate

**Filtering Strategy:**

1. **Quick Filters** (regex patterns):
   - Section headers (e.g., "1. Introduction")
   - References and citations
   - URLs and web addresses
   - Copyright statements
   - Empty or very short chunks

2. **LLM Validation** (using llama3.2:1b):
   - Validates remaining chunks
   - Identifies partial titles and references
   - Detects boilerplate text

3. **Caching**:
   - Uses MD5 hashes of text for cache keys
   - Saves cache to `chunk_validation_cache.json`
   - Tracks hit rate for performance monitoring

**CITATION_PATTERNS:**
- Reference entries: `[1] ...`
- Author citations: `Lastname, A.B.`
- Years: `(2020).`, `1987:`
- DOI entries
- Journal citations
- Academic title-case sequences

**Process:**
1. Loads graph from Step 3
2. Filters chunk nodes through multi-stage validation
3. Removes duplicates and invalid chunks
4. Exports valid nodes with embeddings
5. Saves filtered database as JSON

**Configuration Options:**
```python
batch_size: 32          # Nodes per batch
num_workers: 2          # Parallel workers
llm_sample_rate: 1.0    # Fraction of chunks to validate with LLM (0.0-1.0)
use_cache: True         # Enable caching
```

**Output:** 
- Filtered graph database JSON file
- Validation cache (`chunk_validation_cache.json`)
- Performance statistics

**Usage:**
```bash
python workflows/graph_database/04_filter_and_export_nodes.py
```

---

### Step 5: Create Graph Retriever (Utility Class)
**File:** `src/ms5_ragss/graph_db_utils.py`

**Purpose:** Provide retrieval and query capabilities for the knowledge graph database.

**Key Features:**
- Multiple retrieval methods (semantic, BM25, hybrid, cross-encoder)
- Filtering by minimum chunk length and word count
- Duplicate detection
- RAG (Retrieval-Augmented Generation) support
- Serialization for deployment

**GraphRetriever Class:**

**Initialization:**
```python
GraphRetriever(
    G,                              # NetworkX graph
    embedding_model,                # HuggingFace embeddings
    relational_similarity_db,       # Similarity pickle
    relational_similarity_db_json,  # Similarity JSON
    min_chunk_length=50,
    min_chunk_words=5,
    cross_encoder_model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"
)
```

**Retrieval Methods:**

1. **Semantic Search** (Vector similarity):
   ```python
   retrieve(query, top_k=5, method="semantic")
   ```
   - Embeds query using HuggingFace model
   - Computes cosine similarity
   - Returns top-k chunks

2. **BM25 Keyword Search**:
   ```python
   retrieve_using_BM25(query, top_k=5)
   ```
   - Statistical keyword matching
   - Good for exact term matches

3. **Hybrid Retrieval**:
   ```python
   retrieve_hybrid(query, top_k=10, alpha=0.5)
   ```
   - Combines semantic + BM25
   - `alpha` controls weight (0=BM25, 1=semantic)

4. **Cross-Encoder Reranking**:
   ```python
   retrieve_and_rerank(query, initial_k=20, final_k=5)
   ```
   - Retrieves more candidates
   - Reranks with cross-encoder
   - Returns best matches

**RAG Support:**
```python
retrieve_and_answer(
    query,
    top_k=5,
    method="cross_encoder",
    rag_prompt=None
)
```
- Retrieves relevant chunks
- Constructs prompt with context
- Generates answer using LLM

**Filtering Logic:**
```python
def filter_chunk(text):
    - Minimum length: 50 characters
    - Minimum words: 5
    - Citation patterns excluded
    - Boilerplate patterns excluded
    - Duplicate detection
```

**Persistence:**
```python
retriever.save_model("graph_retriever.pkl")
# Loads later with embedding_model and chat_bot restored
```

**Usage Example:**
```python
from ms5_ragss.graph_db_utils import GraphRetriever
import pickle

# Load graph
with open("graph_database.pkl", "rb") as f:
    G = pickle.load(f)

# Initialize retriever
retriever = GraphRetriever(G, embedding_model, sim_db, sim_json)

# Query
results = retriever.retrieve(
    "What is the geological structure of the North Sea?",
    top_k=5,
    method="cross_encoder"
)

# RAG query
answer = retriever.retrieve_and_answer(
    "Explain the formation of glacial deposits",
    method="hybrid"
)
```

---

## Complete Workflow Execution


### Full Pipeline
```bash
# Step 1: Convert PDFs to Docling
python workflows/graph_database/01_convert_pdfs_to_docling.py

# Step 2: Extract metadata and embeddings
python workflows/graph_database/02_extract_metadata_and_embed.py

# Step 2b (OPTIONAL but RECOMMENDED for 10-100x faster loading):
# Convert JSON files to optimized format
python workflows/graph_database/02b_optional_convert_to_feather.py

# Step 3: Create knowledge graph
# (Automatically uses optimized format if available from Step 2b)
python workflows/graph_database/03_build_knowledge_graph.py

# Step 4: Export filtered nodes
python workflows/graph_database/04_filter_and_export_nodes.py

# Step 5: Query the database
# See query_example.py for usage examples
python workflows/graph_database/query_example.py
```

---

## Directory Structure

```
workflows/graph_database/
├── 01_convert_pdfs_to_docling.py                # Step 1: PDF to Docling
├── 02_extract_metadata_and_embed.py             # Step 2: Extract metadata & embed
├── 02b_optional_convert_to_feather.py           # Step 2b: Optimize (optional)
├── 03_build_knowledge_graph.py                  # Step 3: Build graph
├── 04_filter_and_export_nodes.py                # Step 4: Filter nodes
├── query_example.py                             # Query examples
└── README.md                                    # This file

src/ms5_ragss/
└── graph_db_utils.py                            # GraphRetriever utility class

output_metadata/                                  # Step 2 output (JSONs)
├── document1_metadata.json
├── document2_metadata.json
└── ...

output_metadata.feather                           # Step 2b output (optimized)
output_metadata.parquet                           # Step 2b output (alternative)

graph_database/                                   # Step 3 output
├── knowledge_graph.pkl                          # NetworkX graph
├── similarity_db.pkl                            # Document similarities
├── similarity_db.json                           # JSON format
└── visualizations/                              # HTML visualizations

chunk_validation_cache.json                       # Step 4 cache
```

---

## Performance Considerations

1. **Step 1** (Docling): Slow for large PDFs with many images (~30s per document)
2. **Step 2** (Embeddings): Memory intensive, process in batches
3. **Step 3** (Graph): Similarity computation is O(n²) for documents
4. **Step 4** (Filtering): Use caching and lower LLM sample rate for speed
5. **Step 5** (Retrieval): Cross-encoder is slower but more accurate
