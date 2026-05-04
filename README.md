# StudyBuddy-v2: Advanced Structural RAG Pipeline

StudyBuddy-v2 is an advanced Retrieval-Augmented Generation (RAG) system that evolves the original StudyBuddy-AI with **Structural Awareness**, **Vector Similarity Search**, and **Groq-powered Inference**. It is designed to ingest multi-chapter textbook PDFs while maintaining strict grounding and accurate source citations.

## 🚀 Key Evolutions in v2
- **Vector Database**: Switched from lexical BM25 retrieval to **ChromaDB** with **OpenAI `text-embedding-3-small`** embeddings for semantic understanding.
- **Structural Awareness**: Enhanced chunking logic that preserves hierarchical metadata (Chapter, Section, Subsection) and page-range tracking.
- **Strict Citation Engine**: A Groq-powered inference chain (`llama-3.1-8b-instant`) that enforces a refusal message for out-of-scope queries and mandatory `[Source: Chapter > Section]` citations.
- **Multi-Document Support**: Ingests and processes entire textbook corpora (e.g., Cell Biology, Atomic Foundations, and Sound Waves) simultaneously.

##  Architecture (`src/`)
The v2 pipeline is modularized into specialized layers:

- **`src/loader.py`**: Handles structural PDF extraction using PyMuPDF. It identifies headers, page geography, and document hierarchy.
- **`src/splitter.py`**: Implements **`DocumentChunker`**, which splits text into semantic blocks with token-limit constraints while enriching each chunk with precise structural metadata.
- **`src/chain.py`**: The core RAG engine. It handles vector retrieval via ChromaDB and manages the LLM interaction using a strict guardrail prompt.
- **`src/retriever.py`**: Utility for executing similarity searches against the vector store.

## Evaluation & Analysis (`documents/`)
The system was validated against a 12-question evaluation matrix (Direct, Paraphrased, Out-of-Scope).

| Artifact | Description |
| :--- | :--- |
| **`reflection.md`** | A technical report on the performance of the vector-based approach vs legacy BM25. |
| **`prompt_diff.md`** | Direct evidence of the LLM behavior shift when moving from a permissive to a strict prompt. |
| **`eval_scored.csv`** | The final performance matrix showing 100% accuracy and grounding on in-scope questions. |
| **`eval_raw.csv`** | Raw LLM outputs, retrieved chunks, and citation strings for all 12 queries. |
| **`bm25_comparison.txt`** | A benchmark log comparing the lexical overlap precision of Wk9 vs Wk10 chunks. |

##  Running the Pipeline
1. **Ingest PDFs**: Place PDFs in `data/raw/` and run `python generate_wk10_chunks.py`.
2. **Build Vector Store**: Run `python setup_chroma.py` to embed chunks into the Chroma database.
3. **Run Evaluation**: Run `python run_evaluation.py` to process the evaluation suite.
4. **Ask a Question**: Use the `ask()` function in `src/chain.py` for strictly grounded Q&A.

*Note: Ensure your `.env` contains `OPENAI_API_KEY` for embeddings and `GROQ_API_KEY` for inference.*
