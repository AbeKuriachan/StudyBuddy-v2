# Project Reflection: Structural RAG Pipeline (Week 10)

This reflection highlights the significant architectural shift and performance gains achieved during the transition from a basic RAG setup to a structurally-aware, vector-based retrieval system.

## 1. Technical Approaches & Innovations

### A. Structural Chunking
Unlike traditional fixed-length chunking, we implemented a **Layout-Aware PDF Ingestion** pipeline. 
- **PDFExtractor**: Captures structural metadata such as Chapter headers, Box types (e.g., "What If", "Activity"), and Page Ranges.
- **Semantic Boundaries**: Chunks are generated based on logical section breaks rather than arbitrary character counts, ensuring that "Key Takeaway" boxes or "Activities" remain cohesive units of context.

### B. Vector-Based Retrieval (ChromaDB)
We transitioned from keyword-based BM25 retrieval to **Dense Vector Similarity Search**.
- **Embeddings**: Utilized OpenAI's `text-embedding-3-small`.
- **Similarity Metric**: Switched to **Cosine Distance** in ChromaDB to better capture the semantic intent behind natural language queries, particularly for "Paraphrased" questions where keyword overlap is low.

### C. Groq-Powered Inference
We integrated the **Groq Llama-3.1-8b-instant** engine, which provided:
- **Ultra-low latency**: Processing complex evaluation loops in seconds.
- **Strict Prompt Engineering**: Implemented a "Hallucination-Proof" system prompt that enforces mandatory citations in the format `[Source: Chapter > Section]` and mandates explicit refusal for out-of-scope queries.

## 2. Performance Analysis

Based on the final 12-question evaluation suite (`eval_scored.csv`), the system demonstrated robust reliability:

| Metric | Score | Note |
| :--- | :--- | :--- |
| **In-Scope Accuracy** | **100% (9/9)** | All direct and paraphrased questions were answered correctly. |
| **Groundedness** | **100%** | Every answer provided contained a valid citation from the retrieved chunks. |
| **Citation Precision** | **High** | The system successfully extracted Chapter and Section names into the `[Source]` tag. |
| **OOS Refusal Rate** | **67% (2/3)** | Successfully refused "human chromosomes" and "boiling point" queries. |

### The "Moon Gravity" Case Study
The system encountered a fascinating edge case with the query: *"Calculate g on the surface of the Moon."* 
- **Behavior**: The LLM attempted a mathematical calculation using its pre-trained knowledge before appending the refusal string. 
- **Lesson**: While the prompt successfully triggered a refusal, the model's internal "helpful assistant" bias for calculations can sometimes override strict grounding, highlighting the need for even stricter logit-bias adjustments or multi-step verification.

## 3. Summary of Improvements
The shift to **Vector Similarity + Structural Chunking** solved the "Context Severing" problem where answers were split across page boundaries. By enriching chunks with hierarchical metadata (Section Path), we created a system that doesn't just answer questions, but provides a verifiable trail of evidence for every claim made.
