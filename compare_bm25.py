import sys
import os
import json
import csv

# Add StudyBuddy-AI src to path to import Wk9 classes
studybuddy_ai_path = os.path.join("..", "StudyBuddy", "StudyBuddy-AI")
sys.path.append(os.path.join(studybuddy_ai_path, "src"))

from store import ChunkStore, BM25Index
from ingest import Tokenizer

def load_wk9_chunks(path):
    store = ChunkStore()
    store.load_jsonl(path)
    return store

def load_wk10_chunks(path):
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    store = ChunkStore()
    wk10_chunks = []
    for d in data:
        wk10_chunks.append({
            "id": d["id"],
            "text": d["text"],
            "metadata": d["metadata"]
        })
    store.set_chunks(wk10_chunks)
    return store

def load_questions(path, count=5):
    questions = []
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['Type'] == 'DIRECT':
                questions.append(row['Question'])
                if len(questions) == count:
                    break
    return questions

def main():
    wk9_chunks_path = os.path.join(studybuddy_ai_path, "data", "processed", "chunks_v2.jsonl")
    wk10_chunks_path = "wk10_chunks.json"
    eval_csv_path = os.path.join(studybuddy_ai_path, "documents", "evaluation_results.csv")
    
    print("Loading chunks...")
    wk9_store = load_wk9_chunks(wk9_chunks_path)
    wk10_store = load_wk10_chunks(wk10_chunks_path)
    
    tokenizer = Tokenizer()
    
    print("Building Wk9 BM25 Index...")
    bm25_wk9 = BM25Index(tokenizer)
    bm25_wk9.build_index(wk9_store)
    
    print("Building Wk10 BM25 Index...")
    bm25_wk10 = BM25Index(tokenizer)
    bm25_wk10.build_index(wk10_store)
    
    questions = load_questions(eval_csv_path, count=5)
    
    results_output = ""
    for idx, q in enumerate(questions, 1):
        results_output += f"================ Question {idx} ================\n"
        results_output += f"Q: {q}\n\n"
        
        # Wk9 Retrieval
        wk9_results = bm25_wk9.search(q, top_k=3)
        results_output += "--- BEFORE (Wk9 Chunks) ---\n"
        for i, res in enumerate(wk9_results, 1):
            chunk = res['chunk']
            results_output += f"Result {i} (Score: {res['score']:.2f}):\n"
            results_output += f"ID: {chunk['id']}\n"
            results_output += f"Metadata: {chunk.get('metadata')}\n"
            results_output += f"Text: {chunk['text'][:150]}...\n\n"
            
        # Wk10 Retrieval
        wk10_results = bm25_wk10.search(q, top_k=3)
        results_output += "--- AFTER (Wk10 Chunks) ---\n"
        for i, res in enumerate(wk10_results, 1):
            chunk = res['chunk']
            results_output += f"Result {i} (Score: {res['score']:.2f}):\n"
            results_output += f"ID: {chunk['id']}\n"
            results_output += f"Metadata: {chunk.get('metadata')}\n"
            results_output += f"Text: {chunk['text'][:150]}...\n\n"
            
    with open("bm25_comparison.txt", "w", encoding="utf-8") as f:
        f.write(results_output)
        
    print("Comparison saved to bm25_comparison.txt")

if __name__ == "__main__":
    main()
