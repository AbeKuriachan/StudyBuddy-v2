import os
import sys
import json
import csv
import chromadb
from dotenv import load_dotenv
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

load_dotenv()


studybuddy_ai_path = os.path.join("..", "StudyBuddy", "StudyBuddy-AI")

def load_questions(path, count=10):
    questions = []
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['Type'] == 'DIRECT':
                questions.append({
                    "id": row['Question ID'],
                    "question": row['Question'],
                    "expected_answer": row['Answer']
                })
                if len(questions) == count:
                    break
    return questions

def retrieve(collection, query, k=5):
    results = collection.query(
        query_texts=[query],
        n_results=k
    )
    
    retrieved_chunks = []
    for i in range(len(results['ids'][0])):
        retrieved_chunks.append({
            "id": results['ids'][0][i],
            "text": results['documents'][0][i],
            "metadata": results['metadatas'][0][i],
            "distance": results['distances'][0][i]  # lower is better for cosine distance
        })
    return retrieved_chunks

def main():
    chroma_path = "./chroma_wk10"
    eval_csv_path = os.path.join(studybuddy_ai_path, "documents", "evaluation_results.csv")
    
    print(f"Connecting to ChromaDB at {chroma_path}...")
    client = chromadb.PersistentClient(path=chroma_path)
    
    embedding_func = OpenAIEmbeddingFunction(
        api_key=os.environ.get("OPENAI_API_KEY", ""),
        model_name="text-embedding-3-small"
    )
    
    try:
        collection = client.get_collection(name="wk10_chunks", embedding_function=embedding_func)
    except Exception as e:
        print(f"Error accessing collection: {e}")
        return
        
    print("Loading questions...")
    questions = load_questions(eval_csv_path, count=10)
    
    retrieval_log = []
    
    for q in questions:
        query_text = q['question']
        print(f"Querying: {query_text}")
        
        try:
            chunks = retrieve(collection, query_text, k=5)
            top_chunk = chunks[0] if chunks else None
            
            log_entry = {
                "question_id": q['id'],
                "query": query_text,
                "expected_answer": q['expected_answer'],
                "top_1_chunk_id": top_chunk['id'] if top_chunk else None,
                "top_1_text": top_chunk['text'] if top_chunk else None,
                "top_1_metadata": top_chunk['metadata'] if top_chunk else None,
                "manual_yes_no": "PENDING"  # To be filled manually
            }
            retrieval_log.append(log_entry)
        except Exception as e:
            print(f"Error retrieving for '{query_text}': {e}")
            
    with open("retrieval_log.json", "w", encoding="utf-8") as f:
        json.dump(retrieval_log, f, indent=2)
        
    print(f"Saved retrieval results to retrieval_log.json")

if __name__ == "__main__":
    main()
