import json
import os
import chromadb
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
load_dotenv()

def main():
    chunks_path = 'wk10_chunks.json'
    chroma_path = './chroma_wk10'
    print(f'Loading {chunks_path}...')
    with open(chunks_path, 'r', encoding='utf-8') as f:
        chunks = json.load(f)
    print(f'Connecting to ChromaDB at {chroma_path}...')
    client = chromadb.PersistentClient(path=chroma_path)
    embedding_func = OpenAIEmbeddingFunction(api_key=os.environ.get('OPENAI_API_KEY', ''), model_name='text-embedding-3-small')
    collection_name = 'wk10_chunks'
    try:
        client.delete_collection(name=collection_name)
        print(f'Deleted existing collection {collection_name}')
    except Exception:
        pass
    print('Creating new collection...')
    collection = client.create_collection(name=collection_name, embedding_function=embedding_func, metadata={'hnsw:space': 'cosine'})
    print(f'Embedding {len(chunks)} chunks into Chroma...')
    ids = []
    documents = []
    metadatas = []
    for i, chunk in enumerate(chunks):
        ids.append(chunk['id'])
        documents.append(chunk['text'])
        clean_metadata = {}
        for k, v in chunk['metadata'].items():
            if isinstance(v, (str, int, float, bool)):
                clean_metadata[k] = v
            elif v is None:
                continue
            else:
                clean_metadata[k] = str(v)
        metadatas.append(clean_metadata)
    batch_size = 100
    for i in range(0, len(ids), batch_size):
        print(f'Processing batch {i} to {i + batch_size}...')
        collection.add(ids=ids[i:i + batch_size], documents=documents[i:i + batch_size], metadatas=metadatas[i:i + batch_size])
    print(f'Successfully embedded and stored {collection.count()} chunks in Chroma.')
if __name__ == '__main__':
    main()