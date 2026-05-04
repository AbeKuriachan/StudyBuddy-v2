import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
load_dotenv()
client = chromadb.PersistentClient(path='./chroma_wk10')
embedding_func = OpenAIEmbeddingFunction(api_key=os.environ.get('OPENAI_API_KEY', ''), model_name='text-embedding-3-small')
collection = client.get_collection(name='wk10_chunks', embedding_function=embedding_func)

def retrieve_chunks(query, k=5):
    results = collection.query(query_texts=[query], n_results=k)
    docs = []
    for i in range(len(results['ids'][0])):
        doc = {'id': results['ids'][0][i], 'text': results['documents'][0][i], 'metadata': results['metadatas'][0][i]}
        docs.append(doc)
    return docs
llm = ChatGroq(model_name='llama-3.1-8b-instant', temperature=0)
permissive_prompt = PromptTemplate.from_template('Answer the question using the context:\n\nContext: {context}\n\nQuestion: {question}')
strict_prompt = PromptTemplate.from_template("If the answer is not present, reply exactly: 'I don't have that in my study materials.' After every factual claim, cite the chunk it came from in square brackets, e.g. [Source: chunk_id].\n\nContext: {context}\n\nQuestion: {question}")

def run_query(query, strict=False):
    chunks = retrieve_chunks(query, k=5)
    context_parts = []
    for c in chunks:
        meta = c['metadata']
        section_path = meta.get('section_path', '')
        if section_path:
            source_id = f"{c['id']} - {section_path}"
        else:
            source_id = c['id']
        context_parts.append(f"--- Chunk ID: {source_id} ---\n{c['text']}")
    context = '\n\n'.join(context_parts)
    prompt = strict_prompt if strict else permissive_prompt
    chain = prompt | llm
    response = chain.invoke({'context': context, 'question': query})
    return response.content

def main():
    print('Starting main...')
    queries = ['What is the cell membrane?', 'What acts as the command center of the cell?', 'Calculate g on the surface of the Moon']
    with open('documents/prompt_diff.md', 'w', encoding='utf-8') as f:
        f.write('# Prompt Comparison\n\n')
        for q in queries:
            print(f'Running permissive for: {q}')
            permissive_ans = run_query(q, strict=False)
            print(f'Result permissive for {q}: {permissive_ans[:50]}')
            print(f'Running strict for: {q}')
            strict_ans = run_query(q, strict=True)
            print(f'Result strict for {q}: {strict_ans[:50]}')
            f.write(f'## Query: {q}\n\n')
            f.write(f'### Permissive Prompt Result:\n{permissive_ans}\n\n')
            f.write(f'### Strict Prompt Result:\n{strict_ans}\n\n')
            f.write('---\n')
    print('Done writing to documents/prompt_diff.md')
if __name__ == '__main__':
    main()
