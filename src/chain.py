import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
load_dotenv()

def retrieve_chunks(query, k=5):
    client = chromadb.PersistentClient(path='./chroma_wk10')
    embedding_func = OpenAIEmbeddingFunction(api_key=os.environ.get('OPENAI_API_KEY', ''), model_name='text-embedding-3-small')
    collection = client.get_collection(name='wk10_chunks', embedding_function=embedding_func)
    results = collection.query(query_texts=[query], n_results=k)
    docs = []
    for i in range(len(results['ids'][0])):
        doc = {'id': results['ids'][0][i], 'text': results['documents'][0][i], 'metadata': results['metadatas'][0][i]}
        docs.append(doc)
    return docs

def ask(question):
    chunks = retrieve_chunks(question, k=5)
    llm = ChatGroq(model_name='llama-3.1-8b-instant', temperature=0)
    strict_prompt = PromptTemplate.from_template("If the answer is not present, reply exactly: 'I don't have that in my study materials.' After every factual claim, cite the chunk it came from in square brackets, e.g. [Source: chunk_id].\n\nContext: {context}\n\nQuestion: {question}")
    context_parts = []
    sources = []
    chunk_ids = []
    for c in chunks:
        meta = c['metadata']
        section_path = meta.get('section_path', '')
        chapter_name = meta.get('chapter_name', '')
        subsection_name = meta.get('subsection_name', '')
        if chapter_name and subsection_name:
            source_id = f"Chapter {meta.get('chapter_number', 'X')}: {chapter_name} > {subsection_name}"
        elif section_path:
            source_id = section_path
        else:
            source_id = c['id']
        context_parts.append(f"--- Chunk ID: {source_id} ---\n{c['text']}")
        sources.append(source_id)
        chunk_ids.append(c['id'])
    context = '\n\n'.join(context_parts)
    chain = strict_prompt | llm
    response = chain.invoke({'context': context, 'question': question})
    return {'answer': response.content, 'sources': sources, 'chunk_ids': chunk_ids}