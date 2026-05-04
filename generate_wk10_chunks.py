import json
import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from loader import PDFextractor
from splitter import DocumentChunker

def main():
    raw_dir = os.path.join('data', 'raw')
    output_path = 'wk10_chunks.json'
    extractor = PDFextractor()
    chunker = DocumentChunker(chunk_size=1000, chunk_overlap=200, is_token_limit=True, model_name='cl100k_base')
    all_chunked_docs = []
    for filename in os.listdir(raw_dir):
        if filename.endswith('.pdf'):
            pdf_path = os.path.join(raw_dir, filename)
            print(f'Extracting {pdf_path}...')
            raw_docs = extractor.extract_file(pdf_path)
            print(f'Chunking documents for {filename}...')
            chunked_docs = chunker.chunk_documents(raw_docs)
            all_chunked_docs.extend(chunked_docs)
    output_data = []
    for doc in all_chunked_docs:
        output_data.append({'id': doc.metadata.get('chunk_id'), 'text': doc.page_content, 'metadata': doc.metadata})
    print(f'Saving {len(output_data)} chunks to {output_path}...')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
if __name__ == '__main__':
    main()