import json
import os
import sys


sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from loader import PDFextractor
from splitter import DocumentChunker

def main():
    pdf_path = os.path.join("data", "raw", "iesc102.pdf")
    output_path = "wk10_chunks.json"
    
    print(f"Extracting {pdf_path}...")
    extractor = PDFextractor()
    raw_docs = extractor.extract_file(pdf_path)
    
    print("Chunking documents...")
    chunker = DocumentChunker(chunk_size=1000, chunk_overlap=200, is_token_limit=True, model_name="cl100k_base")
    chunked_docs = chunker.chunk_documents(raw_docs)
    
    output_data = []
    for doc in chunked_docs:
        output_data.append({
            "id": doc.metadata.get("chunk_id"),
            "text": doc.page_content,
            "metadata": doc.metadata
        })
        
    print(f"Saving {len(output_data)} chunks to {output_path}...")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
        
if __name__ == "__main__":
    main()
