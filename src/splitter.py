import uuid
from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

class DocumentChunker:
    """
    Takes parsed Documents from the PDFextractor and chunks them further 
    to fit within specified size limits (characters or tokens), 
    ensuring no metadata or context is lost.
    """
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        is_token_limit: bool = False,
        model_name: str = "cl100k_base"
    ):
        """
        Initializes the chunker.
        
        Args:
            chunk_size: Maximum size of chunks (in characters or tokens).
            chunk_overlap: Overlap between chunks to prevent context loss.
            is_token_limit: If True, chunk_size represents tokens (uses tiktoken).
                            If False, chunk_size represents characters.
            model_name: The tiktoken encoding to use if is_token_limit is True.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.is_token_limit = is_token_limit
        
        try:
            import tiktoken
            self.encoder = tiktoken.get_encoding(model_name)
        except ImportError:
            self.encoder = None
            if is_token_limit:
                raise ImportError("Please install 'tiktoken' to use token limits (pip install tiktoken)")
        
        if is_token_limit:
            self.splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
                encoding_name=model_name,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )
        else:
            self.splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )
            
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Splits documents while preserving existing metadata and adding unique chunk IDs.
        """
        chunked_docs = []
        
        for doc in documents:
            splits = self.splitter.split_documents([doc])
            
            for i, split in enumerate(splits):
                new_meta = split.metadata.copy()
                
                # Extend metadata with new identifying fields
                new_meta["chunk_id"] = str(uuid.uuid4())
                new_meta["sub_chunk_index"] = i  
                
                # Add token count if encoder is available
                if self.encoder:
                    new_meta["token_count"] = len(self.encoder.encode(split.page_content))
                else:
                    new_meta["token_count"] = -1
                
                chunked_docs.append(Document(page_content=split.page_content, metadata=new_meta))
                
        return chunked_docs
