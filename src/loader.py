import os
import re
import warnings
from pathlib import Path
from typing import List, Dict, Any

# Dynamically set up Java via jdk4py so opendataloader works
try:
    from jdk4py import JAVA
    java_bin_dir = os.path.dirname(JAVA)
    if java_bin_dir not in os.environ.get("PATH", ""):
        os.environ["PATH"] = f"{java_bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"
except ImportError:
    warnings.warn("jdk4py is not installed. Please install it using requirements.txt or ensure Java is in PATH.")

try:
    from langchain_opendataloader_pdf import OpenDataLoaderPDFLoader
    from langchain_core.documents import Document
except ImportError:
    warnings.warn("langchain-opendataloader-pdf or langchain-core is not installed.")
    Document = None


class PDFextractor:
    """
    A comprehensive PDF extraction class that uses OpenDataLoader to parse PDFs,
    handling layout nuances like text boxes and equations natively.
    It tags extracted chunks based on heading hierarchy and special textbook formats
    like 'What if' or 'Ready to go beyond'.
    """
    def __init__(self, data_dir: str = None):
        self.data_dir = data_dir

    def extract_file(self, file_path: str) -> List[Document]:
        """Extract a single PDF file and tag its structural metadata."""
        if Document is None:
            raise ImportError("Langchain dependencies are missing.")

        loader = OpenDataLoaderPDFLoader(file_path=file_path, format="markdown")
        raw_docs = loader.load()
        
        if not raw_docs:
            return []
            
        base_meta = {
            "source": raw_docs[0].metadata.get("source", file_path),
            "format": raw_docs[0].metadata.get("format", "markdown")
        }
        
        processed_docs = []
        # Maintain parsing state across pages
        parse_state = {
            "chapter_num": None,
            "chapter_name": None,
            "sub_num": None,
            "sub_name": None,
            "box_type": "Standard",
            "expect_chapter_num": False,
            "expect_chapter_title": False,
            
            # Cross-page accumulation state
            "current_chunk_lines": [],
            "start_page": None,
            "current_page": None,
            "struct_flags": {
                "has_code": False,
                "has_table": False,
                "has_list": False,
                "has_equation": False
            },
            "in_code_block": False,
            "in_chapter_header": False,
            "chapter_header_lines_seen": 0
        }
        
        def commit_chunk():
            if parse_state["current_chunk_lines"]:
                text = '\n'.join(parse_state["current_chunk_lines"]).strip()
                if text:
                    final_block_type = parse_state["box_type"]
                    struct_flags = parse_state["struct_flags"]
                    
                    if final_block_type == "Standard":
                        if struct_flags["has_code"]:
                            final_block_type = "Code"
                        elif struct_flags["has_table"]:
                            final_block_type = "Table"
                        elif struct_flags["has_equation"]:
                            final_block_type = "Equation"
                        elif struct_flags["has_list"]:
                            final_block_type = "List"

                    path_parts = []
                    if parse_state["chapter_num"]:
                        ch_str = f"Chapter {parse_state['chapter_num']}"
                        if parse_state["chapter_name"]:
                            ch_str += f": {parse_state['chapter_name']}"
                        path_parts.append(ch_str)
                    
                    if parse_state["sub_num"]:
                        sub_str = str(parse_state["sub_num"])
                        if parse_state["sub_name"]:
                            sub_str += f" {parse_state['sub_name']}"
                        path_parts.append(sub_str)
                        
                    section_path = " > ".join(path_parts) if path_parts else "Document Content"

                    page_range = [parse_state["start_page"], parse_state["current_page"]]
                    if page_range[0] is None:
                        page_range[0] = parse_state["current_page"]

                    meta = base_meta.copy()
                    meta.update({
                        "page": page_range,
                        "chapter_number": parse_state["chapter_num"],
                        "chapter_name": parse_state["chapter_name"],
                        "subsection_number": parse_state["sub_num"],
                        "subsection_name": parse_state["sub_name"],
                        "section_path": section_path,
                        "block_type": final_block_type
                    })
                    processed_docs.append(Document(page_content=text, metadata=meta))
                
                parse_state["current_chunk_lines"].clear()
                parse_state["struct_flags"] = {
                    "has_code": False,
                    "has_table": False,
                    "has_list": False,
                    "has_equation": False
                }
                # Reset start page to current page for the upcoming lines
                parse_state["start_page"] = parse_state["current_page"]
        
        for doc in raw_docs:
            current_page_num = doc.metadata.get("page", 1)
            parse_state["current_page"] = current_page_num
            if parse_state["start_page"] is None:
                parse_state["start_page"] = current_page_num
                
            self._process_markdown_lines(doc.page_content, parse_state, commit_chunk)
            
        commit_chunk()
        return processed_docs

    def extract_directory(self, dir_path: str = None) -> List[Document]:
        """Extract all PDFs in a specified directory or the default data_dir."""
        target_dir = dir_path or self.data_dir
        if not target_dir:
            raise ValueError("Directory path must be provided either in init or method call.")
        
        target_path = Path(target_dir)
        all_docs = []
        for file in target_path.glob("*.pdf"):
            all_docs.extend(self.extract_file(str(file)))
        return all_docs

    def _process_markdown_lines(self, markdown_text: str, state: Dict[str, Any], commit_chunk) -> None:
        """
        Processes lines of markdown, calling commit_chunk() when logical boundaries are hit.
        """
        lines = markdown_text.split('\n')
        current_chunk_lines = state["current_chunk_lines"]
        struct_flags = state["struct_flags"]
        
        for line in lines:
            stripped = line.strip()
            
            # Structural detection
            if stripped.startswith("```"):
                state["in_code_block"] = not state["in_code_block"]
                struct_flags["has_code"] = True
            elif not state["in_code_block"]:
                if stripped.startswith('|') and stripped.endswith('|') and stripped.count('|') >= 3:
                    struct_flags["has_table"] = True
                elif re.match(r'^(\*|-|\d+\.)\s+', stripped):
                    struct_flags["has_list"] = True
                elif '$$' in stripped or r'\begin{equation}' in stripped or r'\begin{align}' in stripped:
                    struct_flags["has_equation"] = True

            if not stripped:
                current_chunk_lines.append(line)
                continue
                
            # If we are inside a code block, do not try to parse headers
            if state["in_code_block"]:
                current_chunk_lines.append(line)
                continue
                
            is_chapter_header_line = False
            
            # Stateful Chapter Parsing for multi-line headers
            if stripped.lower() == "chapter":
                commit_chunk()
                state["in_chapter_header"] = True
                state["chapter_header_lines_seen"] = 0
                state["chapter_num"] = None
                state["chapter_name"] = None
                state["sub_num"] = None
                state["sub_name"] = None
                state["box_type"] = "Standard"
                current_chunk_lines.append(line)
                continue
                
            if state.get("in_chapter_header"):
                # Abort if we hit a subsection or special box
                if re.match(r'^#{2,6}\s+(\d+\.\d+)[\s:\.-]*(.*)', stripped, re.IGNORECASE) or \
                   re.match(r'^(?:#{1,6}\s*|\*\*?)(What if|Concepts|Ready to go beyond|Key Takeaways|Note|Think It Over|Curiosity|Activity).*', stripped, re.IGNORECASE):
                    state["in_chapter_header"] = False
                else:
                    state["chapter_header_lines_seen"] = state.get("chapter_header_lines_seen", 0) + 1
                    is_chapter_header_line = True
                    
                    if stripped.isdigit() and not state["chapter_num"]:
                        state["chapter_num"] = stripped
                    elif stripped and not state["chapter_name"]:
                        if not state["chapter_num"]:
                            # Before number: accept any non-empty text as title
                            state["chapter_name"] = stripped.lstrip('#').strip()
                        elif stripped.startswith('#'):
                            # After number: only accept as title if it starts with #
                            state["chapter_name"] = stripped.lstrip('#').strip()
                            
                    if state["chapter_num"] and state["chapter_name"]:
                        state["in_chapter_header"] = False
                    elif state["chapter_header_lines_seen"] > 5:
                        state["in_chapter_header"] = False

            if is_chapter_header_line:
                current_chunk_lines.append(line)
                continue
            
            # 1. Match standard inline Chapter Heading
            chapter_match = re.match(r'^#\s+(?:Chapter\s+(\d+)|(\d+))[\s:\.-]*(.*)', stripped, re.IGNORECASE)
            if chapter_match:
                commit_chunk()
                num = chapter_match.group(1) or chapter_match.group(2)
                name = chapter_match.group(3)
                state["chapter_num"] = num
                state["chapter_name"] = name.strip() if name else None
                state["sub_num"] = None
                state["sub_name"] = None
                state["box_type"] = "Standard"
                current_chunk_lines.append(line)
                continue
                
            # 2. Match Subsection Heading
            sub_match = re.match(r'^#{2,6}\s+(\d+\.\d+)[\s:\.-]*(.*)', stripped, re.IGNORECASE)
            if sub_match:
                commit_chunk()
                state["sub_num"] = sub_match.group(1)
                state["sub_name"] = sub_match.group(2).strip() if sub_match.group(2) else None
                state["box_type"] = "Standard"
                current_chunk_lines.append(line)
                continue
                
            # 3. Detect special concept boxes
            box_match = re.match(r'^(?:#{1,6}\s*|\*\*?)(What if|Concepts|Ready to go beyond|Key Takeaways|Note|Think It Over|Curiosity|Activity).*', stripped, re.IGNORECASE)
            if box_match:
                commit_chunk()
                state["box_type"] = box_match.group(1).title()
                current_chunk_lines.append(line)
                continue
                
            current_chunk_lines.append(line)
