import os
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

def load_documents(docs_path="docs"):
    """Load all text files from the docs directory"""
    print(f"Loading documents from {docs_path}...")
    
    # Check if docs directory exists
    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"The directory {docs_path} does not exist. Please create it and add your company files.")
    
    # Load all .json files from the docs directory using TextLoader with utf-8
    import glob
    import json
    from langchain_core.documents import Document

    file_paths = glob.glob(os.path.join(docs_path, "*.json"))
    documents = []
    for fp in file_paths:
        try:
            with open(fp, "r", encoding="utf-8") as f:
                content = f.read()
            try:
                data = json.loads(content)
            except Exception:
                # Try to remove control characters and retry
                cleaned = "".join(ch if (ord(ch) >= 32 or ch in "\n\r\t") else " " for ch in content)
                try:
                    data = json.loads(cleaned)
                except Exception:
                    print(f"Error parsing JSON in {fp}; skipping file.")
                    continue
            # Expecting a list of verse dicts; create one Document per verse
            for item in data:
                content = json.dumps(item, ensure_ascii=False)
                metadata = {"source": fp}
                # include verse_id if available for easy lookup
                if isinstance(item, dict) and "verse_id" in item:
                    metadata["verse_id"] = item.get("verse_id")
                documents.append(Document(page_content=content, metadata=metadata))
        except Exception:
            print(f"Error loading file {fp}")
            raise
    
    if len(documents) == 0:
        raise FileNotFoundError(f"No .txt files found in {docs_path}. Please add your company documents.")
    
   
    for i, doc in enumerate(documents[:2]):  # Show first 2 documents
        print(f"\nDocument {i+1}:")
        print(f"  Source: {doc.metadata['source']}")
        print(f"  Content length: {len(doc.page_content)} characters")
        print(f"  Content preview: {doc.page_content[:100]}...")
        print(f"  metadata: {doc.metadata}")

    return documents

def split_documents(documents, chunk_size=1000, chunk_overlap=0):
    """Split documents into smaller chunks with overlap"""
    print("Splitting documents into chunks...")
    # Use a simple character-level splitter to ensure chunk sizes
    from langchain_core.documents import Document

    max_chars = chunk_size
    overlap = chunk_overlap
    chunks = []
    for doc in documents:
        text = doc.page_content
        start = 0
        while start < len(text):
            end = start + max_chars
            piece = text[start:end]
            # preserve metadata and add chunk-specific info
            meta = dict(doc.metadata) if doc.metadata else {}
            meta.setdefault("source", doc.metadata.get("source") if doc.metadata else None)
            chunks.append(Document(page_content=piece, metadata=meta))
            start = end - overlap if end - overlap > start else end
    
    if chunks:
    
        for i, chunk in enumerate(chunks[:5]):
            print(f"\n--- Chunk {i+1} ---")
            print(f"Source: {chunk.metadata['source']}")
            print(f"Length: {len(chunk.page_content)} characters")
            print(f"Content:")
            print(chunk.page_content)
            print("-" * 50)
        
        if len(chunks) > 5:
            print(f"\n... and {len(chunks) - 5} more chunks")
    
    return chunks

def create_vector_store(chunks, persist_directory="db/chroma_db"):
    """Create and persist ChromaDB vector store"""
    print("Creating embeddings and storing in ChromaDB...")
    embedding_model = OllamaEmbeddings(model="qllama/bge-small-en-v1.5")

    # Ensure no document exceeds model context length (split if necessary)
    max_len = 800
    overlap = 50
    from langchain_core.documents import Document

    prepared = []
    for doc in chunks:
        text = doc.page_content
        if len(text) <= max_len:
            prepared.append(doc)
            continue
        start = 0
        idx = 0
        while start < len(text):
            end = start + max_len
            piece = text[start:end]
            meta = dict(doc.metadata) if doc.metadata else {}
            meta["chunk_of"] = doc.metadata.get("verse_id") if doc.metadata else None
            meta["chunk_index"] = idx
            prepared.append(Document(page_content=piece, metadata=meta))
            idx += 1
            start = end - overlap if end - overlap > start else end

    # Create ChromaDB vector store
    print("--- Creating vector store ---")
    vectorstore = Chroma.from_documents(
        documents=prepared,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"},
    )
    print("--- Finished creating vector store ---")
    
    print(f"Vector store created and saved to {persist_directory}")
    return vectorstore

def main():
    """Main ingestion pipeline"""
    print("=== RAG Document Ingestion Pipeline ===\n")
    
    # Define paths
    docs_path = "vedology/vedology_data/cleaned_data"
    persistent_directory = "db/chroma_db"
    
    # Check if vector store already exists
    if os.path.exists(persistent_directory):
        print("✅ Vector store already exists. No need to re-process documents.")
        
        embedding_model = OllamaEmbeddings(model="qllama/bge-small-en-v1.5")
        vectorstore = Chroma(
            persist_directory=persistent_directory,
            embedding_function=embedding_model, 
            collection_metadata={"hnsw:space": "cosine"}
        )
        print(f"Loaded existing vector store with {vectorstore._collection.count()} documents")
        return vectorstore
    
    print("Persistent directory does not exist. Initializing vector store...\n")
    
    # Step 1: Load documents
    documents = load_documents(docs_path)  

    # Step 2: Documents are already chunked in cleaned_data; skip additional splitting
    # Step 3: Create vector store from loaded documents
    vectorstore = create_vector_store(documents, persistent_directory)
    
    print("\n✅ Ingestion complete! Your documents are now ready for RAG queries.")
    return vectorstore

if __name__ == "__main__":
    main()




# documents = [
#    Document(
#        page_content="Google LLC is an American multinational corporation and technology company focusing on online advertising, search engine technology, cloud computing, computer software, quantum computing, e-commerce, consumer electronics, and artificial intelligence (AI).",
#        metadata={'source': 'docs/google.txt'}
#    ),
#    Document(
#        page_content="Microsoft Corporation is an American multinational corporation and technology conglomerate headquartered in Redmond, Washington.",
#        metadata={'source': 'docs/microsoft.txt'}
#    ),
#    Document(
#        page_content="Nvidia Corporation is an American technology company headquartered in Santa Clara, California.",
#        metadata={'source': 'docs/nvidia.txt'}
#    ),
#    Document(
#        page_content="Space Exploration Technologies Corp., commonly referred to as SpaceX, is an American space technology company headquartered at the Starbase development site in Starbase, Texas.",
#        metadata={'source': 'docs/spacex.txt'}
#    ),
#    Document(
#        page_content="Tesla, Inc. is an American multinational automotive and clean energy company headquartered in Austin, Texas.",
#        metadata={'source': 'docs/tesla.txt'}
#    )
# ]