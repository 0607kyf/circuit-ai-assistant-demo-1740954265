import os
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Settings
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.faiss import FaissVectorStore
import faiss

KNOWLEDGE_PATH = "./knowledge_base"
PERSIST_DIR = "./faiss_index"

os.makedirs(KNOWLEDGE_PATH, exist_ok=True)

# 请确保 Ollama 容器正在运行且 nomic-embed-text 已拉取
Settings.embed_model = OllamaEmbedding(
    model_name="nomic-embed-text",
    base_url="http://localhost:11434"  # 宿主机访问容器内的 Ollama
)

print("Loading documents...")
documents = SimpleDirectoryReader(KNOWLEDGE_PATH, recursive=True).load_data()
print(f"Loaded {len(documents)} document chunks")

print("Creating FAISS vector store...")
vector_store = FaissVectorStore(faiss_index=faiss.IndexFlatL2(768))

print("Building index...")
index = VectorStoreIndex.from_documents(
    documents,
    vector_store=vector_store,
    embed_model=Settings.embed_model
)

print(f"Saving index to {PERSIST_DIR}...")
index.storage_context.persist(persist_dir=PERSIST_DIR)
print("FAISS index built successfully.")
