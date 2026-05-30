import os
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.faiss import FaissVectorStore
import faiss

KNOWLEDGE_PATH = "./knowledge_base"
PERSIST_DIR = "./faiss_index"

os.makedirs(KNOWLEDGE_PATH, exist_ok=True)

# 使用 sentence-transformers 模型，自动处理长文本
print("Loading embedding model...")
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

print("Loading documents...")
documents = SimpleDirectoryReader(KNOWLEDGE_PATH, recursive=True).load_data()
print(f"Loaded {len(documents)} document chunks")

print("Creating FAISS vector store...")
vector_store = FaissVectorStore(faiss_index=faiss.IndexFlatL2(384))  # bge-small 维度是 384

print("Building index...")
index = VectorStoreIndex.from_documents(
    documents,
    vector_store=vector_store,
    embed_model=Settings.embed_model
)

print(f"Saving index to {PERSIST_DIR}...")
index.storage_context.persist(persist_dir=PERSIST_DIR)
print("FAISS index built successfully.")
