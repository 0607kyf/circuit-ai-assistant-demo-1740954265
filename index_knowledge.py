import os
import textwrap
from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex,
    Settings,
)
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core.node_parser import SimpleNodeParser
import chromadb

# ========== 配置 ==========
KNOWLEDGE_PATH = "./knowledge_base"
PERSIST_DIR = "./chroma_db"
COLLECTION_NAME = "circuit_knowledge"

os.makedirs(KNOWLEDGE_PATH, exist_ok=True)

# ========== 初始化嵌入模型 ==========
print("🚀 初始化嵌入模型...")
Settings.embed_model = OllamaEmbedding(
    model_name="nomic-embed-text",
    base_url="http://localhost:11434"
)

# ========== 加载文档 ==========
print(f"📁 读取文件夹: {KNOWLEDGE_PATH}")
documents = SimpleDirectoryReader(KNOWLEDGE_PATH, recursive=True).load_data()
print(f"✅ 加载了 {len(documents)} 个文档块")

# ========== 分割文本（减小块大小，避免超限）==========
print("✂️ 分割文档为知识片段...")
# 使用更小的 chunk_size (300) 并减少重叠
parser = SimpleNodeParser.from_defaults(chunk_size=300, chunk_overlap=20)
nodes = parser.get_nodes_from_documents(documents)
print(f"✅ 生成 {len(nodes)} 个片段")

# ========== 构建向量索引 ==========
print("🔗 构建向量索引...")
db = chromadb.PersistentClient(path=PERSIST_DIR)
try:
    db.delete_collection(COLLECTION_NAME)
except:
    pass
collection = db.create_collection(COLLECTION_NAME)
vector_store = ChromaVectorStore(chroma_collection=collection)

index = VectorStoreIndex.from_documents(
    documents,
    transformations=[parser],
    vector_store=vector_store,
    embed_model=Settings.embed_model,
)

print("🎉 知识库构建完成！")
