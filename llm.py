import os
import chromadb
import logging
import sys

# 开启 llama_index 的调试日志，这样我们可以看到发送给大模型的具体 prompt 和 chunk
logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)
logging.getLogger("httpx").setLevel(logging.DEBUG) # 查看底层 HTTP 请求负载

import llama_index.core
# 使用 simple 全局回调可以打印出事件流程
llama_index.core.set_global_handler("simple")
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel
import json
from llama_index.core import (
    VectorStoreIndex, 
    SimpleDirectoryReader, 
    StorageContext, 
    Settings
)
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.openai_like import OpenAILike
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.postprocessor import LLMRerank, SimilarityPostprocessor
from llama_index.core.indices.query.query_transform import HyDEQueryTransform
from llama_index.core.query_engine import TransformQueryEngine
from llama_index.core import PromptTemplate

app = FastAPI(title="ChromaDB RAG Service")

if not os.path.exists("static"):
    os.makedirs("static")
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", response_class=HTMLResponse)
async def read_root():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()

# --- 1. 基础配置 ---
CHROMA_DB_PATH = "./chroma_db"  # ChromaDB 数据存储目录
COLLECTION_NAME = "my_knowledge_base" # 集合名称（相当于数据库的表）
DATA_DIR = "./data"

# 配置 切片大小，切碎一点，每次带给大模型的上下文就会更加精炼
Settings.chunk_size = 256
Settings.chunk_overlap = 20

# 配置 LLM (对接 LM Studio)
Settings.llm = OpenAILike(
    api_base="http://localhost:1234/v1",
    api_key="lm-studio",
    model="local-model",
    is_chat_model=True,
    context_window=8192,
    timeout=600.0,      # 设置超时时间为 600 秒 (10 分钟)，防止本地 LLM 计算太慢导致断开重试
    max_retries=0       # 禁用自动重试，防止本地 LLM 被并发请求打死
)
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-zh-v1.5")

# --- 2. 初始化 ChromaDB 核心逻辑 ---

def get_vector_index():
    # 初始化 Chroma 本地客户端
    db = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    
    # 获取或创建集合
    chroma_collection = db.get_or_create_collection(COLLECTION_NAME)
    
    # 将 Chroma 封装为 LlamaIndex 的 VectorStore
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    
    # 设置存储上下文
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # 检查数据库是否已有数据
    if chroma_collection.count() == 0:
        print("ChromaDB 为空，正在从 data 目录加载文档...")
        if not os.path.exists(DATA_DIR): os.makedirs(DATA_DIR)
        documents = SimpleDirectoryReader(DATA_DIR).load_data()
        
        # 构建索引并持久化到 Chroma
        index = VectorStoreIndex.from_documents(
            documents, storage_context=storage_context
        )
    else:
        print(f"已检测到 ChromaDB 数据 (count: {chroma_collection.count()})，直接加载索引...")
        # 从已有的 VectorStore 直接构建索引
        index = VectorStoreIndex.from_vector_store(
            vector_store, storage_context=storage_context
        )
    return index

# 全局索引实例
index_instance = get_vector_index()

# --- 3. API 定义 ---
class QueryRequest(BaseModel):
    prompt: str

@app.post("/query")
async def query(request: QueryRequest):
    try:
        # 基础查询引擎
        base_query_engine = index_instance.as_query_engine(
            similarity_top_k=3,
            node_postprocessors=[SimilarityPostprocessor(similarity_cutoff=0.1)],
            streaming=True
        )
        
        # 引入 HyDE (假想文档嵌入算法) 解决对称性语义缺失
        # 自定义 HyDE 提示词，死死限制它长篇大论，要求它只提供一两句核心关键词即可，极大加速本地推理速度
        hyde_prompt_str = (
            "只需写一句非常简短的陈述句来回答问题。要求：直击核心，拒绝任何多余的废话和目录。\n"
            "问题: {context_str}\n"
            "一句话回答: "
        )
        hyde_prompt = PromptTemplate(hyde_prompt_str)
        hyde = HyDEQueryTransform(include_original=True, hyde_prompt=hyde_prompt)
        query_engine = TransformQueryEngine(base_query_engine, query_transform=hyde)
        
        response = query_engine.query(request.prompt)
        
        def event_generator():
            try:
                # 获取并首先流式发送数据来源
                sources = [{"text": n.node.get_content(), "score": n.score} for n in response.source_nodes]
                yield f"data: {json.dumps({'type': 'sources', 'sources': sources})}\n\n"
                
                # 发送不断生成的 Markdown token chunk
                for text_chunk in response.response_gen:
                    yield f"data: {json.dumps({'type': 'chunk', 'text': text_chunk})}\n\n"
                
                yield "data: [DONE]\n\n"
            except Exception as e:
                yield f"data: {json.dumps({'type': 'error', 'detail': str(e)})}\n\n"

        return StreamingResponse(event_generator(), media_type="text/event-stream")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    try:
        if not os.path.exists(DATA_DIR):
            os.makedirs(DATA_DIR)
        
        file_path = os.path.join(DATA_DIR, file.filename)
        with open(file_path, "wb") as buffer:
            buffer.write(await file.read())
        
        print(f"File saved to {file_path}, starting vectorization...")
        new_docs = SimpleDirectoryReader(input_files=[file_path]).load_data()
        for doc in new_docs:
            index_instance.insert(doc)
            
        print(f"File {file.filename} inserted into ChromaDB successfully.")
        return {"filename": file.filename, "status": "success"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)