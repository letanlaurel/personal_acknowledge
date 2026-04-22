# RAG 智能本地知识库大脑 (my_acknowledge)

这是一个基于本地大型语言模型 (LLM) 与向量数据库 (ChromaDB) 构建的高效、定制化的检索增强生成系统（RAG）。只需一键启动，即可为您提供私有化、免联网、具备长上下文理解与检索增强的极客智能全栈体验。

## ✨ 核心特性

- **极致前端体验**：集成具有深色星空风格的 Glassmorphism (毛玻璃) 拟态 UI，体验现代化丝滑动态交互效果。
- **“拖拽即投喂”**：无需繁琐的录入步骤。支持直接拖拽 `Word`、`PDF` 或 `TXT` 纯文本到界面，实时分块读取并自动同步注入至下游大模型大脑。
- **离线安全优先**：内接您本地搭建的类似 LM Studio 的大模型算力接口，使用本地 Embedding，真正做到断网可用，数据 0 泄露风险。
- **高阶检索护航**：
  - **精细切片**：舍弃了粗放无脑的万字吞吐，精准将大文档切碎（Chunk Size = 256Token，20 重叠度），只挑最优的内容解答，保证回答效率。
  - **HyDE 假想嵌入查询改造**：内建了业界公认高级的 `HyDEQueryTransform` 算法解决对话查询的“对称性语义缺失”，匹配更准不漏掉核心知识点！
  - **智能退火机制**：屏蔽了自动的灾难性连接重连和长时间挂死假死问题。

## 🛠️ 环境准备与快速启动

### 1. 基础要求
- **Python 版本**: 建议 Python 3.9+
- 推荐使用独立的虚拟环境（`.venv`）。

### 2. 依赖安装
打开终端并在项目根目录下运行以下命令，装载业务与大模型链路的必备支撑：

```bash
pip install fastapi uvicorn llama-index chromadb pydantic
pip install llama-index-vector-stores-chroma
pip install llama-index-llms-openai-like
pip install llama-index-embeddings-huggingface
# 为了支持原生解析 Word 和 PDF，这三个插件必须安装！
pip install docx2txt pypdf llama-index-readers-file
```

### 3. 一键出击：启动后端服务

确保您的本地大语言模型（如 LM Studio）通过暴露 `http://localhost:1234/v1` 的 API 就绪后，即可执行本工程：

```bash
python llm.py
```

终端打印运行成功后，通过随意的现代浏览器访问 `http://localhost:8000/` 开始尽情探索吧！

## 📂 核心代码说明

- **`llm.py`**：心脏控制枢纽。聚合了 FastAPI 的路由定义、模型加载实例化 (BGE 小语种大模型)、以及 ChromaDB 全局对象的声明与持久化调用逻辑。
- **`static/index.html`**：视觉交互展现。独立单页应用，封装了流式对话的前端交互状态及 FormData API 调用逻辑。
- **`data/`**：数据保险箱。负责存放并留存所有用户利用控制台拖拽传递上传的文件留底拷贝。
- **`chroma_db/`**：神经突触记录点。利用 SQLite 进行长文本打散重构后产生的超维向量库的持久化保存路径。(如需格式化记忆库清零重新录入，直接删除此文件夹即可重建)。

## ⚠️ 注意事项

*   **本地大模型超时处理**：如果您本地的推理算力稍弱而导致 LLM 长时间计算，脚本已贴心地在 `OpenAILike` 中内置了 `timeout=600.0` 和禁闭重试策略保护通道，尽请等待其完成。
*   **关于首次加载的快慢**：启动该 Python 程序和上传新文档时，在首次触发生成向量环节，您的后端会全速通过 HF 加载 embedding 词典，可能会有一两分钟的轻微卡顿，请耐心等待！
