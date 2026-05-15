# On-Call Assistant

On-Call Assistant 是一个面向运维值班场景的 SOP 检索与问答系统。项目内置 10 份 HTML SOP 文档，提供从关键词检索、语义检索到 Agent 流式问答的三层能力。

项目基于 FastAPI 构建，核心能力包括：

- V1：BM25 文档级关键词检索
- V2：DashScope embedding + Milvus Lite chunk 级语义检索
- V3：Agent 问答，结合 BM25、向量检索、RRF 融合排序和工具调用
- HTML SOP 清洗、章节提取、chunk 切分、路径安全校验
- SSE 流式输出，前端按事件类型展示 Agent 执行过程

## 项目结构

```text
Oncall/
├── app/
│   ├── main.py                  # FastAPI 入口
│   ├── config.py                # Settings 配置
│   ├── schemas.py               # Pydantic 模型
│   ├── routers/
│   │   ├── v1.py                # BM25 搜索页面和接口
│   │   ├── v2.py                # Milvus Lite 语义搜索页面和接口
│   │   └── v3.py                # Agent SSE 聊天页面和接口
│   ├── services/
│   │   ├── document_loader.py   # SOP 加载和内存索引
│   │   ├── html_parser.py       # HTML 清洗与章节解析
│   │   ├── chunker.py           # chunk 切分
│   │   ├── bm25_search.py       # BM25 检索
│   │   ├── vector_search.py     # Milvus Lite 向量检索
│   │   ├── embedding_client.py  # DashScope embedding 客户端
│   │   ├── rrf.py               # RRF 融合排序
│   │   └── hybrid_search.py     # BM25 + Vector 混合检索
│   ├── agent/
│   │   ├── runner.py            # Agent 执行流程
│   │   ├── llm.py               # OpenAI-compatible LLM 客户端
│   │   ├── tools.py             # readFile 工具
│   │   ├── events.py            # Agent 事件
│   │   └── prompts.py           # System prompt
│   └── templates/
│       ├── v1.html
│       ├── v2.html
│       └── v3.html
├── data/                        # SOP HTML 文档
├── runtime/                     # 运行时文件，Milvus Lite 数据库默认在这里
├── tests/                       # 单元与验收测试
├── requirements.txt
├── .env.example
└── README.md
```

## 三个版本入口

启动服务后，根路径 `/` 只返回可用路由列表：

```json
{"name":"oncall-assistant","routes":["/v1","/v2","/v3"]}
```

实际使用时打开对应版本页面：

| 入口 | 能力 | 依赖 |
| --- | --- | --- |
| `http://127.0.0.1:8000/v1` | BM25 文档关键词检索 | 本地即可 |
| `http://127.0.0.1:8000/v2` | Milvus Lite + DashScope embedding 语义检索 | `DASHSCOPE_API_KEY`、外网 |
| `http://127.0.0.1:8000/v3` | Agent 聊天、SSE 流式输出、工具调用 | V2 依赖 + LLM API |

演示和最终验收建议直接使用 V3：

```text
http://127.0.0.1:8000/v3
```

## 环境要求

推荐环境：

- Windows + PowerShell
- Python 3.10+
- Conda 环境：`agent`
- 可访问 DashScope 服务的网络
- 有效的 DashScope API Key

当前项目测试使用的解释器示例：

```powershell
E:\anaconda3\envs\agent\python.exe
```

如果你的 Python 路径不同，把下面命令里的解释器路径替换成自己的即可。

## 安装依赖

在项目根目录执行：

```powershell
cd D:\Oncall
E:\anaconda3\envs\agent\python.exe -m pip install -r requirements.txt
```

关键依赖包括：

- `fastapi`、`uvicorn`：Web 服务
- `beautifulsoup4`、`lxml`：HTML 解析
- `jieba`、`rank-bm25`：中文分词和 BM25 检索
- `dashscope`：embedding 调用
- `pymilvus`、`milvus-lite`：本地向量库
- `httpx`：LLM OpenAI-compatible 流式调用
- `pydantic`、`pydantic-settings`：模型和配置校验

安装后可以检查依赖一致性：

```powershell
E:\anaconda3\envs\agent\python.exe -m pip check
```

期望输出：

```text
No broken requirements found.
```

## 配置

复制 `.env.example` 为 `.env`：

```powershell
Copy-Item .env.example .env
```

最少需要配置：

```env
DASHSCOPE_API_KEY=你的 DashScope API Key
```

V3 默认使用 DashScope 的 OpenAI-compatible 接口和 `qwen-max`：

```env
LLM_PROVIDER=dashscope
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_MODEL=qwen-max
```

默认情况下，V3 会复用 `DASHSCOPE_API_KEY` 作为 LLM Key。如果你想单独指定 LLM Key，可以配置：

```env
LLM_API_KEY=你的 LLM API Key
```

常用配置说明：

| 配置项 | 默认值 | 说明 |
| --- | --- | --- |
| `DATA_DIR` | `./data` | SOP HTML 文档目录 |
| `RUNTIME_DIR` | `./runtime` | 运行时目录 |
| `CHUNK_SIZE` | `600` | chunk 目标长度 |
| `CHUNK_OVERLAP_RATIO` | `0.3` | 长文本 chunk overlap 比例 |
| `MIN_CHUNK_SIZE` | `120` | 短尾 chunk 合并阈值 |
| `BM25_TOP_K` | `20` | BM25 候选数量 |
| `VECTOR_TOP_K` | `20` | 向量检索候选数量 |
| `RRF_K` | `60` | RRF 排序参数 |
| `FINAL_TOP_K` | `3` | Agent 最终引用 chunk 数量 |
| `MILVUS_URI` | `./runtime/oncall_milvus.db` | Milvus Lite 本地数据库路径 |
| `MILVUS_COLLECTION` | `sop_chunks` | Milvus collection 名称 |
| `EMBEDDING_MODEL` | `text-embedding-v4` | DashScope embedding 模型 |
| `EMBEDDING_DIM` | `1024` | embedding 维度 |
| `AGENT_TIMEOUT_SECONDS` | `60` | Agent LLM 请求超时时间 |

## 启动服务

推荐命令：

```powershell
cd D:\Oncall
E:\anaconda3\envs\agent\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

启动后访问：

```text
http://127.0.0.1:8000/v3
```

如果 8000 端口被占用，可以换端口：

```powershell
E:\anaconda3\envs\agent\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8001
```

然后访问：

```text
http://127.0.0.1:8001/v3
```

## API 说明

### V1

页面：

```http
GET /v1
```

关键词搜索：

```http
GET /v1/search?q=OOM
```

新增临时文档并重建 BM25：

```http
POST /v1/documents
Content-Type: application/json

{
  "id": "tmp-edge",
  "html": "<html><body><main><h2>一、处理</h2><p>...</p></main></body></html>"
}
```

### V2

页面：

```http
GET /v2
```

语义搜索：

```http
GET /v2/search?q=服务器挂了
```

首次请求会懒加载向量服务：

1. 读取 `data/` 下 SOP
2. HTML 清洗和章节解析
3. chunk 切分
4. 调用 DashScope embedding
5. 写入 Milvus Lite
6. 返回向量检索结果

如果本地旧 collection schema 与当前代码不一致，系统会自动 drop 并重建 collection。

### V3

页面：

```http
GET /v3
```

SSE 流式聊天：

```http
POST /v3/chat/stream
Content-Type: application/json

{
  "message": "服务 OOM 了怎么办？"
}
```

非流式兜底接口：

```http
POST /v3/chat
Content-Type: application/json

{
  "message": "CDN 故障如何处理？"
}
```

V3 事件类型包括：

- `agent_start`：Agent 开始执行
- `status`：当前执行状态
- `tool_call`：工具调用
- `tool_result`：工具结果
- `answer_delta`：LLM 流式答案片段
- `error`：错误事件
- `done`：执行结束

前端不会展示模型思维链，只展示工具调用、工具结果和最终回答。

## 数据处理流程

启动应用时会加载 `data/` 目录下的 SOP HTML：

1. `document_loader.py` 读取 HTML 文件
2. `html_parser.py` 删除 `script/style/noscript`、hidden 节点、`display:none` 节点
3. 解析 `h1/title` 作为标题
4. 提取 header 元信息
5. 根据 `h2/h3` 生成 section
6. `chunker.py` 按 section 边界切分 chunk
7. `bm25_search.py` 构建 BM25 索引
8. V2/V3 首次语义请求时构建 Milvus Lite 向量索引

HTML 文本清洗会处理标准实体和项目 SOP 中使用的命名实体，例如：

- `&period;` -> `.`
- `&colon;` -> `:`
- `&semi;` -> `;`
- `&comma;` -> `,`
- `&rarr;` -> `→`

## Agent 工作流程

V3 Agent 的主要执行链路：

1. 接收用户问题
2. 执行 BM25 chunk 检索
3. 执行 Milvus Lite 语义检索
4. 用 RRF 融合排序，选出最终 top chunks
5. 根据候选 chunk 对应文件调用 `readFile`
6. 拼接 SOP 上下文和用户问题
7. 调用 OpenAI-compatible LLM 流式生成答案
8. 通过 SSE 返回事件给前端

`readFile` 工具有路径安全限制，只允许读取 `data/` 目录下的 `.html` 和 `sop-index.json`，会拒绝路径穿越和通配符。

## 测试

编译检查：

```powershell
E:\anaconda3\envs\agent\python.exe -m compileall app
```

完整测试：

```powershell
E:\anaconda3\envs\agent\python.exe -m unittest discover -s tests -v
```

测试覆盖范围包括：

- HTML 解析器
- Chunker
- Pydantic 模型校验
- BM25 检索
- RRF 融合排序
- 文件读取工具安全边界
- DashScope embedding 客户端边界
- LLM 默认配置
- V1/V2/V3 路由
- V3 SSE 断线检测

注意：完整测试中的 V2 语义检索会访问 DashScope embedding 服务，需要：

- 已安装 `dashscope`
- `.env` 中配置 `DASHSCOPE_API_KEY`
- 当前终端允许访问外网

如果在受限沙箱或公司网络策略下运行，可能出现类似错误：

```text
DashScope embedding failed after retries
WinError 10013
```

这表示网络访问被拦截，不是代码语法或依赖缺失。

## 常见问题

### 1. 打开 `/` 为什么不是聊天页面？

`/` 是健康入口，只返回路由列表。聊天页面在：

```text
http://127.0.0.1:8000/v3
```

### 2. V2 或 V3 返回 `DASHSCOPE_API_KEY is required`

检查 `.env`：

```env
DASHSCOPE_API_KEY=你的 DashScope API Key
```

保存后重启 uvicorn。

### 3. 报 `No module named 'milvus_lite'`

安装 Milvus Lite：

```powershell
E:\anaconda3\envs\agent\python.exe -m pip install milvus-lite
```

### 4. 报 `No module named 'dashscope'`

安装 DashScope SDK：

```powershell
E:\anaconda3\envs\agent\python.exe -m pip install dashscope
```

### 5. Milvus 报 `chunk_id` 类型不匹配

这是旧运行时数据库的 collection schema 与当前代码不一致导致的。当前代码会在 build 阶段自动重建 collection。

必要时也可以手动删除运行时数据库后重启：

```powershell
Remove-Item -Recurse -Force .\runtime\oncall_milvus.db
```

### 6. 修改 SOP 后为什么 V2 结果没变化？

V2 会复用已有 Milvus collection。修改 `data/` 后，如果希望强制重建向量索引，可以删除 `runtime/oncall_milvus.db` 后重启服务，或在代码里调用 `build(..., force_rebuild=True)`。

### 7. V3 没有流式输出

检查：

- 是否打开 `/v3`
- 浏览器控制台是否有请求错误
- `/v3/chat/stream` 是否返回 `text/event-stream`
- `DASHSCOPE_API_KEY` 或 `LLM_API_KEY` 是否配置
- 网络是否允许访问 `dashscope.aliyuncs.com`

## 验收建议

推荐验收顺序：

1. 运行编译检查

   ```powershell
   E:\anaconda3\envs\agent\python.exe -m compileall app
   ```

2. 运行完整测试

   ```powershell
   E:\anaconda3\envs\agent\python.exe -m unittest discover -s tests -v
   ```

3. 启动服务

   ```powershell
   E:\anaconda3\envs\agent\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
   ```

4. 访问 V1

   ```text
   http://127.0.0.1:8000/v1
   ```

   搜索：`OOM`、`CDN`、`故障`

5. 访问 V2

   ```text
   http://127.0.0.1:8000/v2
   ```

   搜索：`服务器挂了`、`CDN 故障`

6. 访问 V3

   ```text
   http://127.0.0.1:8000/v3
   ```

   提问：

   ```text
   服务 OOM 了怎么办？
   ```

   或：

   ```text
   CDN 故障怎么处理？
   ```

验收时重点观察：

- V1 能返回 BM25 文档结果
- V2 能完成首次向量库构建并返回语义结果
- V3 能展示 Agent 状态、工具调用、工具结果和流式答案
- 前端不暴露模型思维链
- 断开 V3 页面请求后后台任务能被取消

## 开发备注

- 当前仓库不是 Git 仓库时，`git diff` 和 `git status` 不可用。
- `.env` 中可能包含真实 API Key，不要提交或外发。
- `runtime/` 是运行时目录，不属于核心源码。
- `__pycache__/` 是 Python 编译缓存，不影响运行。

