import os  # 读取环境变量
import io  # 在内存中处理文件流
import pypdf  # 提取和解析 PDF 文件里的文字
import docx  # 提取和解析 docx 文件里的文字
import json  # 用于保存和读取本地文件
import numpy as np
from fastapi import FastAPI, UploadFile, File  # 接收前端传来的文件
from fastapi.middleware.cors import CORSMiddleware  # 解决前端跨域请求被拦截
from pydantic import BaseModel  # 校验前端发来的 JSON 数据格式
from openai import OpenAI  # 调用兼容 OpenAI 格式的大模型接口
from dotenv import load_dotenv  # 加载 .env 文件里的密钥

load_dotenv()  # 读取根目录的 .env 文件,避免把密钥写进代码里

DB_FILE = "/tmp/knowledge_base.json"  # 这是放文件的

# 定义全局内存数据库(一个存文本,一个存对应的向量)
document_chunks = []
document_vectors = []


# 保存数据到本地为 json 文件
def save_to_local():
    data = {
        "chunks": document_chunks,
        "vectors": document_vectors
    }
    try:
        with open(DB_FILE, 'w', encoding="utf-8") as f:
            json.dump(data, f)
    except Exception as e:
        print(f"保存失败: {e}")


# 从本地读取 json 文件
def load_from_local():
    global document_chunks, document_vectors
    if os.path.exists(DB_FILE):
        try:
            with open(DB_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                document_chunks = data.get("chunks", [])
                document_vectors = data.get("vectors", [])
            print(f"成功从本地加载了 {len(document_chunks)} 个知识片段")
        except Exception as e:
            print(f"读取本地数据失败: {e}")


app = FastAPI()  # 初始化api,把本地代码变成可访问的 web 接口
load_from_local()

# 允许跨域:允许别的域名和端口来访问后端
app.add_middleware(
    CORSMiddleware,  # 启用 CORS 跨域资源
    allow_origins=["*"],  # 允许任何前端域名访问
    allow_methods=["*"],  # 允许任何 HTTP 请求方法
    allow_headers=["*"],  # 允许任何请求头
)

# 初始化 DeepSeek 客户端
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),  # 从环境变量里读取 deep seek 密钥
    base_url="https://api.deepseek.com"  # 向这个服务器发送请求
)


class ChatRequest(BaseModel):  # 定义一个数据校验模型(保证前端传来的数据是正确的)
    message: str  # 数据必须是字符串


# 简单的切片函数
def split_text(text, chunk_size=500, overlap=50):
    # 定义一个切片函数,输入:需要切的文本,输出:包含所有文本的列表
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks  # 返回包含所有文本的列表


# 核心:调用云端接口生成向量
def get_embedding(text):
    try:
        # 这里用的是阿里云,可以替换为腾讯云
        emb_client = OpenAI(
            api_key=os.getenv("ALIYUN_API_KEY"),
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
        )
        response = emb_client.embeddings.create(
            model="text-embedding-v2",
            input=text
        )
        return response.data[0].embedding
    except Exception as e:
        print(f"向量化失败: {e}")
        return None


# 计算两个向量的余弦相似度
def cosine_similarity(vecA, vecB):
    dot_product = np.dot(vecA, vecB)
    normA = np.linalg.norm(vecA)
    normB = np.linalg.norm(vecB)
    return dot_product / (normA * normB)


@app.get("/")
def read_root():
    return {"message": "RAG 后端服务已就绪！"}


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    global document_chunks, document_vectors

    # 监控器1
    print(f"[监控]收到文件:{file.filename}, 上传前内存里又{len(document_chunks)} 个片段")

    content = await file.read()
    text = ""

    # 解析文件:提取上传的文件里边的文字
    if file.filename.endswith(".pdf"):
        reader = pypdf.PdfReader(io.BytesIO(content))
        for page in reader.pages:
            text += page.extract_text() or ""
    elif file.filename.endswith(".docx"):
        doc = docx.Document(io.BytesIO(content))
        for para in doc.paragraphs:
            text += para.text + "\n"
    else:
        return {"message": "不支持的文件格式"}

    # 切片
    chunks = split_text(text)
    if not chunks:
        return {"message": "文档中没有文字"}

    # 打开这两行,意味着清空旧数据(注释掉:多次上传累加)
    # document_chunks = []
    # document_vectors = []

    # 批量生成向量并存入内存
    for chunk in chunks:
        vec = get_embedding(chunk)
        if vec:
            document_chunks.append(chunk)
            document_vectors.append(vec)

    # 监控器2
    print(f"[监控]{file.filename} 处理完毕,现在内存里又 {len(document_chunks)} 个片段")

    save_to_local()

    return {"message": "上传成功", "chunks": len(chunks)}


@app.post("/api/chat")
async def chat(req: ChatRequest):
    message = req.message
    if not message:
        return {"error": "消息不能为空"}

    if not document_vectors:
        return {"reply": "抱歉,请先上传文档"}

    # 1. 获取问题的向量
    query_vec = get_embedding(message)
    if not query_vec:
        return {"error": "查询向量化失败, 请检查API Key"}

    # 2. 遍历计算相似度
    scores = []
    for i, vec in enumerate(document_vectors):
        score = cosine_similarity(query_vec, vec)
        scores.append((i, score))

    # 3. 排序并去前5个
    scores.sort(key=lambda x: x[1], reverse=True)
    top_indices = [idx for idx, _ in scores[:5]]

    # 4. 拼接上下文
    context = "\n\n".join(document_chunks[idx] for idx in top_indices)

    prompt = f"""请根据以下文档片段回答用户问题。如果文档中没有相关信息，请直接回答“文档中未提及”。

文档片段：
{context}

用户问题：{message}
"""

    try:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}]
        )
        reply = response.choices[0].message.content
        return {"reply": reply}
    except Exception as e:
        return {"error": str(e)}
