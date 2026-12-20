# ============================================================
# 导入需要的库
# ============================================================
import os          # 读取环境变量、操作路径
import io          # 在内存中处理文件流，不落盘
import json        # 读写本地 JSON 文件
import uuid        # 生成随机 token，用于登录鉴权
import datetime    # 获取当前日期，用于每日额度重置
import pypdf       # 解析 PDF 文件
import docx        # 解析 Word 文件
import numpy as np # 向量计算
from fastapi import FastAPI, UploadFile, File, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv
import config      # 我们自己的配置文件，所有可调数字都在里面

# ============================================================
# 加载 .env 文件（它在上一级目录，所以要手动指路径）
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # 当前文件所在目录
ROOT_DIR = os.path.dirname(BASE_DIR)                     # 上一级目录
load_dotenv(os.path.join(ROOT_DIR, ".env"))              # 读取上一级的 .env

# ============================================================
# 初始化 FastAPI 应用
# ============================================================
app = FastAPI()

# 允许跨域，前端才能调后端
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 初始化 DeepSeek 客户端，用来生成回答
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)


# ============================================================
# 读写 JSON 的工具函数
# ============================================================
def load_json(path, default):
    """如果文件存在就读出来，不存在就返回默认值"""
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default


def save_json(path, data):
    """把数据写回 JSON 文件"""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ============================================================
# 启动时加载账号、团队、用量
# ============================================================
ACCOUNTS = load_json("accounts.json", {})  # 账号表
TEAMS = load_json("teams.json", {})        # 团队额度表
USAGE = load_json("usage.json", {})        # 每日用量
os.makedirs("knowledge", exist_ok=True)    # 每个团队的切片和向量存这里


# ============================================================
# 日期工具
# ============================================================
def today():
    """返回今天的日期字符串，比如 2026-12-17"""
    return datetime.date.today().isoformat()


# ============================================================
# 每个团队的知识库数据
# ============================================================
def get_team_data(team_id):
    """读某个团队的切片和向量，没有就返回空结构"""
    return load_json(f"knowledge/{team_id}.json", {"chunks": [], "vectors": []})


def save_team_data(team_id, data):
    """把某个团队的切片和向量存回文件"""
    save_json(f"knowledge/{team_id}.json", data)


# ============================================================
# 每日用量统计
# ============================================================
def get_usage(team_id):
    """拿到某团队今天的用量；没有就初始化为 0"""
    d = today()
    USAGE.setdefault(d, {})
    USAGE[d].setdefault(team_id, {"chat": 0, "upload": 0})
    return USAGE[d][team_id]


def check_quota(team_id, kind):
    """
    检查某团队今天是否还有额度
    kind: 'chat' 或 'upload'
    返回: (是否还有额度, 当前上限是多少)
    """
    # 先看这个团队下的账号是否已付费
    paid = False
    for u, info in ACCOUNTS.items():
        if info["team_id"] == team_id:
            paid = info["is_paid"]
            break

    if not paid:
        # 未付费：用免费额度（每账号每天）
        limit = config.FREE_DAILY_CHAT if kind == "chat" else config.FREE_DAILY_UPLOAD
    else:
        # 已付费：用团队额度（teams.json 里单独配置）
        team_cfg = TEAMS.get(team_id, {})
        key = "daily_chat_limit" if kind == "chat" else "daily_upload_limit"
        default = config.DEFAULT_TEAM_CHAT_LIMIT if kind == "chat" else config.DEFAULT_TEAM_UPLOAD_LIMIT
        limit = team_cfg.get(key, default)

    usage = get_usage(team_id)
    return usage[kind] < limit, limit


def inc_usage(team_id, kind):
    """某团队今天某种用量 +1，并写回文件"""
    get_usage(team_id)[kind] += 1
    save_json("usage.json", USAGE)


# ============================================================
# 向量化（调用阿里云百炼）
# ============================================================
def get_embedding(text):
    """把一段文字转成向量；失败返回 None"""
    try:
        emb = OpenAI(
            api_key=os.getenv("ALIYUN_API_KEY"),
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
        )
        r = emb.embeddings.create(model="text-embedding-v2", input=text)
        return r.data[0].embedding
    except Exception as e:
        print(f"向量化失败: {e}")
        return None


# ============================================================
# 余弦相似度
# ============================================================
def cosine_similarity(a, b):
    """计算两个向量的相似度，越大越相似"""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


# ============================================================
# 文本切片
# ============================================================
def split_text(text, size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP):
    """把长文本切成一块一块，块之间保留 overlap 重叠"""
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        start += size - overlap
    return chunks


# ============================================================
# 请求数据格式
# ============================================================
class ChatRequest(BaseModel):
    message: str


# ============================================================
# 鉴权：每次请求都要检查 username + token
# ============================================================
def auth(username: str, token: str):
    """检查账号是否存在、token 是否有效"""
    if username not in ACCOUNTS:
        raise HTTPException(401, "账号不存在")
    if ACCOUNTS[username]["active_token"] != token:
        raise HTTPException(401, "登录已失效，请重新登录")
    return ACCOUNTS[username]


# ============================================================
# 登录接口
# ============================================================
@app.post("/api/login")
def login(req: dict):
    """校验账号密码，成功后生成新 token，旧 token 自动失效"""
    u, p = req.get("username"), req.get("password")
    if u not in ACCOUNTS or ACCOUNTS[u]["password"] != p:
        raise HTTPException(401, "账号或密码错误")

    # 生成新 token 并覆盖旧的 → 实现“异地登录踢掉前一个”
    token = uuid.uuid4().hex
    ACCOUNTS[u]["active_token"] = token
    save_json("accounts.json", ACCOUNTS)

    return {
        "token": token,
        "team_id": ACCOUNTS[u]["team_id"],
        "is_paid": ACCOUNTS[u]["is_paid"]
    }


# ============================================================
# 上传接口
# ============================================================
@app.post("/api/upload")
async def upload_file(
    file: UploadFile = File(...),
    username: str = Header(...),   # 请求头里必须带账号
    token: str = Header(...)       # 请求头里必须带 token
):
    acc = auth(username, token)    # 先鉴权
    team_id = acc["team_id"]       # 拿到这个账号所在的团队

    # 检查上传额度
    ok, limit = check_quota(team_id, "upload")
    if not ok:
        raise HTTPException(429, f"今日上传额度已用完（{limit}）")

    # 读取文件内容
    content = await file.read()

    # 限制文件大小
    if len(content) > config.MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(400, f"文件不能超过 {config.MAX_FILE_SIZE_MB}MB")

    # 按文件类型解析文字
    text = ""
    if file.filename.endswith(".pdf"):
        reader = pypdf.PdfReader(io.BytesIO(content))
        for page in reader.pages:
            text += page.extract_text() or ""
    elif file.filename.endswith(".docx"):
        doc = docx.Document(io.BytesIO(content))
        for para in doc.paragraphs:
            text += para.text + "\n"
    else:
        raise HTTPException(400, "只支持 PDF / DOCX")

    # 切片
    chunks = split_text(text)
    if not chunks:
        raise HTTPException(400, "文档没有文字")

    # 每段切片转向量，存到这个团队的知识库文件里
    team_data = get_team_data(team_id)
    for c in chunks:
        v = get_embedding(c)
        if v:
            team_data["chunks"].append(c)
            team_data["vectors"].append(v)

    save_team_data(team_id, team_data)
    inc_usage(team_id, "upload")   # 用量 +1

    return {"message": "上传成功", "chunks": len(chunks)}


# ============================================================
# 提问接口
# ============================================================
@app.post("/api/chat")
async def chat(
    req: ChatRequest,
    username: str = Header(...),
    token: str = Header(...)
):
    acc = auth(username, token)
    team_id = acc["team_id"]

    # 检查提问额度
    ok, limit = check_quota(team_id, "chat")
    if not ok:
        raise HTTPException(429, f"今日提问额度已用完（{limit}）")

    # 读这个团队的知识库
    team_data = get_team_data(team_id)
    if not team_data["vectors"]:
        return {"reply": "请先上传文档"}

    # 把用户问题转成向量
    qv = get_embedding(req.message)
    if not qv:
        return {"error": "向量化失败"}

    # 和每个切片算相似度，排序取前 TOP_K 个
    scores = [(i, cosine_similarity(qv, v)) for i, v in enumerate(team_data["vectors"])]
    scores.sort(key=lambda x: x[1], reverse=True)
    top = [i for i, _ in scores[:config.TOP_K]]
    context = "\n\n".join(team_data["chunks"][i] for i in top)

    # 拼提示词，让大模型根据资料回答
    prompt = f"""请根据以下文档片段回答问题。文档中没有的信息，请回答“文档中未提及”。

文档片段：
{context}

用户问题：{req.message}
"""

    # 调 DeepSeek 生成回答
    try:
        resp = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=config.LLM_MAX_TOKENS
        )
        reply = resp.choices[0].message.content
        inc_usage(team_id, "chat")   # 用量 +1
        return {"reply": reply}
    except Exception as e:
        return {"error": str(e)}


# ============================================================
# 根路径，用来测服务器是否活着
# ============================================================
@app.get("/")
def root():
    return {"message": "RAG 后端已就绪"}


# ============================================================
# 直接运行这个文件时启动服务器
# ============================================================
if __name__ == "__main__":
    import uvicorn
    import os
    port = int(os.environ.get("PORT", 5001))
    uvicorn.run(app, host="0.0.0.0", port=port)
