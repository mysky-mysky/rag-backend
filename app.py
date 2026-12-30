# ============================================================
# 导入依赖
# ============================================================
import os
import io
import json
import uuid
import datetime
import pypdf
import docx
import numpy as np
from fastapi import FastAPI, UploadFile, File, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv
import config

# ============================================================
# 加载 .env（在上一级目录）
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # 当前文件目录
ROOT_DIR = os.path.dirname(BASE_DIR)                     # 上一级目录
load_dotenv(os.path.join(ROOT_DIR, ".env"))              # 读取上一级的 .env

# ============================================================
# 初始化 FastAPI 和跨域
# ============================================================
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# DeepSeek 客户端（生成回答）
# ============================================================
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

# ============================================================
# 管理员密钥（Render 环境变量里配置）
# ============================================================
ADMIN_KEY = os.getenv("ADMIN_KEY", "change-me-2026")


# ============================================================
# JSON 读写工具
# ============================================================
def load_json(path, default):
    """文件存在就读，不存在返回默认值"""
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default


def save_json(path, data):
    """写回 JSON 文件"""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ============================================================
# 启动时加载数据
# ============================================================
ACCOUNTS = load_json("accounts.json", {})   # 账号表
TEAMS = load_json("teams.json", {})         # 团队配置（含 authorized 开关）
USAGE = load_json("usage.json", {})         # 每日用量
os.makedirs("knowledge", exist_ok=True)     # 每个团队的知识库目录

# ============================================================
# 演示账号：线上没有 accounts.json 时自动补一个
# 演示账号不限额度，方便测试和演示
# ============================================================
if "demo" not in ACCOUNTS:
    ACCOUNTS["demo"] = {
        "password": "demo123456",
        "team_id": "team_demo",
        "is_paid": False,
        "active_token": ""
    }
    save_json("accounts.json", ACCOUNTS)

if "team_demo" not in TEAMS:
    TEAMS["team_demo"] = {
        "authorized": False,
        "daily_chat_limit": 999999,
        "daily_upload_limit": 999999
    }
    save_json("teams.json", TEAMS)


# ============================================================
# 日期工具
# ============================================================
def today():
    """返回今天日期，如 2026-12-17"""
    return datetime.date.today().isoformat()


# ============================================================
# 团队知识库读写
# ============================================================
def get_team_data(team_id):
    """读某团队的切片和向量"""
    return load_json(f"knowledge/{team_id}.json", {"chunks": [], "vectors": []})


def save_team_data(team_id, data):
    """存某团队的切片和向量"""
    save_json(f"knowledge/{team_id}.json", data)


# ============================================================
# 每日用量
# ============================================================
def get_usage(team_id):
    """拿到某团队今天的用量，没有就初始化 0"""
    d = today()
    USAGE.setdefault(d, {})
    USAGE[d].setdefault(team_id, {"chat": 0, "upload": 0})
    return USAGE[d][team_id]


# ============================================================
# 额度检查：看 teams.json 里的 authorized 开关
# authorized=false → 免费额度（每天 2 上传 / 3 提问）
# authorized=true  → 团队额度（teams.json 里 daily_*_limit）
# ============================================================
def check_quota(team_id, kind):
    # 演示账号不限制额度
    if team_id == "team_demo":
        return True, 999999

    team_cfg = TEAMS.get(team_id, {})
    authorized = team_cfg.get("authorized", False)

    if not authorized:
        limit = config.FREE_DAILY_CHAT if kind == "chat" else config.FREE_DAILY_UPLOAD
    else:
        key = "daily_chat_limit" if kind == "chat" else "daily_upload_limit"
        default = config.DEFAULT_TEAM_CHAT_LIMIT if kind == "chat" else config.DEFAULT_TEAM_UPLOAD_LIMIT
        limit = team_cfg.get(key, default)

    usage = get_usage(team_id)
    return usage[kind] < limit, limit


def inc_usage(team_id, kind):
    """用量 +1 并写回文件"""
    get_usage(team_id)[kind] += 1
    save_json("usage.json", USAGE)


# ============================================================
# 向量化（阿里云百炼）
# ============================================================
def get_embedding(text):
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
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


# ============================================================
# 文本切片
# ============================================================
def split_text(text, size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP):
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        start += size - overlap
    return chunks


# ============================================================
# 请求体模型
# ============================================================
class ChatRequest(BaseModel):
    message: str


# ============================================================
# 鉴权：username + token
# ============================================================
def auth(username: str, token: str):
    if username not in ACCOUNTS:
        raise HTTPException(401, "账号不存在")
    if ACCOUNTS[username]["active_token"] != token:
        raise HTTPException(401, "登录已失效，请重新登录")
    return ACCOUNTS[username]


# ============================================================
# 登录接口
# 生成新 token 并覆盖旧的 → 异地登录踢掉前一个
# ============================================================
@app.post("/api/login")
def login(req: dict):
    u, p = req.get("username"), req.get("password")
    if u not in ACCOUNTS or ACCOUNTS[u]["password"] != p:
        raise HTTPException(401, "账号或密码错误")

    token = uuid.uuid4().hex
    ACCOUNTS[u]["active_token"] = token
    save_json("accounts.json", ACCOUNTS)

    return {
        "token": token,
        "team_id": ACCOUNTS[u]["team_id"],
        "is_paid": ACCOUNTS[u].get("is_paid", False)
    }


# ============================================================
# 上传接口
# 解析 PDF/DOCX → 切片 → 向量化 → 存团队知识库
# 原文件不落盘、不存 COS
# ============================================================
@app.post("/api/upload")
async def upload_file(
    file: UploadFile = File(...),
    username: str = Header(...),
    token: str = Header(...)
):
    acc = auth(username, token)
    team_id = acc["team_id"]

    # 检查上传额度
    ok, limit = check_quota(team_id, "upload")
    if not ok:
        raise HTTPException(429, f"今日上传额度已用完（{limit}）")

    content = await file.read()

    # 限制单文件大小
    if len(content) > config.MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(400, f"文件不能超过 {config.MAX_FILE_SIZE_MB}MB")

    # 解析文字
    text = ""
    if file.filename.endswith(".pdf"):
        reader = pypdf.PdfReader(io.BytesIO(content))
        for page in reader.pages:
            text += page.extract_text() or ""
    elif file.filename.endswith(".docx"):
        doc = docx.Document(io.BytesIO(content))
        for para in doc.paragraphs:
            text += para.text + "\n"
        for table in doc.tables:  # 将表格也切一下
            for row in table.rows:
                row_text = [cell.text.strip() for cell in row.cells]
                text += " | ".join(row_text) + "\n"
    else:
        raise HTTPException(400, "只支持 PDF / DOCX")

    print("=== EXTRACTED TEXT ===")
    print(text[:1000])  # 先看前1000字，别一次性打太多

    # 切片
    chunks = split_text(text)
    if not chunks:
        raise HTTPException(400, "文档没有文字")

    # 每片转向量，存团队知识库
    team_data = get_team_data(team_id)
    for c in chunks:
        v = get_embedding(c)
        if v:
            team_data["chunks"].append(c)
            team_data["vectors"].append(v)

    save_team_data(team_id, team_data)
    inc_usage(team_id, "upload")
    return {"message": "上传成功", "chunks": len(chunks)}


# ============================================================
# 提问接口
# 检索团队知识库 → 拼提示词 → 调 DeepSeek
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

    team_data = get_team_data(team_id)
    if not team_data["vectors"]:
        return {"reply": "请先上传文档"}

    # 问题向量化
    qv = get_embedding(req.message)
    if not qv:
        return {"error": "向量化失败"}

    # 相似度排序取前 TOP_K
    scores = [(i, cosine_similarity(qv, v)) for i, v in enumerate(team_data["vectors"])]
    scores.sort(key=lambda x: x[1], reverse=True)
    top = [i for i, _ in scores[:config.TOP_K]]
    context = "\n\n".join(team_data["chunks"][i] for i in top)

    prompt = f"""请根据以下文档片段回答问题。文档中没有的信息，请回答“文档中未提及”。

文档片段：
{context}

用户问题：{req.message}
"""

    try:
        resp = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=config.LLM_MAX_TOKENS
        )
        reply = resp.choices[0].message.content
        inc_usage(team_id, "chat")
        return {"reply": reply}
    except Exception as e:
        return {"error": str(e)}


# ============================================================
# 管理接口：授权/取消授权团队
# 客户付钱后调 authorized=true，不续费调 false
# ============================================================
@app.post("/api/admin/authorize")
def authorize_team(req: dict, admin_key: str = Header(...)):
    if admin_key != ADMIN_KEY:
        raise HTTPException(403, "无权操作")

    team_id = req.get("team_id")
    authorized = req.get("authorized", True)

    if team_id not in TEAMS:
        raise HTTPException(404, "团队不存在")

    TEAMS[team_id]["authorized"] = authorized
    save_json("teams.json", TEAMS)
    return {"message": f"团队 {team_id} 已{'授权' if authorized else '取消授权'}"}


# ============================================================
# 管理接口：把多个账号绑定到同一个团队
# 客户买 10 个号时用一次，这 10 个号共享知识库
# ============================================================
@app.post("/api/admin/bind_team")
def bind_team(req: dict, admin_key: str = Header(...)):
    if admin_key != ADMIN_KEY:
        raise HTTPException(403, "无权操作")

    usernames = req.get("usernames", [])
    team_id = req.get("team_id")

    if not team_id:
        raise HTTPException(400, "缺少 team_id")

    for u in usernames:
        if u in ACCOUNTS:
            ACCOUNTS[u]["team_id"] = team_id

    save_json("accounts.json", ACCOUNTS)

    if team_id not in TEAMS:
        TEAMS[team_id] = {
            "authorized": False,
            "daily_chat_limit": config.DEFAULT_TEAM_CHAT_LIMIT,
            "daily_upload_limit": config.DEFAULT_TEAM_UPLOAD_LIMIT
        }
        save_json("teams.json", TEAMS)

    return {"message": f"已绑定 {len(usernames)} 个账号到 {team_id}"}


# ============================================================
# 根路径，测服务器是否活着
# ============================================================
@app.get("/")
def root():
    return {"message": "RAG 后端已就绪"}


# ============================================================
# 启动
# ============================================================
if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 5001))
    uvicorn.run(app, host="0.0.0.0", port=port)
