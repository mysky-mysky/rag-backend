# ========== 可调参数（改这里就行） ==========
FREE_DAILY_UPLOAD = 2          # 授权前每账号每天上传文件数
FREE_DAILY_CHAT = 3            # 授权前每账号每天提问次数

DEFAULT_TEAM_CHAT_LIMIT = 1000 # 团队每天提问上限（默认）
DEFAULT_TEAM_UPLOAD_LIMIT = 20 # 团队每天上传上限（默认）

MAX_FILE_SIZE_MB = 5           # 单文件大小上限
CHUNK_SIZE = 500               # 切片大小
CHUNK_OVERLAP = 50             # 切片重叠

TOP_K = 5                      # 检索返回前几个片段
LLM_MAX_TOKENS = 500           # 大模型回复最大 token

# 不同团队的额度（按需改）
TEAM_LIMITS = {
    "default": {"chat": 1000, "upload": 20},
    # "team_1001": {"chat": 500, "upload": 10},   # 示例：某个团队特殊额度
}
