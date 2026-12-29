import json

TEAMS_FILE = "teams.json"

with open(TEAMS_FILE, "r", encoding="utf-8") as f:
    teams = json.load(f)

for team_id, cfg in teams.items():
    cfg["authorized"] = False   # 默认未授权

with open(TEAMS_FILE, "w", encoding="utf-8") as f:
    json.dump(teams, f, ensure_ascii=False, indent=2)

print(f"已给 {len(teams)} 个团队加上 authorized 字段")
