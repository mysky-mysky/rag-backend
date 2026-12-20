import json
import random
import string

accounts = {}
teams = {}

for i in range(1, 101):
    username = str(1000 + i)  # 1001 ~ 1100
    password = ''.join(random.choices(string.ascii_letters + string.digits, k=8))
    team_id = f"team_{username}"
    accounts[username] = {
        "password": password,
        "team_id": team_id,
        "is_paid": False,
        "active_token": ""
    }
    teams[team_id] = {
        "daily_chat_limit": 1000,
        "daily_upload_limit": 20
    }

with open("accounts.json", "w", encoding="utf-8") as f:
    json.dump(accounts, f, ensure_ascii=False, indent=2)

with open("teams.json", "w", encoding="utf-8") as f:
    json.dump(teams, f, ensure_ascii=False, indent=2)

with open("usage.json", "w", encoding="utf-8") as f:
    json.dump({}, f)

print("已生成 accounts.json、teams.json、usage.json")
