import os, time, requests

IDS = ["1706.03762", "2005.11401", "1810.04805", "2106.09685", "2307.03172", "2004.04906"]

os.makedirs("data", exist_ok=True)
for i in IDS:
    path = f"data/{i}.pdf"
    if os.path.exists(path):
        continue
    r = requests.get(f"https://arxiv.org/pdf/{i}", timeout=60)
    if r.status_code == 200 and r.content[:4] == b"%PDF":
        open(path, "wb").write(r.content)
        print("saved", path)
    else:
        print("failed", i, r.status_code)
    time.sleep(3)
