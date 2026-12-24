"""거래소(KRX) 로그인 상태를 딱 한 번만 확인해 응답 코드와 안내 문구를 출력한다. 계정 정보는 출력하지 않는다. 결과: research/krx_login.json"""
import json, os, re
from pathlib import Path
import requests
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
B = "https://data.krx.co.kr/contents/MDC/COMS/client/"
s = requests.Session()
out = {}
try:
    a = s.get(B + "MDCCOMS001.cmd", headers={"User-Agent": UA}, timeout=20)
    b = s.get(B + "view/login.jsp?site=mdc", headers={"User-Agent": UA, "Referer": B + "MDCCOMS001.cmd"}, timeout=20)
    r = s.post(B + "MDCCOMS001D1.cmd", timeout=20, headers={"User-Agent": UA, "Referer": B + "MDCCOMS001.cmd"},
               data={"mbrNm": "", "telNo": "", "di": "", "certType": "", "mbrId": os.environ["KRX_ID"], "pw": os.environ["KRX_PW"]})
    out = {"page": [a.status_code, b.status_code], "status": r.status_code, "type": r.headers.get("content-type")}
    try:
        d = r.json()
        out |= {"code": d.get("_error_code"), "msg": str(d.get("_error_message"))[:200], "keys": sorted(d)[:20]}
    except ValueError:
        out["text"] = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", r.text))[:300]
except Exception as e:
    out["error"] = repr(e)[:300]
for k in ("KRX_ID", "KRX_PW"):
    out = json.loads(json.dumps(out, ensure_ascii=False).replace(os.environ.get(k) or "\0", "***"))
print("로그인 점검", json.dumps(out, ensure_ascii=False), flush=True)
Path("research").mkdir(exist_ok=True)
json.dump(out, open("research/krx_login.json", "w"), ensure_ascii=False)
