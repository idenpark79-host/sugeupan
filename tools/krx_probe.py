"""연구: 공매도 조회가 중간부터 막히는 까닭"""
import json, sys, time
from pathlib import Path
import requests
Path("research").mkdir(exist_ok=True)
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.1f}s]", *a, flush=True)
U = "https://data.krx.co.kr/comm/bldAttendant/getJsonData.cmd"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
R1 = "https://data.krx.co.kr/contents/MDC/MDI/outerLoader/index.cmd"
R2 = "https://data.krx.co.kr/contents/MMC/SRTM/srtm/index.cmd"
H = lambda ua="Mozilla/5.0", ref=R1: {"User-Agent": ua, "Referer": ref, "X-Requested-With": "XMLHttpRequest"}


def ask(s, h, nm, **d):
    r = s.post(U, headers=h, data=d, timeout=30)
    try:
        j = r.json()
        k = next((v for v in j.values() if isinstance(v, list)), [])
        return len(k), None
    except Exception:
        return -1, (r.status_code, r.headers.get("Content-Type"), " ".join(r.text.split())[:400])


SV = lambda d, m="STK": dict(bld="dbms/MDC/STAT/srt/MDCSTAT30101", trdDd=d, mktId=m, inqCond="STMFRTSCIFDRFSSRSWBC")
SB = lambda d, m="STK": dict(bld="dbms/MDC/STAT/srt/MDCSTAT30501", trdDd=d, mktTpCd="1" if m == "STK" else "2")
FL = lambda d, i: dict(bld="dbms/MDC/STAT/standard/MDCSTAT02401", strtDd=d, endDd=d, mktId="ALL", invstTpCd=i, trdVolVal="2", askBid="3")
S = requests.Session()
days = ["20261224", "20261223", "20261222", "20261221", "20261218", "20261217", "20261216", "20261215", "20261214", "20261211"]
log("처음 공매도 거래", [ask(S, H(), "", **SV(d)) for d in days[:4]])
log("처음 공매도 잔고", [ask(S, H(), "", **SB(d)) for d in days[:4]])
n = 0
for r in range(8):
    L = [ask(S, H(), "", **FL(days[r % 10], i)) for i in ("1000", "2000", "3000", "3100", "6000", "4000", "5000", "7100", "8000", "9000", "9001", "7050")]
    n += len(L)
    a, b = ask(S, H(), "", **SV(days[r % 10])), ask(S, H(), "", **SB(days[2 + r % 8]))
    log("수급 누적", n, "수급", [x[0] for x in L], "공매도 거래", a, "잔고", b)
    if a[0] < 0:
        break
log("새 세션", ask(requests.Session(), H(), "", **SV(days[1])))
log("새 세션 + 크롬 UA", ask(requests.Session(), H(UA), "", **SV(days[1])))
log("새 세션 + 공매도 화면 Referer", ask(requests.Session(), H(UA, R2), "", **SV(days[1])))
s2 = requests.Session()
g = s2.get("https://data.krx.co.kr/contents/MDC/MDI/mdiLoader/index.cmd?menuId=MDC0203", headers={"User-Agent": UA}, timeout=30)
log("화면 먼저 열기", g.status_code, len(g.text), "→", ask(s2, H(UA), "", **SV(days[1])))
for w in (30, 60):
    time.sleep(w)
    log(f"{w}초 쉰 뒤", ask(requests.Session(), H(UA), "", **SV(days[1])), "수급", ask(S, H(), "", **FL(days[0], "1000")))
# 한 날씩 천천히
k = 0
for i in range(25):
    x = ask(S, H(), "", **SV(days[i % 10]))
    k += x[0] > 0
    time.sleep(1.5)
log("1.5초 간격 공매도 25번 중 성공", k, x)
json.dump({"ok": True}, open("research/probe.json", "w"))
