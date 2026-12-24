"""연구: 한국거래소 조회가 몰릴 때 왜 실패하는지, 날짜별 전 종목 조회로 바꾸면 되는지 확인"""
import sys, time, json
from pathlib import Path
import requests, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pykrx import stock
import universe
Path("research").mkdir(exist_ok=True)
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.1f}s]", *a, flush=True)
D = "20261224"
l = universe.krx_listing(D)
codes = l.sort_values("Marcap", ascending=False).Code.tolist()
log("종목", len(l))
# 1) 날짜별 전 종목
for inv in ("금융투자", "보험", "투신", "사모", "은행", "기타금융", "연기금", "기타법인", "개인", "외국인", "기타외국인"):
    t = time.time()
    try:
        d = stock.get_market_net_purchases_of_equities_by_ticker(D, D, "ALL", inv)
        log("날짜별", inv, len(d), round(time.time() - t, 2), d["순매수거래대금"].head(2).to_dict())
    except Exception as e:
        log("날짜별", inv, "실패", repr(e)[:100])
for mk in ("KOSPI", "KOSDAQ"):
    for nm, f in (("공매도 거래", stock.get_shorting_volume_by_ticker), ("공매도 잔고", stock.get_shorting_balance_by_ticker)):
        for day in (D, "20261222", "20261221"):
            try:
                d = f(day, mk)
                log(nm, mk, day, len(d), list(d.columns), d.iloc[:1].to_dict() if len(d) else "")
            except Exception as e:
                log(nm, mk, day, "실패", repr(e)[:100])
# 2) 종목별 (직접 요청해서 실패할 때 무엇이 오는지 본다)
isin = {}
from pykrx.website.krx.market.ticker import StockTicker
try:
    tk = StockTicker()
    isin = {c: tk.get_isin(c) if hasattr(tk, "get_isin") else None for c in codes[:400]}
except Exception as e:
    log("isin 실패", repr(e)[:200])
log("isin", list(isin.items())[:3])
S = requests.Session()
H = {"User-Agent": "Mozilla/5.0", "Referer": "https://data.krx.co.kr/contents/MDC/MDI/outerLoader/index.cmd", "X-Requested-With": "XMLHttpRequest"}
ok = bad = 0
first = None
for k, c in enumerate(codes[:260]):
    try:
        r = S.post("https://data.krx.co.kr/comm/bldAttendant/getJsonData.cmd", headers=H, timeout=30,
                   data={"bld": "dbms/MDC/STAT/standard/MDCSTAT02303", "strtDd": "20261215", "endDd": D, "isuCd": isin.get(c) or "", "inqTpCd": "2", "trdVolVal": "2", "askBid": "3"})
        try:
            j = r.json(); ok += 1
            if k == 0:
                log("첫 응답", str(j)[:300])
        except Exception:
            bad += 1
            if first is None:
                first = k
                log("처음 실패", k, r.status_code, dict(list(r.headers.items())[:8]), r.text[:600].replace("\n", " "))
            if bad in (5, 20):
                log("쉬었다가", bad); time.sleep(20)
    except Exception as e:
        bad += 1
        log("오류", repr(e)[:100])
    if k % 50 == 49:
        log("종목별", k + 1, "성공", ok, "실패", bad)
log("종목별 끝: 성공", ok, "실패", bad, "처음 실패한 순서", first, "쿠키", S.cookies.get_dict())
# 3) 쿠키 없이 매번 새 연결
ok = bad = 0
for k, c in enumerate(codes[:60]):
    r = requests.post("https://data.krx.co.kr/comm/bldAttendant/getJsonData.cmd", headers=H, timeout=30,
                      data={"bld": "dbms/MDC/STAT/standard/MDCSTAT02303", "strtDd": "20261215", "endDd": D, "isuCd": isin.get(c) or "", "inqTpCd": "2", "trdVolVal": "2", "askBid": "3"})
    try:
        r.json(); ok += 1
    except Exception:
        bad += 1
log("새 연결 60번: 성공", ok, "실패", bad)
json.dump({"ok": True}, open("research/probe.json", "w"))
