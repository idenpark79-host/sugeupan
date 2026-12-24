"""연구: 날짜별 전 종목 조회로 바꾼 수급·공매도 수집이 예전 방식(종목별)과 같은 값을 주는지, 얼마나 걸리는지"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import universe, shorts
from pykrx import stock
Path("research").mkdir(exist_ok=True)
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.1f}s]", *a, flush=True)
l = universe.krx_listing("20261224").sort_values("Marcap", ascending=False)
l = l[l.Code.str.endswith("0")]
big = [c for c in l.Code[:320] if (universe.CACHE / f"flow_{c}.csv").exists()]
log("저장된 수급 파일", len(list(universe.CACHE.glob("flow_*.csv"))), "공매도 파일", len(list(universe.CACHE.glob("short_*.csv"))))
last = pd.Series([universe._read_cache(universe.CACHE / f"flow_{c}.csv").index.max() for c in big]).value_counts().sort_index()
log("수급 마지막 날짜", {str(k.date()): int(v) for k, v in last.items()})
sc = [c for c in l.Code[:700] if (universe.CACHE / f"short_{c}.csv").exists()]
last = pd.Series([universe._read_cache(universe.CACHE / f"short_{c}.csv").index.max() for c in sc]).value_counts().sort_index()
log("공매도 마지막 날짜", {str(k.date()): int(v) for k, v in last.items()})
px = {c: universe._read_cache(universe.CACHE / f"{c}.csv") for c in l.Code[:700]}
px = {c: d for c, d in px.items() if d is not None}
log("시세", len(px), "마지막", max(d.index.max() for d in px.values()).date())
F = universe.fetch_flows({c: px[c] for c in big if c in px}, 10)
log("수급 이어받기 끝", len(F), {str(k.date()): int(v) for k, v in pd.Series([f.index.max() for f in F.values()]).value_counts().items()})
for c in big[:3] + big[150:152]:
    d = universe.normalize_flow(stock.get_market_trading_value_by_date("20261214", "20261224", c, detail=True))
    a, b = F[c].reindex(d.index), d
    log(c, "종목별과 최대 차이(원)", float((a[b.columns] - b).abs().max().max()), "빈 날", int(a.isna().any(axis=1).sum()))
rest = [c for c in l[(l.Marcap >= 3e11)].Code if c in px and c not in F]
G = universe.fetch_flows({c: px[c] for c in rest[:60]}, 1.1)
log("새 종목 60개 1년치", len(G), {str(k.date()): int(v) for k, v in pd.Series([f.index.max() for f in G.values()]).value_counts().items()}, "길이", int(np.median([len(f) for f in G.values()])) if G else 0)
H = shorts.fetch(sc, px, False, log=log)
log("공매도 끝", len(H), {str(k.date()): int(v) for k, v in pd.Series([f.index.max() for f in H.values()]).value_counts().items()})
for c in sc[:3]:
    d = stock.get_shorting_status_by_date("20261214", "20261224", c)
    d.index = pd.to_datetime(d.index)
    d = d[["거래량", "잔고수량"]].astype(float).rename(columns={"거래량": "sv", "잔고수량": "bal"})
    a = H[c].reindex(d.index)
    print(c, pd.concat([a, d], axis=1).to_string())
json.dump({"ok": True}, open("research/flowcheck.json", "w"))
