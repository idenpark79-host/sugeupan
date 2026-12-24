"""연구: 공매도 잔고 — 날짜별 전 종목 조회와 종목별 조회가 같은 값인지"""
import json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import universe, shorts
stock = universe.krx()
Path("research").mkdir(exist_ok=True)
D = [pd.Timestamp(x) for x in ("2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18", "2026-12-21", "2026-12-22")]
X = {d: shorts._short_day(d)[0] for d in D}
for c in ("005930", "000660", "402340", "035420", "247540"):
    a = pd.DataFrame({d: X[d].loc[c] if c in X[d].index else None for d in D}).T
    b = stock.get_shorting_status_by_date("20261214", "20261224", c)
    b.index = pd.to_datetime(b.index)
    b2 = stock.get_shorting_balance_by_date("20261214", "20261224", c)
    b2.index = pd.to_datetime(b2.index)
    print("==", c); print(pd.concat([a.add_prefix("하루치_"), b.add_prefix("종합_"), b2[["공매도잔고"]].add_prefix("잔고조회_")], axis=1).to_string())
F = {d: universe.flow_day(d)[0] for d in D[-3:]}
for c in ("005930", "000660"):
    n = universe.normalize_flow(stock.get_market_trading_value_by_date("20261218", "20261222", c, detail=True))
    a = pd.DataFrame({d: F[d].loc[c] for d in D[-3:]}).T
    print("==", c); print(((a[n.columns] - n) / 1e8).round(1).to_string())
json.dump({"ok": True}, open("research/flowcheck.json", "w"))
