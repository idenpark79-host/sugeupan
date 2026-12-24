"""오늘 신호가 뜬 종목 코드 점검(저장된 시세만 사용, 거래소 접속 없음). 결과: research/today.json"""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd, setups as SX
pr = {}
for f in Path("cache").glob("*.csv"):
    if re.fullmatch(r"[0-9A-Z]{5}0", f.stem):
        try:
            d = pd.read_csv(f, index_col=0, parse_dates=True)
            if {"Open", "High", "Low", "Close", "Volume"} <= set(d.columns) and len(d) > 260 and d.index.max() >= pd.Timestamp("2026-12-20"):
                pr[f.stem] = d
        except Exception:
            pass
P = SX._panel(pr, {c: 2e11 for c in pr}, None); X = SX._signals(P)
print("점검 종목", len(pr), P["idx"][-1].date(), flush=True)
T = {k: [c for c, x in zip(P["codes"], X["S"][k].fillna(False).values[-1]) if x] for k in sorted(SX.POLICY["families"])}
print("점검", T, flush=True)
Path("research").mkdir(exist_ok=True); json.dump(T, open("research/today.json", "w"))
