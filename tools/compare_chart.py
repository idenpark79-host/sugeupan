"""지금 운영 규칙 20년 자산 곡선 vs 코스피·코스닥 (월말, 2006년 말=100) + 연도별 수익률 → research/compare.json"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim20 as S
import FinanceDataReader as fdr
FIXED = {"no_stop_rev": True, "stop_k": 1.5, "limit": .01, "mkt": "KOSPI", "fam": "rev", "per": .07, "slots": 5, "rev_stop": .35, "hmax_rev": 15,
         "cash_yield": True, "park": True, "park_breadth": True, "day": .30}
for t in range(S.d0 - 1, S.d1 + 1):
    S.picks(t)
eq = S.run(FIXED)[0]
a, b = S.d0 - 1, S.d1
idx = S.idx[a:b + 1]
df = pd.DataFrame({"rule": eq[a:b + 1], "kospi": S.K[a:b + 1]}, index=idx)
kq = fdr.DataReader("KQ11", str(idx[0].date()))["Close"]
df["kosdaq"] = kq.reindex(idx).ffill().bfill()
df = df / df.iloc[0] * 100
m = df.resample("ME").last()
y = df.resample("YE").last()
yr = (y / y.shift(1) - 1).iloc[1:] * 100
first = (y.iloc[0] / 100 - 1) * 100
out = {"start": str(idx[0].date()), "end": str(idx[-1].date()),
       "monthly": {str(i.strftime("%y.%m")): [round(float(v), 1) for v in r] for i, r in m.iterrows()},
       "yearly": {int(i.year): [round(float(v), 1) for v in r] for i, r in yr.iterrows()},
       "first_year": [round(float(v), 1) for v in first], "final": [round(float(v), 1) for v in df.iloc[-1]],
       "mdd": [round(float((df[c] / df[c].cummax() - 1).min() * 100), 1) for c in df]}
print(out["final"], out["mdd"], out["first_year"], flush=True)
Path("research").mkdir(exist_ok=True)
json.dump(out, open("research/compare.json", "w"), ensure_ascii=False)
