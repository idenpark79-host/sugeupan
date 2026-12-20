"""분봉 캐시 시각 확인용."""
import json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import intraday_data as D
out = {}
for iv in ("5m", "60m"):
    for code in ("069500", "005930"):
        p = D.CI / iv / f"{code}.pkl"
        if not p.exists():
            out[f"{iv}/{code}"] = "없음"; continue
        x = pd.read_pickle(p)
        days = sorted(set(x.index.normalize()))
        d = days[-2]
        g = x[x.index.normalize() == d]
        out[f"{iv}/{code}"] = {"n": len(x), "days": len(days), "first": str(x.index[0]), "last": str(x.index[-1]), "tz": str(x.index.tz),
                               "sample_day": str(d.date()), "times": list(g.index.strftime("%H:%M"))[:8] + ["..."] + list(g.index.strftime("%H:%M"))[-4:],
                               "bars_per_day": int(len(g))}
Path("research").mkdir(exist_ok=True)
json.dump(out, open("research/intraday_peek.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False))
