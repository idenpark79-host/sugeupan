"""진단: 모멘텀·저변동성 바스켓이 비정상적으로 나쁜 원인 — 보유 한 달 단위 최악·최고 종목, 연도별 성적. 결과: research/diag.json"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim_new2 as N
S = N.S
names = S.names if hasattr(S, "names") else {}
out = {}
for key, fn in (("F5 모멘텀 6", N.F("F5", 6, "none")), ("F1 저변동성 60", N.F("F1", 60, "none")), ("F4 60", N.F("F4", 60, "none"))):
    rows = []
    for i, t in enumerate(N.MS[:-1]):
        t2 = N.MS[i + 1]
        J = fn(t - 1)
        for j in J:
            if not np.isfinite(N.CO[t, j]):
                continue
            ex = N.CO[t2, j] if np.isfinite(N.CO[t2, j]) else N.CLV[t2 - 1, j]
            raw = (S.Ov[t2, j] if np.isfinite(S.Ov[t2, j]) else S.last_valid[t2 - 1, j]) / S.Ov[t, j] - 1
            rows.append((str(S.idx[t].date()), S.cols[j], names.get(S.cols[j], ""), round((ex / N.CO[t, j] - 1) * 100, 1), round(raw * 100, 1),
                         int(np.isnan(S.Cv[t2 - 1, j])), int(N.bad[t:t2, j].sum()),
                         round(float(np.nanmin(S.Cv[t:t2, j] / S.Cv[t - 1:t2 - 1, j] - 1)) * 100, 1) if t2 > t else None))
    df = pd.DataFrame(rows, columns=["month", "code", "name", "ret", "raw", "dead", "bad", "worst_day"])
    df["y"] = df.month.str[:4]
    out[key] = {"n": len(df), "mean": round(df.ret.mean(), 2), "median": round(df.ret.median(), 2), "dead": int(df.dead.sum()),
                "by_year": df.groupby("y").ret.mean().round(2).to_dict(), "worst": df.nsmallest(25, "ret").values.tolist(),
                "best": df.nlargest(10, "ret").values.tolist(), "under_-50": int((df.ret < -50).sum())}
    print(key, {k: v for k, v in out[key].items() if k not in ("worst", "best")}, flush=True)
    for r in out[key]["worst"][:25]:
        print("  ", r, flush=True)
json.dump(out, open(S.OUT / "diag.json", "w"), ensure_ascii=False, indent=1, default=str)
