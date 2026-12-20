"""최종안 상세 검증: 수천 가지 경우의 '한계 효과'에서 두 반쪽(2007~2016, 2017~2026) 모두 좋았던 값만 모은 '고원' 설정.
결과: research/final.json"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim20 as S

FINAL = {"per": .07, "slots": 5, "volsize": .006, "limit": .01, "no_stop_rev": True, "stop_k": 1.5, "fam": "rev", "mkt": "KOSPI",
         "park": True, "park_breadth": True}
PICK = {"per": .07, "slots": 5, "volsize": .006, "limit": .03, "no_stop_rev": True, "stop_k": 1.5, "fam": "rev", "mkt": "KOSPI",
        "park": True, "park_breadth": True, "overheat": True}
NOETF = {k: v for k, v in FINAL.items() if k not in ("park", "park_breadth")}
ALLMKT = {k: v for k, v in FINAL.items() if k != "mkt"}
a_h, b_h = S.seg(*S.HOLD)
a_d, b_d = S.seg(*S.DESIGN)
out = {}
for key, cfg in (("base", {}), ("final", FINAL), ("grid_pick", PICK), ("final_no_etf", NOETF), ("final_all_market", ALLMKT)):
    eqs, invs, etfs, tr = S.run(cfg)
    r = {"all": S.metrics(eqs, invs, etfs, tr, S.d0, S.d1), "hold": S.metrics(eqs, invs, etfs, tr, a_h, b_h),
         "design": S.metrics(eqs, invs, etfs, tr, a_d, b_d), "phase": S.by_phase(eqs, invs, tr, S.d0, S.d1),
         "era": S.by_era(eqs, S.d0, S.d1),
         "yearly": {str(y): S.metrics(eqs, invs, etfs, tr, *S.seg(f"{y}-01-01", f"{y}-12-31")) for y in range(S.idx[S.d0].year, S.idx[S.d1].year + 1)}}
    if len(tr):
        r["why"] = {k: {"n": int(len(g)), "avg": round(float(g.ret.mean()) * 100, 2), "win": round(float((g.ret > 0).mean()) * 100, 1)} for k, g in tr.groupby("why")}
        r["setup"] = {k: {"n": int(len(g)), "avg": round(float(g.ret.mean()) * 100, 2), "win": round(float((g.ret > 0).mean()) * 100, 1)} for k, g in tr.groupby("setup")}
    r["curve"] = [[str(S.idx[t].date()), round(float(eqs[t])), round(float(S.K[t] / S.K[S.d0 - 1] * S.CAP))] for t in range(S.d0, S.d1 + 1, 5)]
    e = eqs[S.d0 - 1:S.d1 + 1]
    k = S.K[S.d0 - 1:S.d1 + 1]
    r["kospi_mdd"] = round(float((k / np.maximum.accumulate(k) - 1).min()) * 100, 1)
    out[key] = r
    print(key, r["all"], r["hold"], r["design"], flush=True)
json.dump({"final_cfg": FINAL, "variants": out}, open(S.OUT / "final.json", "w"), ensure_ascii=False, indent=1, default=str)
