"""단타(당일·하룻밤) 패턴 20년 검증 — 일봉으로 확인할 수 있는 것만 (분봉·호가가 필요한 초단타는 데이터가 없어 제외).
비용: 매수 0.05% + 매도(연도별 거래세 + 0.05%) + 슬리피지 왕복 0.1%. 코스피·코스닥 거래대금 30억 이상 종목, 상장폐지 포함.
결과: research/daytrade.json"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim20 as S

C, O, H, L = S.Cv, S.Ov, S.Hv, S.Lv
pC = S.prevC
liq = (pd.DataFrame(S.amt20).shift(1) >= 3e9).values & np.isfinite(O) & np.isfinite(C) & (pC > 0)
cost = (.0005 + S.SELL_T + .001)[:, None]                  # 왕복 비용(연도별)
yr = S.idx.year.values
kq = S.IS_KQ[None, :]
rng_prev = np.vstack([np.full(len(S.cols), np.nan), (H - L)[:-1]])
lock = S.LOCK_UP | S.LOCK_DN
gap = O / pC - 1
day = C / O - 1                                           # 시가 매수 → 종가 매도
nxt_o = np.vstack([O[1:], np.full(len(S.cols), np.nan)])
ovn = nxt_o / C - 1                                       # 종가 매수 → 다음 날 시가 매도
r1 = C / pC - 1
vb_entry = O + .5 * rng_prev                              # 변동성 돌파(래리 윌리엄스 k=0.5)
vb = np.where(H >= vb_entry, C / np.maximum(vb_entry, O) - 1, np.nan)
amt = C * np.nan_to_num(S.P["V"].values if hasattr(S.P["V"], "values") else S.P["V"])
amt_rank = pd.DataFrame(np.where(liq, amt, np.nan)).rank(axis=1, ascending=False).values
prev_r1 = np.vstack([np.full(len(S.cols), np.nan), r1[:-1]])
prev_top = np.vstack([np.full(len(S.cols), False), (amt_rank <= 30)[:-1]])
TESTS = {
    "갭 하락 3%↑ 시가 매수 → 종가": (gap <= -.03, day),
    "갭 상승 3%↑ 추격 → 종가": (gap >= .03, day),
    "변동성 돌파 k=0.5 → 종가": (np.isfinite(vb), vb),
    "전날 -7%↓ 급락주 시가 매수 → 종가": (prev_r1 <= -.07, day),
    "전날 +15%↑ 급등주 시가 매수 → 종가": (prev_r1 >= .15, day),
    "전날 거래대금 상위 30 시가 매수 → 종가": (prev_top, day),
    "종가 매수 → 다음 날 시가 (모든 종목)": (np.ones_like(liq), ovn),
    "당일 -5%↓ 마감 종가 매수 → 다음 날 시가": (r1 <= -.05, ovn),
    "당일 +10%↑ 마감 종가 매수 → 다음 날 시가": (r1 >= .10, ovn),
}
out = {}
for nm, (sig, ret) in TESTS.items():
    m = sig & liq & np.isfinite(ret) & ~lock
    net = ret - cost
    res = {}
    for lab, mk in (("전체", np.ones_like(m)), ("코스피", ~kq & np.ones_like(m)), ("코스닥", kq & np.ones_like(m))):
        mm = m & mk
        x = net[mm]
        if len(x) < 100:
            continue
        by_half = {h: round(float(net[mm & (yr[:, None] >= a) & (yr[:, None] <= b)].mean()) * 100, 3)
                   for h, (a, b) in (("07~16", (2007, 2016)), ("17~26", (2017, 2026)))}
        yy = pd.Series(net[mm], index=np.broadcast_to(yr[:, None], mm.shape)[mm]).groupby(level=0).mean()
        res[lab] = {"n": int(len(x)), "gross": round(float(ret[mm].mean()) * 100, 3), "net": round(float(x.mean()) * 100, 3),
                    "win": round(float((x > 0).mean()) * 100, 1), **by_half, "plus_years": int((yy > 0).sum()), "years": int(len(yy))}
    out[nm] = res
    print(nm, res.get("전체"), flush=True)
out["_cost_avg"] = round(float(cost[S.d0:].mean()) * 100, 3)
json.dump(out, open(S.OUT / "daytrade.json", "w"), ensure_ascii=False, indent=1)
