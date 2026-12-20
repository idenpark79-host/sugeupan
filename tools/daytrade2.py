"""'강하게 마감한 종목 종가 매수 → 다음 날 시가 매도'(종가 베팅) 심층 검증 — 20년, 상장폐지 포함, 연도별 거래세.
조건별·연도별 성적, 슬리피지 민감도, 하루 N종목 포트폴리오(최대 낙폭·연도별 코스피 비교).
결과: research/daytrade2.json"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim20 as S

C, O, H, L, pC = S.Cv, S.Ov, S.Hv, S.Lv, S.prevC
V = S.P["V"].values if hasattr(S.P["V"], "values") else S.P["V"]
liq = (pd.DataFrame(S.amt20).shift(1) >= 3e9).values & np.isfinite(C) & (pC > 0)
yr = S.idx.year.values
YR = np.broadcast_to(yr[:, None], C.shape)
r1 = C / pC - 1
nxt_o = np.vstack([O[1:], np.full(C.shape[1], np.nan)])
nxt_c = np.vstack([C[1:], np.full(C.shape[1], np.nan)])
nxt_lockdn = np.vstack([S.LOCK_DN[1:], np.zeros(C.shape[1], bool)])
ovn = nxt_o / C - 1
o2c = nxt_c / C - 1
v20 = pd.DataFrame(V).rolling(20, min_periods=10).mean().shift(1).values
vr = V / v20
near_hi = C >= H * .98
base_cost = (.0005 + S.SELL_T + .001)[:, None]
kq = np.broadcast_to(S.IS_KQ[None, :], C.shape)
ph = np.broadcast_to(np.r_["side", S.phase_now[:-1]][:, None] if False else S.phase_now[:, None], C.shape)
lim_c = np.where(S.idx < pd.Timestamp("2015-06-15"), .145, .295)[:, None]
ok0 = liq & np.isfinite(ovn) & ~S.LOCK_UP & ~nxt_lockdn & (r1 < lim_c)      # 상한가로 마감한 날은 종가에 살 수 없다고 보고 제외


def stat(m, ret, extra=0.0):
    x = (ret - base_cost - extra)[m]
    if len(x) < 200:
        return None
    yy = pd.Series(x, index=YR[m]).groupby(level=0).mean()
    return {"n": int(len(x)), "net": round(float(x.mean()) * 100, 3), "win": round(float((x > 0).mean()) * 100, 1),
            "h1": round(float(yy.loc[2007:2016].mean()) * 100, 3), "h2": round(float(yy.loc[2017:2026].mean()) * 100, 3),
            "y20_26": {int(k): round(float(v) * 100, 2) for k, v in yy.loc[2020:].items()}, "plus_years": int((yy > 0).sum()), "years": int(len(yy))}


out = {"grid": {}}
out["bucket"] = {}
for lo, hi in ((.05, .10), (.10, .15), (.15, .20), (.20, .25), (.25, .295)):
    for f_nm, f in (("없음", np.ones_like(ok0)), ("고가 근처 마감", near_hi)):
        for mk_nm, mk in (("코스피", ~kq), ("코스닥", kq)):
            m = ok0 & (r1 >= lo) & (r1 < hi) & f & mk & (YR >= 2017)
            s_ = stat(m, ovn)
            if s_:
                out["bucket"][f"{int(lo * 100)}~{int(hi * 100)}% · {f_nm} · {mk_nm}"] = s_
for th in (.05, .07, .10, .15, .20, .25):
    for f_nm, f in (("없음", np.ones_like(ok0)), ("고가 근처 마감", near_hi), ("거래량 2배↑", vr >= 2), ("고가 근처+거래량 2배", near_hi & (vr >= 2))):
        for mk_nm, mk in (("전체", np.ones_like(ok0)), ("코스피", ~kq), ("코스닥", kq)):
            m = ok0 & (r1 >= th) & f & mk
            s_ = stat(m, ovn)
            if s_:
                out["grid"][f"+{int(th * 100)}% · {f_nm} · {mk_nm}"] = s_
best_key = "+10% · 없음 · 전체"
m10 = ok0 & (r1 >= .10)
out["slip"] = {f"+{int(e * 1000) / 10}%p": stat(m10, ovn, e) for e in (0, .002, .004, .006)}
out["exit_next_close"] = stat(m10, o2c)
out["by_phase"] = {p: stat(m10 & (ph == p), ovn) for p in ("up", "side", "down")}

# 포트폴리오: 매일 조건 종목 중 상승률 높은 순 N개, 종목당 순자산 w, 다음 날 시가 매도. 나머지 현금은 CD 이자.
def port(th, N, w, filt=None, extra=0.0, start=None):
    m = ok0 & (r1 >= th) & (filt if filt is not None else True)
    d0_ = S.d0 if start is None else max(S.d0, int(np.searchsorted(S.idx, pd.Timestamp(start))))
    eq = 1.0
    curve = np.full(len(S.idx), np.nan)
    for t in range(d0_ - 1, S.d1):
        curve[t] = eq
        j = np.flatnonzero(m[t])
        if len(j):
            j = j[np.argsort(-r1[t, j])][:N]
            g = (ovn[t, j] - base_cost[t, 0] - extra)
            eq *= 1 + w * g.sum() + (1 - w * len(j)) * S.CASH_D[t]
        else:
            eq *= 1 + S.CASH_D[t]
    curve[S.d1] = eq
    e = curve[d0_ - 1:S.d1 + 1]
    yrs = (S.d1 - d0_ + 1) / 245
    yy = {}
    for y in range(S.idx[d0_].year, S.idx[S.d1].year + 1):
        a, b = S.seg(f"{y}-01-01", f"{y}-12-31")
        yy[y] = [round((curve[b] / curve[a - 1] - 1) * 100, 1), round((S.K[b] / S.K[a - 1] - 1) * 100, 1)]
    return {"cagr": round((e[-1] ** (1 / yrs) - 1) * 100, 1), "mdd": round(float((e / np.maximum.accumulate(e) - 1).min()) * 100, 1),
            "wins": sum(1 for v in yy.values() if v[0] >= v[1]), "yr": yy}


out["port"] = {}
for th, N, w, fn, filt in ((.10, 5, .10, "", None), (.15, 3, .10, "", None), (.15, 5, .10, "고가 근처", near_hi), (.20, 3, .10, "", None),
                           (.15, 5, .10, "코스피 고가 근처", near_hi & ~kq), (.10, 5, .10, "코스피 고가 근처", near_hi & ~kq)):
    for ex in (0, .002, .004):
        k = f"+{int(th * 100)}% · {N}종목 · {int(w * 100)}%{(' · ' + fn) if fn else ''} · 추가비용 {ex * 100:.1f}%p"
        out["port"][k] = port(th, N, w, filt, ex, "2017-01-01")
        print(k, {x: out["port"][k][x] for x in ("cagr", "mdd", "wins")}, flush=True)
json.dump(out, open(S.OUT / "daytrade2.json", "w"), ensure_ascii=False, indent=1)
