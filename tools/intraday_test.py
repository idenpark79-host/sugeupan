"""분봉 단타 8개 전략 검증 — 설계 ChatGPT(2026-12-20), 실행 Claude.
공통: 신호는 봉 마감 기준, 체결은 다음 봉 시가. 손절은 봉 종가로 확인 후 다음 봉 시가. 지정 시각 청산은 그 시각 봉의 시가.
종목당 하루 첫 신호 하나만. 비용: 주식 수수료 0.015%×2 + 거래세 0.20% + 호가 절반×2 + 슬리피지 0.02%, ETF는 세금 없음.
야후 분봉은 15:00(5분봉 마지막 14:55봉, 60분봉 마지막 14:00봉)까지만 있어, 15:10·15:15 청산은 '15:00 종가'로, S1의 14:50 진입은 '14:30 진입'(마지막 30분)으로 옮겨 시험.
결과: research/intraday.json"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import intraday_data as D

OUT = Path("research"); OUT.mkdir(exist_ok=True)


def days(df, min_bars=10):
    """하루 단위로 (시각 'HH:MM' 배열, O,H,L,C,V, VWAP) 묶음."""
    out = {}
    for d, g in df.groupby(df.index.normalize()):
        g = g[(g.index.strftime("%H:%M") >= "09:00") & (g.index.strftime("%H:%M") <= "15:25")]
        if len(g) < min_bars:
            continue
        t = g.index.strftime("%H:%M").values
        o, h, l, c, v = (g[k].values.astype(float) for k in ("Open", "High", "Low", "Close", "Volume"))
        tp = (h + l + c) / 3
        vw = np.cumsum(tp * v) / np.maximum(np.cumsum(v), 1)
        out[d] = (t, o, h, l, c, v, vw)
    return out


def at(t, hhmm):
    i = np.flatnonzero(t == hhmm)
    return int(i[0]) if len(i) else None


def run_trade(o, c, i_e, i_x, stop_px=None, target_px=None, last=None):
    """i_e 봉 시가 매수 → (손절: 종가 ≤ stop이면 다음 봉 시가 / 목표: 종가 ≥ target이면 다음 봉 시가) / i_x 봉 시가 청산."""
    if i_e is None or i_x is None or i_e >= len(o) or i_x <= i_e or i_x > len(o):
        return None
    ep = o[i_e]
    for k in range(i_e, i_x):
        if stop_px is not None and c[k] <= stop_px:
            return ep, o[k + 1] if k + 1 < len(o) else c[k]
        if target_px is not None and c[k] >= target_px:
            return ep, o[k + 1] if k + 1 < len(o) else c[k]
    return ep, (o[i_x] if i_x < len(o) else c[-1])           # i_x == 봉 개수면 마지막 봉 종가(15:00)


R = {}


def rec(name, p, d, ep, xp, etf):
    if not (np.isfinite(ep) and np.isfinite(xp) and ep > 0):
        return
    g = xp / ep - 1
    R.setdefault((name, p), []).append((d, g, g - D.cost(ep, xp, etf)))


L5 = D.load("5m")
etf5 = days(L5.pop(D.ETF)) if D.ETF in L5 else {}
# ── ETF 전략 ──
for d, (t, o, h, l, c, v, vw) in etf5.items():
    i0, i925, i950, i1015, i955, i1000, i1325, i1330, i1450, i1515 = (at(t, x) for x in ("09:00", "09:25", "09:50", "10:15", "09:55", "10:00", "13:25", "13:30", "14:30", "15:15"))
    if i0 is None:
        continue
    op = o[i0]
    for p in (.003, .006):                     # S1 장초반 모멘텀 → 장후반
        if i925 is not None and c[i925] / op - 1 >= p and i1450 is not None:
            r = run_trade(o, c, i1450, len(o), stop_px=o[i1450] * (1 - .004))
            r and rec("S1 ETF 장초반 모멘텀→장후반", p, d, *r, True)
    for p in (.008, .012):                     # S2 오전 급락 반등
        if i955 is not None and c[i955] / op - 1 <= -p and c[i955] > o[i955] and i1000 is not None and i1450 is not None:
            r = run_trade(o, c, i1000, i1450, stop_px=o[i1000] * (1 - .006))
            r and rec("S2 ETF 오전 급락 반등", p, d, *r, True)
    for p in (.005, .01):                      # S3 오후 추세 지속
        if i1325 is not None and c[i1325] / op - 1 >= p and c[i1325] > vw[i1325] and i1330 is not None and i1515 is not None:
            r = run_trade(o, c, i1330, len(o), stop_px=o[i1330] * (1 - .004))
            r and rec("S3 ETF 오후 추세 지속", p, d, *r, True)

# ── 종목 전략 (5분봉) ──
for code, df in L5.items():
    for d, (t, o, h, l, c, v, vw) in days(df).items():
        i0 = at(t, "09:00"); i955 = at(t, "09:55"); i1000 = at(t, "10:00"); i1510 = len(t)
        if i0 is None:
            continue
        op = o[i0]
        e = etf5.get(d)
        # S4 시장 대비 과매도 반등
        if e is not None and i955 is not None and i1000 is not None and i955 >= 1:
            et, eo, _, _, ec, _, _ = e
            j0, j955 = at(et, "09:00"), at(et, "09:55")
            if j0 is not None and j955 is not None:
                rel = (c[i955] / op - 1) - (ec[j955] / eo[j0] - 1)
                last5 = c[i955] / c[i955 - 1] - 1
                for p in (.04, .06):
                    if rel <= -p and last5 >= .005:
                        ep = o[i1000]; xp = None
                        for k in range(i1000, i1510 - 1):
                            if c[k] <= ep * (1 - .015) or c[k] >= vw[k]:
                                xp = o[k + 1]; break
                        rec("S4 시장 대비 과매도 반등", p, d, ep, xp if xp is not None else c[-1], False)
        # S5·S6·S7: 10:00~13:30 신호
        lo_rng = [k for k in range(len(t)) if "10:00" <= t[k] <= "13:30"]
        for p in (.04, .06):
            done5 = done6 = done7 = False
            for k in lo_rng:
                if k + 1 >= len(t):
                    break
                # S5 급락 거래량 폭증 후 반전: 직전 3봉 누적 ≤ -p, 그 3봉 거래량 ≥ 이전 9봉, 이번 봉이 직전 고가 돌파 마감
                if not done5 and k >= 13:
                    cum = c[k - 1] / o[k - 3] - 1
                    if cum <= -p and v[k - 3:k].sum() >= v[k - 12:k - 3].sum() and c[k] > h[k - 1]:
                        i_x = min(k + 1 + 12, i1510)
                        r = run_trade(o, c, k + 1, i_x, stop_px=o[k + 1] * (1 - .015))
                        r and rec("S5 급락·거래량 폭증 후 반전", p, d, *r, False); done5 = True
                # S6 강세주 VWAP 눌림 회복
                if not done6 and k >= 1 and h[:k + 1].max() >= op * (1 + p) and c[k - 1] < vw[k - 1] and c[k] >= vw[k]:
                    ep_ = o[k + 1]
                    r = run_trade(o, c, k + 1, i1510, stop_px=ep_ * (1 - .015), target_px=ep_ * 1.03)
                    r and rec("S6 강세주 VWAP 눌림 회복", p, d, *r, False); done6 = True
                # S7 오전 급락 저점 재확인
                if not done7 and t[k] >= "10:30":
                    i10 = at(t, "10:00")
                    Lm = l[i0:i10].min() if i10 else np.nan
                    if np.isfinite(Lm) and Lm <= op * (1 - p) and Lm <= l[k] <= Lm * 1.003 and c[k] >= Lm * 1.01:
                        ep_ = o[k + 1]
                        r = run_trade(o, c, k + 1, i1510, stop_px=Lm * .9999, target_px=ep_ * 1.025)
                        r and rec("S7 오전 급락 저점 재확인", p, d, *r, False); done7 = True

# ── S8 시간봉 급락 후 회복 (60분봉 2년) ──
L60 = D.load("60m")
L60.pop(D.ETF, None)
for code, df in L60.items():
    for d, (t, o, h, l, c, v, vw) in days(df, 5).items():
        i9, i10, i11, i15 = at(t, "09:00"), at(t, "10:00"), at(t, "11:00"), len(t)
        if None in (i9, i10, i11):
            continue
        for p in (.04, .06):
            if c[i9] / o[i9] - 1 <= -p and c[i10] >= (o[i9] + c[i9]) / 2:
                r = run_trade(o, c, i11, i15, stop_px=o[i11] * .98)
                r and rec("S8 시간봉 급락 후 회복", p, d, *r, False)

out = {}
for (nm, p), rows in sorted(R.items()):
    df = pd.DataFrame(rows, columns=["d", "g", "n"])
    dd = sorted(df.d.unique())
    half = dd[len(dd) // 2] if dd else None
    daily = df.groupby("d").n.mean()
    t_ = float(daily.mean() / (daily.std() / np.sqrt(len(daily)))) if len(daily) > 2 and daily.std() > 0 else None
    out[f"{nm} p={p}"] = {"n": int(len(df)), "days": int(len(dd)), "gross": round(float(df.g.mean()) * 100, 3), "net": round(float(df.n.mean()) * 100, 3),
                          "win": round(float((df.n > 0).mean()) * 100, 1), "h1": round(float(df[df.d < half].n.mean()) * 100, 3) if half is not None else None,
                          "h2": round(float(df[df.d >= half].n.mean()) * 100, 3) if half is not None else None,
                          "daily_t": round(t_, 2) if t_ is not None else None, "plus_days": round(float((daily > 0).mean()) * 100, 1),
                          "from": str(pd.Timestamp(dd[0]).date()) if dd else None, "to": str(pd.Timestamp(dd[-1]).date()) if dd else None}
    print(nm, p, out[f"{nm} p={p}"], flush=True)
json.dump(out, open(OUT / "intraday.json", "w"), ensure_ascii=False, indent=1)
