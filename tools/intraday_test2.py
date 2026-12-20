"""분봉 2차 검증 — 설계 ChatGPT(2026-12-20 2차), 실행 Claude.
A) 한 번에 크게 버는 분봉 단타(60분봉 3년, 1~3일 보유 허용)
   A1 급락 후 종일 회복 · A2 20일 고점 돌파 후 고가 유지 · A3 시장 급락일 상대강도
   '14:00 기준' = 09:00~13:00봉까지 본 상태, 체결은 14:00봉 시가. 손절·목표는 봉 종가로 확인 후 다음 봉 시가(밤사이 갭 포함).
   같은 종목 보유 중 중복 진입 금지.
B) 스윙 반등형 신호(dip·rsi2·rsi30, 코스피, 사이트 추천과 같은 채택 규칙)의 다음 날 진입 시점 개선
   기준: 신호 다음 날 09:00 시가 매수. 청산은 기존 스윙 규칙(종가가 5일선 위 → 다음 날 시가, 최대 15거래일)으로 같음.
   같은 신호·같은 청산일로 짝지어 순수익 차이를 비교.
   B1 시가 대비 p% 아래 지정가(09:05~11:00, 저가가 주문가보다 1틱 이상 낮을 때만 체결, 미체결 시 11:00 매수)
   B2 오전 하락 진정 확인(09:15~11:00 사이 시가 대비 저가 ≤ -p 이고 종가가 직전 2봉 고가 돌파 → 다음 봉 시가, 미충족 시 11:00)
   B3 09:00에 절반, p시에 나머지 절반
결과: research/intraday2.json"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import intraday_data as D

OUT = Path("research"); OUT.mkdir(exist_ok=True)
log = lambda *a: print(*a, flush=True)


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


def summ(rows, cols=("d", "g", "n")):
    df = pd.DataFrame(rows, columns=list(cols))
    if not len(df):
        return {"n": 0}
    dd = sorted(df.d.unique()); half = dd[len(dd) // 2]
    daily = df.groupby("d").n.mean()
    t_ = float(daily.mean() / (daily.std() / np.sqrt(len(daily)))) if len(daily) > 2 and daily.std() > 0 else None
    yr = df.groupby(pd.to_datetime(df.d).dt.year).n.mean()
    return {"n": int(len(df)), "days": int(len(dd)), "gross": round(float(df.g.mean()) * 100, 3), "net": round(float(df.n.mean()) * 100, 3),
            "win": round(float((df.n > 0).mean()) * 100, 1), "h1": round(float(df[df.d < half].n.mean()) * 100, 3),
            "h2": round(float(df[df.d >= half].n.mean()) * 100, 3), "daily_t": round(t_, 2) if t_ is not None else None,
            "by_year": {int(k): round(float(v) * 100, 3) for k, v in yr.items()},
            "from": str(pd.Timestamp(dd[0]).date()), "to": str(pd.Timestamp(dd[-1]).date())}


def series(df, min_bars=5):
    """종목 60분봉을 하루 단위로 이어 붙인 배열 + 날짜별 위치."""
    dd = days(df, min_bars)
    keys = sorted(dd)
    O, H, L_, C, V, T, DI = [], [], [], [], [], [], []
    start = {}
    for k, d in enumerate(keys):
        t, o, h, l, c, v, _ = dd[d]
        start[d] = len(O)
        O += list(o); H += list(h); L_ += list(l); C += list(c); V += list(v); T += list(t); DI += [k] * len(t)
    return keys, start, dd, *(np.array(x) for x in (O, H, L_, C, V)), np.array(T), np.array(DI)


# ── 일봉(사이트와 같은 패널) ──
import sim20 as S
t_of = {d: i for i, d in enumerate(S.idx)}
MA5 = S.MA[5]

# ── A: 60분봉 3년 ──
L60 = D.load("60m")
etf = L60.pop(D.ETF, None)
E = {}
if etf is not None:
    ed = days(etf, 5)
    ek = sorted(ed)
    for k in range(1, len(ek)):
        t, o, h, l, c, v, _ = ed[ek[k]]
        i13 = at(t, "13:00")
        if i13 is not None:
            E[ek[k]] = c[i13] / ed[ek[k - 1]][4][-1] - 1          # 14:00 기준 ETF 전일 대비
R = {}


def recA(name, p, d, ep, xp):
    if np.isfinite(ep) and np.isfinite(xp) and ep > 0:
        g = xp / ep - 1
        R.setdefault((name, p), []).append((d, g, g - D.cost(ep, xp, False)))


def prevclose(code, d, proxy):
    j = S.j_of.get(code); t = t_of.get(d)
    if j is None or t is None or t == 0:
        return proxy
    pc = S.Cv[t - 1, j]
    return pc if np.isfinite(pc) and abs(pc / proxy - 1) < .03 else proxy


SPEC = {"A1 급락 후 종일 회복": dict(ps=(.07, .10), tgt=.07, stop=.03, hold=2),
        "A2 20일 고점 돌파 후 고가 유지": dict(ps=(1.5, 2.0), tgt=.10, stop=.04, hold=3),
        "A3 시장 급락일 상대강도": dict(ps=(.015, .025), tgt=.08, stop=.03, hold=2)}
for n_, (code, df) in enumerate(L60.items()):
    keys, start, dd, O, H, Lo, C, V, T, DI = series(df)
    if len(keys) < 25:
        continue
    dH = np.array([dd[d][2].max() for d in keys]); dV = np.array([dd[d][5].sum() for d in keys]); dC = np.array([dd[d][4][-1] for d in keys])
    busy = {nm: {p: -1 for p in sp["ps"]} for nm, sp in SPEC.items()}
    for k in range(21, len(keys) - 1):
        d = keys[k]
        t, o, h, l, c, v, _ = dd[d]
        i13, i14 = at(t, "13:00"), at(t, "14:00")
        if i13 is None or i14 is None or at(t, "09:00") != 0:
            continue
        pc = prevclose(code, d, dC[k - 1])
        op, lo, hi, px = o[0], l[:i14].min(), h[:i14].max(), c[i13]
        ie = start[d] + i14
        conds = {"A1 급락 후 종일 회복": lambda p: lo <= pc * (1 - p) and px >= lo * 1.04 and px > op,
                 "A2 20일 고점 돌파 후 고가 유지": lambda p: px > dH[k - 20:k].max() and px >= hi * .99 and v[:i14].sum() >= p * dV[k - 20:k].mean(),
                 "A3 시장 급락일 상대강도": lambda p: d in E and E[d] <= -p and px / pc - 1 >= .02 and px >= hi * .985}
        for nm, sp in SPEC.items():
            for p in sp["ps"]:
                if ie <= busy[nm][p] or not conds[nm](p):
                    continue
                kx = k + sp["hold"]
                if kx >= len(keys):
                    continue
                tx = dd[keys[kx]][0]
                ix = start[keys[kx]] + (at(tx, "14:00") if at(tx, "14:00") is not None else len(tx) - 1)
                ep = O[ie]
                r = run_trade(O, C, ie, ix, stop_px=ep * (1 - sp["stop"]), target_px=ep * (1 + sp["tgt"]))
                if r:
                    recA(nm, p, d, *r)
                    busy[nm][p] = ix
    if n_ % 100 == 0:
        log("A", n_, "/", len(L60))

out = {}
for (nm, p), rows in sorted(R.items()):
    out[f"{nm} p={p}"] = summ(rows); log(nm, p, out[f"{nm} p={p}"])


# ── B: 스윙 반등형 진입 시점 ──
def swing_exit(t_sig, j):
    """신호일 t_sig → 다음 날 시가 진입, 종가가 5일선 위면 다음 날 시가 청산, 최대 15거래일. (청산가, 끝까지 갔는지)"""
    e = t_sig + 1
    for k in range(e, min(e + 15, S.nd)):
        if np.isfinite(S.Cv[k, j]) and np.isfinite(MA5[k, j]) and S.Cv[k, j] > MA5[k, j]:
            return (S.Ov[k + 1, j], True) if k + 1 < S.nd else (S.Cv[k, j], False)
    k = e + 15
    return (S.Ov[k, j], True) if k < S.nd else (S.last_valid[-1, j], False)


def signals(t_lo, t_hi, mode):
    out_ = []
    for t in range(max(t_lo, S.d0), min(t_hi, S.nd - 1)):
        if mode == "picks":
            cand = [(pk["code"], pk["j"], pk["setup"]) for pk in S.picks(t) if pk["setup"] in S.REV and not S.IS_KQ[pk["j"]]]
        else:
            cand = []
            for k_ in S.REV:
                for j in np.flatnonzero(S._SV[k_][t]):
                    if not S.IS_KQ[j]:
                        cand.append((S.cols[j], j, k_))
        seen = set()
        for code, j, k_ in cand:
            if code not in seen:
                seen.add(code); out_.append((t, code, j, k_))
    return out_


def harm(a, b):
    return 2 / (1 / a + 1 / b)


def paired(iv, mode):
    Lx = D.load(iv); Lx.pop(D.ETF, None)
    dd_all = {}
    first = min(min(x.index) for x in Lx.values()).normalize()
    t_lo = int(np.searchsorted(S.idx, first)) - 1
    sig = signals(t_lo, S.nd, mode)
    RB, fills = {}, {}
    for t, code, j, k_ in sig:
        if code not in Lx or t + 1 >= S.nd:
            continue
        if code not in dd_all:
            dd_all[code] = days(Lx[code], 10 if iv == "5m" else 5)
        de = S.idx[t + 1]
        if de not in dd_all[code]:
            continue
        tt, o, h, l, c, v, _ = dd_all[code][de]
        if at(tt, "09:00") != 0:
            continue
        op = o[0]
        if not np.isfinite(S.Ov[t + 1, j]) or abs(S.Ov[t + 1, j] / op - 1) > .03:
            continue                                   # 일봉·분봉 가격 기준이 다르면 제외(액면분할 등)
        xp, done = swing_exit(t, j)
        if not np.isfinite(xp):
            continue
        i11 = at(tt, "11:00")
        base_n = xp / op - 1 - D.cost(op, xp)
        alts = {}
        for p in (.01, .02):                            # B1 지정가
            lim = float(np.floor(op * (1 - p) / D.tick(op * (1 - p))) * D.tick(op * (1 - p)))
            win = [k for k in range(len(tt)) if ("09:05" if iv == "5m" else "09:00") <= tt[k] < "11:00"]
            hit = any(l[k] <= lim - D.tick(lim) for k in win)
            fills.setdefault(("B1 시가 대비 할인 지정가", p), []).append(hit)
            if hit:
                alts[("B1 시가 대비 할인 지정가", p)] = lim
            elif i11 is not None:
                alts[("B1 시가 대비 할인 지정가", p)] = o[i11]
        if iv == "5m":
            for p in (.01, .02):                        # B2 하락 진정 확인
                px_ = None
                for k in range(len(tt) - 1):
                    if not ("09:10" <= tt[k] <= "10:50") or k < 2:
                        continue
                    if l[:k + 1].min() <= op * (1 - p) and c[k] > max(h[k - 2], h[k - 1]):
                        px_ = o[k + 1]; break
                hit = px_ is not None
                fills.setdefault(("B2 오전 하락 진정 확인", p), []).append(hit)
                if hit:
                    alts[("B2 오전 하락 진정 확인", p)] = px_
                elif i11 is not None:
                    alts[("B2 오전 하락 진정 확인", p)] = o[i11]
        else:
            for p in (11, 14):                          # B3 분할
                ip = at(tt, f"{p}:00")
                if ip is not None:
                    alts[("B3 09시 절반 + p시 절반", p)] = harm(op, o[ip])
        for key, ap in alts.items():
            alt_n = xp / ap - 1 - D.cost(ap, xp)
            RB.setdefault(key, []).append((de, alt_n - base_n, base_n, alt_n, done, k_))
    res = {}
    for key, rows in sorted(RB.items()):
        df = pd.DataFrame(rows, columns=["d", "diff", "base", "alt", "done", "setup"])
        daily = df.groupby("d")["diff"].mean()
        t_ = float(daily.mean() / (daily.std() / np.sqrt(len(daily)))) if len(daily) > 2 and daily.std() > 0 else None
        dd = sorted(df.d.unique()); half = dd[len(dd) // 2]
        res[f"{key[0]} p={key[1]} ({iv}, {mode})"] = {
            "n": int(len(df)), "days": int(len(dd)), "base_net": round(float(df.base.mean()) * 100, 3), "alt_net": round(float(df.alt.mean()) * 100, 3),
            "diff": round(float(df["diff"].mean()) * 100, 3), "better": round(float((df["diff"] > 0).mean()) * 100, 1),
            "h1": round(float(df[df.d < half]["diff"].mean()) * 100, 3), "h2": round(float(df[df.d >= half]["diff"].mean()) * 100, 3),
            "daily_t": round(t_, 2) if t_ is not None else None,
            "fill": round(float(np.mean(fills[key])) * 100, 1) if key in fills else None,
            "open_marked": int((~df.done).sum()), "from": str(pd.Timestamp(dd[0]).date()), "to": str(pd.Timestamp(dd[-1]).date())}
        log(key, res[f"{key[0]} p={key[1]} ({iv}, {mode})"])
    return res


for iv in ("5m", "60m"):
    for mode in ("picks", "raw"):
        try:
            out.update(paired(iv, mode))
        except Exception as e:
            log("B 실패", iv, mode, repr(e)[:300])
json.dump(out, open(OUT / "intraday2.json", "w"), ensure_ascii=False, indent=1)
log("끝")
