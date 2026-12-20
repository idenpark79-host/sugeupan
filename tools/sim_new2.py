"""3차-2: 데이터 정제 후 재검증 + 지금 규칙 자체를 고치는 미검토 방법 2가지. 설계 Claude, 20년(2007~2026) 상장폐지 포함.
3차-1에서 저변동성(60일)이 2007~16 연 -7.6%·낙폭 -69%, 모멘텀이 연 -30% 등 현실과 맞지 않는 값이 나와 원인을 막는다:
- 정제: 가격제한폭(2015-06-15 전 ±15%, 이후 ±30%)을 넘는 하루 변동, '-25% 뒤 +25%' 같은 단발 오류는 수익 0으로 처리(액면분할·감자 미반영 등)
- 고를 때: 그날 거래가 있고 최근 60일 중 57일 이상 거래, 최근 250일 안에 위 오류가 없는 종목만(거래정지·관리 종목 배제)
채택 기준(3차-1과 같음, 결과 보기 전 고정): 두 반쪽(2007~16, 2017~26) 모두 연수익·샤프가 지금 규칙보다 높고 20년 낙폭 -20%보다 얕을 것,
 파라미터가 2값인 후보는 두 값 모두 통과해야 함.
후보
- R 정제한 팩터 소매(F1 저변동성 60·250, F3 고배당 전체·저변동 절반, F4 저PBR+저변동 60·250, F5 모멘텀 6·12) — 필터 없음/200일선, 비중 30·50%
- Q 반등형 신호에 재무 거르개: Q1 흑자(PER>0) · Q2 흑자+배당 · Q3 PBR 중앙값 이하 · Q4 250일 변동성 중앙값 이하 (지난달 말 재무 기준)
- P 지수 ETF 대신 팩터 바스켓 보유: 지금 규칙이 KODEX 200을 들고 있는 기간에만 그 몫을 팩터 바스켓으로(전환 비용 0.25%)
결과: research/newmethods2.json"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim20 as S

t0 = time.time()
log = lambda *a: print(f"[new2 {time.time() - t0:6.0f}s]", *a, flush=True)
nd, d0, d1, idx = S.nd, S.d0, S.d1, S.idx
Cv, Ov, LV = S.Cv, S.Ov, S.last_valid
Vv = S.P["V"].values.astype(float)
amt20 = S.amt20
nc = len(S.cols)
MS = [t for t in range(d0, d1 + 1) if idx[t].month != idx[t - 1].month]
MSS = set(MS)
a_h, b_h = S.seg(*S.HOLD)
a_d, b_d = S.seg(*S.DESIGN)
Z = np.zeros(nd)
OUT = {}

# ── 정제 ──
lim = np.where(idx < pd.Timestamp("2015-06-15"), .15, .30)[:, None] + .01
rl = np.vstack([np.zeros(nc), LV[1:] / LV[:-1] - 1])
rl = np.where(np.isfinite(rl), rl, 0.0)
bad = (np.abs(rl) > lim) | S._bad
CLV = np.cumprod(1 + np.where(bad, 0.0, rl), axis=0) * np.where(np.isfinite(LV[0]), LV[0], 1.0)
CLV = np.where(np.isfinite(LV), CLV, np.nan)
gap = Ov / LV
CO = np.where(np.isfinite(gap) & (np.abs(gap - 1) <= lim), CLV * gap, CLV)
bad250 = pd.DataFrame(bad.astype(float)).rolling(250, min_periods=1).max().values > 0
trad60 = pd.DataFrame((Vv > 0).astype(float)).rolling(60, min_periods=60).sum().values
OUT["clean"] = {"bad_days": int(bad.sum()), "bad_stocks": int(bad.any(0).sum())}
log("정제", OUT["clean"])

FIXED = {"no_stop_rev": True, "stop_k": 1.5, "limit": .01, "mkt": "KOSPI", "fam": "rev", "per": .07, "slots": 5, "rev_stop": .35, "hmax_rev": 15,
         "cash_yield": True, "park": True, "park_breadth": True, "day": .30}
for t in range(d0 - 1, d1 + 1):
    S.picks(t)
eq_cur, inv_cur, etf_cur, tr_cur = S.run(FIXED)
r_cur = np.nan_to_num(np.r_[0, eq_cur[1:] / eq_cur[:-1] - 1])


def M(eq):
    return {h: S.metrics(eq, Z, Z, pd.DataFrame(), a, b) for h, (a, b) in (("all", (d0, d1)), ("hold", (a_h, b_h)), ("design", (a_d, b_d)))}


def wins(eq):
    n = 0
    for y in range(idx[d0].year, idx[d1].year + 1):
        a, b = S.seg(f"{y}-01-01", f"{y}-12-31")
        n += (eq[b] / eq[a - 1]) >= (S.K[b] / S.K[a - 1])
    return int(n)


M_CUR = M(eq_cur)
OUT["now"] = {"m": M_CUR, "wins": wins(eq_cur)}
log("지금 규칙", M_CUR["all"]["cagr"], M_CUR["all"]["mdd"], M_CUR["all"]["sharpe"], M_CUR["hold"]["cagr"], M_CUR["design"]["cagr"])


def passes(m):
    return bool(m["hold"]["cagr"] > M_CUR["hold"]["cagr"] and m["design"]["cagr"] > M_CUR["design"]["cagr"]
                and (m["hold"]["sharpe"] or -9) > M_CUR["hold"]["sharpe"] and (m["design"]["sharpe"] or -9) > M_CUR["design"]["sharpe"]
                and m["all"]["mdd"] > -20)


def brief(m):
    return {h: [m[h]["cagr"], m[h]["mdd"], m[h]["sharpe"]] for h in ("all", "hold", "design")}


def mix(r_b, w):
    Ea, Eb = 1 - w, w
    eq = np.full(nd, np.nan); eq[d0 - 1] = 1.0
    for t in range(d0, d1 + 1):
        if t in MSS and t > d0:
            tot = Ea + Eb; tot -= abs(Eb - w * tot) * .001
            Ea, Eb = (1 - w) * tot, w * tot
        Ea *= 1 + r_cur[t]; Eb *= 1 + r_b[t]
        eq[t] = Ea + Eb
    return eq


def basket(sel_fn):
    eq = np.full(nd, np.nan); eq[d0 - 1] = 1.0
    cash, h = 1.0, {}
    for t in range(d0, d1 + 1):
        cash *= 1 + S.CASH_D[t]
        if t in MSS:
            opx = {}
            for j in list(h):
                o = CO[t, j] if np.isfinite(CO[t, j]) else CLV[t - 1, j]
                h[j] *= o / CLV[t - 1, j]; opx[j] = o
            J = sel_fn(t - 1); Js = set(J)
            for j in list(h):
                if j not in Js:
                    cash += h.pop(j) * (1 - S.SELL_T[t])
            tot = cash + sum(h.values())
            new = [j for j in J if j not in h and np.isfinite(CO[t, j]) and not S.LOCK_UP[t, j]]
            if J and new:
                per = min(tot / len(J), cash / len(new))
                for j in new:
                    h[j] = per * (1 - S.BUY_C); cash -= per; opx[j] = CO[t, j]
            for j in h:
                h[j] *= CLV[t, j] / opx[j]
        else:
            for j in h:
                h[j] *= CLV[t, j] / CLV[t - 1, j]
        eq[t] = cash + sum(h.values())
    return eq


Rr = pd.DataFrame(np.where(bad, 0.0, rl))
VOL = {60: Rr.rolling(60, min_periods=55).std().values, 250: Rr.rolling(250, min_periods=220).std().values}
del Rr
Kma200 = pd.Series(S.K).rolling(200).mean().values


def univ(ts, n=400):
    ok = np.isfinite(Cv[ts]) & (Cv[ts] >= 1000) & np.isfinite(amt20[ts]) & np.isfinite(Cv[max(ts - 250, 0)])
    ok &= (Vv[ts] > 0) & (np.nan_to_num(trad60[ts]) >= 57) & ~bad250[ts]
    c = np.flatnonzero(ok)
    return c[np.argsort(-amt20[ts, c])][:n]


def topn(c, score, n=20, asc=True):
    m = np.isfinite(score)
    c, score = c[m], score[m]
    return list(c[np.argsort(score if asc else -score)][:n])


# 재무(3차-1에서 받아 둔 월말 스냅샷)
FD = S.universe.CACHE / "fund"
FJ = {}
for ts in [t - 1 for t in MS]:
    f = FD / f"{idx[ts].strftime('%Y%m%d')}.pkl"
    if not f.exists():
        continue
    df = pd.read_pickle(f); df.index = [str(x).zfill(6) for x in df.index]
    arr = {c: np.full(nc, np.nan) for c in ("PBR", "PER", "DIV")}
    for c in arr:
        if c in df.columns:
            s = pd.to_numeric(df[c], errors="coerce")
            jj = np.array([S.j_of.get(x, -1) for x in s.index]); m = jj >= 0
            arr[c][jj[m]] = s.values[m]
    FJ[ts] = arr
log("재무 스냅샷", len(FJ), "/", len(MS))
NAN = np.full(nc, np.nan)


def F(kind, prm, filt):
    def sel(ts):
        if filt == "ma200" and not (np.isfinite(Kma200[ts]) and S.K[ts] > Kma200[ts]):
            return []
        c = univ(ts)
        if kind == "F1":
            return topn(c, VOL[prm][ts, c])
        if kind == "F5":
            lb = 21 * prm
            return topn(c, CLV[ts - 21, c] / CLV[ts - lb, c] - 1, asc=False)
        fj = FJ.get(ts)
        if fj is None:
            return []
        pbr, per, div = fj["PBR"][c], fj["PER"][c], fj["DIV"][c]
        if kind == "F3":
            m = div > 0
            if prm == "lowvol":
                v = VOL[250][ts, c]; m &= v <= np.nanmedian(v)
            return topn(c[m], div[m], asc=False)
        if kind == "F4":
            m = (pbr > 0) & np.isfinite(VOL[prm][ts, c]); cc = c[m]
            return topn(cc, pd.Series(pbr[m]).rank().values + pd.Series(VOL[prm][ts, cc]).rank().values)
        return []
    return sel


# ── R: 정제한 팩터 소매 ──
SPEC = {"F1 저변동성": ("F1", (60, 250)), "F3 고배당": ("F3", ("all", "lowvol")), "F4 저PBR+저변동": ("F4", (60, 250)), "F5 모멘텀": ("F5", (6, 12))}
RB = {}
OUT["R"] = {}
for nm, (kind, prms) in SPEC.items():
    for filt in ("none", "ma200"):
        for prm in prms:
            key = f"{nm} p={prm} 필터={filt}"
            eq = basket(F(kind, prm, filt))
            r = np.nan_to_num(np.r_[0, eq[1:] / eq[:-1] - 1]); RB[key] = r
            res = {"alone": brief(M(eq)), "corr": round(float(np.corrcoef(r[d0:d1 + 1], r_cur[d0:d1 + 1])[0, 1]), 2)}
            for w in (.3, .5):
                e = mix(r, w); m = M(e)
                res[str(w)] = {**brief(m), "wins": wins(e), "pass": passes(m)}
            OUT["R"][key] = res
            log(key, "단독", res["alone"]["all"], "반쪽", res["alone"]["hold"][0], res["alone"]["design"][0], "| 30%", res["0.3"]["all"], res["0.3"]["pass"],
                "| 50%", res["0.5"]["all"], res["0.5"]["pass"])

# ── Q: 반등형 신호에 재무 거르개 ──
month_ts = np.full(nd, -1)
for t in range(d0, d1 + 1):
    month_ts[t] = max([m - 1 for m in MS if m <= t], default=-1)
SV0 = {k: v.copy() for k, v in S._SV.items()}
liq_now = amt20 >= 3e9


def qmask(kind):
    Mk = np.ones((nd, nc), bool)
    for t in range(d0 - 1, d1 + 1):
        ts = month_ts[t] if t >= d0 else month_ts[d0]
        fj = FJ.get(ts)
        if kind == "Q4":
            v = VOL[250][t]; ref = np.nanmedian(np.where(liq_now[t], v, np.nan))
            Mk[t] = np.nan_to_num(v, nan=9) <= ref
            continue
        if fj is None:
            continue
        per, div, pbr = fj["PER"], fj["DIV"], fj["PBR"]
        if kind == "Q1":
            Mk[t] = np.nan_to_num(per) > 0
        elif kind == "Q2":
            Mk[t] = (np.nan_to_num(per) > 0) & (np.nan_to_num(div) > 0)
        elif kind == "Q3":
            p_ = np.where(np.nan_to_num(pbr) > 0, pbr, np.nan)
            Mk[t] = np.nan_to_num(p_, nan=99) <= np.nanmedian(p_)
    return Mk


OUT["Q"] = {}
for kind, nm in (("Q1", "흑자만"), ("Q2", "흑자+배당"), ("Q3", "PBR 중앙값 이하"), ("Q4", "250일 변동성 중앙값 이하")):
    try:
        Mk = qmask(kind)
        for k in S._SV:
            S._SV[k] = SV0[k] & Mk
        S._PICKS.clear()
        eqs, invs, etfs, tr = S.run(FIXED)
        m = M(eqs)
        OUT["Q"][f"{kind} {nm}"] = {**brief(m), "wins": wins(eqs), "pass": passes(m), "trades": int(len(tr)),
                                    "avg": round(float(tr.ret.mean()) * 100, 2) if len(tr) else None, "win": round(float((tr.ret > 0).mean()) * 100, 1) if len(tr) else None}
        log(kind, nm, OUT["Q"][f"{kind} {nm}"])
    except Exception as e:
        log("Q 실패", kind, repr(e)[:200])
for k in S._SV:
    S._SV[k] = SV0[k]
S._PICKS.clear()
OUT["now"]["trades"] = int(len(tr_cur)); OUT["now"]["avg"] = round(float(tr_cur.ret.mean()) * 100, 2); OUT["now"]["win"] = round(float((tr_cur.ret > 0).mean()) * 100, 1)

# ── P: KODEX 200 몫을 팩터 바스켓으로 ──
w_etf = np.r_[0, np.nan_to_num(etf_cur[:-1] / eq_cur[:-1])]
OUT["P"] = {}
for nm, (kind, prms) in SPEC.items():
    for prm in prms:
        key = f"{nm} p={prm} 필터=none"
        r_f = RB[key]
        r = r_cur + w_etf * (r_f - (S.kret - S.ETF_FEE))
        r = r - np.abs(np.r_[0, np.diff(w_etf)]) * .0025
        eq = np.full(nd, np.nan); eq[d0 - 1] = 1.0; eq[d0:] = np.cumprod(1 + r[d0:])
        m = M(eq)
        OUT["P"][f"{nm} p={prm}"] = {**brief(m), "wins": wins(eq), "pass": passes(m)}
        log("P", nm, prm, OUT["P"][f"{nm} p={prm}"])
OUT["etf_share"] = round(float(np.mean(w_etf[d0:d1 + 1])) * 100, 1)

# 판정: 2값 후보는 두 값 모두 통과
passed = []
for nm, (kind, prms) in SPEC.items():
    for filt in ("none", "ma200"):
        for w in ("0.3", "0.5"):
            if all(OUT["R"][f"{nm} p={p} 필터={filt}"][w]["pass"] for p in prms):
                passed.append(f"R {nm} {filt} {w}")
    if all(OUT["P"][f"{nm} p={p}"]["pass"] for p in prms):
        passed.append(f"P {nm}")
passed += [f"Q {k}" for k, v in OUT["Q"].items() if v["pass"]]
OUT["passed"] = passed
log("통과", passed)
json.dump(OUT, open(S.OUT / "newmethods2.json", "w"), ensure_ascii=False, indent=1, default=str)
log("끝")
