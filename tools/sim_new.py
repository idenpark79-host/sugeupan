"""3차: 지금까지 검토하지 않은 방법 — 20년(2007~2026), 상장폐지 662종목 포함 패널, 매매 비용·연도별 거래세 반영.
설계: Claude (ChatGPT 앱 연결이 끊겨 단독 설계). 채택 기준은 결과를 보기 전에 아래처럼 고정.

채택 기준
- 각 후보(소매)를 지금 운영 규칙과 월초 재조정으로 섞는다(후보 비중 w = 30%, 50%, 재조정 이동액의 0.1% 비용).
- 같은 필터·같은 비중에서 후보의 파라미터 두 값이 '모두' 다음을 만족하면 통과:
  ① 2007~16과 2017~26 두 반쪽 모두 연수익률과 샤프가 지금 규칙보다 높다  ② 20년 최대 낙폭이 -20%보다 얕다
- 통과가 여럿이면 '두 반쪽 샤프 개선 중 작은 쪽'이 큰 순. 통과한 후보끼리 합친 안도 같은 기준으로 확인.

후보
- N1 거래량 동반 20일 고점 돌파 단기(분봉 2차 A2의 20년 일봉 판, 종가 매수·다음 날 시가 매수 두 방식): 거래 단위 성적 + 10슬롯 소매
- F1 저변동성(60·250일) · F2 저PBR(전체·흑자만) · F3 고배당(전체·저변동 절반 안에서) · F4 저PBR+저변동 합산(60·250일)
  · F5 모멘텀(6·12개월, 최근 1개월 제외): 매달 첫 거래일 시가 재조정, 그날 기준 거래대금 상위 400 중 20종목, 필터 없음/코스피 200일선 위에서만
- E1 섹터 ETF 순환(매도 거래세 없음): 국내 업종·테마 KODEX·TIGER, 3·6개월 수익 상위 2개, 200일선 위·거래대금 10억 이상만, 나머지 CD
- Y1 연말 배당: 10월 말 배당수익률 상위 20(코스피, 유동성 상위 400), 11월 첫 거래일 시가 매수 → 12월 끝에서 3번째 거래일 종가 매도, 그 밖의 기간은 지금 규칙
결과: research/newmethods.json"""
from __future__ import annotations
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim20 as S

t0 = time.time()
log = lambda *a: print(f"[new {time.time() - t0:6.0f}s]", *a, flush=True)
nd, d0, d1 = S.nd, S.d0, S.d1
Cv, Ov, Hv, Lv, LV = S.Cv, S.Ov, S.Hv, S.Lv, S.last_valid
Vv = S.P["V"].values.astype(float)
amt20 = S.amt20
idx = S.idx
MS = [t for t in range(d0, d1 + 1) if idx[t].month != idx[t - 1].month]
MSS = set(MS)
a_h, b_h = S.seg(*S.HOLD)
a_d, b_d = S.seg(*S.DESIGN)
Z = np.zeros(nd)
OUT = {}

# ── 지금 운영 규칙 ──
FIXED = {"no_stop_rev": True, "stop_k": 1.5, "limit": .01, "mkt": "KOSPI", "fam": "rev", "per": .07, "slots": 5, "rev_stop": .35, "hmax_rev": 15,
         "cash_yield": True, "park": True, "park_breadth": True, "day": .30}
for t in range(d0 - 1, d1 + 1):
    S.picks(t)
eq_cur = S.run(FIXED)[0]
r_cur = np.r_[0, eq_cur[1:] / eq_cur[:-1] - 1]
r_cur = np.nan_to_num(r_cur)
log("지금 규칙", S.metrics(eq_cur, Z, Z, pd.DataFrame(), d0, d1))


def M(eq):
    return {h: S.metrics(eq, Z, Z, pd.DataFrame(), a, b) for h, (a, b) in (("all", (d0, d1)), ("hold", (a_h, b_h)), ("design", (a_d, b_d)))}


def yrs(eq):
    out = {}
    for y in range(idx[d0].year, idx[d1].year + 1):
        a, b = S.seg(f"{y}-01-01", f"{y}-12-31")
        out[y] = (round((eq[b] / eq[a - 1] - 1) * 100, 1), round((S.K[b] / S.K[a - 1] - 1) * 100, 1))
    return out


def mix(r_b, w, r_a=None):
    r_a = r_cur if r_a is None else r_a
    Ea, Eb = 1 - w, w
    eq = np.full(nd, np.nan); eq[d0 - 1] = 1.0
    for t in range(d0, d1 + 1):
        if t in MSS and t > d0:
            tot = Ea + Eb
            tot -= abs(Eb - w * tot) * .001
            Ea, Eb = (1 - w) * tot, w * tot
        Ea *= 1 + r_a[t]; Eb *= 1 + r_b[t]
        eq[t] = Ea + Eb
    return eq


M_CUR = M(eq_cur)
Y_CUR = yrs(eq_cur)
OUT["now"] = {"m": M_CUR, "wins": sum(a >= b for a, b in Y_CUR.values())}


# ── 공통 바스켓 엔진(월초 시가 재조정, 유지 종목은 그대로, 빠진 자리만 교체) ──
def basket(sel_fn, O_=Ov, LV_=LV, sellc=None, buyc=S.BUY_C, fee=0.0, lockup=S.LOCK_UP, reb=MS):
    sellc = S.SELL_T if sellc is None else sellc
    rebs = set(reb)
    eq = np.full(nd, np.nan); eq[d0 - 1] = 1.0
    cash, h = 1.0, {}
    for t in range(d0, d1 + 1):
        cash *= 1 + S.CASH_D[t]
        if t in rebs:
            opx = {}
            for j in list(h):
                o = O_[t, j] if np.isfinite(O_[t, j]) else LV_[t - 1, j]
                h[j] *= o / LV_[t - 1, j]; opx[j] = o
            J = [j for j in sel_fn(t - 1)]
            Js = set(J)
            for j in list(h):
                if j not in Js:
                    cash += h.pop(j) * (1 - sellc[t])
            tot = cash + sum(h.values())
            new = [j for j in J if j not in h and np.isfinite(O_[t, j]) and not (lockup is not None and lockup[t, j])]
            if J and new:
                per = min(tot / len(J), cash / len(new))
                for j in new:
                    h[j] = per * (1 - buyc); cash -= per; opx[j] = O_[t, j]
            for j in h:
                h[j] *= LV_[t, j] / opx[j] * (1 - fee)
        else:
            for j in h:
                h[j] *= LV_[t, j] / LV_[t - 1, j] * (1 - fee)
        eq[t] = cash + sum(h.values())
    return eq


def report(name, eq_s, params_key):
    r_s = np.nan_to_num(np.r_[0, eq_s[1:] / eq_s[:-1] - 1])
    res = {"alone": M(eq_s), "corr": round(float(np.corrcoef(r_s[d0:d1 + 1], r_cur[d0:d1 + 1])[0, 1]), 2), "mix": {}}
    for w in (.3, .5):
        e = mix(r_s, w)
        m = M(e); y = yrs(e)
        ok = (m["hold"]["cagr"] > M_CUR["hold"]["cagr"] and m["design"]["cagr"] > M_CUR["design"]["cagr"]
              and (m["hold"]["sharpe"] or -9) > M_CUR["hold"]["sharpe"] and (m["design"]["sharpe"] or -9) > M_CUR["design"]["sharpe"]
              and m["all"]["mdd"] > -20)
        res["mix"][str(w)] = {"m": m, "wins": sum(a >= b for a, b in y.values()), "pass": bool(ok),
                              "sh_gain": round(min(m["hold"]["sharpe"] - M_CUR["hold"]["sharpe"], m["design"]["sharpe"] - M_CUR["design"]["sharpe"]), 3)}
    OUT.setdefault("cand", {})[name] = res
    a = res["alone"]["all"]
    log(name, "단독", a["cagr"], a["mdd"], a["sharpe"], "상관", res["corr"], "| 30%", res["mix"]["0.3"]["m"]["all"]["cagr"], res["mix"]["0.3"]["m"]["all"]["mdd"],
        res["mix"]["0.3"]["pass"], "| 50%", res["mix"]["0.5"]["m"]["all"]["cagr"], res["mix"]["0.5"]["m"]["all"]["mdd"], res["mix"]["0.5"]["pass"])
    return r_s


# ── 시점 기준 유니버스·지표 ──
Rr = pd.DataFrame(Cv).pct_change(fill_method=None)
VOL = {60: Rr.rolling(60, min_periods=50).std().values, 250: Rr.rolling(250, min_periods=200).std().values}
del Rr
Kma200 = pd.Series(S.K).rolling(200).mean().values


def univ(ts, n=400, kospi=False):
    ok = np.isfinite(Cv[ts]) & (Cv[ts] >= 1000) & np.isfinite(amt20[ts]) & (np.arange(len(S.cols)) >= 0)
    ok &= np.isfinite(Cv[max(ts - 250, 0)])
    if kospi:
        ok &= ~S.IS_KQ
    c = np.flatnonzero(ok)
    return c[np.argsort(-amt20[ts, c])][:n]


def on_filter(ts, f):
    return f == "none" or (np.isfinite(Kma200[ts]) and S.K[ts] > Kma200[ts])


def topn(c, score, n=20, asc=True):
    m = np.isfinite(score)
    c, score = c[m], score[m]
    return list(c[np.argsort(score if asc else -score)][:n])


# ── 재무 스냅샷(KRX, 월말) ──
FD = S.universe.CACHE / "fund"
FD.mkdir(parents=True, exist_ok=True)
FUND = {}


def fund_one(ts):
    ds = idx[ts].strftime("%Y%m%d")
    f = FD / f"{ds}.pkl"
    if f.exists():
        return ts, pd.read_pickle(f)
    k = S.src.k
    for a in range(3):
        try:
            try:
                df = k.get_market_fundamental(ds, market="ALL")
            except Exception:
                df = pd.concat([k.get_market_fundamental(ds, market=m_) for m_ in ("KOSPI", "KOSDAQ")])
            if df is not None and len(df) > 100:
                df.to_pickle(f)
                return ts, df
        except Exception as e:
            log("재무 실패", ds, a, str(e)[:80]); time.sleep(5)
    return ts, None


try:
    tf = time.time()
    with ThreadPoolExecutor(max_workers=4) as ex:
        for i, (ts, df) in enumerate(ex.map(fund_one, [t - 1 for t in MS])):
            if df is not None:
                FUND[ts] = df
            if i % 40 == 0:
                log("재무", i, "/", len(MS), "받음", len(FUND))
            if time.time() - tf > 5400:
                break
except Exception as e:
    log("재무 전체 실패", str(e)[:200])
log("재무 스냅샷", len(FUND), "/", len(MS))
OUT["fund_months"] = len(FUND)
FJ = {}
for ts, df in FUND.items():
    df = df.copy(); df.index = [str(x).zfill(6) for x in df.index]
    arr = {c: np.full(len(S.cols), np.nan) for c in ("PBR", "PER", "DIV")}
    for c in arr:
        if c in df.columns:
            s = pd.to_numeric(df[c], errors="coerce")
            for code, v in s.items():
                j = S.j_of.get(code)
                if j is not None:
                    arr[c][j] = v
    FJ[ts] = arr


def fsel(ts, key):
    return FJ.get(ts, {}).get(key, np.full(len(S.cols), np.nan))


def F(kind, prm, filt):
    def sel(ts):
        if not on_filter(ts, filt):
            return []
        c = univ(ts)
        if kind == "F1":
            return topn(c, VOL[prm][ts, c])
        if kind == "F5":
            lb = 21 * prm
            sc = Cv[ts - 21, c] / Cv[ts - lb, c] - 1 if ts - lb >= 0 else np.full(len(c), np.nan)
            return topn(c, sc, asc=False)
        if ts not in FJ:
            return []
        pbr, per, div = fsel(ts, "PBR")[c], fsel(ts, "PER")[c], fsel(ts, "DIV")[c]
        if kind == "F2":
            m = (pbr > 0) & ((per > 0) if prm == "profit" else True)
            return topn(c[m], pbr[m])
        if kind == "F3":
            m = div > 0
            if prm == "lowvol":
                v = VOL[250][ts, c]; m &= v <= np.nanmedian(v)
            return topn(c[m], div[m], asc=False)
        if kind == "F4":
            m = (pbr > 0) & np.isfinite(VOL[prm][ts, c])
            cc = c[m]
            sc = pd.Series(pbr[m]).rank().values + pd.Series(VOL[prm][ts, cc]).rank().values
            return topn(cc, sc)
        return []
    return sel


SPEC = {"F1 저변동성": ("F1", (60, 250)), "F2 저PBR": ("F2", ("all", "profit")), "F3 고배당": ("F3", ("all", "lowvol")),
        "F4 저PBR+저변동": ("F4", (60, 250)), "F5 모멘텀": ("F5", (6, 12))}
R_S = {}
for nm, (kind, prms) in SPEC.items():
    if kind in ("F2", "F3", "F4") and len(FJ) < len(MS) * .8:
        log(nm, "재무 데이터 부족으로 건너뜀"); continue
    for filt in ("none", "ma200"):
        for prm in prms:
            key = f"{nm} p={prm} 필터={filt}"
            try:
                R_S[key] = report(key, basket(F(kind, prm, filt)), key)
            except Exception as e:
                log("실패", key, repr(e)[:200])

# ── Y1 연말 배당 ──
try:
    if len(FJ) >= len(MS) * .8:
        for w_ in (None,):
            eq = np.full(nd, np.nan); eq[d0 - 1] = 1.0
            r_y = r_cur.copy()
            for y in range(idx[d0].year, idx[d1].year + 1):
                nov = [t for t in MS if idx[t].year == y and idx[t].month == 11]
                dec = [t for t in range(d0, d1 + 1) if idx[t].year == y and idx[t].month == 12]
                if not nov or len(dec) < 5:
                    continue
                ta, tb = nov[0], dec[-3]
                c = univ(ta - 1, kospi=True)
                J = [j for j in topn(c[fsel(ta - 1, "DIV")[c] > 0], fsel(ta - 1, "DIV")[c][fsel(ta - 1, "DIV")[c] > 0], asc=False) if np.isfinite(Ov[ta, j])]
                if not J:
                    continue
                vals = np.ones(len(J)) / len(J) * (1 - S.BUY_C)
                prev = 1.0
                for t in range(ta, tb + 1):
                    base = Ov[ta, J] if t == ta else LV[t - 1, J]
                    vals = vals * LV[t, J] / base
                    cur = vals.sum() * ((1 - S.SELL_T[t]) if t == tb else 1)
                    r_y[t] = cur / prev - 1; prev = cur
            eq_y = np.full(nd, np.nan); eq_y[d0 - 1] = 1.0; eq_y[d0:] = np.cumprod(1 + r_y[d0:])
            R_S["Y1 연말 배당"] = report("Y1 연말 배당", eq_y, "Y1")
except Exception as e:
    log("Y1 실패", repr(e)[:300])

# ── E1 섹터 ETF 순환 ──
try:
    import FinanceDataReader as fdr
    el = fdr.StockListing("ETF/KR")
    log("ETF 목록", len(el), list(el.columns)[:12])
    nm_ = el["Name"].astype(str)
    m = nm_.str.match(r"^(KODEX|TIGER) ") & ~nm_.str.contains("레버리지|인버스|선물|합성|미국|중국|차이나|일본|인도|베트남|유럽|글로벌|채권|국고채|국채|골드|금현물|원유|달러|엔화|커버드|TR|액티브|200|코스피|코스닥|KRX300|MSCI|나스닥|S&P|단기|머니|CD|KOFR|혼합|TDF|리츠")
    if "Category" in el.columns:
        m &= el["Category"].astype(str).isin(["2"])
    syms = list(el[m]["Symbol"].astype(str))
    log("섹터·테마 ETF 후보", len(syms))
    EC, EO, EA = {}, {}, {}

    def ef(sym):
        try:
            x = fdr.DataReader(sym, "2005-01-01")
            return sym, x if x is not None and len(x) > 260 else None
        except Exception:
            return sym, None
    with ThreadPoolExecutor(max_workers=6) as ex:
        for sym, x in ex.map(ef, syms):
            if x is not None:
                x = x[~x.index.duplicated()].reindex(idx)
                EC[sym] = x["Close"].where(x["Close"] > 0); EO[sym] = x["Open"].where(x["Open"] > 0)
                EA[sym] = (x["Close"] * x["Volume"]).rolling(20, min_periods=15).mean()
    es = sorted(EC)
    log("섹터 ETF 시세", len(es), "· 2010년 전 상장", sum(EC[s].first_valid_index() is not None and EC[s].first_valid_index() < pd.Timestamp("2010-01-01") for s in es))
    if es:
        ECv = pd.DataFrame(EC)[es].values; EOv = pd.DataFrame(EO)[es].values; EAv = pd.DataFrame(EA)[es].values
        ELV = pd.DataFrame(ECv).ffill().values
        EMA = pd.DataFrame(ECv).rolling(200, min_periods=200).mean().values
        names_e = dict(zip(el.Symbol.astype(str), el.Name))

        def esel(lb):
            def sel(ts):
                ok = np.isfinite(ECv[ts]) & np.isfinite(EMA[ts]) & (ECv[ts] > EMA[ts]) & (np.nan_to_num(EAv[ts]) >= 1e9)
                if ts - lb < 0:
                    return []
                sc = ECv[ts] / ECv[ts - lb] - 1
                c = np.flatnonzero(ok & np.isfinite(sc))
                J = list(c[np.argsort(-sc[c])][:2])
                return J + [None] * (2 - len(J))
            return sel

        for lb_m in (3, 6):
            selfn = esel(21 * lb_m)
            # None 자리는 현금(CD)으로: 엔진은 J 길이로 나누므로 빈자리를 현금으로 둔다
            def sel2(ts, f=selfn):
                J = f(ts)
                return [j for j in J if j is not None], len(J)
            eq = np.full(nd, np.nan); eq[d0 - 1] = 1.0
            cash, h = 1.0, {}
            for t in range(d0, d1 + 1):
                cash *= 1 + S.CASH_D[t]
                if t in MSS:
                    opx = {}
                    for j in list(h):
                        o = EOv[t, j] if np.isfinite(EOv[t, j]) else ELV[t - 1, j]
                        h[j] *= o / ELV[t - 1, j]; opx[j] = o
                    J, slots = sel2(t - 1)
                    for j in list(h):
                        if j not in J:
                            cash += h.pop(j) * (1 - .0005)
                    tot = cash + sum(h.values())
                    for j in J:
                        if j not in h and np.isfinite(EOv[t, j]):
                            amt = min(tot / 2, cash)
                            h[j] = amt * (1 - .0005); cash -= amt; opx[j] = EOv[t, j]
                    for j in h:
                        h[j] *= ELV[t, j] / opx[j] * (1 - .0045 / 245)
                else:
                    for j in h:
                        h[j] *= ELV[t, j] / ELV[t - 1, j] * (1 - .0045 / 245)
                eq[t] = cash + sum(h.values())
            R_S[f"E1 섹터 ETF 순환 p={lb_m}개월"] = report(f"E1 섹터 ETF 순환 p={lb_m}개월", eq, "E1")
except Exception as e:
    log("E1 실패", repr(e)[:300])

# ── N1 거래량 돌파 단기(거래 단위 + 소매) ──
try:
    H20 = pd.DataFrame(Hv).rolling(20, min_periods=20).max().shift(1).values
    V20 = pd.DataFrame(Vv).rolling(20, min_periods=15).mean().shift(1).values
    lim = np.where(idx < pd.Timestamp("2015-06-15"), .15, .30)
    N1 = {}
    for p in (1.5, 2.0):
        sig = {}
        for t in range(max(d0, 25), d1 - 4):
            with np.errstate(invalid="ignore", divide="ignore"):
                m = (Cv[t] > H20[t]) & (Cv[t] >= .99 * Hv[t]) & (Vv[t] >= p * V20[t]) & (amt20[t] >= 3e9) & (Cv[t] / S.prevC[t] - 1 < lim[t] - .01)
            js = np.flatnonzero(np.nan_to_num(m))
            if len(js):
                sig[t] = js[np.argsort(-(Vv[t, js] / V20[t, js]))]
        for mode in ("close", "open"):
            rows, busy = [], {}
            for t, js in sig.items():
                for j in js:
                    if busy.get(j, -1) >= t:
                        continue
                    if mode == "close":
                        e, ep = t + 1, Cv[t, j]
                    else:
                        if S.LOCK_UP[t + 1, j] or not np.isfinite(Ov[t + 1, j]):
                            continue
                        e, ep = t + 1, Ov[t + 1, j]
                    st, tg = ep * .96, ep * 1.10
                    xp, k_x = None, None
                    for k in range(e, t + 4):
                        o, hh, ll = Ov[k, j], Hv[k, j], Lv[k, j]
                        if not np.isfinite(o):
                            continue
                        first = not (mode == "open" and k == e)
                        if first and o <= st:
                            xp = o
                        elif ll <= st:
                            xp = st
                        elif first and o >= tg:
                            xp = o
                        elif hh >= tg:
                            xp = tg
                        if xp is not None:
                            k_x = k; break
                    if xp is None:
                        k_x = t + 3; xp = LV[k_x, j]
                    g = xp / ep - 1
                    n = xp * (1 - S.SELL_T[k_x]) / (ep * (1 + S.BUY_C)) - 1
                    rows.append((t, idx[t].year, g, n)); busy[j] = k_x
            df = pd.DataFrame(rows, columns=["t", "y", "g", "n"])
            daily = df.groupby("t").n.mean()
            byy = df.groupby("y").n.mean()
            N1[f"p={p} {mode}"] = {"n": int(len(df)), "gross": round(df.g.mean() * 100, 3), "net": round(df.n.mean() * 100, 3), "win": round((df.n > 0).mean() * 100, 1),
                                   "hold": round(df[df.y <= 2016].n.mean() * 100, 3), "design": round(df[df.y >= 2017].n.mean() * 100, 3),
                                   "plus_years": int((byy > 0).sum()), "years": int(len(byy)),
                                   "daily_t": round(float(daily.mean() / (daily.std() / np.sqrt(len(daily)))), 2), "by_year": {int(k): round(v * 100, 2) for k, v in byy.items()}}
            log("N1", p, mode, {k: v for k, v in N1[f"p={p} {mode}"].items() if k != "by_year"})
        # 소매: 종가 매수, 10슬롯 × 10%
        eq = np.full(nd, np.nan); eq[d0 - 1] = 1.0
        cash, pos = 1.0, []
        for t in range(d0, d1 + 1):
            cash *= 1 + S.CASH_D[t]
            keep = []
            for ps in pos:
                j = ps["j"]; o, hh, ll = Ov[t, j], Hv[t, j], Lv[t, j]
                xp = None
                if np.isfinite(o):
                    if o <= ps["st"]: xp = o
                    elif ll <= ps["st"]: xp = ps["st"]
                    elif o >= ps["tg"]: xp = o
                    elif hh >= ps["tg"]: xp = ps["tg"]
                if xp is None and t >= ps["tx"]:
                    xp = LV[t, j]
                if xp is not None:
                    cash += ps["q"] * xp * (1 - S.SELL_T[t])
                else:
                    keep.append(ps)
            pos = keep
            eqv = cash + sum(ps["q"] * LV[t, ps["j"]] for ps in pos)
            held = {ps["j"] for ps in pos}
            for j in sig.get(t, []):
                if len(pos) >= 10:
                    break
                if j in held:
                    continue
                amt = min(eqv * .10, cash)
                if amt < eqv * .02:
                    break
                ep = Cv[t, j]
                pos.append({"j": j, "q": amt * (1 - S.BUY_C) / ep, "st": ep * .96, "tg": ep * 1.10, "tx": t + 3})
                cash -= amt
            eq[t] = cash + sum(ps["q"] * LV[t, ps["j"]] for ps in pos)
        R_S[f"N1 거래량 돌파 단기 p={p}"] = report(f"N1 거래량 돌파 단기 p={p}", eq, "N1")
    OUT["N1_trades"] = N1
except Exception as e:
    import traceback; traceback.print_exc()
    log("N1 실패", repr(e)[:300])

# ── 채택 판정 ──
groups = {}
for k in OUT.get("cand", {}):
    base = k.split(" p=")[0]
    filt = k.split("필터=")[1] if "필터=" in k else ""
    groups.setdefault((base, filt), []).append(k)
passed = {}
for (base, filt), ks in groups.items():
    for w in ("0.3", "0.5"):
        need = 1 if base.startswith("Y1") else 2
        if len(ks) >= need and all(OUT["cand"][k]["mix"][w]["pass"] for k in ks):
            passed[f"{base} {filt} w={w}".replace("  ", " ")] = (min(OUT["cand"][k]["mix"][w]["sh_gain"] for k in ks), (base, filt))
OUT["passed"] = {k: v[0] for k, v in sorted(passed.items(), key=lambda x: -x[1][0])}
log("통과", OUT["passed"])
try:
    grp = []
    for k, (g, bf) in sorted(passed.items(), key=lambda x: -x[1][0]):
        if bf not in grp:
            grp.append(bf)
    ens = {bf: np.mean([R_S[k] for k in groups[bf]], axis=0) for bf in grp}
    OUT["ensemble"] = {}
    for bf, r in ens.items():
        for w in (.3, .5):
            e = mix(r, w); OUT["ensemble"][f"{bf[0]} {bf[1]} w={w}"] = {"m": M(e), "wins": sum(a >= b for a, b in yrs(e).values())}
    if len(ens) >= 2:
        r_c = np.mean(list(ens.values()), axis=0)
        for w in (.3, .5):
            e = mix(r_c, w)
            OUT["combo"] = OUT.get("combo", {}); OUT["combo"][str(w)] = {"members": [f"{a} {b}" for a, b in ens], "m": M(e), "wins": sum(a >= b for a, b in yrs(e).values())}
        log("결합", {w: (v["m"]["all"]["cagr"], v["m"]["all"]["mdd"], v["m"]["all"]["sharpe"], v["wins"]) for w, v in OUT["combo"].items()})
except Exception as e:
    log("결합 실패", repr(e)[:200])
json.dump(OUT, open(S.OUT / "newmethods.json", "w"), ensure_ascii=False, indent=1, default=str)
log("끝")
