"""지난 36개월 모의투자 재연 — 주문 도우미 규칙을 하루씩 적용.
기법 채택(어떤 기법을 쓸지)은 매달 첫 거래일에, 그 전에 결과가 확정된 신호만으로 다시 판정한다(사이트와 같은 기준).
매매 규칙은 sim_month.py와 같다: 종가 뒤 계획 → 다음 날 주문, 매도 신호는 다음 날 시가, 매수는 전날 종가 +3% 지정가,
종목당 min(100만 원, 순자산/5), 하루 매수 300만 원, 최대 5종목, 비용 매수 0.05%·매도 0.25%.
결과: research/sim36.json"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import site_build as sb, setups as SX
import data as rawdata

OUT = Path("research"); OUT.mkdir(exist_ok=True)
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
MONTHS = int(os.environ.get("SIM_MONTHS", 36))
CAP = float(os.environ.get("SIM_CAPITAL", 10_000_000))
MAX_ORDER, MAX_DAY, MAX_POS = 1_000_000, 3_000_000, 5
BUY_C, SELL_C = .0005, .0025
G = ("on", "mid", "off")

src = sb.Source(bool(os.environ.get("DEMO")))
lst = src.listing()
u = lst[(lst.Marcap >= 1e11) & lst.Code.str.endswith("0") & ~lst.Name.str.contains("스팩|리츠")].sort_values("Marcap", ascending=False)
codes = list(u.Code)[:300] if os.environ.get("DEMO") else list(u.Code)
names = dict(zip(lst.Code, lst.Name))
pr = src.scan_prices(codes, 10)
pr = {c: d[["Open", "High", "Low", "Close", "Volume"]] for c, d in pr.items()}
P = SX._panel(pr, dict(zip(lst.Code, lst.Marcap)), None)
X = SX._signals(P)
C, O, L = P["C"], P["O"], P["L"]
Cv, Ov, Lv = C.values, O.values, L.values
idx, cols = C.index, list(C.columns)
nd = len(idx)
ma, atr, reg = X["ma"], X["atr"].values, X["regime"]
amt20 = X["amt20"].values
years = idx.year.values
j_of = {c: j for j, c in enumerate(cols)}
start_day = idx[-1] - pd.DateOffset(months=MONTHS) + pd.Timedelta(days=1)
d0 = int(np.searchsorted(idx, start_day))
d1 = nd - 1
log("기간", idx[d0].date(), "~", idx[d1].date(), d1 - d0 + 1, "거래일 · 종목", len(cols))

# ── 신호별 결과를 한 번만 계산 (진입일 d, 수익률 r, 보유일 dy) ──
SIG = {}
for key, sig in X["S"].items():
    if key != "_base" and key not in SX.SETUPS:
        continue
    m = sig.fillna(False).values.copy()
    m[:250] = False
    m[nd - 2:] = False
    d, c = np.nonzero(m)
    if len(d) < 40:
        continue
    if key != "_base":
        df = pd.DataFrame({"d": d, "c": c, "a": amt20[d, c]}).sort_values(["d", "a"], ascending=[True, False]).groupby("d").head(20)
        d, c = df.d.values, df.c.values
    for rule in (list(SX.RULES) if key == "_base" else [SX.SETUPS[key]["rule"]]):
        r, dy = SX._exits(P, X, d, c, rule)
        ok = np.isfinite(r)
        SIG[(key, rule)] = (d[ok], r[ok], dy[ok], reg[d[ok]], years[d[ok]])
log("신호 결과 계산", len(SIG))


def adopt(m0):
    """m0일 아침 기준으로 이미 매도까지 끝난 신호만 써서 기법별·국면별 채택 여부와 우위(edge)."""
    base = {}
    for rule in SX.RULES:
        if ("_base", rule) not in SIG:
            continue
        d, r, dy, rg, yr = SIG[("_base", rule)]
        k = d + dy < m0
        base[rule] = {"all": SX._stat(r[k], dy[k]), **{g: SX._stat(r[k & (rg == g)], dy[k & (rg == g)]) for g in G}}
    res = {}
    for key, s_ in SX.SETUPS.items():
        rule = s_["rule"]
        if (key, rule) not in SIG or rule not in base:
            continue
        d, r, dy, rg, yr = SIG[(key, rule)]
        k = d + dy < m0
        if k.sum() < 40:
            continue
        st = {"all": SX._stat(r[k], dy[k]), **{g: SX._stat(r[k & (rg == g)], dy[k & (rg == g)]) for g in G}}
        yy = [s["avg"] for y in np.unique(yr[k]) if (s := SX._stat(r[k & (yr == y)], dy[k & (yr == y)]))]
        lose = sum(v < 0 for v in yy)
        for g in G:
            s = st[g] if (st[g] and st[g]["n"] >= 60) else st["all"]
            bs = base[rule][g] if (s is st[g] and base[rule][g]) else base[rule]["all"]
            ok = bool(s and bs and s["avg"] - bs["avg"] >= .3 and s["win"] >= bs["win"] - 5 and (s["pf"] or 0) >= 1.1
                      and (s["pf"] or 0) > (bs["pf"] or 0) and lose <= max(3, len(yy) // 3))
            if ok:
                res[(key, g)] = round(s["avg"] - bs["avg"], 2)
    return res


month_first = {}
for t in range(d0 - 1, d1 + 1):
    ym = (idx[t].year, idx[t].month)
    month_first.setdefault(ym, t)
OKM = {ym: adopt(t) for ym, t in month_first.items()}
log("월별 채택 판정 끝", {f"{y}-{m:02d}": len(v) for (y, m), v in list(OKM.items())[:3]}, "…")


def picks(t):
    """t일 종가 기준 추천 — 사이트와 같은 순서: 우위 큰 기법부터, 기법당 최대 5개, 전체 12개."""
    g = str(reg[t])
    okg = OKM[(idx[t].year, idx[t].month)]
    keys = sorted([k for (k, gg) in okg if gg == g], key=lambda k: -okg[(k, g)])
    out, seen = [], set()
    for k in keys:
        cand = np.flatnonzero(X["S"][k].fillna(False).values[t]) if k not in _SV else np.flatnonzero(_SV[k][t])
        if not len(cand):
            continue
        q = X["q"].values[t, cand] if k == "dip" else np.zeros(len(cand))
        n_ = 0
        for jj in cand[np.lexsort((-np.nan_to_num(amt20[t, cand]), -np.nan_to_num(q)))]:
            code = cols[jj]
            if code in seen:
                continue
            seen.add(code)
            rule = SX.SETUPS[k]["rule"]
            kind, hmax, ks, cap = SX.RULES[rule][:4]
            px = Cv[t, jj]
            a = atr[t, jj] if np.isfinite(atr[t, jj]) else px * .03
            out.append({"code": code, "setup": k, "rule": rule, "stop": max(px - ks * a, px * (1 - cap))})
            n_ += 1
            if n_ >= 5:
                break
    return out[:12]


_SV = {k: v.fillna(False).values for k, v in X["S"].items() if k in SX.SETUPS}


def tick_down(p):
    t = 1 if p < 2000 else 5 if p < 5000 else 10 if p < 20000 else 50 if p < 50000 else 100 if p < 200000 else 500 if p < 500000 else 1000
    return np.floor(p / t) * t


def exit_hit(p, t):
    j = j_of[p["code"]]
    c = Cv[t, j]
    if not np.isfinite(c):
        return None
    if c <= p["stop"]:
        return "손절"
    kind, hmax = SX.RULES[p["rule"]][:2]
    if kind == "ma5" and c > ma[5].values[t, j]:
        return "5일선 회복"
    if kind == "ma10" and c < ma[10].values[t, j]:
        return "10일선 이탈"
    if kind == "ma20" and c < ma[20].values[t, j]:
        return "20일선 이탈"
    if t - p["bi"] + 1 >= hmax:
        return "최대 보유일"
    return None


cash, posl, trades, curve = CAP, [], [], []
p_sells, p_buys = [], []
for t in range(d0 - 1, d1 + 1):
    if t >= d0:
        for p in p_sells:
            j = j_of[p["code"]]
            px = Ov[t, j] if np.isfinite(Ov[t, j]) else Cv[t, j]
            cash += p["qty"] * px * (1 - SELL_C)
            trades.append({"code": p["code"], "name": names.get(p["code"], p["code"]), "setup": p["setup"], "buy": str(idx[p["bi"]].date()),
                           "sell": str(idx[t].date()), "bpx": round(p["px"]), "spx": round(px), "stop": round(p["stop"]),
                           "ret": round((px * (1 - SELL_C) / (p["px"] * (1 + BUY_C)) - 1) * 100, 2),
                           "pl": round(p["qty"] * (px * (1 - SELL_C) - p["px"] * (1 + BUY_C))), "why": p["why"], "days": t - p["bi"]})
            posl.remove(p)
        day_buy = 0
        for b in p_buys:
            j = j_of[b["code"]]
            o_, l_ = Ov[t, j], Lv[t, j]
            if not np.isfinite(o_):
                continue
            fill = o_ if o_ <= b["lim"] else (b["lim"] if l_ <= b["lim"] else None)
            if fill is None:
                continue
            qty = int(b["amt"] // fill)
            cost = qty * fill * (1 + BUY_C)
            if qty < 1 or cost > cash or day_buy + qty * fill > MAX_DAY or len(posl) >= MAX_POS:
                continue
            cash -= cost
            day_buy += qty * fill
            posl.append({**b, "qty": qty, "px": fill, "bi": t})
    val = sum(p["qty"] * (Cv[t, j_of[p["code"]]] if np.isfinite(Cv[t, j_of[p["code"]]]) else p["px"]) for p in posl)
    if t >= d0:
        curve.append([str(idx[t].date()), round(cash + val), round(val)])
    p_sells = []
    for p in posl:
        why = exit_hit(p, t)
        if why and t < d1:
            p["why"] = why
            p_sells.append(p)
    p_buys = []
    if t < d1:
        held = {p["code"] for p in posl}
        slots = MAX_POS - (len(posl) - len(p_sells))
        per = min(MAX_ORDER, (cash + val) / MAX_POS)
        for pk in picks(t):
            if slots <= 0:
                break
            if pk["code"] in held:
                continue
            lim = tick_down(Cv[t, j_of[pk["code"]]] * 1.03)
            if per // lim < 1:
                continue
            p_buys.append({**pk, "lim": lim, "amt": per})
            slots -= 1
log("시뮬레이션 끝", len(trades), "건")

# ── 지수 ──
bench = {}
for nm, sym in (("KOSPI", "^KS11"), ("KOSDAQ", "^KQ11")):
    s = None
    try:
        s = src.index(nm, days=int(MONTHS * 31 + 60))["Close"]
    except Exception:
        pass
    if s is None or len(s) < 200 or s.index[0] > idx[d0 - 1]:
        try:
            s = rawdata.fetch(sym, "5y")["Close"]
        except Exception as e:
            log("지수 실패", nm, e)
            s = None
    if s is not None:
        s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
        s = s.reindex(idx[d0 - 1:d1 + 1]).ffill()
        bench[nm] = [round(float(v / s.iloc[0] * CAP)) if np.isfinite(v) else None for v in s.iloc[1:]]

eq = pd.Series([c[1] for c in curve], index=pd.to_datetime([c[0] for c in curve]), dtype=float)
inv = pd.Series([c[2] for c in curve], index=eq.index, dtype=float)
me = eq.groupby([eq.index.year, eq.index.month]).last()
prev = me.shift(1).fillna(CAP)
monthly = [[f"{y}-{m:02d}", round(float(v / pv - 1) * 100, 2)] for (y, m), v, pv in zip(me.index, me.values, prev.values)]
bm = {}
for nm, vals in bench.items():
    s = pd.Series(vals, index=eq.index, dtype=float).ffill()
    e_ = s.groupby([s.index.year, s.index.month]).last()
    bm[nm] = [round(float(v / pv - 1) * 100, 2) for v, pv in zip(e_.values, e_.shift(1).fillna(CAP).values)]
tr = pd.DataFrame(trades)


def ystat(e, tt):
    out = {"ret": round(float(e.iloc[-1] / e.iloc[0] - 1) * 100, 2) if len(e) else None,
           "mdd": round(float((e / e.cummax() - 1).min()) * 100, 2) if len(e) else None}
    if len(tt):
        out.update({"n": int(len(tt)), "win": round(float((tt.ret > 0).mean()) * 100, 1), "avg": round(float(tt.ret.mean()), 2),
                    "pf": round(float(tt.pl[tt.pl > 0].sum() / -tt.pl[tt.pl < 0].sum()), 2) if (tt.pl < 0).any() else None})
    return out


yearly = {}
for y in sorted(set(eq.index.year)):
    e = eq[eq.index.year == y]
    e0 = eq[eq.index.year < y]
    e = pd.concat([pd.Series([e0.iloc[-1] if len(e0) else CAP], index=[e.index[0] - pd.Timedelta(days=1)]), e])
    st = ystat(e, tr[tr.sell.str[:4] == str(y)] if len(tr) else tr)
    for nm, vals in bench.items():
        s = pd.Series(vals, index=eq.index, dtype=float).ffill()
        s0 = s[s.index.year < y]
        st[nm] = round(float(s[s.index.year == y].iloc[-1] / (s0.iloc[-1] if len(s0) else CAP) - 1) * 100, 2)
    yearly[str(y)] = st
tot = ystat(pd.concat([pd.Series([CAP], index=[eq.index[0] - pd.Timedelta(days=1)]), eq]), tr)
tot.update({nm: round(float(pd.Series(v).ffill().iloc[-1] / CAP - 1) * 100, 2) for nm, v in bench.items()})
tot["exposure"] = round(float((inv / eq).mean()) * 100, 1)
tot["cagr"] = round(float((eq.iloc[-1] / CAP) ** (365.25 / max(1, (eq.index[-1] - eq.index[0]).days + 1)) - 1) * 100, 2)
by_setup = {k: {"n": int(len(g)), "win": round(float((g.ret > 0).mean()) * 100, 1), "avg": round(float(g.ret.mean()), 2), "pl": int(g.pl.sum())}
            for k, g in tr.groupby("setup")} if len(tr) else {}
by_why = {k: {"n": int(len(g)), "avg": round(float(g.ret.mean()), 2), "pl": int(g.pl.sum())} for k, g in tr.groupby("why")} if len(tr) else {}
stops = tr[tr.why == "손절"] if len(tr) else tr
gap = {"n": int(len(stops)), "beyond_stop_avg": round(float((stops.spx / stops.stop - 1).mean()) * 100, 2) if len(stops) else None,
       "beyond_stop_worst": round(float((stops.spx / stops.stop - 1).min()) * 100, 2) if len(stops) else None}
adopt_cnt = {f"{y}-{m:02d}": sorted({k for (k, g) in v}) for (y, m), v in OKM.items()}
reg_days = pd.Series([str(reg[t]) for t in range(d0, d1 + 1)]).value_counts().to_dict()
out = {"period": [str(idx[d0].date()), str(idx[d1].date())], "months": MONTHS,
       "rules": {"capital": CAP, "max_order": MAX_ORDER, "max_day": MAX_DAY, "max_pos": MAX_POS, "buy_cost": BUY_C, "sell_cost": SELL_C},
       "total": tot, "yearly": yearly, "monthly": monthly, "bench_monthly": bm, "by_setup": by_setup, "by_why": by_why, "stop_gap": gap,
       "adopted": adopt_cnt, "regime_days": reg_days, "curve": curve, "bench": bench,
       "best": tr.nlargest(8, "pl").to_dict("records") if len(tr) else [], "worst": tr.nsmallest(8, "pl").to_dict("records") if len(tr) else [],
       "open": [{"code": p["code"], "name": names.get(p["code"]), "setup": p["setup"], "buy": str(idx[p["bi"]].date())} for p in posl]}
log("합계", tot)
log("연도", yearly)
log("기법", by_setup)
log("매도 이유", by_why, gap)
json.dump(out, open(OUT / "sim36.json", "w"), ensure_ascii=False, indent=1, default=str)
log("끝")
