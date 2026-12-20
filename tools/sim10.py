"""10년치(데이터 처음 1년은 준비 기간) 모의투자 재연 — 시장 국면(상승·횡보·하락)별 성적과 국면 맞춤 개선안 비교.
- 기법 채택은 매달 첫 거래일에, 그 전에 매도까지 끝난 신호만으로 다시 판정 (사이트와 같은 기준)
- 국면(설명·적응 공통, 그날 전날 종가까지의 데이터만 사용): 코스피 60거래일 수익률 > +5% 상승장, < -5% 하락장, 그 사이 횡보장
- 자금 규칙은 비율로: 기준안 = 지금 주문 도우미를 1,000만 원에 쓴 것과 같은 비율 (종목당 순자산 10%, 최대 5종목, 하루 매수 30%)
- 개선안은 설계 기간(2018~2022)에서 고르고 검증 기간(2023~)에서 확인한다
VARIANTS 환경변수(JSON)로 추가 개선안을 넣을 수 있다. 결과: research/sim10.json"""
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
CAP = 10_000_000
BUY_C, SELL_C, ETF_C = .0005, .0025, .0005
SPLIT = os.environ.get("SIM_SPLIT", "2023-01-01")
G = ("on", "mid", "off")
REV = {"dip", "rsi2", "rsi30"}                       # 반등형(평균 회귀)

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
MA = {k: ma[k].values for k in (5, 10, 20)}
amt20 = X["amt20"].values
years = idx.year.values
j_of = {c: j for j, c in enumerate(cols)}

# ── 코스피 (국면 판정·지수 ETF 대용) ──
kos = None
try:
    kos = src.index("KOSPI", days=3700)["Close"]
except Exception:
    pass
if kos is None or len(kos) < 1000:
    try:
        kos = rawdata.fetch("^KS11", "10y", demo=bool(os.environ.get("DEMO")))["Close"]
    except Exception as e:
        log("코스피 실패 → 패널 지수 사용", e)
        kos = None
if kos is not None:
    kos.index = pd.to_datetime(kos.index).tz_localize(None).normalize()
    kos = kos[~kos.index.duplicated()].reindex(idx).ffill().bfill()
if kos is None or kos.isna().mean() > .2:
    w = np.nan_to_num(P["cap"])
    r_ = (C.pct_change().fillna(0) * w).sum(axis=1) / (C.notna() * w).sum(axis=1).replace(0, np.nan)
    kos = (1 + r_.fillna(0)).cumprod()
    log("코스피 대신 패널 지수")
K = kos.values.astype(float)
kret = np.nan_to_num(np.r_[0, K[1:] / K[:-1] - 1])
r60 = kos / kos.shift(60) - 1
phase_now = np.where(r60 > .05, "up", np.where(r60 < -.05, "down", "side"))       # 그날 종가 기준
phase_now[r60.isna().values] = "side"
PH = {"up": "상승장", "side": "횡보장", "down": "하락장"}

# ── 신호별 결과 (진입일 d, 수익률 r, 보유일 dy) ──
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


def adopt(m0):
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
            if bs is None:
                continue
            ok = bool(s and s["avg"] - bs["avg"] >= .3 and s["win"] >= bs["win"] - 5 and (s["pf"] or 0) >= 1.1
                      and (s["pf"] or 0) > (bs["pf"] or 0) and lose <= max(3, len(yy) // 3))
            if ok:
                res[(key, g)] = round(s["avg"] - bs["avg"], 2)
    return res


d0 = int(np.searchsorted(idx, pd.Timestamp(os.environ.get("SIM_START", str(idx[min(260, nd - 300)].date())))))
d1 = nd - 1
month_first = {}
for t in range(d0 - 1, d1 + 1):
    month_first.setdefault((idx[t].year, idx[t].month), t)
OKM = {ym: adopt(t) for ym, t in month_first.items()}
log("기간", idx[d0].date(), "~", idx[d1].date(), "· 월별 채택 판정", len(OKM), "· 첫 달 채택", len(OKM[min(OKM)]))
_SV = {k: v.fillna(False).values for k, v in X["S"].items() if k in SX.SETUPS}
_PICKS = {}


def picks(t):
    if t in _PICKS:
        return _PICKS[t]
    g = str(reg[t])
    okg = OKM[(idx[t].year, idx[t].month)]
    keys = sorted([k for (k, gg) in okg if gg == g], key=lambda k: -okg[(k, g)])
    out, seen = [], set()
    for k in keys:
        cand = np.flatnonzero(_SV[k][t])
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
            stop = max(px - ks * a, px * (1 - cap))
            out.append({"code": code, "j": jj, "setup": k, "rule": rule, "stop": stop, "stop_pct": stop / px - 1})
            n_ += 1
            if n_ >= 5:
                break
    _PICKS[t] = out[:12]
    return _PICKS[t]


def tick_down(p):
    t = 1 if p < 2000 else 5 if p < 5000 else 10 if p < 20000 else 50 if p < 50000 else 100 if p < 200000 else 500 if p < 500000 else 1000
    return np.floor(p / t) * t


BASE = {"name": "지금 규칙", "per": {"up": .10, "side": .10, "down": .10}, "slots": {"up": 5, "side": 5, "down": 5},
        "day": .30, "limit": .03, "stop": "signal", "allow": {"up": "all", "side": "all", "down": "all"},
        "park": [], "trend_exit_down": None}


def run(cfg):
    cfg = {**BASE, **cfg}
    cash, etf, posl, trades = float(CAP), 0.0, [], []
    eqs, invs, etfs = np.full(nd, np.nan), np.full(nd, np.nan), np.full(nd, np.nan)
    p_sells, p_buys = [], []
    park_on = False
    for t in range(d0 - 1, d1 + 1):
        ph_prev = phase_now[t - 1]
        if t >= d0:
            if park_on:                                  # 전날 밤 정한 지수 ETF 보유분에 오늘 지수 수익률
                etf *= 1 + kret[t]
            for p in p_sells:
                j = p["j"]
                px = Ov[t, j] if np.isfinite(Ov[t, j]) else Cv[t, j]
                cash += p["qty"] * px * (1 - SELL_C)
                trades.append({"code": p["code"], "setup": p["setup"], "bi": p["bi"], "si": t, "ph": p["ph"], "rg": p["rg"],
                               "ret": px * (1 - SELL_C) / (p["px"] * (1 + BUY_C)) - 1,
                               "pl": p["qty"] * (px * (1 - SELL_C) - p["px"] * (1 + BUY_C)), "why": p["why"]})
                posl.remove(p)
            day_buy = 0.0
            eq_prev = eqs[t - 1] if np.isfinite(eqs[t - 1]) else CAP
            for b in p_buys:
                j = b["j"]
                o_, l_ = Ov[t, j], Lv[t, j]
                if not np.isfinite(o_):
                    continue
                fill = o_ if o_ <= b["lim"] else (b["lim"] if l_ <= b["lim"] else None)
                if fill is None:
                    continue
                if not (np.isfinite(b["amt"]) and np.isfinite(fill)):
                    continue
                qty = int(b["amt"] // fill)
                cost = qty * fill * (1 + BUY_C)
                if cost > cash and etf > 0:              # 지수 ETF를 팔아 매수 대금 마련
                    need = min(etf, (cost - cash) / (1 - ETF_C))
                    etf -= need
                    cash += need * (1 - ETF_C)
                if qty < 1 or cost > cash or day_buy + qty * fill > cfg["day"] * eq_prev or len(posl) >= b["slots"]:
                    continue
                cash -= cost
                day_buy += qty * fill
                stop = fill * (1 + b["stop_pct"]) if cfg["stop"] == "fill" else b["stop"]
                posl.append({**b, "qty": qty, "px": fill, "bi": t, "stop": stop})
        val = sum(p["qty"] * (Cv[t, p["j"]] if np.isfinite(Cv[t, p["j"]]) else p["px"]) for p in posl)
        eq = cash + etf + val
        if t >= d0 - 1:
            eqs[t], invs[t], etfs[t] = eq, val, etf
        # 오늘 밤 계획
        ph = phase_now[t]
        p_sells = []
        for p in posl:
            j = p["j"]
            c = Cv[t, j]
            if not np.isfinite(c) or t >= d1:
                continue
            kind, hmax = SX.RULES[p["rule"]][:2]
            if cfg["trend_exit_down"] and ph == "down" and kind == "ma20":
                kind = cfg["trend_exit_down"]
            why = None
            if c <= p["stop"]:
                why = "손절"
            elif kind == "ma5" and c > MA[5][t, j]:
                why = "5일선 회복"
            elif kind == "ma10" and c < MA[10][t, j]:
                why = "10일선 이탈"
            elif kind == "ma20" and c < MA[20][t, j]:
                why = "20일선 이탈"
            elif t - p["bi"] + 1 >= hmax:
                why = "최대 보유일"
            if why:
                p["why"] = why
                p_sells.append(p)
        p_buys = []
        if t < d1:
            held = {p["code"] for p in posl}
            slots_max = cfg["slots"][ph]
            slots = slots_max - (len(posl) - len(p_sells))
            per = cfg["per"][ph] * eq
            allow = cfg["allow"][ph]
            for pk in picks(t):
                if slots <= 0:
                    break
                if pk["code"] in held or (allow == "rev" and pk["setup"] not in REV) or (allow == "trend" and pk["setup"] in REV):
                    continue
                lim = tick_down(Cv[t, pk["j"]] * (1 + cfg["limit"]))
                if per // lim < 1:
                    continue
                p_buys.append({**pk, "lim": lim, "amt": per, "slots": slots_max, "ph": ph, "rg": str(reg[t])})
                slots -= 1
            # 남는 현금 지수 ETF로 (내일 하루 보유)
            want = ph in cfg["park"]
            if want and not park_on:
                reserve = sum(b["amt"] for b in p_buys) * 1.01
                mv = max(0.0, cash - reserve)
                etf += mv * (1 - ETF_C)
                cash -= mv
            elif park_on and not want and etf > 0:
                cash += etf * (1 - ETF_C)
                etf = 0.0
            elif want and park_on:
                reserve = sum(b["amt"] for b in p_buys) * 1.01
                if cash > reserve * 1.5 + .02 * eq:
                    mv = cash - reserve
                    etf += mv * (1 - ETF_C)
                    cash -= mv
            park_on = want
    return eqs, invs, etfs, pd.DataFrame(trades)


def metrics(eqs, invs, etfs, tr, a, b):
    """a~b 거래일 구간 성적 (a 전날 종가를 시작점으로)."""
    e = eqs[a - 1:b + 1]
    e = e[np.isfinite(e)]
    if len(e) < 2:
        return None
    yrs = (b - a + 1) / 245
    dr = e[1:] / e[:-1] - 1
    out = {"ret": round((e[-1] / e[0] - 1) * 100, 1), "cagr": round(((e[-1] / e[0]) ** (1 / yrs) - 1) * 100, 1),
           "mdd": round(float((e / np.maximum.accumulate(e) - 1).min()) * 100, 1),
           "sharpe": round(float(dr.mean() / dr.std() * np.sqrt(245)), 2) if dr.std() > 0 else None,
           "expo": round(float(np.nanmean(invs[a:b + 1] / eqs[a:b + 1])) * 100, 0),
           "etf": round(float(np.nanmean(etfs[a:b + 1] / eqs[a:b + 1])) * 100, 0)}
    out["calmar"] = round(out["cagr"] / -out["mdd"], 2) if out["mdd"] < 0 else None
    k = K[a - 1:b + 1]
    out["kospi"] = round((k[-1] / k[0] - 1) * 100, 1)
    if len(tr):
        s = tr[(tr.si >= a) & (tr.si <= b)]
        if len(s):
            out.update({"n": int(len(s)), "win": round(float((s.ret > 0).mean()) * 100, 1), "avg": round(float(s.ret.mean()) * 100, 2),
                        "pf": round(float(s.pl[s.pl > 0].sum() / -s.pl[s.pl < 0].sum()), 2) if (s.pl < 0).any() else None})
    return out


def by_phase(eqs, invs, tr, a, b):
    """국면별: 그 국면이던 날들의 하루 수익률을 이어 붙인 결과, 같은 날들의 코스피, 그 국면에 산 매매 성적."""
    res = {}
    dr = eqs[a:b + 1] / eqs[a - 1:b] - 1
    ph = phase_now[a - 1:b]                         # 전날 종가 기준 국면 (그날 아침에 알 수 있는 것)
    for p in ("up", "side", "down"):
        m = (ph == p) & np.isfinite(dr)
        if m.sum() == 0:
            continue
        x = {"days": int(m.sum()), "share": round(float(m.mean()) * 100, 0),
             "ret": round((np.prod(1 + dr[m]) - 1) * 100, 1), "kospi": round((np.prod(1 + kret[a:b + 1][m]) - 1) * 100, 1),
             "ann": round(((np.prod(1 + dr[m])) ** (245 / m.sum()) - 1) * 100, 1),
             "kospi_ann": round(((np.prod(1 + kret[a:b + 1][m])) ** (245 / m.sum()) - 1) * 100, 1),
             "expo": round(float(np.nanmean((invs[a:b + 1] / eqs[a:b + 1])[m])) * 100, 0)}
        if len(tr):
            s = tr[(tr.ph == p) & (tr.si >= a) & (tr.si <= b)]
            if len(s):
                x.update({"n": int(len(s)), "win": round(float((s.ret > 0).mean()) * 100, 1), "avg": round(float(s.ret.mean()) * 100, 2),
                          "pf": round(float(s.pl[s.pl > 0].sum() / -s.pl[s.pl < 0].sum()), 2) if (s.pl < 0).any() else None,
                          "stop_share": round(float((s.why == "손절").mean()) * 100, 0)})
        res[p] = x
    return res


VARIANTS = [
    {"key": "base"},
    {"key": "stop_fill", "name": "손절가를 실제 매수가 기준으로", "stop": "fill"},
    {"key": "limit1", "name": "매수 지정가 +1%", "limit": .01},
    {"key": "size_phase", "name": "국면별 종목 수 (상승 8 · 횡보 5 · 하락 3)",
     "slots": {"up": 8, "side": 5, "down": 3}, "per": {"up": .11, "side": .10, "down": .08}},
    {"key": "rev_down", "name": "하락장엔 반등형 기법만", "allow": {"up": "all", "side": "all", "down": "rev"}},
    {"key": "trend_exit", "name": "하락장에선 추세 기법을 10일선 이탈로 매도", "trend_exit_down": "ma10"},
    {"key": "park_up", "name": "상승장엔 남는 현금을 코스피 ETF로", "park": ["up"]},
    {"key": "park_up_side", "name": "상승·횡보장엔 남는 현금을 코스피 ETF로", "park": ["up", "side"]},
]
VARIANTS += json.loads(os.environ.get("VARIANTS", "[]"))
a_all, b_all = d0, d1
s_idx = int(np.searchsorted(idx, pd.Timestamp(SPLIT)))
res = {}
for v in VARIANTS:
    key = v.pop("key")
    eqs, invs, etfs, tr = run(v)
    r = {"name": v.get("name", BASE["name"]), "cfg": v,
         "all": metrics(eqs, invs, etfs, tr, a_all, b_all), "design": metrics(eqs, invs, etfs, tr, a_all, s_idx - 1),
         "test": metrics(eqs, invs, etfs, tr, s_idx, b_all),
         "phase": by_phase(eqs, invs, tr, a_all, b_all), "phase_design": by_phase(eqs, invs, tr, a_all, s_idx - 1),
         "phase_test": by_phase(eqs, invs, tr, s_idx, b_all)}
    yr = {}
    for y in sorted(set(years[a_all:b_all + 1])):
        ii = np.flatnonzero(years == y)
        aa, bb = max(ii[0], a_all), min(ii[-1], b_all)
        yr[str(y)] = metrics(eqs, invs, etfs, tr, aa, bb)
    r["yearly"] = yr
    if key == "base" and len(tr):
        r["setup_phase"] = {f"{k}/{p}": {"n": int(len(g)), "win": round(float((g.ret > 0).mean()) * 100, 1),
                                         "avg": round(float(g.ret.mean()) * 100, 2), "pl_pct": round(float(g.pl.sum()) / CAP * 100, 1)}
                            for (k, p), g in tr.groupby(["setup", "ph"])}
        r["why"] = {k: {"n": int(len(g)), "avg": round(float(g.ret.mean()) * 100, 2), "pl_pct": round(float(g.pl.sum()) / CAP * 100, 1)}
                    for k, g in tr.groupby("why")}
        r["regime_x_phase"] = pd.crosstab(pd.Series(reg[a_all:b_all + 1], name="regime"),
                                          pd.Series(phase_now[a_all - 1:b_all], name="phase")).to_dict()
        r["curve"] = [[str(idx[t].date()), round(float(eqs[t]))] for t in range(a_all, b_all + 1, 5)]
    if key in ("base",) or "combo" in key:
        r["curve"] = [[str(idx[t].date()), round(float(eqs[t])), round(float(K[t] / K[a_all - 1] * CAP))] for t in range(a_all, b_all + 1, 5)]
    res[key] = r
    log(key, "전체", r["all"], "\n        설계", r["design"], "\n        검증", r["test"], "\n        국면", {p: (x["ret"], x["kospi"], x.get("n")) for p, x in r["phase"].items()})
out = {"period": [str(idx[a_all].date()), str(idx[b_all].date())], "split": SPLIT, "phase_rule": "코스피 60거래일 수익률 > +5% 상승장 · < -5% 하락장 · 그 사이 횡보장 (전날 종가 기준)",
       "phase_days": pd.Series(phase_now[a_all - 1:b_all]).map(PH).value_counts().to_dict(), "variants": res}
json.dump(out, open(OUT / "sim10.json", "w"), ensure_ascii=False, indent=1, default=str)
log("끝")
