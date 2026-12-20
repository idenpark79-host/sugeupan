"""주문 도우미 규칙으로 과거 한 달을 하루씩 재연하는 모의투자 시뮬레이션.
A) 지금 추천 알고리즘(매매 기법)을 그 달에 그대로 적용 — 기법 채택 여부는 그 달 시작 전 데이터로만 판정
B) 그 달에 사이트가 실제로 추천했던 종목(track/picks.csv)
공통 규칙(주문 도우미와 동일)
- 매일 종가 뒤 계획 → 다음 날 주문
- 매도: 보유 종목의 매도 규칙 발동(손절가 이하 종가·5일선 회복·10/20일선 이탈·최대 보유일) → 다음 날 시가
- 매수: 추천 중 안 가진 종목, 종목당 min(100만 원, 순자산/5), 전날 종가 +3% 지정가(시가가 그 아래면 시가 체결,
        시가가 위면 장중 저가가 지정가까지 내려와야 지정가 체결), 하루 매수 합계 300만 원, 최대 5종목
- 비용: 매수 0.05%, 매도 0.25% (수수료·세금·슬리피지)
결과: research/sim.json"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import site_build as sb, setups as SX

OUT = Path("research"); OUT.mkdir(exist_ok=True)
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
S0, S1 = os.environ.get("SIM_START", "2026-11-01"), os.environ.get("SIM_END", "2026-11-30")
CAP = float(os.environ.get("SIM_CAPITAL", 10_000_000))
MAX_ORDER, MAX_DAY, MAX_POS = 1_000_000, 3_000_000, 5
BUY_C, SELL_C = .0005, .0025
src = sb.Source(bool(os.environ.get("DEMO")))
lst = src.listing()
u = lst[(lst.Marcap >= 1e11) & lst.Code.str.endswith("0") & ~lst.Name.str.contains("스팩|리츠")].sort_values("Marcap", ascending=False)
codes = list(u.Code)[:300] if os.environ.get("DEMO") else list(u.Code)
names = dict(zip(lst.Code, lst.Name))
pr = src.scan_prices(codes, 10)
pr = {c: d[["Open", "High", "Low", "Close", "Volume"]] for c, d in pr.items()}
P = SX._panel(pr, dict(zip(lst.Code, lst.Marcap)), None)
X = SX._signals(P)
C, O, H, L = P["C"], P["O"], P["H"], P["L"]
idx, cols = C.index, list(C.columns)
nd = len(idx)
ma = X["ma"]
atr = X["atr"]
reg = X["regime"]
j_of = {c: j for j, c in enumerate(cols)}
days = [i for i, d in enumerate(idx) if S0 <= str(d.date()) <= S1]
if not days:
    raise SystemExit("기간 데이터 없음")
d0, d1 = days[0], days[-1]
log("기간", idx[d0].date(), "~", idx[d1].date(), len(days), "거래일 · 데이터 끝", idx[-1].date())

# ── A) 기법 채택 여부: 기간 시작 전 데이터로만 (국면별) ──
amt20 = X["amt20"].values
cut = d0 - 1
book = {}
base = {}
for key, sig in X["S"].items():
    if key != "_base" and key not in SX.SETUPS:
        continue
    m = sig.fillna(False).values.copy()
    m[:250] = False
    m[cut - 60:] = False                      # 기간 시작 전에 결과가 확정된 신호만
    d, c = np.nonzero(m)
    if len(d) < 40:
        continue
    if key != "_base":
        df = pd.DataFrame({"d": d, "c": c, "a": amt20[d, c]}).sort_values(["d", "a"], ascending=[True, False]).groupby("d").head(20)
        d, c = df.d.values, df.c.values
    rules = list(SX.RULES) if key == "_base" else [SX.SETUPS[key]["rule"]]
    for rule in rules:
        r, dy = SX._exits(P, X, d, c, rule)
        ok = np.isfinite(r)
        rg = reg[d]
        st = {g: SX._stat(r[ok & (rg == g)], dy[ok & (rg == g)]) for g in ("on", "mid", "off")}
        st["all"] = SX._stat(r[ok], dy[ok])
        yrs = pd.Series(r[ok]).groupby(idx.year.values[d][ok]).mean()
        if key == "_base":
            base[rule] = st
        else:
            book[key] = {"rule": rule, "st": st, "lose": int((yrs[pd.Series(r[ok]).groupby(idx.year.values[d][ok]).size() >= 40] < 0).sum()),
                         "years": int((pd.Series(r[ok]).groupby(idx.year.values[d][ok]).size() >= 40).sum())}
OKG = {}
for key, b in book.items():
    for g in ("on", "mid", "off"):
        s = b["st"][g] if (b["st"][g] and b["st"][g]["n"] >= 60) else b["st"]["all"]
        bs = base[b["rule"]][g] if (s is b["st"][g] and base[b["rule"]].get(g)) else base[b["rule"]]["all"]
        ok = bool(s and bs and s["avg"] - bs["avg"] >= .3 and s["win"] >= bs["win"] - 5 and (s["pf"] or 0) >= 1.1
                  and (s["pf"] or 0) > (bs["pf"] or 0) and b["lose"] <= max(3, b["years"] // 3))
        OKG[(key, g)] = (ok, round(s["avg"] - bs["avg"], 2) if s and bs else -99)
log("채택(국면별)", {f"{k}/{g}": v[0] for (k, g), v in OKG.items() if v[0]})


def picks_A(t):
    """그날 종가 기준 추천(지금 알고리즘의 순위 규칙: 기법 우위 순 → 기법당 최대 5개, 반등형은 질 점수·거래대금, 그 외 거래대금)."""
    g = str(reg[t])
    keys = sorted([k for k in book if OKG.get((k, g), (False,))[0]], key=lambda k: -OKG[(k, g)][1])
    out, seen = [], set()
    for k in keys:
        cand = np.flatnonzero(X["S"][k].fillna(False).values[t])
        if not len(cand):
            continue
        q = X["q"].values[t, cand] if k == "dip" else np.zeros(len(cand))
        order = np.lexsort((-amt20[t, cand], -q))
        n_ = 0
        for jj in cand[order]:
            code = cols[jj]
            if code in seen:
                continue
            seen.add(code)
            kind, hmax, ks, cap = SX.RULES[book[k]["rule"]][:4]
            px = C.values[t, jj]
            a = atr.values[t, jj] if np.isfinite(atr.values[t, jj]) else px * .03
            out.append({"code": code, "setup": k, "rule": book[k]["rule"], "stop": max(px - ks * a, px * (1 - cap))})
            n_ += 1
            if n_ >= 5:
                break
    return out[:12]


# ── B) 그 달에 실제로 사이트가 추천한 종목 ──
tr = pd.read_csv("track/picks.csv", dtype={"code": str, "date": str})
tr = tr[(tr.date >= S0) & (tr.date <= S1)]
pos_of = {str(d.date()): i for i, d in enumerate(idx)}


def picks_B(t):
    ds = str(idx[t].date())
    rows = tr[tr.date == ds].sort_values(["h", "rank"])
    out = []
    for _, r in rows.iterrows():
        if r.code not in j_of or any(o["code"] == r.code for o in out):
            continue
        rule = SX.SETUPS[r.src]["rule"] if r.src in SX.SETUPS else None
        out.append({"code": r.code, "setup": r.src if r.src in SX.SETUPS else "예전 점수 모델", "rule": rule,
                    "stop": float(r.stop) if pd.notna(r.stop) else None, "target": float(r.target) if pd.notna(r.target) else None,
                    "h": int(r.h) if pd.notna(r.h) else 20})
    return out[:12]


def tick_down(p):
    t = 1 if p < 2000 else 5 if p < 5000 else 10 if p < 20000 else 50 if p < 50000 else 100 if p < 200000 else 500 if p < 500000 else 1000
    return np.floor(p / t) * t


def exit_hit(pos, t):
    """t일 종가 기준 매도 규칙 발동 여부."""
    j = j_of[pos["code"]]
    c = C.values[t, j]
    if not np.isfinite(c):
        return None
    held = t - pos["bi"] + 1                       # 매수일 포함 보유 거래일
    if pos.get("stop") and c <= pos["stop"]:
        return "손절가 이하 종가"
    rule = pos.get("rule")
    if rule:
        kind, hmax = SX.RULES[rule][:2]
        if kind == "ma5" and c > ma[5].values[t, j]:
            return "5일선 회복"
        if kind == "ma10" and c < ma[10].values[t, j]:
            return "10일선 이탈"
        if kind == "ma20" and c < ma[20].values[t, j]:
            return "20일선 이탈"
        if held >= hmax:
            return f"최대 보유 {hmax}일"
    else:                                          # 예전 점수 모델 추천: 목표가·손절가·기간
        if pos.get("target") and c >= pos["target"]:
            return "목표가 도달"
        if held >= pos.get("h", 20):
            return f"보유 {pos.get('h', 20)}일 경과"
    return None


def simulate(pick_fn, label, end_t):
    cash, posl, trades, curve = CAP, [], [], []
    pending_sells, pending_buys = [], []
    for t in range(d0 - 1, end_t + 1):
        # 1) 오늘 시가·장중 체결 (전날 밤 계획)
        if t >= d0:
            for p in pending_sells:
                j = j_of[p["code"]]
                px = O.values[t, j] if np.isfinite(O.values[t, j]) else C.values[t, j]
                cash += p["qty"] * px * (1 - SELL_C)
                ret = px * (1 - SELL_C) / (p["px"] * (1 + BUY_C)) - 1
                trades.append({"code": p["code"], "name": names.get(p["code"], p["code"]), "setup": p["setup"], "buy": str(idx[p["bi"]].date()),
                               "bpx": round(p["px"]), "sell": str(idx[t].date()), "spx": round(px), "qty": p["qty"], "ret": round(ret * 100, 2),
                               "pl": round(p["qty"] * (px * (1 - SELL_C) - p["px"] * (1 + BUY_C))), "reason": p["why"]})
                posl.remove(p)
            day_buy = 0
            for b in pending_buys:
                j = j_of[b["code"]]
                o_, l_ = O.values[t, j], L.values[t, j]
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
                posl.append({"code": b["code"], "qty": qty, "px": fill, "bi": t, "setup": b["setup"], "rule": b["rule"],
                             "stop": b["stop"], "target": b.get("target"), "h": b.get("h", 20)})
        # 2) 오늘 종가 평가
        val = sum(p["qty"] * (C.values[t, j_of[p["code"]]] if np.isfinite(C.values[t, j_of[p["code"]]]) else p["px"]) for p in posl)
        if t >= d0:
            curve.append([str(idx[t].date()), round(cash + val), len(posl)])
        # 3) 오늘 밤 계획 (매수 신호는 기간 안에서만, 매도는 끝까지)
        pending_sells = []
        for p in posl:
            if t >= p["bi"]:
                why = exit_hit(p, t)
                if why and t < end_t:
                    p["why"] = why
                    pending_sells.append(p)
        pending_buys = []
        if t <= d1 - 1 or (t == d0 - 1):
            held = {p["code"] for p in posl}
            slots = MAX_POS - (len(posl) - len(pending_sells))
            eq = cash + val
            per = min(MAX_ORDER, eq / MAX_POS)
            for pk in pick_fn(t):
                if slots <= 0:
                    break
                if pk["code"] in held:
                    continue
                jj = j_of[pk["code"]]
                lim = tick_down(C.values[t, jj] * 1.03)
                if per // lim < 1:
                    continue
                pending_buys.append({**pk, "lim": lim, "amt": per})
                slots -= 1
    last = end_t
    openp = [{"code": p["code"], "name": names.get(p["code"], p["code"]), "setup": p["setup"], "buy": str(idx[p["bi"]].date()), "bpx": round(p["px"]),
              "now": round(C.values[last, j_of[p["code"]]]), "qty": p["qty"],
              "ret": round((C.values[last, j_of[p["code"]]] * (1 - SELL_C) / (p["px"] * (1 + BUY_C)) - 1) * 100, 2)} for p in posl]
    eqs = np.array([c_[1] for c_ in curve], float)
    dd = float((eqs / np.maximum.accumulate(eqs) - 1).min()) if len(eqs) else 0
    rets = [t_["ret"] for t_ in trades]
    res = {"label": label, "start": curve[0][0] if curve else None, "end": curve[-1][0] if curve else None, "capital": CAP,
           "final": curve[-1][1] if curve else CAP, "ret": round((curve[-1][1] / CAP - 1) * 100, 2) if curve else 0, "mdd": round(dd * 100, 2),
           "n_trades": len(trades), "win": round(float(np.mean([r > 0 for r in rets])) * 100, 1) if rets else None,
           "avg_trade": round(float(np.mean(rets)), 2) if rets else None, "trades": trades, "open": openp, "curve": curve,
           "invested_avg": None}
    log(label, {k: res[k] for k in ("start", "end", "final", "ret", "mdd", "n_trades", "win", "avg_trade")}, "보유 중", len(openp))
    return res


try:
    kos = src.index("KOSPI", days=200)["Close"]
    kq = src.index("KOSDAQ", days=200)["Close"]
except Exception:
    kos = kq = None


def bench(s, a, b):
    if s is None:
        return None
    s = s[(s.index >= idx[a - 1]) & (s.index <= idx[b])]
    return round(float(s.iloc[-1] / s.iloc[0] - 1) * 100, 2) if len(s) > 1 else None


out = {"period": [S0, S1], "rules": {"capital": CAP, "max_order": MAX_ORDER, "max_day": MAX_DAY, "max_pos": MAX_POS, "buy_cost": BUY_C, "sell_cost": SELL_C},
       "adopted": {f"{k}/{g}": v for (k, g), v in OKG.items() if v[0]},
       "regime_days": pd.Series([str(reg[t]) for t in days]).value_counts().to_dict()}
out["A"] = simulate(picks_A, "지금 알고리즘", d1)
out["B"] = simulate(picks_B, "실제 추천", d1)
out["bench"] = {"KOSPI": bench(kos, d0, d1), "KOSDAQ": bench(kq, d0, d1)}
# 기간 끝 이후 오늘까지 계속 규칙대로 들고 갔다면 (남은 보유 종목 정리 포함)
out["A_after"] = simulate(picks_A, "지금 알고리즘(이후 매도까지)", nd - 1)
out["B_after"] = simulate(picks_B, "실제 추천(이후 매도까지)", nd - 1)
out["bench_after"] = {"KOSPI": bench(kos, d0, nd - 1), "KOSDAQ": bench(kq, d0, nd - 1)}
log("지수", out["bench"], out["bench_after"])
json.dump(out, open(OUT / "sim.json", "w"), ensure_ascii=False, indent=1, default=str)
log("끝")
