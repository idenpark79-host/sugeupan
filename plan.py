"""자산 배분과 모의계좌 — 화면의 '할 일'과 성적은 모두 이 규칙대로 굴린 모의계좌에서 나온다.

- 급락 반등 종목(rebound.py)을 먼저 채우고, 남는 돈은 셋으로 나눠 한국·미국·금 ETF에 둔다.
  · 한국(KODEX 200): 코스피가 60일 동안 5% 넘게 올랐고 200일선 위이며 20일선 위 종목이 절반 이상일 때
  · 미국(TIGER 미국S&P500)·금(ACE KRX금현물): 월말 종가가 10개월 평균보다 높으면 다음 한 달
  · 꺼진 몫은 CD금리 ETF
- 모의계좌: 2026-12-24 종가 신호부터 1,000만 원으로 시작. 매수·매도는 다음 거래일 시가, 수수료·거래세·ETF 세금(15.4%)을 뺀다.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np, pandas as pd
import rebound as R

ETF = {"kr": ("069500", "KODEX 200", 0.0), "us": ("360750", "TIGER 미국S&P500", .154), "gold": ("411060", "ACE KRX금현물", .154),
       "cd": ("357870", "TIGER CD금리투자KIS(합성)", .154)}
LAB = {"kr": "한국", "us": "미국", "gold": "금", "cd": "현금"}
CASH0, BUY_C, ETF_C, BAND = 10_000_000, .0005, .0005, .02


def sell_cost(d) -> float:
    y = pd.Timestamp(d).year
    return {2025: .0015}.get(y, .0020 if y >= 2026 else .0018) + .0005


def monthly(close: pd.Series, day) -> dict:
    """월말 종가 > 최근 10개월 월말 평균이면 다음 한 달 보유. 이번 달이 아직 안 끝났으면 지난달 말 기준."""
    c = close.dropna()
    c = c[c.index <= pd.Timestamp(day)]
    m = c.groupby(c.index.to_period("M")).last()
    d = pd.Timestamp(day)
    if m.index[-1] == d.to_period("M") and (d + pd.offsets.BDay(1)).to_period("M") == d.to_period("M"):
        m = m.iloc[:-1]
    if len(m) < 10:
        return {"on": False, "line": None}
    ma = float(m.iloc[-10:].mean())
    return {"on": bool(m.iloc[-1] > ma), "line": round(ma), "month": str(m.index[-1])}


def korea(kospi: pd.Series, breadth: float, day) -> dict:
    k = kospi.dropna()
    k = k[k.index <= pd.Timestamp(day)]
    r60, ma = float(k.iloc[-1] / k.iloc[-61] - 1), float(k.iloc[-200:].mean())
    return {"on": bool(r60 > .05 and k.iloc[-1] > ma and breadth >= .5), "r60": round(r60 * 100, 1), "line": round(ma, 1), "breadth": round(breadth * 100)}


def targets(etf: dict, kospi: pd.Series, breadth: float, day) -> dict:
    s = {"kr": korea(kospi, breadth, day), "us": monthly(etf["us"].Close, day), "gold": monthly(etf["gold"].Close, day)}
    for k in s:
        s[k]["w"] = 1 / 3 if s[k]["on"] else 0.0
    return s


def new_account(day) -> dict:
    return {"start": str(pd.Timestamp(day).date()), "cash0": CASH0, "cash": float(CASH0), "pos": [], "etf": {}, "tax": 0.0, "last": None, "plan": None, "hist": [], "trades": []}


def _row(df, d):
    try:
        r = df.loc[pd.Timestamp(d)]
        return r if float(r.get("Volume", 1) or 0) > 0 and float(r.Open or 0) > 0 else None
    except KeyError:
        return None


def _last(df, d):
    c = df.Close[df.index <= pd.Timestamp(d)].dropna()
    return float(c.iloc[-1]) if len(c) else None


def _etf_sell(A, k, won, px):
    h = A["etf"][k]
    q = min(h["q"], won / px)
    g = q * (px - h["px"])
    tax = ETF[k][2] * g if g > 0 else 0.0
    A["cash"] += q * px * (1 - ETF_C) - tax
    A["tax"] += tax
    h["q"] -= q
    if h["q"] * px < 1000:
        A["cash"] += h["q"] * px
        A["etf"].pop(k)


def equity(A, prices, etf, d) -> float:
    return A["cash"] + sum(p["q"] * (_last(prices[p["code"]], d) if p["code"] in prices else p["px"]) for p in A["pos"]) + \
        sum(h["q"] * _last(etf[k], d) for k, h in A["etf"].items())


def step(A: dict, d, prices: dict, etf: dict, day_picks: list, tg: dict, kospi_close: float) -> dict:
    """거래일 d 하루: 어제 세운 계획을 시가에 실행 → 종가로 평가 → 내일 계획."""
    d = pd.Timestamp(d)
    pl = A.get("plan")
    if pl:
        e0 = pl["eq"]
        for p in [p for p in A["pos"] if p.get("sell")]:
            r = _row(prices[p["code"]], d) if p["code"] in prices else None
            if r is None:
                continue                                              # 거래정지면 열리는 날 판다
            c = sell_cost(d)
            A["cash"] += p["q"] * float(r.Open) * (1 - c)
            ret = float(r.Open) * (1 - c) / (p["px"] * (1 + BUY_C)) - 1
            A["trades"].append({"code": p["code"], "name": p["name"], "in": p["d"], "out": str(d.date()), "px0": p["px"], "px1": float(r.Open), "ret": round(ret * 100, 2)})
            A["pos"].remove(p)
        px = {k: (float(x.Open) if (x := _row(etf[k], d)) is not None else _last(etf[k], d)) for k in ETF}
        need = sum(b["amt"] for b in pl["buy"]) * 1.01 - A["cash"]
        for k in ("cd", "kr", "us", "gold"):                          # 살 돈이 모자라면 ETF를 판다(꺼진 것부터)
            if need > 0 and k in A["etf"]:
                v = A["etf"][k]["q"] * px[k]
                _etf_sell(A, k, min(v, need * 1.002), px[k])
                need = sum(b["amt"] for b in pl["buy"]) * 1.01 - A["cash"]
        for b in pl["buy"]:
            r = _row(prices[b["code"]], d) if b["code"] in prices else None
            if r is None or len(A["pos"]) >= R.SLOTS or sum(p["code"] == b["code"] for p in A["pos"]) >= R.LOTS:
                continue
            o, l = float(r.Open), float(r.Low)
            fill = o if o <= b["limit"] else b["limit"] if l <= b["limit"] else None
            if not fill:
                continue
            q = int(b["amt"] // fill)
            if q < 1 or q * fill * (1 + BUY_C) > A["cash"]:
                continue
            A["cash"] -= q * fill * (1 + BUY_C)
            A["pos"].append({"code": b["code"], "name": b["name"], "q": q, "px": fill, "d": str(d.date()), "n": 0})
        idle = A["cash"] + sum(h["q"] * px[k] for k, h in A["etf"].items())
        want = {k: pl["w"][k] * idle for k in ("kr", "us", "gold")}
        want["cd"] = max(0.0, idle - sum(want.values())) * .995
        for k in ETF:
            v = A["etf"][k]["q"] * px[k] if k in A["etf"] else 0.0
            if v > 0 and (want[k] <= 0 or v - want[k] > BAND * e0):
                _etf_sell(A, k, v - want[k], px[k])
        for k in ETF:
            v = A["etf"][k]["q"] * px[k] if k in A["etf"] else 0.0
            x = min(want[k] - v, A["cash"])
            if x > (BAND * e0 if v > 0 else 10000):
                q = x * (1 - ETF_C) / px[k]
                h = A["etf"].setdefault(k, {"q": 0.0, "px": 0.0})
                h["px"] = (h["px"] * h["q"] + x) / (h["q"] + q)
                h["q"] += q
                A["cash"] -= x
    eq = equity(A, prices, etf, d)
    for p in A["pos"]:
        df = prices.get(p["code"])
        p["n"] += 1
        if df is None:
            continue
        c = df.Close[df.index <= d].astype(float).dropna()
        r2 = float(R.rsi(c.to_frame(), 2).iloc[-1, 0])
        p["sell"] = bool(p.get("sell") or r2 > R.RSI_EXIT or p["n"] >= R.HMAX or c.iloc[-1] <= p["px"] * (1 - R.STOP))
        p["why"] = "단기 반등" if r2 > R.RSI_EXIT else "보유 15일" if p["n"] >= R.HMAX else "손절" if p["sell"] else None
        p["line"] = round(R.sell_line(c) or 0)
    held = {}
    for p in A["pos"]:
        held.setdefault(p["code"], []).append(p)
    more = lambda x: len(L := held.get(x["code"], [])) < R.LOTS and all(not p.get("sell") and x["close"] <= p["px"] for p in L)     # 처음이거나, 더 싸진 종목 한 번 더
    free = R.SLOTS - sum(not p.get("sell") for p in A["pos"])
    buy = [{"code": x["code"], "name": x["name"], "amt": round(R.PER * eq), "limit": x["limit"], "close": x["close"], **({"add": True} if x["code"] in held else {})}
           for x in day_picks if more(x)][:max(0, min(free, R.PER_DAY))]
    A["plan"] = {"date": str(d.date()), "eq": round(eq), "buy": buy, "sell": [p["code"] for p in A["pos"] if p.get("sell")], "w": {k: tg[k]["w"] for k in ("kr", "us", "gold")}}
    A["hist"].append([str(d.date()), round(eq), round(float(kospi_close), 2)])
    A["last"] = str(d.date())
    return A


def view(A: dict, prices: dict, etf: dict, tg: dict) -> dict:
    """화면용 요약: 지금 비중, 내일 할 일, 보유 종목, 끝난 매매, 자산 흐름."""
    d = A["last"]
    eq = equity(A, prices, etf, d)
    pct = lambda v: round(v / eq * 100, 1)
    G = {}                                                            # 같은 종목 두 몫은 한 줄로. 한 몫만 팔 때는 따로 보여 준다
    for p in A["pos"]:
        G.setdefault((p["code"], bool(p.get("sell"))), []).append(p)
    hold = []
    for (c, sell), L in G.items():
        q, now = sum(p["q"] for p in L), _last(prices[c], d) if c in prices else L[0]["px"]
        hold.append({"code": c, "name": L[0]["name"], "px": round(sum(p["q"] * p["px"] for p in L) / q, 2), "now": now, "d": L[0]["d"], "n": L[0]["n"], "sell": sell,
                     "why": L[0].get("why"), "line": L[0].get("line"), "w": pct(q * now), "lots": len(L), "part": (c, not sell) in G})
    for h in hold:
        h["ret"] = round((h["now"] / h["px"] - 1) * 100, 2)
    n_buy = len(A["plan"]["buy"])
    stay = sum(h["w"] for h in hold if not h["sell"]) + n_buy * R.PER * 100
    rest = max(0.0, 100 - stay)
    al = [{"k": "stock", "name": "급락 반등 종목", "w": round(stay, 1), "on": bool(n_buy or any(not h["sell"] for h in hold))}]
    for k in ("kr", "us", "gold"):
        al.append({"k": k, "code": ETF[k][0], "name": ETF[k][1], "w": round(rest * tg[k]["w"], 1), "on": tg[k]["on"], "line": tg[k].get("line"), "close": _last(etf[k], d)})
    al.append({"k": "cd", "code": ETF["cd"][0], "name": ETF["cd"][1], "w": round(100 - sum(x["w"] for x in al), 1), "on": True, "close": _last(etf["cd"], d)})
    now = {k: pct(h["q"] * _last(etf[k], d)) for k, h in A["etf"].items()}
    for x in al[1:]:
        x["now"] = now.get(x["k"], 0.0)
    h = A["hist"]
    return {"start": A["start"], "asof": d, "eq": round(eq), "ret": round((eq / A["cash0"] - 1) * 100, 2), "kospi": round((h[-1][2] / h[0][2] - 1) * 100, 2),
            "alloc": al, "hold": hold, "buy": A["plan"]["buy"], "trades": A["trades"][-60:][::-1], "hist": h[-500:]}


def run(path: Path, days: list, prices: dict, etf: dict, kospi: pd.Series, picks_by_day: dict, breadth_by_day: dict, start=None):
    """저장된 모의계좌를 불러와 아직 처리하지 않은 거래일을 차례로 굴린다."""
    A = json.loads(path.read_text(encoding="utf-8")) if path.exists() else new_account(start or days[-1])
    todo = [x for x in days if A["last"] is None and x == pd.Timestamp(A["start"]) or A["last"] and x > pd.Timestamp(A["last"])]
    tg = None
    for x in todo:
        k = str(x.date())
        tg = targets(etf, kospi, breadth_by_day[k], x)
        A = step(A, x, prices, etf, picks_by_day.get(k, []), tg, float(kospi[kospi.index <= x].iloc[-1]))
    if tg is None:
        x = pd.Timestamp(A["last"] or days[-1])
        tg = targets(etf, kospi, breadth_by_day.get(str(x.date()), .5), x)
    return A, tg
