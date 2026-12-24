"""20년 재검증(당시 시가총액 기준): 기존 기법 + 저명한 저서 14개 기법. 결과: research/books.json
통과 기준(결과 보기 전 고정): 거래 단위 — 두 반쪽(2007~16, 2017~26) 모두 순수익이 양수이고 같은 청산의 무작위 매수보다 0.3%p 이상 높을 것.
운용 단위 — 두 반쪽 모두 연수익·샤프가 비교 규칙보다 높고 최대 낙폭이 -20%보다 얕을 것."""
import json, sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import numpy as np, pandas as pd
import books
books.install()
import sim20 as S
SX = S.SX
OUT = {"tech": {}, "port": {}}
h1 = S.idx < pd.Timestamp("2017-01-01")
MK = {"all": np.ones(len(S.cols), bool), "kospi": ~S.IS_KQ}


def tech(sig, rule, mk):
    m = sig.fillna(False).values & MK[mk][None, :]
    m[:S.d0] = False; m[S.nd - 21:] = False
    d, c = np.nonzero(m)
    if len(d) < 80:
        return None
    df = pd.DataFrame({"d": d, "c": c, "a": S.amt20[d, c]}).sort_values(["d", "a"], ascending=[True, False]).groupby("d").head(20)
    d, c = df.d.values, df.c.values
    r, dy = SX._exits(S.P, S.X, d, c, rule)
    ok = np.isfinite(r); d, r = d[ok], r[ok]
    f = lambda q: [int(q.sum()), round(float(r[q].mean()) * 100, 2), round(float((r[q] > 0).mean()) * 100, 1)] if q.sum() > 30 else None
    dm = pd.Series(r).groupby(d).mean(); yr = pd.Series(r).groupby(S.years[d]).mean()
    return {"all": f(np.ones(len(r), bool)), "h1": f(h1[d]), "h2": f(~h1[d]), "t": round(float(dm.mean() / dm.std() * len(dm) ** .5), 1), "plus": int((yr > 0).sum()), "years": len(yr)}


for mk in MK:
    base = {ru: tech(S.X["S"]["_base"], ru, mk) for ru in SX.RULES}
    OUT["tech"][mk] = {"_base": base}
    for k, s_ in SX.SETUPS.items():
        if k not in S.X["S"]:
            continue
        x = tech(S.X["S"][k], s_["rule"], mk)
        if x and x["h1"] and x["h2"]:
            b = base[s_["rule"]]
            x["ok"] = bool(all(x[h][1] > 0 and x[h][1] - b[h][1] >= .3 for h in ("h1", "h2")))
            x["edge"] = [round(x[h][1] - b[h][1], 2) for h in ("h1", "h2")]
        OUT["tech"][mk][k] = x
        S.log(mk, k, x)
    S.log(mk, "무작위", base)

OKM0 = {k: dict(v) for k, v in S.OKM.items()}
REV0 = set(S.REV)
BASE = {"no_stop_rev": True, "stop_k": 1.5, "limit": .01, "mkt": "KOSPI", "fam": "all", "per": .07, "slots": 5, "rev_stop": .35, "hmax_rev": 15,
        "cash_yield": True, "park": True, "park_breadth": True, "day": .30}
cur = {"dip", "rsi2", "rsi30", "pull"}
grp = lambda *g: {k for k, v in books.NEW.items() if v[2] in g}
okk = {k for k, v in OUT["tech"]["kospi"].items() if v and v.get("ok")}
SETS = {"now": cur, "now-dip": cur - {"dip"}, "now+connors": cur | grp("connors"), "now+fade": cur | grp("fade"), "now+rev all": cur | grp("connors", "fade"),
        "now+trend": cur | grp("trend"), "passed only": okk, "now+passed": cur | okk, "park only": set()}


def go(keys, cfg, always=False):
    S._PICKS.clear()
    S.REV.clear(); S.REV.update(REV0 | {k for k in keys if k in books.NEW and books.NEW[k][1] == "mr5"})
    S.OKM.clear()
    for ym, v in OKM0.items():
        S.OKM[ym] = {(k, g): (v.get((k, g), 0.01)) for k in keys for g in S.G} if always else {kk: x for kk, x in v.items() if kk[0] in keys}
    e, i, f, tr = S.run({**BASE, **cfg})
    w = 0
    for y in range(2007, 2027):
        a, b = S.seg(f"{y}-01-01", f"{y}-12-31"); w += e[b] / e[a - 1] >= S.K[b] / S.K[a - 1]
    ms = {h: S.metrics(e, i, f, tr, *S.seg(*r)) for h, r in (("all", ("2007-01-01", "2026-12-31")), ("h1", S.HOLD), ("h2", S.DESIGN))}
    return {h: {k: m.get(k) for k in ("cagr", "mdd", "sharpe", "n", "win", "avg", "expo", "etf")} for h, m in ms.items()} | {"wins": int(w)}


for nm, keys in SETS.items():
    for al in (False, True):
        for per, sl in ((.07, 5), (.10, 5), (.05, 10)):
            if not keys and (al or per != .07):
                continue
            k_ = f"{nm} | {'항상' if al else '월별 채택'} | {per}x{sl}"
            OUT["port"][k_] = go(keys, {"per": per, "slots": sl}, al)
            r = OUT["port"][k_]; S.log(k_, [[r[h][x] for x in ("cagr", "mdd", "sharpe", "n", "win", "avg")] for h in ("all", "h1", "h2")], r["wins"])
OUT["sets"] = {k: sorted(v) for k, v in SETS.items()}
json.dump(OUT, open(S.OUT / "books.json", "w"), ensure_ascii=False, indent=1, default=float)
S.log("끝")
