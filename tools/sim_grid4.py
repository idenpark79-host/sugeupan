"""해마다 코스피를 이기면서 낙폭은 작게: 지수 ETF(KODEX 200) 보유 조건·비중·변동성 목표 + 종목 반등 매매 (레버리지·인버스 없음).
고르는 규칙(결과 보기 전 고정): 낙폭 한도 L(-20/-25/-30/-35%)마다, 두 반쪽(2007~16, 2017~26) 모두 낙폭이 L보다 얕고
연수익률이 그 반쪽 코스피 이상인 안 중에서 ① 두 반쪽 '코스피를 이긴 해 수'의 작은 쪽 최대 ② 같으면 두 반쪽 초과 연수익의 작은 쪽 최대.
결과: research/grid4.json"""
from __future__ import annotations
import itertools, json, math, multiprocessing as mp, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim20 as S

t0 = time.time()
log = lambda *a: print(f"[grid4 {time.time() - t0:6.0f}s]", *a, flush=True)
BASE4 = {"per": .07, "slots": 5, "fam": "rev", "rev_stop": .35, "hmax_rev": 15, "cash_yield": 1}
GRID = {"idx_on": ["phase_up", "ma200", "ma200_b", "ma120_m", "ma50_200", "dual", "always"], "idx_w": [.5, .7, .85, 1.0], "idx_off_w": [0, .2],
        "idx_vt": [0, .15, .20, .25], "band": [.05, .10], "per_on": [.05, .07, .10], "slots_on": [3, 5, 8], "per_off": [.07, .10, .13],
        "slots_off": [5, 7], "fam_on": ["rev", "dip_rsi2", "none", "rev_mom"], "fam_off": ["rev", "dip_rsi2"], "hmax_rev": [15, 20]}
NOWCFG = {**BASE4, "park": True, "park_breadth": True}
HYP = {"core_ma200": {"idx_on": "ma200", "idx_w": 1.0, "idx_off_w": 0, "idx_vt": 0, "band": .05, "per_on": .07, "slots_on": 5, "per_off": .07, "slots_off": 5, "fam_on": "rev", "fam_off": "rev", "hmax_rev": 15},
       "core_dual_vt20": {"idx_on": "dual", "idx_w": 1.0, "idx_off_w": 0, "idx_vt": .20, "band": .05, "per_on": .05, "slots_on": 3, "per_off": .10, "slots_off": 7, "fam_on": "rev", "fam_off": "rev", "hmax_rev": 15},
       "buyhold_index": {"idx_on": "always", "idx_w": 1.0, "idx_off_w": 1.0, "idx_vt": 0, "band": .10, "per_on": .07, "slots_on": 5, "per_off": .07, "slots_off": 5, "fam_on": "none", "fam_off": "none", "hmax_rev": 15}}
SPEC = {"base": None}
N = int(os.environ.get("GRID_N", 3000))
NB = 8
FIXED = {"no_stop_rev": True, "stop_k": 1.5, "limit": .01, "mkt": "KOSPI", "fam": "rev", **BASE4}
NOW = {"per": .07, "slots": 5, "fam": "rev", "rev_stop": .35, "hmax_rev": 15, "park": True, "park_breadth": True, "cash_yield": True}


def to_cfg(pt):
    c = {**FIXED, **{k: v for k, v in pt.items() if v is not None}}
    c["per"] = c.get("per_off", .07)
    c["slots"] = int(c.get("slots_off", 5))
    for k in list(c):
        if k.startswith("slots_"):
            c[k] = int(c[k])
    c["cash_yield"] = bool(c.get("cash_yield", 0))
    c["rev_stop"] = abs(c.get("rev_stop", .35))
    c["day"] = max(.30, max(c.get(f"per_{p}", c["per"]) for p in ("on", "off")) * 3)
    return c


keys = list(GRID)
rng = np.random.default_rng(20261222)
pts, seen = [("now", None)], set()
for nm, h in HYP.items():
    pts.append((f"hyp_{nm}", h))
size = int(np.prod([len(v) for v in GRID.values()]))
while len(pts) < min(N, size + len(HYP) + 1):
    pt = {k: GRID[k][rng.integers(len(GRID[k]))] for k in keys}
    tp = tuple(json.dumps(pt[k]) for k in keys)
    if tp not in seen:
        seen.add(tp); pts.append((f"r{len(pts)}", pt))
for t in range(S.d0 - 1, S.d1 + 1):
    S.picks(t)
a_all, b_all = S.d0, S.d1
a_h, b_h = S.seg(*S.HOLD)
a_d, b_d = S.seg(*S.DESIGN)
edges = np.linspace(a_all, b_all + 1, NB + 1).astype(int)


def job(item):
    nm, pt = item
    try:
        eqs, invs, etfs, tr = S.run({**FIXED, **NOWCFG} if pt is None else to_cfg(pt))
    except Exception as e:
        return nm, None, str(e)[:200]
    e = eqs[a_all - 1:b_all + 1]
    yr = {}
    for y in range(S.idx[a_all].year, S.idx[b_all].year + 1):
        a, b = S.seg(f"{y}-01-01", f"{y}-12-31")
        yr[y] = (round((eqs[b] / eqs[a - 1] - 1) * 100, 1), round((S.K[b] / S.K[a - 1] - 1) * 100, 1))
    return nm, ((e[1:] / e[:-1] - 1).astype(np.float32),
                {"all": S.metrics(eqs, invs, etfs, tr, a_all, b_all), "hold": S.metrics(eqs, invs, etfs, tr, a_h, b_h),
                 "design": S.metrics(eqs, invs, etfs, tr, a_d, b_d), "phase": S.by_phase(eqs, invs, tr, a_all, b_all), "yr": yr}), None


if __name__ == "__main__":
    log("경우", len(pts), "· 격자", size)
    R, ERR = {}, {}
    with mp.get_context("fork").Pool(os.cpu_count()) as pool:
        for nm, res, err in pool.imap_unordered(job, pts, chunksize=4):
            (ERR.__setitem__(nm, err) if err else R.__setitem__(nm, res))
    names_ = [nm for nm, _ in pts if nm in R]
    PT = dict(pts)
    M = {nm: R[nm][1] for nm in names_}
    D = np.vstack([R[nm][0] for nm in names_])
    bidx = np.searchsorted(edges[1:-1] - a_all, np.arange(D.shape[1]), side="right")
    mu_b = np.array([[D[i, bidx == b].mean() for b in range(NB)] for i in range(len(names_))])
    nb_ = np.array([(bidx == b).sum() for b in range(NB)])

    def pbo(c):
        if len(c) < 10:
            return None
        lam = []
        for IS in itertools.combinations(range(NB), NB // 2):
            OS = [b for b in range(NB) if b not in IS]
            si, so = (mu_b[c][:, list(IS)] * nb_[list(IS)]).sum(1), (mu_b[c][:, OS] * nb_[OS]).sum(1)
            w_ = ((so < so[int(np.argmax(si))]).sum() + 1) / (len(so) + 1)
            lam.append(math.log(w_ / (1 - w_)))
        return round(float(np.mean(np.array(lam) <= 0)), 3)

    wins = lambda nm, y1, y2: sum(1 for y, (a_, b_) in M[nm]["yr"].items() if y1 <= y <= y2 and a_ >= b_)
    kh, kd = M["now"]["hold"]["kospi"], M["now"]["design"]["kospi"]
    yrs_h, yrs_d = (S.idx[a_h].year, 2016), (2017, S.idx[b_d].year)
    def key(nm):
        m = M[nm]
        return (min(wins(nm, *yrs_h), wins(nm, *yrs_d)), min(m["hold"]["cagr"] - KC["hold"], m["design"]["cagr"] - KC["design"]))
    KC = {}
    for h, (a, b) in (("hold", (a_h, b_h)), ("design", (a_d, b_d))):
        KC[h] = round(((S.K[b] / S.K[a - 1]) ** (245 / (b - a + 1)) - 1) * 100, 2)
    brief = lambda nm: {"all": [M[nm]["all"][k] for k in ("cagr", "mdd", "sharpe", "expo", "etf")], "hold": [M[nm]["hold"][k] for k in ("cagr", "mdd")],
                        "design": [M[nm]["design"][k] for k in ("cagr", "mdd")], "wins": [wins(nm, *yrs_h), wins(nm, *yrs_d)],
                        "phase": {p: [x["ann"], x["kospi_ann"], x["expo"]] for p, x in M[nm]["phase"].items()}}
    front = {}
    for L in (-20, -25, -30, -35):
        el = [nm for nm in names_ if M[nm]["hold"] and M[nm]["design"] and M[nm]["hold"]["mdd"] >= L and M[nm]["design"]["mdd"] >= L
              and M[nm]["hold"]["cagr"] >= KC["hold"] and M[nm]["design"]["cagr"] >= KC["design"]]
        if not el:
            continue
        b = max(el, key=key)
        nb = [x for x in el if x != b and PT[x] and PT[b] and sum(json.dumps(PT[x].get(k)) != json.dumps(PT[b].get(k)) for k in keys) <= 2]
        front[str(L)] = {"pick": b, "pt": PT[b], "n": len(el), **brief(b), "yr": M[b]["yr"],
                         "nbr": [len(nb), float(np.median([key(x)[0] for x in nb])) if nb else None, round(float(np.median([M[x]["all"]["cagr"] for x in nb])), 2) if nb else None],
                         "pbo": pbo([names_.index(x) for x in el])}
    marg = {k: {json.dumps(v): [round(float(np.mean(z)), 2) if (z := [key(nm)[0] for nm in names_ if PT[nm] and json.dumps(PT[nm].get(k)) == json.dumps(v)]) else None,
                                round(float(np.mean([M[nm]["all"]["mdd"] for nm in names_ if PT[nm] and json.dumps(PT[nm].get(k)) == json.dumps(v)] or [np.nan])), 1)]
                for v in GRID[k]} for k in keys}
    gpt = None
    out = {"n": len(names_), "err": ERR, "kospi_cagr": KC, "now": {**brief("now"), "yr": M["now"]["yr"]}, "gpt_select": gpt, "hyp": {nm: brief(nm) for nm in names_ if nm.startswith("hyp_")},
           "front": front, "marg": marg}
    json.dump(out, open(S.OUT / "grid4.json", "w"), ensure_ascii=False, indent=1, default=str)
    log("끝")
