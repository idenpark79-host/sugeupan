"""낙폭 한도 안에서 수익을 최대로: 20년(2007~2026) 2,500가지 경우로 '낙폭-수익 경계선'을 그린다.

고르는 규칙 (결과 보기 전에 고정)
- 낙폭 한도 L(-15/-20/-25/-30%)마다: 2007~2016과 2017~2026 두 반쪽 모두 최대 낙폭이 L보다 얕고 샤프가 양수인 경우만 남긴다
- 그중 '두 반쪽 연수익률 중 낮은 쪽'이 가장 큰 경우를 고른다 (한쪽 시기 대박에 끌려가지 않게)
- 고른 안과 설정이 2개 이하만 다른 이웃들의 중앙값도 함께 본다 (한 점짜리 우연인지, 넓은 고원인지)
- CSCV로 과최적화 확률(PBO)을 잰다
추가된 수익 장치: 남는 현금 CD금리 ETF 이자(CD 91일 연평균 - 0.1%p), 비중·종목 수 확대, 상승·횡보장 지수 ETF 코어
결과: research/grid2.json"""
from __future__ import annotations
import itertools, json, math, multiprocessing as mp, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim20 as S

t0 = time.time()
log = lambda *a: print(f"[grid2 {time.time() - t0:6.0f}s]", *a, flush=True)
N = int(os.environ.get("GRID_N", 2500))
NB = 8
DIMS = {
    "per": [.07, .10, .15, .20],
    "slots": [5, 8, 10, 15],
    "volsize": [0, .006, .010, .015],
    "fam": ["rev", "rev_only", "dip_rsi2"],
    "rev_stop": [.15, .25, .35],
    "hmax_rev": [5, 10, 15],
    "park": ["none", "up_b", "up_b_core30", "up_b_core60", "up_b_core100"],
    "cash_yield": [0, 1],
    "limit": [.01, .03],
    "mkt": ["KOSPI", "all"],
}
NOW = {"per": .07, "slots": 5, "volsize": .006, "fam": "rev", "rev_stop": .25, "hmax_rev": 10, "park": "up_b", "cash_yield": 0, "limit": .01, "mkt": "KOSPI"}


def to_cfg(pt):
    c = {"per": pt["per"], "slots": pt["slots"], "limit": pt["limit"], "day": max(.30, pt["per"] * 3), "no_stop_rev": True, "stop_k": 1.5,
         "fam": pt["fam"], "rev_stop": pt["rev_stop"], "hmax_rev": pt["hmax_rev"]}
    if pt["volsize"]:
        c["volsize"] = pt["volsize"]
    if pt["cash_yield"]:
        c["cash_yield"] = True
    if pt["mkt"] == "KOSPI":
        c["mkt"] = "KOSPI"
    c.update({"none": {}, "up_b": {"park": True, "park_breadth": True},
              "up_b_core30": {"park": True, "park_breadth": True, "core200": .3},
              "up_b_core60": {"park": True, "park_breadth": True, "core200": .6},
              "up_b_core100": {"park": True, "park_breadth": True, "core200": 1.0}}[pt["park"]])
    return c


keys = list(DIMS)
rng = np.random.default_rng(20261221)
pts, seen = [("now", NOW)], {tuple(NOW[k] for k in keys)}
for k in keys:
    for v in DIMS[k]:
        pt = {**NOW, k: v}
        tp = tuple(pt[x] for x in keys)
        if tp not in seen:
            pts.append((f"one:{k}={v}", pt)); seen.add(tp)
while len(pts) < N:
    pt = {k: DIMS[k][rng.integers(len(DIMS[k]))] for k in keys}
    tp = tuple(pt[x] for x in keys)
    if tp not in seen:
        pts.append((f"r{len(pts)}", pt)); seen.add(tp)
for t in range(S.d0 - 1, S.d1 + 1):
    S.picks(t)
a_all, b_all = S.d0, S.d1
a_h, b_h = S.seg(*S.HOLD)
a_d, b_d = S.seg(*S.DESIGN)
edges = np.linspace(a_all, b_all + 1, NB + 1).astype(int)


def job(item):
    nm, pt = item
    try:
        eqs, invs, etfs, tr = S.run(to_cfg(pt))
    except Exception as e:
        return nm, None, str(e)[:200]
    e = eqs[a_all - 1:b_all + 1]
    return nm, ((e[1:] / e[:-1] - 1).astype(np.float32),
                {"all": S.metrics(eqs, invs, etfs, tr, a_all, b_all), "hold": S.metrics(eqs, invs, etfs, tr, a_h, b_h),
                 "design": S.metrics(eqs, invs, etfs, tr, a_d, b_d)}), None


if __name__ == "__main__":
    log("경우의 수", len(pts), "· 전체 격자", int(np.prod([len(v) for v in DIMS.values()])), "·", os.cpu_count(), "코어")
    R, ERR = {}, {}
    with mp.get_context("fork").Pool(os.cpu_count()) as pool:
        for i, (nm, res, err) in enumerate(pool.imap_unordered(job, pts, chunksize=4)):
            (ERR.__setitem__(nm, err) if err else R.__setitem__(nm, res))
            if i % 250 == 0:
                log("  진행", i)
    names_ = [nm for nm, _ in pts if nm in R]
    PT = dict(pts)
    M = {nm: R[nm][1] for nm in names_}
    D = np.vstack([R[nm][0] for nm in names_])
    T = D.shape[1]
    bidx = np.searchsorted(edges[1:-1] - a_all, np.arange(T), side="right")
    mu_b = np.array([[D[i, bidx == b].mean() for b in range(NB)] for i in range(len(names_))])
    nb_ = np.array([(bidx == b).sum() for b in range(NB)])

    def pbo(cands):
        """CSCV: 8구간 중 4구간 수익률로 고른 1등이 나머지 4구간에서 중간 아래로 떨어지는 비율."""
        if len(cands) < 10:
            return None
        lams = []
        for IS in itertools.combinations(range(NB), NB // 2):
            OS = [b for b in range(NB) if b not in IS]
            si = (mu_b[cands][:, list(IS)] * nb_[list(IS)]).sum(1)
            so = (mu_b[cands][:, OS] * nb_[OS]).sum(1)
            best = int(np.argmax(si))
            w_ = ((so < so[best]).sum() + 1) / (len(so) + 1)
            lams.append(math.log(w_ / (1 - w_)))
        return round(float(np.mean(np.array(lams) <= 0)), 3)

    def objv(nm):
        m = M[nm]
        return min(m["hold"]["cagr"], m["design"]["cagr"])

    frontier = {}
    for L in (-15, -20, -25, -30):
        elig = [nm for nm in names_ if M[nm]["hold"] and M[nm]["design"] and M[nm]["hold"]["mdd"] >= L and M[nm]["design"]["mdd"] >= L
                and (M[nm]["hold"]["sharpe"] or 0) > 0 and (M[nm]["design"]["sharpe"] or 0) > 0]
        if not elig:
            frontier[str(L)] = None
            continue
        best = max(elig, key=objv)
        bp = PT[best]
        nbr = [nm for nm in elig if nm != best and sum(PT[nm][k] != bp[k] for k in keys) <= 2]
        frontier[str(L)] = {"pick": best, "pt": bp, "n_elig": len(elig), **{k: M[best][k] for k in ("all", "hold", "design")},
                            "obj": round(objv(best), 2), "nbr_n": len(nbr),
                            "nbr_obj_median": round(float(np.median([objv(x) for x in nbr])), 2) if nbr else None,
                            "nbr_cagr_median": round(float(np.median([M[x]["all"]["cagr"] for x in nbr])), 2) if nbr else None,
                            "pbo": pbo([names_.index(x) for x in elig])}
        log("낙폭 한도", L, best, bp, "전체", M[best]["all"]["cagr"], M[best]["all"]["mdd"], "봉인", M[best]["hold"]["cagr"], "설계", M[best]["design"]["cagr"],
            "이웃 중앙값", frontier[str(L)]["nbr_obj_median"], "PBO", frontier[str(L)]["pbo"])
    marg = {k: {str(v): {"n": len(ii := [nm for nm in names_ if PT[nm][k] == v]),
                         "cagr": round(float(np.mean([M[nm]["all"]["cagr"] for nm in ii])), 2),
                         "mdd": round(float(np.mean([M[nm]["all"]["mdd"] for nm in ii])), 2),
                         "obj": round(float(np.mean([objv(nm) for nm in ii])), 2)} for v in DIMS[k]} for k in keys}
    # 고른 안들 상세 (연도별·국면·곡선)
    detail = {}
    for L, f in frontier.items():
        if not f:
            continue
        eqs, invs, etfs, tr = S.run(to_cfg(f["pt"]))
        detail[L] = {"yearly": {str(y): (lambda m: m and {k: m[k] for k in ("ret", "mdd", "kospi")})(S.metrics(eqs, invs, etfs, tr, *S.seg(f"{y}-01-01", f"{y}-12-31")))
                                for y in range(S.idx[a_all].year, S.idx[b_all].year + 1)},
                     "phase": S.by_phase(eqs, invs, tr, a_all, b_all), "era": S.by_era(eqs, a_all, b_all),
                     "curve": [[str(S.idx[t].date()), round(float(eqs[t]))] for t in range(a_all, b_all + 1, 20)]}
    out = {"n": len(names_), "errors": ERR, "frontier": frontier, "marginal": marg, "detail": detail,
           "now": {k: M["now"][k] for k in ("all", "hold", "design")},
           "kospi": {"all": M["now"]["all"]["kospi"], "hold": M["now"]["hold"]["kospi"], "design": M["now"]["design"]["kospi"],
                     "mdd": round(float((S.K[a_all - 1:b_all + 1] / np.maximum.accumulate(S.K[a_all - 1:b_all + 1]) - 1).min()) * 100, 1)},
           "kospi_curve": [[str(S.idx[t].date()), round(float(S.K[t] / S.K[a_all - 1] * S.CAP))] for t in range(a_all, b_all + 1, 20)]}
    json.dump(out, open(S.OUT / "grid2.json", "w"), ensure_ascii=False, indent=1, default=str)
    log("끝")
