"""국면별(상승·횡보·하락) 손잡이 격자 — 설계는 ChatGPT, 실행은 Claude. 격자는 research_static/grid3.json.
고르는 규칙은 grid2와 같음: 낙폭 한도마다 두 반쪽 모두 한도 안·샤프 양수인 안 중 '두 반쪽 연수익률의 낮은 쪽' 최대, 이웃 중앙값·PBO 함께.
결과: research/grid3.json"""
from __future__ import annotations
import itertools, json, math, multiprocessing as mp, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim20 as S

t0 = time.time()
log = lambda *a: print(f"[grid3 {time.time() - t0:6.0f}s]", *a, flush=True)
SPEC = json.load(open(Path(__file__).resolve().parents[1] / "research_static" / "grid3.json"))
GRID, HYP = SPEC["grid"], SPEC.get("hyp", {})
N = int(os.environ.get("GRID_N", 3000))
NB = 8
FIXED = {"no_stop_rev": True, "stop_k": 1.5, "limit": .01, "mkt": "KOSPI", "fam": "rev"}
NOW = {"per": .07, "slots": 5, "fam": "rev", "rev_stop": .35, "hmax_rev": 15, "park": True, "park_breadth": True, "cash_yield": True}


def to_cfg(pt):
    c = {**FIXED, **{k: v for k, v in pt.items() if v is not None}}
    c["per"] = c.get("per_side", c.get("per", .07))
    c["slots"] = int(c.get("slots_side", c.get("slots", 5)))
    for k in list(c):
        if k.startswith("slots_"):
            c[k] = int(c[k])
    c["cash_yield"] = bool(c.get("cash_yield", 0))
    c["rev_stop"] = abs(c.get("rev_stop", .35))
    c["day"] = max(.30, max(c.get(f"per_{p}", c["per"]) for p in ("up", "side", "down")) * 3)
    return c


keys = list(GRID)
rng = np.random.default_rng(20261222)
pts, seen = [("now", SPEC["base"])], set()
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
        eqs, invs, etfs, tr = S.run(to_cfg(pt))
    except Exception as e:
        return nm, None, str(e)[:200]
    e = eqs[a_all - 1:b_all + 1]
    return nm, ((e[1:] / e[:-1] - 1).astype(np.float32),
                {"all": S.metrics(eqs, invs, etfs, tr, a_all, b_all), "hold": S.metrics(eqs, invs, etfs, tr, a_h, b_h),
                 "design": S.metrics(eqs, invs, etfs, tr, a_d, b_d), "phase": S.by_phase(eqs, invs, tr, a_all, b_all)}), None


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

    obj = lambda nm: min(M[nm]["hold"]["cagr"], M[nm]["design"]["cagr"])
    brief = lambda nm: {"all": [M[nm]["all"][k] for k in ("cagr", "mdd", "sharpe")], "hold": [M[nm]["hold"][k] for k in ("cagr", "mdd")],
                        "design": [M[nm]["design"][k] for k in ("cagr", "mdd")],
                        "phase": {p: [x["ann"], x["kospi_ann"], x["expo"]] for p, x in M[nm]["phase"].items()}}
    front = {}
    for L in (-15, -20, -25, -30):
        el = [nm for nm in names_ if M[nm]["hold"] and M[nm]["design"] and M[nm]["hold"]["mdd"] >= L and M[nm]["design"]["mdd"] >= L
              and (M[nm]["hold"]["sharpe"] or 0) > 0 and (M[nm]["design"]["sharpe"] or 0) > 0]
        if not el:
            continue
        b = max(el, key=obj)
        nb = [x for x in el if x != b and PT[x] and PT[b] and sum(json.dumps(PT[x].get(k)) != json.dumps(PT[b].get(k)) for k in keys) <= 2]
        front[str(L)] = {"pick": b, "pt": PT[b], "n": len(el), **brief(b), "obj": round(obj(b), 2),
                         "nbr": [len(nb), round(float(np.median([obj(x) for x in nb])), 2) if nb else None], "pbo": pbo([names_.index(x) for x in el])}
    marg = {k: {json.dumps(v): round(float(np.mean([obj(nm) for nm in names_ if PT[nm] and json.dumps(PT[nm].get(k)) == json.dumps(v)] or [np.nan])), 2)
                for v in GRID[k]} for k in keys}
    # ChatGPT 채택 규칙: 두 반쪽 모두 기준보다 CAGR·샤프 이상, 낙폭 이하 → 두 기간 칼마 최솟값 상위 10% → 최빈 설정에 가장 가까운 안
    nw = M["now"]
    calm = lambda m: m["cagr"] / max(.1, -m["mdd"])
    ok = [nm for nm in names_ if nm != "now" and all(M[nm][h] and M[nm][h]["cagr"] >= nw[h]["cagr"] and (M[nm][h]["sharpe"] or 0) >= (nw[h]["sharpe"] or 0)
                                                     and M[nm][h]["mdd"] >= nw[h]["mdd"] for h in ("hold", "design"))]
    gpt = None
    if ok:
        top = sorted(ok, key=lambda nm: -min(calm(M[nm]["hold"]), calm(M[nm]["design"])))[:max(1, len(ok) // 10)]
        mode = {k: max(GRID[k], key=lambda v: sum(json.dumps(PT[x].get(k)) == json.dumps(v) for x in top)) for k in keys}
        g_ = max(top, key=lambda nm: (sum(json.dumps(PT[nm].get(k)) == json.dumps(mode[k]) for k in keys), min(calm(M[nm]["hold"]), calm(M[nm]["design"]))))
        gpt = {"pick": g_, "pt": PT[g_], "n_ok": len(ok), "n_top": len(top), "mode": mode, **brief(g_)}
    out = {"n": len(names_), "err": ERR, "now": brief("now"), "gpt_select": gpt, "hyp": {nm: brief(nm) for nm in names_ if nm.startswith("hyp_")},
           "front": front, "marg": marg}
    json.dump(out, open(S.OUT / "grid3.json", "w"), ensure_ascii=False, indent=1, default=str)
    log("끝")
