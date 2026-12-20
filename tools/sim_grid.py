"""수많은 경우의 수를 20년(2007~2026)에 돌리고, 과최적화를 통계로 걸러 고르는 검증 (Claude × ChatGPT).

과최적화 방지 (결과 보기 전에 고정)
1. 구간 8개(약 2.5년씩)로 나눠 구간별 샤프를 따로 잰다. 고르는 기준은 '8개 구간 샤프의 중앙값'(한두 해 대박에 끌려가지 않게)
2. 조건: 2007~2016과 2017~2026 두 반쪽 모두에서 지금 규칙보다 샤프가 높고, 20년 최대 낙폭이 -35%보다 얕을 것
3. CSCV(조합 대칭 교차검증)로 '과최적화 확률(PBO)'을 잰다: 8개 구간 중 4개로 고른 1등이 나머지 4개에서 중간 아래로 떨어지는 비율
4. 디플레이티드 샤프(DSR): 시험한 경우의 수만큼 운으로 나올 수 있는 샤프를 빼고도 남는지
5. 한 칸 최고점보다 '고원'을 본다: 각 설정값이 바뀔 때 평균 성적이 어떻게 움직이는지(한계 효과)
국장 특성: 연도별 증권거래세, 가격제한폭(±15%→±30%)과 상·하한가 체결 불가, 상장폐지 종목, 공매도 금지 기간, 연말 대주주 매물, 테마 과열
결과: research/grid.json"""
from __future__ import annotations
import itertools, json, math, multiprocessing as mp, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim20 as S

t0 = time.time()
log = lambda *a: print(f"[grid {time.time() - t0:6.0f}s]", *a, flush=True)
N = int(os.environ.get("GRID_N", 3000))
NB = 8
DIMS = {
    "per": [.07, .10, .15],                    # 종목당 비중
    "slots": [5, 8, 12],                       # 최대 종목 수
    "volsize": [0, .006, .010],                # 변동성 역비중(순자산 위험 %)
    "stop_k": [.7, 1.0, 1.5],                  # 손절 거리 배율
    "no_stop_rev": [0, 1],                     # 반등형 가격 손절 없음
    "park": ["none", "up", "up_breadth", "up_breadth_capvol", "core50"],   # 남는 현금 지수 ETF
    "cap200": [0, .3],                         # 코스피 200일선 아래 총한도
    "fam": ["all", "rev", "no_mom", "no_pat", "trend"],                   # 쓰는 기법 묶음
    "mom_up": [0, 1],                          # 모멘텀 기법은 상승장에서만
    "macro": ["off", "shock", "full"],         # 대외 변수
    "seasonal": [0, 1],                        # 12월 15일 이후 신규 매수 쉼
    "overheat": [0, 1],                        # 테마 과열 제외
    "mkt": ["all", "KOSPI"],                   # 시장
    "limit": [.01, .03],                       # 매수 지정가
    "timestop": [0, 1],                        # 시간 손절
}
BASE_PT = {"per": .10, "slots": 5, "volsize": 0, "stop_k": 1.0, "no_stop_rev": 0, "park": "none", "cap200": 0, "fam": "all",
           "mom_up": 0, "macro": "off", "seasonal": 0, "overheat": 0, "mkt": "all", "limit": .03, "timestop": 0}
PRE = {"base": BASE_PT,
       "gpt_combo": {**BASE_PT, "volsize": .008, "park": "up_breadth_capvol"},
       "claude_park": {**BASE_PT, "park": "up_breadth"}}


def to_cfg(pt):
    c = {"per": pt["per"], "slots": pt["slots"], "limit": pt["limit"], "day": max(.30, pt["per"] * 3)}
    if pt["volsize"]:
        c["volsize"] = pt["volsize"]
    if pt["stop_k"] != 1.0:
        c["stop_k"] = pt["stop_k"]
    for k in ("no_stop_rev", "mom_up", "seasonal", "overheat", "timestop"):
        if pt[k]:
            c[k] = True
    c.update({"none": {}, "up": {"park": True}, "up_breadth": {"park": True, "park_breadth": True},
              "up_breadth_capvol": {"park": True, "park_breadth": True, "etf_cap": True, "etf_vol": True},
              "core50": {"core200": .5, "etf_vol": True}}[pt["park"]])
    if pt["cap200"]:
        c["cap200"] = pt["cap200"]
    if pt["fam"] != "all":
        c["fam"] = pt["fam"]
    c.update({"off": {}, "shock": {"shock": True}, "full": {"shock": True, "macro": True}}[pt["macro"]])
    if pt["mkt"] != "all":
        c["mkt"] = pt["mkt"]
    return c


rng = np.random.default_rng(20261220)
keys = list(DIMS)
pts, seen = [], set()
for nm, pt in PRE.items():
    pts.append((nm, pt)); seen.add(tuple(pt[k] for k in keys))
for k in keys:                                  # 기준에서 한 가지씩만 바꾼 경우 (한계 효과의 뼈대)
    for v in DIMS[k]:
        pt = {**BASE_PT, k: v}
        tp = tuple(pt[x] for x in keys)
        if tp not in seen:
            pts.append((f"one:{k}={v}", pt)); seen.add(tp)
while len(pts) < N:
    pt = {k: DIMS[k][rng.integers(len(DIMS[k]))] for k in keys}
    tp = tuple(pt[x] for x in keys)
    if tp not in seen:
        pts.append((f"r{len(pts)}", pt)); seen.add(tp)
log("경우의 수", len(pts), "· 전체 격자", int(np.prod([len(v) for v in DIMS.values()])))

for t in range(S.d0 - 1, S.d1 + 1):             # 추천 목록은 모든 경우가 같이 쓰므로 미리 계산(복제 프로세스가 공유)
    S.picks(t)
a_all, b_all = S.d0, S.d1
edges = np.linspace(a_all, b_all + 1, NB + 1).astype(int)
a_h, b_h = S.seg(*S.HOLD)
a_d, b_d = S.seg(*S.DESIGN)


def job(item):
    nm, pt = item
    t1 = time.time()
    try:
        eqs, invs, etfs, tr = S.run(to_cfg(pt))
    except Exception as e:
        return nm, None, str(e)[:200]
    e = eqs[a_all - 1:b_all + 1]
    dr = (e[1:] / e[:-1] - 1).astype(np.float32)
    out = {"all": S.metrics(eqs, invs, etfs, tr, a_all, b_all), "hold": S.metrics(eqs, invs, etfs, tr, a_h, b_h),
           "design": S.metrics(eqs, invs, etfs, tr, a_d, b_d), "sec": round(time.time() - t1, 1)}
    return nm, (dr, out), None


if __name__ == "__main__":
    log("병렬 실행", os.cpu_count(), "코어")
    R, ERR = {}, {}
    with mp.get_context("fork").Pool(os.cpu_count()) as pool:
        for i, (nm, res, err) in enumerate(pool.imap_unordered(job, pts, chunksize=2)):
            if err:
                ERR[nm] = err
            else:
                R[nm] = res
            if i % 40 == 0:
                log("  진행", i, "/", len(pts), "· 오류", len(ERR))
    names_ = [nm for nm, _ in pts if nm in R]
    PT = dict(pts)
    D = np.vstack([R[nm][0] for nm in names_])          # 경우 × 날짜 하루 수익률
    T = D.shape[1]
    bidx = np.searchsorted(edges[1:-1] - a_all, np.arange(T), side="right")

    def sharpe(x):
        s = x.std()
        return float(x.mean() / s * math.sqrt(245)) if s > 0 else 0.0

    SRB = np.array([[sharpe(D[i, bidx == b]) for b in range(NB)] for i in range(len(names_))])
    robust = np.median(SRB, axis=1)
    M = {nm: R[nm][1] for nm in names_}
    ib = names_.index("base")
    base = M["base"]

    # ── CSCV 과최적화 확률 (Bailey·Borwein·López de Prado·Zhu) ──
    mu_b = np.array([[D[i, bidx == b].mean() for b in range(NB)] for i in range(len(names_))])
    sq_b = np.array([[(D[i, bidx == b] ** 2).mean() for b in range(NB)] for i in range(len(names_))])
    nb_ = np.array([(bidx == b).sum() for b in range(NB)])
    lams = []
    for IS in itertools.combinations(range(NB), NB // 2):
        OS = [b for b in range(NB) if b not in IS]

        def sr_set(bs):
            w = nb_[list(bs)] / nb_[list(bs)].sum()
            m = (mu_b[:, list(bs)] * w).sum(1)
            v = (sq_b[:, list(bs)] * w).sum(1) - m ** 2
            return m / np.sqrt(np.maximum(v, 1e-12))
        si, so = sr_set(IS), sr_set(OS)
        best = int(np.argmax(si))
        rank = (so < so[best]).sum() + 1
        w_ = rank / (len(so) + 1)
        lams.append(math.log(w_ / (1 - w_)))
    PBO = float(np.mean(np.array(lams) <= 0))

    # ── 고르는 규칙 (사전 고정) ──
    def ok(nm):
        m = M[nm]
        return (m["hold"] and m["design"] and m["all"] and (m["hold"]["sharpe"] or -9) > (base["hold"]["sharpe"] or -9)
                and (m["design"]["sharpe"] or -9) > (base["design"]["sharpe"] or -9) and m["all"]["mdd"] > -35)
    cand = [i for i, nm in enumerate(names_) if ok(nm)]
    order = sorted(cand, key=lambda i: -robust[i])
    pick = names_[order[0]] if order else "base"
    ip = names_.index(pick)

    # ── 디플레이티드 샤프 (시험한 경우의 수 반영) ──
    from statistics import NormalDist
    nd_ = NormalDist()
    sr_d = np.array([D[i].mean() / D[i].std() for i in range(len(names_))])     # 일간 샤프
    x = D[ip].astype(float)
    g3 = float(((x - x.mean()) ** 3).mean() / x.std() ** 3)
    g4 = float(((x - x.mean()) ** 4).mean() / x.std() ** 4)
    Nn = len(names_)
    em = .5772156649
    sr0 = math.sqrt(sr_d.var()) * ((1 - em) * nd_.inv_cdf(1 - 1 / Nn) + em * nd_.inv_cdf(1 - 1 / (Nn * math.e)))
    srp = sr_d[ip]
    DSR = nd_.cdf((srp - sr0) * math.sqrt(T - 1) / math.sqrt(max(1e-9, 1 - g3 * srp + (g4 - 1) / 4 * srp ** 2)))

    # ── 한계 효과: 각 설정값을 쓴 경우들의 평균 (구간 중앙값 샤프, 두 반쪽 샤프) ──
    marg = {}
    for k in keys:
        marg[k] = {}
        for v in DIMS[k]:
            ii = [i for i, nm in enumerate(names_) if PT[nm][k] == v]
            if ii:
                marg[k][str(v)] = {"n": len(ii), "robust": round(float(np.mean(robust[ii])), 3),
                                   "hold": round(float(np.mean([M[names_[i]]["hold"]["sharpe"] or 0 for i in ii])), 3),
                                   "design": round(float(np.mean([M[names_[i]]["design"]["sharpe"] or 0 for i in ii])), 3)}

    # ── 고른 안 vs 지금 규칙: 같은 날짜 블록 부트스트랩 ──
    def boot(i1, i2, a, b, n=2000, block=20):
        r1, r2 = D[i1, a - a_all:b - a_all + 1], D[i2, a - a_all:b - a_all + 1]
        Tt = len(r1)
        g = np.random.default_rng(7)
        w = 0
        for _ in range(n):
            st = g.integers(0, Tt - block, Tt // block + 1)
            ii = (st[:, None] + np.arange(block)[None, :]).ravel()[:Tt]
            w += sharpe(r2[ii]) > sharpe(r1[ii])
        return round(w / n * 100, 1)

    # ── 국장 특성 진단 (지금 규칙 / 고른 안) ──
    def kr_diag(i):
        r = D[i].astype(float)
        dts = S.idx[a_all:b_all + 1]
        ann = lambda z: round(((np.prod(1 + z)) ** (245 / max(1, len(z))) - 1) * 100, 1)
        sb = S.SHORT_BAN[a_all:b_all + 1]
        mon = pd.Series(r, index=dts).groupby(dts.month).mean() * 21 * 100
        kq = S.kret[a_all:b_all + 1]
        return {"short_ban": {"days": int(sb.sum()), "ann_on": ann(r[sb]), "ann_off": ann(r[~sb]), "kospi_on": ann(kq[sb]), "kospi_off": ann(kq[~sb])},
                "month": {int(k): round(float(v), 2) for k, v in mon.items()},
                "kospi_month": {int(k): round(float(v), 2) for k, v in (pd.Series(kq, index=dts).groupby(dts.month).mean() * 21 * 100).items()}}

    top = [names_[i] for i in order[:15]]
    rows = {nm: {"pt": PT[nm], "robust": round(float(robust[names_.index(nm)]), 3), "blocks": [round(float(v), 2) for v in SRB[names_.index(nm)]],
                 **{k: M[nm][k] for k in ("all", "hold", "design")}} for nm in names_}
    yrs = {}
    for nm in ("base", pick, "gpt_combo"):
        i = names_.index(nm)
        e = np.r_[1.0, np.cumprod(1 + D[i].astype(float))]
        yy = {}
        for y in range(S.idx[a_all].year, S.idx[b_all].year + 1):
            m_ = (S.idx[a_all - 1:b_all + 1].year == y)
            ii = np.flatnonzero(m_)
            if len(ii) > 1:
                a0 = max(ii[0] - 1, 0)
                yy[str(y)] = round((e[ii[-1]] / e[a0] - 1) * 100, 1)
        yrs[nm] = yy
    kos_y = {}
    for y in range(S.idx[a_all].year, S.idx[b_all].year + 1):
        a, b = S.seg(f"{y}-01-01", f"{y}-12-31")
        kos_y[str(y)] = round((S.K[b] / S.K[a - 1] - 1) * 100, 1)
    curve = {nm: [round(float(v) * 1e7) for v in np.r_[1.0, np.cumprod(1 + D[names_.index(nm)].astype(float))][::5]] for nm in ("base", pick)}
    curve["kospi"] = [round(float(S.K[t] / S.K[a_all - 1]) * 1e7) for t in range(a_all - 1, b_all + 1, 5)]
    curve["dates"] = [str(S.idx[t].date()) for t in range(a_all - 1, b_all + 1, 5)]
    out = {"n": len(names_), "errors": ERR, "grid_size": int(np.prod([len(v) for v in DIMS.values()])), "blocks": [str(S.idx[a_all + e_].date()) for e_ in (edges[:-1] - a_all)],
           "pbo": round(PBO, 3), "dsr": round(float(DSR), 3), "pick": pick, "pick_pt": PT[pick], "n_pass": len(cand), "top": top,
           "boot_hold": boot(ib, ip, a_h, b_h), "boot_design": boot(ib, ip, a_d, b_d), "marginal": marg,
           "kr_base": kr_diag(ib), "kr_pick": kr_diag(ip), "yearly": yrs, "kospi_yearly": kos_y, "curve": curve, "rows": rows,
           "ew_group": S.EW_GROUP, "sec_per_run": round(float(np.mean([M[nm]["sec"] for nm in names_])), 1)}
    json.dump(out, open(S.OUT / "grid.json", "w"), ensure_ascii=False, indent=1, default=str)
    log("PBO", out["pbo"], "DSR", out["dsr"], "고른 안", pick, PT[pick], "통과", len(cand))
    log("지금 규칙", base["hold"], base["design"])
    log("고른 안", M[pick]["hold"], M[pick]["design"], "부트스트랩", out["boot_hold"], out["boot_design"])
    log("끝")
