"""오를 확률(1주·1개월·3개월)과 '어느 가격에 먼저 닿을까' 확률 — 매일 밤 최근 7년 데이터로 다시 학습하고 검증한다.

1) 오를 확률: 그래디언트 부스팅 분류기(추세·이격·변동성·거래·RSI·52주 고저·시장 국면 특징).
   학습은 '보정 구간(최근 1년)' 이전 데이터로 → 보정 구간에서 실제 상승 비율로 확률을 보정(등위 회귀) → 그 성적이 검증치.
   그다음 전체로 다시 학습해 오늘 값을 낸다(보정은 그대로 적용).
2) 먼저 닿을 확률: 보정 구간의 실제 20거래일 경로(고가·저가)를 종목 일간 변동성 단위로 바꿔,
   위 u·아래 d 거리 격자마다 '위를 먼저 / 아래를 먼저 / 둘 다 못 닿음' 비율을 표로 만든다(오를 확률 3구간별).
   화면에서는 저항·지지 같은 실제 가격을 이 표에 대입해 확률을 읽는다.
3) 실시간 검증: 매주 한 번 오늘의 1개월 오를 확률을 기록해 두고, 1개월이 지나면 실제 결과와 맞춰 누적한다.
"""
from __future__ import annotations
import gzip, io, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
import setups as SX, books

HS = (5, 20, 60)
GRID = [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 10, 12]      # 일간 변동성(σ) 단위 거리
BH = 20                                                          # 먼저 닿을 확률의 기간(거래일)


def _features(P, X):
    C, H, L, V = P["C"], P["H"], P["L"], P["V"]
    idx = C.index
    nd, nc = C.shape
    lr = np.log(C).diff()
    vol = {n: lr.rolling(n, min_periods=int(n * .7)).std() for n in (5, 20, 60)}
    park = np.sqrt((np.log(H / L) ** 2).rolling(20, min_periods=14).mean() / (4 * np.log(2)))
    capT = P["capT"]
    w = np.nan_to_num(capT.shift(1).values)
    ir = (lr.fillna(0) * w).sum(axis=1) / (C.notna() * w).sum(axis=1).replace(0, np.nan)
    rep = lambda s: pd.DataFrame(np.repeat(s.values[:, None], nc, 1), index=idx, columns=C.columns)
    ma = X["ma"]
    F = {
        "lv5": np.log(vol[5].clip(lower=1e-3)), "lv20": np.log(vol[20].clip(lower=1e-3)), "lv60": np.log(vol[60].clip(lower=1e-3)),
        "lpk": np.log(park.clip(lower=1e-3)), "lmv": rep(np.log(ir.rolling(20).std().clip(lower=1e-4))),
        "r5": C / C.shift(5) - 1, "r20": C / C.shift(20) - 1, "r60": C / C.shift(60) - 1, "r250": C / C.shift(250) - 1,
        "d20": C / ma[20] - 1, "d60": C / ma[60] - 1, "d200": C / ma[200] - 1,
        "hi52": C / H.rolling(250, min_periods=200).max() - 1, "lo52": C / L.rolling(250, min_periods=200).min() - 1,
        "rsi14": SX._rsi(C, 14), "vr": V / V.rolling(20, min_periods=15).mean(),
        "mr20": rep(np.exp(ir.rolling(20).sum()) - 1), "mr60": rep(np.exp(ir.rolling(60).sum()) - 1),
        "lcap": np.log(capT.clip(lower=1)),
        "amt": np.log(X["amt20"].clip(lower=1e6)),
    }
    return F, vol[20]


def _clf():
    return HistGradientBoostingClassifier(max_iter=160, learning_rate=.06, max_leaf_nodes=31, min_samples_leaf=500,
                                          l2_regularization=1.0, random_state=0)


def build(prices: dict, caps: dict, log=print, live_path: Path | None = None):
    P = SX._panel(prices, caps, None)
    X = SX._signals(P)
    C, H, L = P["C"], P["H"], P["L"]
    idx, codes = C.index, P["codes"]
    nd, nc = C.shape
    F, sd = _features(P, X)
    FN = list(F)
    FA = np.stack([F[k].values for k in FN], axis=2).astype(np.float32)      # (일, 종목, 특징)
    liq = (X["amt20"] >= 3e9).values
    okf = np.isfinite(FA[:, :, :4]).all(2) & liq
    lc = np.log(C.values)
    cal0 = nd - 250                                                         # 보정 구간 시작(최근 약 1년)
    out_today, meta = {}, {"H": {}}
    pu_cal20 = None
    for Hh in HS:
        fr = np.full((nd, nc), np.nan)
        fr[:-Hh] = lc[Hh:] - lc[:-Hh]
        stride = 3 if Hh == 5 else 5
        rows = np.arange(max(260, nd - 7 * 250), nd - Hh, stride)
        dd, cc = np.meshgrid(rows, np.arange(nc), indexing="ij")
        dd, cc = dd.ravel(), cc.ravel()
        y = fr[dd, cc]
        m = np.isfinite(y) & okf[dd, cc]
        dd, cc, y = dd[m], cc[m], y[m]
        Xf = FA[dd, cc]
        yb = (y > 0).astype(int)
        tr = dd < cal0 - Hh                     # 보정 구간과 정답 기간이 겹치지 않게
        ca = dd >= cal0
        rng = np.random.default_rng(Hh)
        itr = np.flatnonzero(tr)
        if len(itr) > 300000:
            itr = rng.choice(itr, 300000, replace=False)
        if len(itr) < 20000 or ca.sum() < 2000:
            log(f"    오를 확률 {Hh}일: 표본 부족")
            continue
        m1 = _clf().fit(Xf[itr], yb[itr])
        raw = m1.predict_proba(Xf[ca])[:, 1]
        ycal = yb[ca]
        mk = lambda: IsotonicRegression(out_of_bounds="clip", y_min=.02, y_max=.98)
        # 검증용: 보정 구간을 앞·뒤 반으로 나눠 서로 다른 반으로 보정한 값(보정 자체도 표본 밖에서 평가)
        half = dd[ca] < np.median(dd[ca])
        pc = np.empty(len(raw))
        pc[half] = mk().fit(raw[~half], ycal[~half]).predict(raw[half])
        pc[~half] = mk().fit(raw[half], ycal[half]).predict(raw[~half])
        iso = mk().fit(raw, ycal)                                   # 오늘 값에 쓰는 보정은 구간 전체로
        base = float(ycal.mean())
        hi, lo = pc >= np.quantile(pc, .8), pc <= np.quantile(pc, .2)
        bins = np.quantile(pc, np.linspace(0, 1, 6))
        cal_tab = []
        for a, b in zip(bins[:-1], bins[1:]):
            mm = (pc >= a) & (pc <= b)
            if mm.sum() > 50:
                cal_tab.append([round(float(pc[mm].mean()) * 100, 1), round(float(ycal[mm].mean()) * 100, 1), int(mm.sum())])
        v = {"auc": round(float(roc_auc_score(ycal, pc)), 3), "brier": round(float(np.mean((pc - ycal) ** 2)), 4),
             "brier0": round(float(np.mean((base - ycal) ** 2)), 4), "base": round(base * 100, 1),
             "hiUp": round(float(ycal[hi].mean()) * 100, 1), "loUp": round(float(ycal[lo].mean()) * 100, 1),
             "cal": cal_tab, "n": int(ca.sum()), "from": str(idx[cal0].date()), "to": str(idx[min(nd - 1, int(dd[ca].max()) + Hh)].date())}
        # 최근 1년 검증을 통과했을 때만 오를 확률을 쓴다 (우연보다 낫고, 보정된 확률이 '평균값 하나'보다 잘 맞을 때)
        v["ok"] = bool(v["auc"] >= .52 and v["brier"] <= v["brier0"])
        meta["H"][str(Hh)] = v
        log(f"    오를 확률 {Hh}일 검증({v['from']}~): AUC {v['auc']} · 상위 20% 실제 상승 {v['hiUp']}% vs 하위 20% {v['loUp']}% (평균 {v['base']}%)")
        # 오늘 값: 전체(정답이 있는 날까지)로 다시 학습 → 같은 보정 적용
        iall = np.flatnonzero(dd < nd - Hh)
        if len(iall) > 300000:
            iall = rng.choice(iall, 300000, replace=False)
        m2 = _clf().fit(Xf[iall], yb[iall])
        t = nd - 1
        jj = np.flatnonzero(okf[t])
        pt = iso.predict(m2.predict_proba(FA[t, jj])[:, 1])
        for j, p in zip(jj, pt):
            out_today.setdefault(codes[j], {})[str(Hh)] = round(float(p) * 100, 1) if v["ok"] else None
        if Hh == BH:
            pu_cal20 = (dd[ca], cc[ca], pc)
    # ── 1개월 상대 전망(전체 종목 중 순위)과 예상 범위: 20년 검증에서 가장 잘 맞은 방식(tools/fc20.py의 C) ──
    try:
        rel, rmeta = _relative(P, X, F, liq, lc, log)
        for c_, v_ in rel.items():
            out_today.setdefault(c_, {}).update(v_)
        meta["rel"] = rmeta
    except Exception as e:
        log("    상대 전망 실패", repr(e)[:200])
    # ── 먼저 닿을 확률 표 (보정 구간의 실제 경로, 오를 확률 3구간별) ──
    if pu_cal20 is not None:
        d0, c0, pc = pu_cal20
        keep = d0 + BH < nd
        d0, c0, pc = d0[keep], c0[keep], pc[keep]
        s0 = sd.values[d0, c0]
        ok = np.isfinite(s0) & (s0 > 0)
        d0, c0, pc, s0 = d0[ok], c0[ok], pc[ok], s0[ok]
        k = np.arange(1, BH + 1)
        lh, ll = np.log(H.values), np.log(L.values)
        zh = (lh[d0[:, None] + k[None, :], c0[:, None]] - lc[d0, c0][:, None]) / s0[:, None]
        zl = (ll[d0[:, None] + k[None, :], c0[:, None]] - lc[d0, c0][:, None]) / s0[:, None]
        zh, zl = np.nan_to_num(zh, nan=-99), np.nan_to_num(zl, nan=99)
        G = np.array(GRID)
        big = BH + 5
        fu = np.where((zh[:, :, None] >= G[None, None, :]).any(1), (zh[:, :, None] >= G[None, None, :]).argmax(1), big)   # (N, g)
        fd = np.where((zl[:, :, None] <= -G[None, None, :]).any(1), (zl[:, :, None] <= -G[None, None, :]).argmax(1), big)
        cuts = np.quantile(pc, [1 / 3, 2 / 3])
        grp = np.digitize(pc, cuts)
        tab = []
        for g in range(3):
            mg = grp == g
            a, b = fu[mg][:, :, None], fd[mg][:, None, :]
            upf = ((a < b) & (a < big)).mean(0) + .5 * ((a == b) & (a < big)).mean(0)
            dnf = ((b < a) & (b < big)).mean(0) + .5 * ((a == b) & (b < big)).mean(0)
            tab.append({"up": np.round(upf * 100, 1).tolist(), "dn": np.round(dnf * 100, 1).tolist(), "n": int(mg.sum())})
        a, b = fu[:, :, None], fd[:, None, :]
        allt = {"up": np.round((((a < b) & (a < big)).mean(0) + .5 * ((a == b) & (a < big)).mean(0)) * 100, 1).tolist(),
                "dn": np.round((((b < a) & (b < big)).mean(0) + .5 * ((a == b) & (b < big)).mean(0)) * 100, 1).tolist(), "n": int(len(fu))}
        meta["barrier"] = {"H": BH, "grid": GRID, "cuts": [round(float(x) * 100, 1) for x in cuts], "tab": tab, "all": allt,
                           "grp_ok": bool(meta["H"].get(str(BH), {}).get("ok"))}
        log(f"    먼저 닿을 확률 표: {len(d0):,}개 경로 (오를 확률 구간 경계 {meta['barrier']['cuts']})")
    t = nd - 1
    for j, code in enumerate(codes):
        if code in out_today and np.isfinite(sd.values[t, j]):
            out_today[code]["sd"] = round(float(sd.values[t, j]) * 100, 3)
    # ── 실시간 검증(주 1회 기록 → 1개월 뒤 채점) ──
    if live_path is not None:
        try:
            meta["live"] = _live(live_path, idx, C, out_today, log)
        except Exception as e:
            log("    실시간 검증 실패", e)
    meta["asof"] = str(idx[-1].date())
    return out_today, meta


RANGE_Q = (-1.222, 1.106)                                       # 20거래일 수익률의 10%·90% 지점(변동성 단위, 2007~2026)


def _relative(P, X, F, liq, lc, log):
    H, C = 20, P["C"]
    I = books.indicators(P, X)
    G = {**F, "crsi": I["crsi"], "pctb": I["pctb"], "bw": I["bw"], "adx": I["adx"], "max20": I["r1"].rolling(20, min_periods=15).max(),
         "s200": X["ma"][200] / X["ma"][200].shift(20) - 1, "r126": C.shift(20) / C.shift(126) - 1, "rsi2": X["rsi2"]}
    mk = ("lmv", "mr20", "mr60")
    nd, nc = C.shape
    ok = liq & np.isfinite(C.values)
    rows = np.append(np.arange(max(260, nd - 9 * 245), nd - 1, 5), nd - 1)
    A = []
    for k, v in G.items():
        a = np.where(ok, v.values, np.nan)[rows]
        A.append(v.values[rows] if k in mk else pd.DataFrame(a).rank(axis=1, pct=True).values)
    A = np.stack(A, 2).astype(np.float32)
    fr = np.full((len(rows), nc), np.nan)
    m = rows + H < nd
    fr[m] = lc[rows[m] + H] - lc[rows[m]]
    fr[~ok[rows]] = np.nan
    with np.errstate(all="ignore"):
        y = (fr > np.nanmedian(np.where(np.isfinite(fr).any(1)[:, None], fr, 0), 1, keepdims=True)).astype(int)
    fit = lambda i, j: HistGradientBoostingClassifier(max_iter=160, learning_rate=.05, max_leaf_nodes=31, min_samples_leaf=800, l2_regularization=5.0,
                                                      random_state=0).fit(A[i, j], y[i, j])

    def smp(mask):
        i, j = np.nonzero(mask[:, None] & np.isfinite(fr))
        q = np.random.default_rng(1).permutation(len(i))[:300000]
        return i[q], j[q]
    cut = nd - 250                                               # 최근 1년은 따로 떼어 확인
    i, j = smp(rows + H < cut)
    c1, ic = fit(i, j), []
    for r in np.flatnonzero((rows >= cut) & m):
        jj = np.flatnonzero(np.isfinite(fr[r]))
        ic.append(np.corrcoef(pd.Series(c1.predict_proba(A[r, jj])[:, 1]).rank(), pd.Series(fr[r, jj]).rank())[0, 1])
    ic = float(np.mean(ic))
    c2 = fit(*smp(m))
    jj = np.flatnonzero(ok[-1])
    g = pd.Series(c2.predict_proba(A[-1, jj])[:, 1]).rank(pct=True).values * 100
    unit = np.exp((F["lv20"].values[-1] + F["lv60"].values[-1]) / 2) * H ** .5
    out = {}
    for a, b in zip(jj, g):
        o = {}
        if ic > .03:                                             # 최근 1년에 통하지 않으면 전망을 내지 않는다
            o["g20"] = round(float(b), 1)
        if np.isfinite(unit[a]):
            o["rg20"] = [round(float(np.exp(q * unit[a]) - 1) * 100, 1) for q in RANGE_Q]
        out[P["codes"][a]] = o
    log(f"    1개월 상대 전망: 최근 1년 순위상관 {ic:.3f} · {len(out)}종목")
    return out, {"ic": round(ic, 3), "ok": ic > .03}


def _live(path: Path, idx, C, today: dict, log):
    pend_p, agg_p = path / "fc_pending.csv.gz", path / "fc_live.json"
    pend = pd.read_csv(pend_p, dtype={"code": str}) if pend_p.exists() else pd.DataFrame(columns=["date", "code", "p", "c"])
    agg = json.loads(agg_p.read_text(encoding="utf-8")) if agg_p.exists() else {"bins": [[0, 0] for _ in range(10)], "dates": []}
    pos = {str(d.date()): i for i, d in enumerate(idx)}
    keep = []
    for (dt_, ), g in pend.groupby(["date"]):
        i = pos.get(str(dt_))
        if i is None or i + BH >= len(idx):
            keep.append(g); continue
        c_end = C.iloc[i + BH]
        for _, r in g.iterrows():
            ce = c_end.get(r.code)
            if pd.isna(ce):
                continue
            b = min(int(float(r.p) // 10), 9)
            agg["bins"][b][0] += 1
            agg["bins"][b][1] += int(ce > float(r.c))
        agg["dates"].append(str(dt_))
    pend = pd.concat(keep) if keep else pend.iloc[0:0]
    today_d = str(idx[-1].date())
    wk = pd.Timestamp(today_d).isocalendar()[:2]
    if not any(pd.Timestamp(d).isocalendar()[:2] == wk for d in pend.date.astype(str).unique()):
        c_now = C.iloc[-1]
        add = pd.DataFrame([{"date": today_d, "code": k, "p": v["20"], "c": float(c_now[k])} for k, v in today.items() if "20" in v and pd.notna(c_now.get(k))])
        pend = pd.concat([pend, add], ignore_index=True)
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as f:
        f.write(pend.to_csv(index=False).encode("utf-8"))
    pend_p.write_bytes(buf.getvalue())
    agg_p.write_text(json.dumps(agg, ensure_ascii=False), encoding="utf-8")
    n = sum(b[0] for b in agg["bins"])
    log(f"    실시간 검증 누적 {n:,}건 · 대기 {len(pend):,}건")
    return {"bins": [[i * 10, b[0], round(b[1] / b[0] * 100, 1) if b[0] else None] for i, b in enumerate(agg["bins"])], "n": n,
            "since": agg["dates"][0] if agg["dates"] else None, "pending": int(len(pend))}
