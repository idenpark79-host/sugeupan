"""주가 예상 범위(1주·1개월·3개월) 방법 비교 — 연도별 워크포워드(그 해 이전 데이터로 학습 → 그 해 예측).
A 현행: 60일 변동성 × √H 단위의 과거 분포 분위수
B 변동성 개선: HAR식(5·20·60일 + 고저폭 Parkinson + 시장 변동성) 회귀로 앞으로의 변동성을 예측해 단위로 사용
C 조건부 분위 회귀: B 단위로 나눈 수익률의 분위수를 특징(추세·이격·거래·RSI·52주 고점·시장 국면 등)으로 그래디언트 부스팅 학습
평가: 80%·50% 범위 적중률(보정), 80% 범위 평균 폭(좁을수록 좋음), 분위 손실(pinball), 오를 확률의 Brier 점수·AUC
결과: research/fc.json"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import site_build as sb, setups as SX

OUT = Path("research"); OUT.mkdir(exist_ok=True)
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
DEMO = bool(os.environ.get("DEMO"))
src = sb.Source(DEMO)
lst = src.listing()
u = lst[(lst.Marcap >= 1e11) & lst.Code.str.endswith("0") & ~lst.Name.str.contains("스팩|리츠")].sort_values("Marcap", ascending=False)
codes = list(u.Code)[:300] if DEMO else list(u.Code)
pr = src.scan_prices(codes, 10)
pr = {c: d[["Open", "High", "Low", "Close", "Volume"]] for c, d in pr.items()}
P = SX._panel(pr, dict(zip(lst.Code, lst.Marcap)), None)
X = SX._signals(P)
C, O, H, L, V = P["C"], P["O"], P["H"], P["L"], P["V"]
idx = C.index
nd, nc = C.shape
log("패널", C.shape)

lr = np.log(C).diff()
vol = {n: lr.rolling(n, min_periods=int(n * .7)).std() for n in (5, 20, 60)}
park = np.sqrt((np.log(H / L) ** 2).rolling(20, min_periods=14).mean() / (4 * np.log(2)))
w = np.nan_to_num(P["cap"])
ir = (lr.fillna(0) * w).sum(axis=1) / (C.notna() * w).sum(axis=1).replace(0, np.nan)
mvol = ir.rolling(20).std()
ma = X["ma"]
feat = {
    "lv5": np.log(vol[5].clip(lower=1e-3)), "lv20": np.log(vol[20].clip(lower=1e-3)), "lv60": np.log(vol[60].clip(lower=1e-3)),
    "lpk": np.log(park.clip(lower=1e-3)),
    "lmv": pd.DataFrame(np.repeat(np.log(mvol.clip(lower=1e-4)).values[:, None], nc, 1), index=idx, columns=C.columns),
    "r5": C / C.shift(5) - 1, "r20": C / C.shift(20) - 1, "r60": C / C.shift(60) - 1, "r250": C / C.shift(250) - 1,
    "d20": C / ma[20] - 1, "d60": C / ma[60] - 1, "d200": C / ma[200] - 1,
    "hi52": C / H.rolling(250, min_periods=200).max() - 1, "lo52": C / L.rolling(250, min_periods=200).min() - 1,
    "rsi14": SX._rsi(C, 14), "vr": V / V.rolling(20, min_periods=15).mean(),
    "mr20": pd.DataFrame(np.repeat((np.exp(ir.rolling(20).sum()) - 1).values[:, None], nc, 1), index=idx, columns=C.columns),
    "lcap": pd.DataFrame(np.repeat(np.log(np.maximum(P["cap"], 1))[None, :], nd, 0), index=idx, columns=C.columns),
    "amt": np.log((X["amt20"]).clip(lower=1e6)),
}
FN = list(feat)
LIQ = (X["amt20"] >= 3e9).values
years = idx.year.values
res = {"asof": str(idx[-1].date()), "H": {}}

for Hh in (5, 20, 60):
    fr = (np.log(C.shift(-Hh)) - np.log(C)).values                  # 오늘 종가 → H일 뒤 종가 (로그)
    stride = 3 if Hh == 5 else 5
    rows = np.arange(260, nd - Hh, stride)
    dd, cc = np.meshgrid(rows, np.arange(nc), indexing="ij")
    dd, cc = dd.ravel(), cc.ravel()
    y = fr[dd, cc]
    Xf = np.column_stack([feat[k].values[dd, cc] for k in FN]).astype(np.float32)
    ok = np.isfinite(y) & LIQ[dd, cc] & np.isfinite(Xf[:, :4]).all(1) & (np.abs(y) < 2)
    dd, cc, y, Xf = dd[ok], cc[ok], y[ok], Xf[ok]
    yr = years[dd]
    log(f"H={Hh} 표본", len(y))
    sA = np.exp(Xf[:, FN.index("lv60")]) * np.sqrt(Hh)                # A: 60일 변동성
    QS = np.array([.1, .25, .5, .75, .9])
    out = {}
    for name in ("A", "B", "C"):
        out[name] = {"c80": [], "c50": [], "w80": [], "w50": [], "pin": [], "brier": [], "auc": [], "hiUp": [], "loUp": [], "n": []}
    for ty in range(2019, int(years[-1]) + 1):
        tr, te = (yr < ty) & (yr >= ty - 7), yr == ty
        # 학습 구간 끝 H일은 정답이 시험 연도와 겹치므로 제외
        tr &= dd < np.searchsorted(years, ty) - Hh
        if te.sum() < 1000 or tr.sum() < 20000:
            continue
        rng = np.random.default_rng(ty)
        itr = np.flatnonzero(tr)
        if len(itr) > 300000:
            itr = rng.choice(itr, 300000, replace=False)
        ite = np.flatnonzero(te)
        yt = y[ite]
        # ── A ──
        zA = y[itr] / sA[itr]
        qA = np.quantile(zA, QS)
        predA = qA[None, :] * sA[ite, None]
        puA = np.full(len(ite), float((zA > 0).mean()))
        # ── B: 앞으로의 실현 변동성 예측 (|수익률| 로그 회귀) ──
        XB = Xf[:, [0, 1, 2, 3, 4]]
        tgt = np.log(np.abs(y[itr]) + 1e-4)
        lrB = LinearRegression().fit(XB[itr], tgt)
        sB = np.exp(lrB.predict(XB))
        zB = y[itr] / sB[itr]
        qB = np.quantile(zB, QS)
        predB = qB[None, :] * sB[ite, None]
        puB = np.full(len(ite), float((zB > 0).mean()))
        # ── C: B 단위 수익률의 조건부 분위수 + 오를 확률 ──
        predC = np.zeros((len(ite), 5))
        for k, q in enumerate(QS):
            m = HistGradientBoostingRegressor(loss="quantile", quantile=float(q), max_iter=150, learning_rate=.08, max_leaf_nodes=31,
                                              min_samples_leaf=400, l2_regularization=1.0, random_state=0)
            m.fit(Xf[itr], zB)
            predC[:, k] = m.predict(Xf[ite]) * sB[ite]
        predC = np.sort(predC, axis=1)                                   # 분위 교차 방지
        clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=.06, max_leaf_nodes=31, min_samples_leaf=500, l2_regularization=1.0, random_state=0)
        clf.fit(Xf[itr], (y[itr] > 0).astype(int))
        puC = clf.predict_proba(Xf[ite])[:, 1]
        up = (yt > 0).astype(float)
        for name, pq, pu in (("A", predA, puA), ("B", predB, puB), ("C", predC, puC)):
            o = out[name]
            o["c80"].append(float(((yt >= pq[:, 0]) & (yt <= pq[:, 4])).mean()))
            o["c50"].append(float(((yt >= pq[:, 1]) & (yt <= pq[:, 3])).mean()))
            o["w80"].append(float(np.median(np.exp(pq[:, 4]) - np.exp(pq[:, 0]))))
            o["w50"].append(float(np.median(np.exp(pq[:, 3]) - np.exp(pq[:, 1]))))
            o["pin"].append(float(np.mean([np.mean(np.maximum(q * (yt - pq[:, k]), (q - 1) * (yt - pq[:, k]))) for k, q in enumerate(QS)])))
            o["brier"].append(float(np.mean((pu - up) ** 2)))
            try:
                o["auc"].append(float(roc_auc_score(up, pu)) if np.std(pu) > 0 else .5)
            except Exception:
                o["auc"].append(.5)
            hi, lo = pu >= np.quantile(pu, .8), pu <= np.quantile(pu, .2)
            o["hiUp"].append(float(up[hi].mean()) if np.std(pu) > 0 else float(up.mean()))
            o["loUp"].append(float(up[lo].mean()) if np.std(pu) > 0 else float(up.mean()))
            o["n"].append(int(len(ite)))
        log(f"  {ty} " + " | ".join(f"{k}: c80 {out[k]['c80'][-1]:.3f} w80 {out[k]['w80'][-1]:.3f} pin {out[k]['pin'][-1]:.5f} auc {out[k]['auc'][-1]:.3f}" for k in out))
    summ = {}
    if not out["A"]["n"]:
        continue
    for name, o in out.items():
        n_ = np.array(o["n"], float)
        summ[name] = {k: round(float(np.average(o[k], weights=n_)), 4) for k in o if k != "n"}
        summ[name]["years"] = {str(y_): [round(a, 3), round(b, 3)] for y_, a, b in zip(range(2019, 2019 + len(o["c80"])), o["c80"], o["w80"])}
    res["H"][str(Hh)] = summ
    log("H", Hh, json.dumps({k: {kk: v[kk] for kk in ("c80", "c50", "w80", "pin", "brier", "auc", "hiUp", "loUp")} for k, v in summ.items()}, ensure_ascii=False))
json.dump(res, open(OUT / "fc.json", "w"), ensure_ascii=False, indent=1)
log("끝")
