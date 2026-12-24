"""주가 예측 20년 재검증: 해마다 그 이전 자료로만 학습해 다음 해를 예측(2012~2026). 결과: research/fc20.json
A 현행(오를지 여부, 원래 특징) / B 시장 대비 강할지(같은 특징, 날짜별 순위) / C B + 저서·논문 특징(코너스 RSI·%b·ADX·밴드폭·MAX·200일선 기울기)
지표: 날짜별 순위상관(IC), 상·하위 20% 실제 시장 대비 수익, 연도별 부호. 채택 기준(미리 고정): IC가 연도의 70% 이상에서 양수이고 두 반쪽 모두 상위-하위 차이가 양수, 그중 평균 IC 최대.
범위: 변동성 단위 과거 분위수로 만든 80% 범위의 실제 적중률."""
import json, sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import numpy as np, pandas as pd
import sim20 as S, books, forecast2 as F2
from sklearn.ensemble import HistGradientBoostingClassifier as HGB, HistGradientBoostingRegressor as HGR
P, X = S.P, S.X
F, sd = F2._features(P, X)
I = books.indicators(P, X)
EX = {"crsi": I["crsi"], "pctb": I["pctb"], "bw": I["bw"], "adx": I["adx"], "max20": I["r1"].rolling(20, min_periods=15).max(),
      "s200": X["ma"][200] / X["ma"][200].shift(20) - 1, "r126": P["C"].shift(20) / P["C"].shift(126) - 1, "rsi2": X["rsi2"]}
liq = np.nan_to_num(S.amt20) >= 3e9
lc = np.log(S.last_valid)                                  # 상장폐지는 마지막 가격으로 청산한 것으로 본다
alive = np.isfinite(S.Cv)
nd, nc = S.nd, len(S.cols)
rows = np.arange(400, nd - 1, 5)
MKT_F = {"lmv", "mr20", "mr60"}
mk = lambda D: {k: v.values.astype(np.float32) for k, v in D.items()}
F, EX = mk(F), mk(EX)


def ranks(A):
    out = np.full((len(rows), nc), np.nan, np.float32)
    for i, t in enumerate(rows):
        v = np.where(liq[t] & alive[t], A[t], np.nan)
        out[i] = pd.Series(v).rank(pct=True).values
    return out


raw = {k: v[rows] for k, v in F.items()}
rk = {k: ranks(v) for k, v in {**F, **EX}.items() if k not in MKT_F}
VARS = {"A": [raw[k] for k in F], "B": [rk[k] for k in F if k not in MKT_F] + [raw[k] for k in MKT_F],
        "C": [rk[k] for k in rk] + [raw[k] for k in MKT_F]}
VARS = {k: np.stack(v, 2) for k, v in VARS.items()}
yr = S.years[rows]
OUT = {}
SC = {}
for H in (5, 20, 60):
    fr = np.full((len(rows), nc), np.nan)
    m = rows + H < nd
    fr[m] = lc[rows[m] + H] - lc[rows[m]]
    fr[~(liq[rows] & alive[rows])] = np.nan
    # 상장폐지·거래정지로 미래 값이 멈춘 것도 그대로 포함
    ret = np.exp(fr) - 1
    rel = ret - np.nanmean(ret, 1, keepdims=True)
    yrel = (fr > np.nanmedian(fr, 1, keepdims=True)).astype(int)
    OUT[H] = {}
    for vn, A in VARS.items():
        y = (fr > 0).astype(int) if vn == "A" else yrel
        sc = np.full(fr.shape, np.nan)
        for Y in range(2012, int(yr.max()) + 1):
            f0 = rows[np.flatnonzero(yr == Y)[0]]
            tr = (rows + H < f0)[:, None] & np.isfinite(fr)
            i, j = np.nonzero(tr)
            q = np.random.default_rng(Y).permutation(len(i))[:300000]
            clf = HGB(max_iter=160, learning_rate=.05, max_leaf_nodes=31, min_samples_leaf=800, l2_regularization=5.0, random_state=0).fit(A[i[q], j[q]], y[i[q], j[q]])
            i, j = np.nonzero((yr == Y)[:, None] & liq[rows] & alive[rows])
            sc[i, j] = clf.predict_proba(A[i, j])[:, 1]
        SC[(H, vn)] = sc
        rec = []
        for i in range(len(rows)):
            o = np.isfinite(sc[i]) & np.isfinite(fr[i])
            if o.sum() < 80:
                continue
            r = pd.Series(sc[i, o]).rank(pct=True).values
            rec.append((yr[i], np.corrcoef(r, pd.Series(fr[i, o]).rank().values)[0, 1], rel[i, o][r > .8].mean() * 100, rel[i, o][r <= .2].mean() * 100,
                        rel[i, o][r > .95].mean() * 100, (yrel[i, o][r > .8]).mean() * 100, (yrel[i, o][r <= .2]).mean() * 100))
        d = pd.DataFrame(rec, columns=["y", "ic", "top", "bot", "top5", "hit_top", "hit_bot"])
        g = d.groupby("y").mean()
        s = lambda q: {k: round(float(v), 3) for k, v in q.drop(columns="y").mean().items()}
        OUT[H][vn] = {"all": s(d), "h1": s(d[d.y <= 2018]), "h2": s(d[d.y >= 2019]), "ic_plus": round(float((g.ic > 0).mean()), 2),
                      "years": {int(y): [round(float(a), 3), round(float(b), 2)] for y, a, b in zip(g.index, g.ic, g.top - g.bot)}}
        S.log("예측", H, vn, OUT[H][vn])
    # 범위: 60일·20일 변동성 평균 단위
    sg = (F["lv20"][rows] + F["lv60"][rows]) / 2
    z = fr / (np.exp(sg) * H ** .5)
    cov = {}
    for Y in range(2012, int(yr.max()) + 1):
        f0 = rows[np.flatnonzero(yr == Y)[0]]
        zt = z[(rows + H < f0)]; zt = zt[np.isfinite(zt)]
        a, b = np.quantile(zt, [.1, .9]); zz = z[yr == Y]; zz = zz[np.isfinite(zz)]
        if len(zz):
            cov[int(Y)] = round(float(((zz >= a) & (zz <= b)).mean() * 100), 1)
    zz = z[np.isfinite(z)]
    OUT[H]["range"] = {"cover": cov, "q": [round(float(v), 3) for v in np.quantile(zz, [.1, .25, .5, .75, .9])]}
    S.log("범위", H, OUT[H]["range"])

# 예측 상위 20종목을 매달 교체해 들고 있었을 때(비용 포함, 유동성 상위 400)
for H, vn in ((20, "B"), (20, "C"), (60, "C")):
    sc = SC[(H, vn)]
    for uni in ("all", "kospi"):
        for tn in (20, 40):
            pos = {}; eq = [1.0]; ys = []
            ix = np.arange(np.flatnonzero(yr == 2012)[0], len(rows) - 4, 4)
            for a in ix:
                t, u = rows[a], rows[a + 4]
                o = np.isfinite(sc[a]) & (~S.IS_KQ if uni == "kospi" else True)
                c = np.flatnonzero(o); c = c[np.argsort(-S.amt20[t, c])][:400]
                J = set(c[np.argsort(-sc[a, c])][:tn])
                ch = len(J - set(pos)) / tn
                o1 = np.where(np.isfinite(S.Ov[t + 1]), S.Ov[t + 1], S.last_valid[t]); o2 = np.where(np.isfinite(S.Ov[u + 1]), S.Ov[u + 1], S.last_valid[u])
                r = np.mean([o2[j] / o1[j] - 1 for j in J])
                eq.append(eq[-1] * (1 + r - ch * (S.SELL_T[t] + .0015))); ys.append(S.years[t]); pos = {j: 1 for j in J}
            e = np.array(eq); n = len(ys) * 20 / 245
            y_ = pd.Series(e[1:] / e[:-1]).groupby(ys).prod() - 1
            kr = pd.Series([S.K[rows[a + 4]] / S.K[rows[a]] for a in ix]).groupby(ys).prod() - 1
            OUT.setdefault("top", {})[f"{H}일 {vn} {uni} {tn}"] = x = {"cagr": round((e[-1] ** (1 / n) - 1) * 100, 1), "mdd": round(float((e / np.maximum.accumulate(e) - 1).min()) * 100, 1),
                "kospi": round((float((1 + kr).prod()) ** (1 / n) - 1) * 100, 1), "wins": f"{int((y_ > kr).sum())}/{len(kr)}", "years": {int(k): [round(v * 100, 1), round(kr[k] * 100, 1)] for k, v in y_.items()}}
            S.log("상위 보유", H, vn, uni, tn, x)
json.dump(OUT, open(S.OUT / "fc20.json", "w"), ensure_ascii=False, indent=1, default=float)
S.log("예측 끝")
