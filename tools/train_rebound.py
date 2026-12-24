"""급락 반등 모형 학습(해마다 한 번): 20년 시세(상장폐지 포함) → 사건·결과 → LightGBM → models/rebound_*.txt
연구 실행(research.yml)에 이 파일을 넣어 돌리면 research/rebound_*.txt 로도 남긴다. CHECK=1 이면 해마다 그 전 자료로만 학습한 성적을 함께 계산한다."""
import json, os, sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import numpy as np, pandas as pd, lightgbm as lgb
import rebound as R

PARAM = dict(objective="regression", learning_rate=.03, min_data_in_leaf=400, feature_fraction=.5, bagging_fraction=.6, bagging_freq=1, lambda_l2=20, verbose=-1, max_bin=63)
stock = lambda L: [f for f in L if f[:2] != "m_"]
KINDS = {"full4": (R.BASE, dict(num_leaves=4), 400), "full7": (R.BASE, dict(num_leaves=7), 300), "stock": (stock(R.BASE), dict(num_leaves=15), 200),
         "shape4": (R.FEATS, dict(num_leaves=4), 400), "shape7": (R.FEATS, dict(num_leaves=7), 300), "shapestock": (stock(R.FEATS), dict(num_leaves=15), 200)}


def outcome(P, r2, t, j, sell_t, buy_c=.0005):
    """다음 날 시가 매수 → 2일 RSI 65 초과(또는 15거래일, -35%) 다음 날 시가 매도. 거래정지면 다시 열리는 날 시가, 끝내 안 열리면 30%만 회수."""
    C, V = P["C"].values, np.nan_to_num(P["V"].values)
    O = np.where(V > 0, P["O"].values, np.nan)
    LV = P["C"].ffill().values
    nxt = pd.DataFrame(O).bfill().values
    HX = np.where(np.isfinite(nxt), nxt, LV * .3)
    nd = len(C)
    e = np.where(t + 1 < nd, O[np.minimum(t + 1, nd - 1), j], np.nan)
    ret, dy, done, pend, nn = np.full(len(t), np.nan), np.zeros(len(t)), ~np.isfinite(e), np.zeros(len(t), bool), np.zeros(len(t))
    for h in range(1, 40):
        u = t + h
        live = ~done & (u < nd)
        uu = np.minimum(u, nd - 1)
        s = live & pend                                                    # 전날 종가에 정해진 매도
        px = np.where(np.isfinite(O[uu, j]), O[uu, j], HX[uu, j])
        ret[s], dy[s], done[s] = (px * (1 - sell_t[uu]) / (e * (1 + buy_c)) - 1)[s], h, True
        live &= ~s
        c = C[uu, j]
        nn = np.where(live & ~np.isfinite(c), nn + 1, 0)
        f = live & (nn >= 5)
        ret[f], dy[f], done[f] = (HX[uu, j] * (1 - sell_t[uu]) / (e * (1 + buy_c)) - 1)[f], h, True
        with np.errstate(invalid="ignore"):
            pend |= live & ~f & np.isfinite(c) & ((c <= e * (1 - R.STOP)) | (r2[uu, j] > R.RSI_EXIT) | (h >= R.HMAX))
    return ret, dy


def events(P, K, vix, nasdaq, kq, sell_t, win=1000, warm=270, log=print):
    """긴 기간을 겹치는 창으로 나눠(메모리·실제 운용과 같은 창 길이) 사건별 특징과 결과를 모은다."""
    nd, out, a = len(P["C"]), [], 0
    while a + warm < nd:
        b = min(nd, a + win)
        Q = {k: P[k].iloc[a:b] for k in ("C", "O", "H", "L", "V", "cap")}
        keep = Q["C"].notna().sum() > 30
        cols = np.flatnonzero(keep.values)
        Q = {k: v.iloc[:, cols] for k, v in Q.items()}
        X = R.features(Q, K, vix, nasdaq, kq[cols])
        m = X["cand"].values.copy(); m[:warm] = False
        t, j = np.nonzero(m)
        if len(t):
            A = np.empty((len(t), len(R.FEATS)), np.float32)
            for q, f in enumerate(R.FEATS):
                A[:, q] = X["kq"][j] if f == "kq" else X["up"].values[t, j] if f == "up" else X["F"][f[2:]].values[t, j] if f[:2] == "f_" else X["M"][f[2:]].values[t]
            out.append((t + a, cols[j], A))
        log("창", P["C"].index[a].date(), P["C"].index[b - 1].date(), len(t))
        a += win - warm
    T, J, A = np.concatenate([x[0] for x in out]), np.concatenate([x[1] for x in out]), np.concatenate([x[2] for x in out])
    r2 = R.rsi(P["C"], 2).values
    y, dy = outcome(P, r2, T, J, sell_t)
    return T, J, A, y, dy


def fit(A, y, t, nd, seeds=3, threads=0):
    """[(이름, 모형, 특징 번호)]"""
    ok = np.isfinite(y)
    w = 1 / np.sqrt(np.bincount(t[ok], minlength=nd)[t[ok]])               # 한 날에 몰린 사건의 무게를 줄인다
    ms = []
    for k, (cols, o, rounds) in KINDS.items():
        c = [R.FEATS.index(f) for f in cols]
        for s in range(seeds):
            ds = lgb.Dataset(A[ok][:, c], np.clip(y[ok], -.25, .25), weight=w, feature_name=cols, params={"max_bin": 63, "verbose": -1})
            ms.append((f"{k}_{s}", lgb.train({**PARAM, **o, "seed": s, "num_threads": threads}, ds, rounds), c))
    return ms


def main(S, vix, nasdaq, check=False, dest="models"):
    P = {**{k: S.P[k] for k in ("C", "O", "H", "L", "V")}, "cap": S.P["capT"]}
    T, J, A, y, dy = events(P, pd.Series(S.K, S.idx), vix, nasdaq, S.IS_KQ, S.SELL_T, log=S.log)
    S.log("사건", len(T), "평균 순수익", round(float(np.nanmean(y)) * 100, 2))
    res = None
    if check:
        Y, p = S.years[T], np.full(len(T), np.nan)
        for yr in [2009] + list(range(2010, int(Y.max()) + 1)):
            f0 = int(np.searchsorted(S.idx, pd.Timestamp(f"{yr}-01-01")))
            tr = (Y >= 2010) if yr == 2009 else (T + dy + 2 < f0)
            te = (Y <= 2009) if yr == 2009 else Y == yr
            p[te] = R.score(A[te], [(m, c) for _, m, c in fit(A[tr], y[tr], T[tr], S.nd)])
        res = {"T": T, "J": J, "p": p, "y": y, "dy": dy}
    d = Path(dest); d.mkdir(exist_ok=True)
    for f in d.glob("rebound_*.txt"):
        f.unlink()
    for k, m, _ in fit(A, y, T, S.nd):
        m.save_model(str(d / f"rebound_{k}.txt"))
    (d / "rebound.json").write_text(json.dumps({"trained_to": str(S.idx[-1].date()), "events": int(len(T)), "features": list(R.FEATS), "threshold": R.TH}, ensure_ascii=False, indent=1))
    return res


if __name__ == "__main__":
    import shutil, sim20 as S, yfinance as yf
    def yh(s):
        d = yf.download(s, start="2002-01-01", progress=False, auto_adjust=False)["Close"]
        d = d.iloc[:, 0] if isinstance(d, pd.DataFrame) else d
        d.index = pd.to_datetime(d.index).tz_localize(None)
        return d.dropna()
    main(S, yh("^VIX"), yh("^IXIC"), bool(os.environ.get("CHECK")))
    for f in Path("models").glob("rebound*"):
        shutil.copy(f, Path("research") / f.name)
