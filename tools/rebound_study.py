"""급락 반등 + 자산 배분 규칙의 20년 재연(상장폐지 포함) → research/curve20.json, research/rebound_study.json, 새 모형(research/rebound_*.txt)

해마다 한 번(또는 규칙을 고칠 때) 연구 실행(research.yml, script=tools/rebound_study.py)으로 돌린다.
- 예측: 해마다 그 전 자료로만 학습한 모형(2007~2009년만 2010년 이후로 학습)
- 체결: 다음 날 시가(전일 종가 +3%까지), 거래정지일 체결 없음, 상·하한가 잠김이면 못 사고 못 팜, 수수료·거래세·ETF 세금 반영
- 남는 돈: 한국(코스피)·미국(S&P 500 총수익, 원화)·금(국제 금값, 원화) 3분의 1씩, 꺼진 몫은 CD금리
"""
import json, os, subprocess, sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import numpy as np, pandas as pd
try:
    import numba                                                            # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "numba"], check=True)
import engine, rebound as R, sim20 as S, train_rebound as TR

OUT = Path("research"); OUT.mkdir(exist_ok=True)
idx, nd, nc, d0, d1 = S.idx, S.nd, len(S.cols), S.d0, S.d1


def yh(sym, col="Close"):
    if hasattr(S, "FR"):                                                    # 저장해 둔 자료로 돌릴 때
        d = S.FR["us_" + sym][col]
    else:
        import yfinance as yf
        d = yf.download(sym, start="2002-01-01", progress=False, auto_adjust=False)[col]
        d = d.iloc[:, 0] if isinstance(d, pd.DataFrame) else d
        d.index = pd.to_datetime(d.index).tz_localize(None)
    d = d.dropna().sort_index()
    return d[~d.index.duplicated()]


on_idx = lambda s: s.reindex(s.index.union(idx)).ffill().reindex(idx)
lag = lambda x: np.r_[0.0, x[:-1]]


def assets():
    """원화로 본 자산 셋의 하루 수익률과 목표 비중."""
    fx = yh("KRW=X")
    r = fx.pct_change()
    fx = on_idx(fx[~((r.abs() > .05) & (r.shift(-1).abs() > .05) & (np.sign(r) != np.sign(r.shift(-1))))])       # 튀었다 돌아온 오류값
    def us(sym):
        s = yh(sym).copy()
        s.index = s.index + pd.DateOffset(days=1)                           # 한국 날짜에 아는 마지막 미국 종가
        return on_idx(s) * fx
    px = {"kr": (pd.Series(S.K, idx), .0015, 0.0), "us": (us("^SP500TR"), .0050, .154), "gold": (us("GC=F"), .0050, .154)}
    me = np.r_[[idx[t].month != idx[t + 1].month for t in range(nd - 1)], False]
    def ten(p):
        m = p[me]
        return np.nan_to_num((m > m.rolling(10).mean()).astype(float).reindex(idx).ffill().values)
    K = pd.Series(S.K)
    kr = ((K.pct_change(60) > .05) & (K > K.rolling(200, min_periods=150).mean())).values & (S.breadth >= .5)
    W = np.stack([lag(kr.astype(float)), lag(ten(px["us"][0])), lag(ten(px["gold"][0]))], 1) / 3
    ret = np.stack([p.pct_change().fillna(0).values - f / 245 for p, f, _ in px.values()], 1)
    return ret, W, np.array([t for *_, t in px.values()])


def avoid(T, J):
    """그날 사지 않는 종목이었나(rebound.risky). 적자 여부는 그때까지 나온 마지막 월말 투자지표의 EPS로 본다. 관리종목 이력은 없어서 빼고 계산한다."""
    if hasattr(S, "A"):
        tm, eps = pd.to_datetime(S.A["fund_t"]), S.A["fund"][:, :, 4]
    else:
        F = sorted((S.universe.CACHE / "fund").glob("*.pkl"))
        tm, eps = pd.to_datetime([f.stem for f in F]), np.full((len(F), nc), np.nan, np.float32)
        for i, f in enumerate(F):
            d = pd.read_pickle(f)
            d.index = [str(x).zfill(6) for x in d.index]
            eps[i] = pd.to_numeric(d["EPS"], errors="coerce")[~d.index.duplicated()].reindex(S.cols).values
    k = np.searchsorted(tm, idx[T], side="right") - 1
    loss = ~(np.where(k >= 0, eps[np.maximum(k, 0), J], np.nan) > 0)
    cap, kq, out = S.P["capT"].values[T, J], np.asarray(S.IS_KQ)[J], np.zeros(len(T), bool)
    o = np.argsort(T, kind="stable")
    for g in np.split(o, np.flatnonzero(np.diff(T[o])) + 1):
        out[g] = R.risky(idx[T[g[0]]], np.nan_to_num(cap[g]), kq[g], loss[g])
    return out


def simulate(T, J, p, A, th=R.TH, extra=0.0):
    """p: 기대 순수익. extra: 왕복 비용을 더 얹어 본다."""
    ret, W, tax = A
    m = np.isfinite(p) & (p >= th)
    d = pd.DataFrame({"t": T[m], "j": J[m], "s": p[m]}).sort_values(["t", "s"], ascending=[True, False]).groupby("t").head(30)
    cs = np.zeros(nd + 1, np.int64); np.add.at(cs, d.t.values + 1, 1); cs = np.cumsum(cs)
    V = np.nan_to_num(S.P["V"].values)
    O = np.where(V > 0, S.Ov, np.nan)
    nxt = pd.DataFrame(O).bfill().values
    HX = np.where(np.isfinite(nxt), nxt, S.last_valid * .3)
    EX = R.rsi(S.P["C"], 2).values > R.RSI_EXIT
    z = np.zeros((1, 1))
    return engine.sim(O, S.Hv, S.Lv, S.Cv, S.last_valid, HX, S.LOCK_UP, S.LOCK_DN, EX, z, cs, d.j.values.astype(np.int64), np.ones(len(d)), np.zeros(len(d), np.int64), np.zeros(1),
                      R.PER, R.SLOTS, R.PER_DAY, R.PER * R.PER_DAY + .002, R.HMAX, R.STOP, R.LIMIT, 0, 0, 0.0, S.SELL_T + extra, .0005, S.CASH_D, ret, W, np.full(3, .0005), tax, .02, d0, d1, 1e7, False, R.LOTS)


def seg(a, b):
    return max(int(np.searchsorted(idx, pd.Timestamp(a))), d0), min(int(np.searchsorted(idx, pd.Timestamp(b), side="right")) - 1, d1)


def met(res, a, b):
    eq, TRD = res[0], res[3]
    e = eq[a - 1:b + 1]
    r, q = e[1:] / e[:-1] - 1, TRD[(TRD[:, 1] >= a) & (TRD[:, 1] <= b)]
    f = lambda x, k: round(float(x), k)
    return {"cagr": f(((e[-1] / e[0]) ** (245 / (b - a + 1)) - 1) * 100, 1), "mdd": f((e / np.maximum.accumulate(e) - 1).min() * 100, 1), "sharpe": f(r.mean() / r.std() * 245 ** .5, 2),
            "trades": len(q), "win": f((q[:, 3] > 0).mean() * 100, 1) if len(q) else None, "avg": f(q[:, 3].mean() * 100, 2) if len(q) else None}


def main():
    res = TR.main(S, yh("^VIX"), yh("^IXIC"), check=True, dest=str(OUT))
    T, J, raw = res["T"], res["J"], res["p"]
    p = np.where(avoid(T, J), np.nan, raw)
    A = assets()
    rep = {}
    for nm, q, kw in (("기준", p, {}), ("문턱 2.5%", p, {"th": .025}), ("문턱 3.25%", p, {"th": .0325}), ("비용 +1%p", p, {"extra": .01}), ("피하는 종목 없이", raw, {})):
        r = simulate(T, J, q, A, **kw)
        rep[nm] = {k: met(r, *seg(*v)) for k, v in (("전체", ("2007-01-01", "2099-12-31")), ("2007~16", ("2007-01-01", "2016-12-31")), ("2017~", ("2017-01-01", "2099-12-31")))}
        S.log(nm, rep[nm])
    r = simulate(T, J, p, A)
    a, b = seg("2007-01-01", "2099-12-31")
    e, k = pd.Series(r[0][a - 1:b + 1], idx[a - 1:b + 1]), pd.Series(S.K[a - 1:b + 1], idx[a - 1:b + 1])
    g = lambda s: s.groupby(s.index.to_period("M"))
    yr = []
    for y in range(idx[a].year, idx[b].year + 1):
        u, v = seg(f"{y}-01-01", f"{y}-12-31")
        yr.append([y, round(float(r[0][v] / r[0][u - 1] - 1) * 100, 1), round(float(S.K[v] / S.K[u - 1] - 1) * 100, 1)])
    m, n = met(r, a, b), (b - a + 1) / 245
    L = r[3][r[3][:, 1] >= nd - 250]
    L = L[np.argsort(-L[:, 1], kind="stable")][:40]
    cur = {"from": str(e.index[1].date()), "to": str(e.index[-1].date()), "cagr": m["cagr"], "kcagr": round(((k.iloc[-1] / k.iloc[0]) ** (1 / n) - 1) * 100, 1), "mdd": m["mdd"],
           "kmdd": round(float((k / k.cummax() - 1).min()) * 100, 1),
           "pts": [[str(d.index[-1].date()), round(float(d.iloc[-1] / e.iloc[0]), 4), round(float(q.iloc[-1] / k.iloc[0]), 4)] for (_, d), (_, q) in zip(g(e), g(k))],
           "years": yr, "trades": [[S.names.get(S.cols[int(x[2])], ""), S.cols[int(x[2])], str(idx[int(x[0])].date()), str(idx[int(x[1])].date()), round(float(x[3]) * 100, 1)] for x in L]}
    json.dump(cur, open(OUT / "curve20.json", "w"), ensure_ascii=False)
    json.dump({"asof": str(idx[-1].date()), "events": int(len(T)), "result": rep, "years": yr}, open(OUT / "rebound_study.json", "w"), ensure_ascii=False, indent=1)
    s = pd.DataFrame({"t": T, "p": p}).groupby("t").p.max()
    (OUT / "signal.csv").write_text("\n".join(f"{idx[t].date()},{round(max(0, float(v)) / R.TH * 100, 1)}" for t, v in s[s.index >= nd - 260].items()) + "\n")
    S.log("끝", {k_: v for k_, v in cur.items() if k_ not in ("pts", "years", "trades")})


if __name__ == "__main__":
    main()
