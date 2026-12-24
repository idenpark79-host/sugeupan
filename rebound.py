"""급락 반등 — 시장 전체가 눌린 날, 다음 날 시가에 사서 단기 반등에 파는 매매.

20년(2007~2026, 상장폐지 종목 포함) 자료를 하나씩 쪼개 보면 '과매도 반등' 매매의 이익은 거의 전부 시장 전체가 급락한 날에 나오고,
평소의 과매도 신호는 비용을 빼면 남는 것이 없었다(5일선 위 종목이 30% 이상인 날 평균 0.0~0.2%, 20% 미만인 날 1.2~3.3%).
그래서 '언제'와 '무엇을'을 함께 배운 모형으로 기대 순수익을 예측하고, 2.75% 이상일 때만 산다(2.5~3.5% 어디든 결과가 비슷한 평평한 구간의 가운데). 근거: tools/rebound_study.py

- 후보: 20일 평균 거래대금 30억 이상, 2일 RSI 10 미만·코너스 RSI 10 미만·20일선 대비 -10% 아래·RSI 30 회복 중 하나
- 모형: 해마다 그 전 자료로 새로 학습한 LightGBM의 평균(models/rebound_*.txt). 시장+종목 두 종류와 종목만 한 종류를, 기본 특징(41개)과
  하루 움직임의 생김새를 더한 특징(54개)으로 각각 만든다. 특징은 모두 신호일 종가까지 아는 값이다
  (모형을 일부러 단순하게 했다. 잎 4~7개짜리가 15~31개짜리보다, 두 특징 묶음의 평균이 하나씩보다 두 반쪽 모두에서 나았다)
- 매수: 다음 거래일 시가, 하루 4종목·최대 6종목, 종목당 자산의 7%
  (모두 찼을 때의 비중 40% 남짓은 그대로 두고 종목당 몫을 키운 쪽이, 최대 낙폭은 같고 연 수익은 2%p 남짓 높았다)
- 이미 산 종목이 처음 산 값보다 더 싸졌는데 신호가 다시 뜨면 한 몫 더 산다(두 몫까지). 두 반쪽 모두에서 수익·승률이 함께 나아졌다
- 사지 않는 종목(risky): 시가총액이 상장폐지 기준에 가까운 종목, 관리종목·투자주의환기종목, 결산·감사보고서 철(2월~4월 중순)의 적자 기업.
  20년 동안 한 번에 반 넘게 잃은 매매는 거의 모두 3~4월의 작은 적자 기업에서 거래정지·상장폐지로 나왔다. 다른 석 달에 같은 규칙을 걸면 효과가 없다
- 매도: 2일 RSI가 65를 넘은 다음 날 시가, 늦어도 15거래일 (재난 대비 -35%)
"""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).parent
TH, PER, SLOTS, PER_DAY, HMAX, STOP, RSI_EXIT, LIMIT = .0275, .07, 6, 4, 15, .35, 65, .03
LOTS = 2                                                                      # 같은 종목은 두 몫까지: 처음 산 값보다 싸졌고 신호가 다시 떴을 때만
MIN_AMT = 3e9
CAP_KOSPI, CAP_KOSDAQ = 500e8, 300e8                                          # 상장폐지 시가총액 기준(2027년에 적용될 값)
AUDIT, AUDIT_CAP = ((2, 1), (4, 15)), 2000e8                                  # 결산·감사보고서 철, 이때 피하는 적자 기업의 크기
BASE = ["m_k5", "m_br5", "m_br", "m_nr2", "m_vix", "m_vixn", "m_k20", "m_k60", "m_k200", "m_kvol", "m_nq5", "f_d5", "f_r5", "f_d20", "f_d200",
         "f_crsi", "f_rsi2", "f_rsi14", "f_atrp", "f_r120", "f_hi250", "f_lamt", "f_x5", "f_vr", "m_ew5", "m_ew1", "m_ew20", "m_br5_1", "m_wd10",
         "m_br5_m3", "m_disp", "m_k3", "m_kdd", "f_d5v", "f_r5v", "f_d20v", "f_ndn5", "f_x3", "f_lo250", "kq", "up"]
# 하루 움직임의 생김새: 종가가 그날 어디서 끝났나, 갭과 장중 등락, 한 달 동안 밤사이·장중에 각각 얼마나 움직였나, 변동성, 연속 하락 일수
SHAPE = ["f_pos", "f_gap", "f_intra", "f_r1v", "f_on20", "f_it20", "f_sd60", "f_max20", "f_streak", "f_d60", "f_r250",
         "f_lcap", "f_turn"]                                                  # 시가총액, 거래대금 회전율
FEATS = BASE + SHAPE


def rsi(C, n):
    d = C.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def crsi(C):
    """코너스 RSI: 3일 RSI, 연속 등락 일수의 2일 RSI, 하루 등락률의 100일 백분위 평균."""
    chg = np.sign(C.diff()).fillna(0).values
    st = np.zeros(C.shape)
    for t in range(1, len(st)):
        st[t] = np.where(chg[t] == 0, 0, np.where(np.sign(st[t - 1]) == chg[t], st[t - 1] + chg[t], chg[t]))
    pr = C.pct_change(fill_method=None).rolling(100, min_periods=80).rank(pct=True) * 100
    return (rsi(C, 3) + rsi(pd.DataFrame(st, C.index, C.columns), 2) + pr) / 3


def panel(prices: dict, days: int = 520, shares: dict | None = None) -> dict:
    """{코드: 일봉} → 최근 days일 표. 거래가 없던 날의 시가·고가·저가는 종가로 채운다. shares: {코드: 상장주식수} → 시가총액."""
    ok = {c: d for c, d in prices.items() if d is not None and len(d) > 30}
    idx = sorted(set().union(*[d.index[-days:] for d in list(ok.values())[:400]]))[-days:]
    idx = pd.DatetimeIndex(idx)
    g = lambda k: pd.DataFrame({c: d[k].reindex(idx) for c, d in ok.items()}, index=idx).astype(float)
    C, O, H, L, V = g("Close"), g("Open"), g("High"), g("Low"), g("Volume")
    C = C.where(C > 0)
    cap = C * pd.Series(shares or {}, dtype=float).reindex(C.columns)
    return {"C": C, "O": O.where(O > 0).fillna(C), "H": H.where(H > 0).fillna(C), "L": L.where(L > 0).fillna(C), "V": V, "cap": cap}


def features(P: dict, kospi: pd.Series, vix: pd.Series, nasdaq: pd.Series, kosdaq: np.ndarray):
    """모든 (날짜, 종목)의 특징과 후보 여부. vix·nasdaq은 미국 날짜 그대로 넣으면 한국 날짜로 하루 늦춰 쓴다."""
    C, O, H, L, V = P["C"], P["O"], P["H"], P["L"], P["V"]
    idx = C.index
    ma = {n: C.rolling(n, min_periods=n).mean() for n in (5, 20, 60, 200)}
    amt20 = (C * V).rolling(20, min_periods=15).mean()
    ever = (amt20.max() >= MIN_AMT).values                                    # 한 번이라도 거래대금 기준을 넘은 종목만 시장 통계에 쓴다
    tr = np.fmax(np.fmax((H - L).values, (H - C.shift()).abs().values), (L - C.shift()).abs().values)
    atr = pd.DataFrame(tr, idx, C.columns).rolling(14, min_periods=10).mean()
    r = {k: C / C.shift(k) - 1 for k in (1, 3, 5, 20, 120, 250)}
    liq = amt20 >= MIN_AMT
    lq = lambda A: A.where(liq)
    r2, r14, cr = rsi(C, 2), rsi(C, 14), crsi(C)
    up200, atrp = C > ma[200], atr / C
    F = {"d5": C / ma[5] - 1, "r5": r[5], "d20": C / ma[20] - 1, "d200": C / ma[200] - 1, "crsi": cr, "rsi2": r2, "rsi14": r14, "atrp": atrp, "r120": r[120],
         "hi250": C / H.rolling(250, min_periods=200).max() - 1, "lamt": np.log(amt20.clip(lower=1)), "vr": V / V.rolling(20, min_periods=15).mean().shift(1),
         "ndn5": (r[1] < 0).astype(float).rolling(5).mean(), "lo250": C / L.rolling(250, min_periods=200).min() - 1}
    ap = atrp.where(atrp > 0)
    F["d5v"], F["r5v"], F["d20v"] = F["d5"] / ap, F["r5"] / ap, F["d20"] / ap
    dn = (r[1] < 0).astype(float)
    cum = dn.cumsum()
    F |= {"pos": (C - L) / (H - L).where(H > L), "gap": O / C.shift(1) - 1, "intra": C / O - 1, "r1v": r[1] / ap, "sd60": r[1].rolling(60, min_periods=40).std(),
          "max20": r[1].rolling(20, min_periods=15).max(), "streak": cum - cum.where(dn == 0).ffill().fillna(0), "d60": C / ma[60] - 1, "r250": r[250],
          "lcap": np.log(P["cap"].where(P["cap"] > 0)), "turn": np.log(amt20 / P["cap"].where(P["cap"] > 0))}
    F["on20"], F["it20"] = (F[k].rolling(20, min_periods=15).sum() for k in ("gap", "intra"))
    F["x5"] = r[5].sub(lq(r[5]).mean(axis=1), axis=0)
    ew = {k: lq(r[k]).median(axis=1) for k in (1, 3, 5, 20)}
    F["x3"] = r[3].sub(ew[3], axis=0)
    E = C.loc[:, ever]
    br5 = (E > ma[5].loc[:, ever]).where(E.notna() & ma[5].loc[:, ever].notna()).mean(axis=1)
    br = (E > ma[20].loc[:, ever]).sum(axis=1) / E.notna().sum(axis=1)
    K = kospi[~kospi.index.duplicated()].sort_index()
    K = K.reindex(K.index.union(idx)).ffill()
    kr = K.pct_change()
    asof = lambda s, lag: (lambda z: z.reindex(z.index.union(idx)).ffill().reindex(idx))(pd.Series(s.values, s.index + pd.DateOffset(days=lag)).pipe(lambda z: z[~z.index.duplicated()]))
    M = {"k5": K.pct_change(5), "k20": K.pct_change(20), "k60": K.pct_change(60), "k3": K.pct_change(3), "k200": K / K.rolling(200, min_periods=150).mean() - 1,
         "kvol": kr.rolling(20).std() * np.sqrt(245), "kdd": K / K.rolling(250, min_periods=100).max() - 1}
    M = {k: v.reindex(idx) for k, v in M.items()}
    vx, nq = vix.dropna().sort_index(), nasdaq.dropna().sort_index()
    M |= {"vix": asof(vx, 1), "vixn": asof((vx / vx.rolling(60).mean()).dropna(), 1), "nq5": asof(nq.pct_change(5).dropna(), 1), "br5": br5, "br": br,
          "nr2": (r2 < 10).astype(float).where(liq).mean(axis=1), "ew1": ew[1], "ew5": ew[5], "ew20": ew[20], "br5_1": br5.shift(1),
          "br5_m3": br5.rolling(3).mean(), "wd10": (br5 < .25).rolling(10, min_periods=1).sum(), "disp": lq(r[5].clip(-.5, .5)).std(axis=1, ddof=0)}
    cand = liq & C.notna() & (V > 0) & ((r2 < 10) | (cr < 10) | (F["d20"] < -.10) | ((C > ma[200]) & (r14 > 30) & (r14.shift(1) <= 30)))
    return {"F": F, "M": M, "cand": cand, "up": up200, "kq": np.asarray(kosdaq, float), "amt20": amt20, "rsi2": r2}


def matrix(X: dict, t: int, j: np.ndarray) -> np.ndarray:
    """t번째 날, j 종목들의 학습 순서대로 늘어놓은 특징."""
    out = np.empty((len(j), len(FEATS)), np.float32)
    for q, f in enumerate(FEATS):
        out[:, q] = X["kq"][j] if f == "kq" else X["up"].values[t, j] if f == "up" else X["F"][f[2:]].values[t, j] if f[:2] == "f_" else X["M"][f[2:]].values[t]
    return out


_MODELS = None


def models():
    """[(모형, 쓰는 특징 번호)] — 특징 이름은 모형 파일에 들어 있다."""
    global _MODELS
    if _MODELS is None:
        import lightgbm as lgb
        ms = [lgb.Booster(model_file=str(f)) for f in sorted((ROOT / "models").glob("rebound_*.txt"))]
        if not ms:
            raise FileNotFoundError("models/rebound_*.txt")
        _MODELS = [(m, [FEATS.index(n) for n in m.feature_name()]) for m in ms]
    return _MODELS


def score(A: np.ndarray, ms=None) -> np.ndarray:
    """기대 순수익(비용을 뺀 한 번 매매 평균)."""
    return np.mean([m.predict(A[:, c]) for m, c in (ms or models())], axis=0) if len(A) else np.zeros(0)


def risky(day, cap, kosdaq, loss=None, admin=None) -> np.ndarray:
    """사지 않는 종목 표시. cap: 시가총액(원), loss: 적자 여부(모르면 None → 감사철에는 적자로 본다), admin: 관리·투자주의환기 여부."""
    cap = np.asarray(cap, float)
    known, c = np.isfinite(cap), np.nan_to_num(cap)
    bad = c < np.where(np.asarray(kosdaq, float) > 0, CAP_KOSDAQ, CAP_KOSPI) if known.any() else np.zeros(len(cap), bool)
    if admin is not None:
        bad = bad | np.asarray(admin, bool)
    d = pd.Timestamp(day)
    if known.any() and AUDIT[0] <= (d.month, d.day) <= AUDIT[1]:
        bad = bad | ((np.ones(len(cap), bool) if loss is None else np.asarray(loss, bool)) & (c < AUDIT_CAP))
    return bad


def reasons(X: dict, t: int, j: int) -> list[str]:
    """화면에 쓰는 이유 [시장이 얼마나 눌렸나(없으면 빈칸), 이 종목이 얼마나 빠졌나]."""
    M, F = X["M"], X["F"]
    f = lambda k: float(F[k].values[t, j])
    b, wd, k5 = float(M["br5"].values[t]), int(np.nan_to_num(M["wd10"].values[t])), float(M["k5"].values[t]) * 100
    a = f"5일선 위에 있는 종목이 {b * 100:.0f}%뿐" if b < .35 else f"최근 10일 중 {wd}일이 급락 구간" if wd >= 2 else ""
    if k5 <= -2:
        a = (a + ", " if a else "") + f"코스피 5일 {k5:.1f}%"
    r5, d20, r120 = f("r5") * 100, f("d20") * 100, f("r120") * 100
    b_ = f"5일 동안 {r5:.0f}%, 20일선보다 {-d20:.0f}% 아래" if d20 < -1 else f"5일 동안 {r5:.0f}%"
    if r120 >= 20:
        b_ += f" (6개월은 +{r120:.0f}%)"
    return [a, b_]


def sell_line(C: pd.Series) -> float | None:
    """내일 종가가 이 값을 넘으면 2일 RSI가 65를 넘는다(그다음 날 시가 매도). 이미 넘었으면 0."""
    c = C.dropna().astype(float)
    if len(c) < 30:
        return None
    d = c.diff()
    u = d.clip(lower=0).ewm(alpha=.5, adjust=False).mean().iloc[-1]
    v = (-d.clip(upper=0)).ewm(alpha=.5, adjust=False).mean().iloc[-1]
    q = RSI_EXIT / (100 - RSI_EXIT)
    return max(0.0, float(c.iloc[-1] + q * v - u))                           # (u+x)/2 ÷ v/2 > q


def today(X: dict, P: dict, names: dict, markets: dict, days: int = 1, loss: set | None = None, admin: set | None = None) -> list[dict]:
    """최근 days일 각각의 신호 세기와 살 종목. loss: 적자 기업 코드(모르면 None), admin: 관리·투자주의환기 종목 코드."""
    C, idx, codes = P["C"], P["C"].index, list(P["C"].columns)
    out = []
    for t in range(len(idx) - days, len(idx)):
        j = np.flatnonzero(X["cand"].values[t])
        has = lambda S: None if S is None else np.array([codes[k] in S for k in j], bool)
        j = j[~risky(idx[t], P["cap"].values[t, j], X["kq"][j], has(loss), has(admin))]
        s = score(matrix(X, t, j))
        o = np.argsort(-s)
        rows = []
        for i in o[:12]:
            q, c = int(j[i]), codes[int(j[i])]
            px = float(C.values[t, q])
            rows.append({"code": c, "name": names.get(c, c), "mkt": markets.get(c), "close": round(px, 2), "exp": round(float(s[i]) * 100, 1),
                         "why": reasons(X, t, q), "stop": round(px * (1 - STOP)), "w": round(PER * 100, 1), "limit": round(px * (1 + LIMIT))})
        out.append({"date": str(idx[t].date()), "best": round(float(s.max()) * 100, 2) if len(s) else 0.0, "n": int(len(j)), "rows": rows,
                    "br5": round(float(X["M"]["br5"].values[t]) * 100), "br": round(float(X["M"]["br"].values[t]) * 100), "picks": [r for r in rows if r["exp"] >= TH * 100][:SLOTS + PER_DAY]})
    return out
