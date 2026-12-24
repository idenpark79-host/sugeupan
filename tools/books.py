"""저명한 차트 매매 저서의 규칙(책에 적힌 기본값 그대로, 조정 없음) → 일봉 신호.
Connors·Alvarez, Raschke·Connors, DeMark, Bollinger, Nison, Minervini, Elder, Crabel, Hosoda(일목균형표)"""
import numpy as np, pandas as pd
import setups as SX
NEW = {  # 키: (이름, 청산 규칙, 묶음)
    "d7": ("더블 7 (Connors)", "mr5", "connors"), "crsi2": ("누적 RSI (Connors)", "mr5", "connors"),
    "crsi": ("코너스 RSI", "mr5", "connors"), "pctb": ("%b 3일 과매도 (Connors)", "mr5", "connors"),
    "soup": ("거북이 수프 (Raschke)", "mr5", "fade"), "td9": ("TD 셋업 9 (DeMark)", "mr5", "fade"),
    "engulf": ("상승 장악형 (Nison)", "mr5", "fade"), "hammer": ("망치형 (Nison)", "mr5", "fade"),
    "vcp": ("추세 템플릿·변동성 수축 (Minervini)", "tr20", "trend"), "squeeze": ("볼린저 스퀴즈 (Bollinger)", "tr20", "trend"),
    "grail": ("성배 눌림목 (Raschke)", "tr10", "trend"), "elder": ("삼중 스크린 (Elder)", "tr10", "trend"),
    "nr7": ("NR7 돌파 (Crabel)", "tr10", "trend"), "ichi": ("일목 구름 돌파 (Hosoda)", "tr20", "trend")}


def indicators(P, X):
    C, O, H, L, V = (P[k] for k in "COHLV")
    ma = {n: C.rolling(n, min_periods=n).mean() for n in (50, 150)}
    chg = np.sign(C.diff()).fillna(0).values
    st = np.zeros(C.shape)
    for t in range(1, len(st)):
        st[t] = np.where(chg[t] == 0, 0, np.where(np.sign(st[t - 1]) == chg[t], st[t - 1] + chg[t], chg[t]))
    r1 = C.pct_change(fill_method=None)
    crsi = (SX._rsi(C, 3) + SX._rsi(pd.DataFrame(st, C.index, C.columns), 2) + r1.rolling(100, min_periods=80).rank(pct=True) * 100) / 3
    sd = C.rolling(20, min_periods=20).std(ddof=0)
    m20 = X["ma"][20]
    pctb = (C - (m20 - 2 * sd)) / (4 * sd).replace(0, np.nan)
    bw = 4 * sd / m20
    up, dn = H.diff(), -L.diff()
    a = lambda x: x.ewm(alpha=1 / 14, adjust=False).mean()
    pc = C.shift()
    tr = np.maximum(H - L, np.maximum((H - pc).abs(), (L - pc).abs()))
    pdi = 100 * a(up.where((up > dn) & (up > 0), 0)) / a(tr)
    mdi = 100 * a(dn.where((dn > up) & (dn > 0), 0)) / a(tr)
    adx = a(100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan))
    return dict(ma50=ma[50], ma150=ma[150], crsi=crsi, pctb=pctb, bw=bw, adx=adx, pdi=pdi, mdi=mdi, sd=sd, r1=r1)


def signals(P, X):
    C, O, H, L, V = (P[k] for k in "COHLV")
    I = indicators(P, X)
    ma, v20 = X["ma"], X["vol20"]
    liq = X["amt20"] >= 3e9
    up200 = C > ma[200]
    S = {}
    S["d7"] = liq & up200 & (C <= C.rolling(7).min())
    S["crsi2"] = liq & up200 & (X["rsi2"] + X["rsi2"].shift() < 35)
    S["crsi"] = liq & up200 & (I["crsi"] < 10)
    S["pctb"] = liq & up200 & ((I["pctb"] < .2).rolling(3).sum() == 3)
    # 20일 신저가를 새로 깼다가(직전 저점은 4거래일 이상 전) 그 위로 되돌아 마감
    pl = L.rolling(20).min().shift(1)
    S["soup"] = liq & (L < pl) & (L.rolling(3).min().shift(1) > pl) & (C > pl)
    d4 = (C < C.shift(4))
    S["td9"] = liq & (d4.rolling(9).sum() == 9) & ~d4.shift(9).fillna(False).astype(bool) & \
        (np.minimum(L, L.shift(1)) <= np.minimum(L.shift(2), L.shift(3)))
    fall = (C.shift(1) / C.shift(11) - 1) <= -.10
    S["engulf"] = liq & fall & (C.shift() < O.shift()) & (C > O) & (O <= C.shift()) & (C >= O.shift()) & (V >= v20)
    body, rng = (C - O).abs(), H - L
    lo, hi = np.minimum(C, O) - L, H - np.maximum(C, O)
    S["hammer"] = liq & fall & (lo >= 2 * body) & (hi <= .15 * rng) & (rng > 0) & (L <= L.rolling(20).min())
    m50, m150, m200 = I["ma50"], I["ma150"], ma[200]
    hi52, lo52 = H.rolling(250, min_periods=200).max(), L.rolling(250, min_periods=200).min()
    rg = lambda n: H.rolling(n).max() / L.rolling(n).min() - 1
    tt = (C > m150) & (C > m200) & (m150 > m200) & (m200 > m200.shift(21)) & (m50 > m150) & (C > m50) & (C >= lo52 * 1.3) & (C >= hi52 * .75) & (X["rsr"] >= 70)
    vcp = (rg(10) < .6 * rg(20).shift(10)) & (rg(20).shift(10) < rg(40).shift(20))
    S["vcp"] = liq & tt & vcp.shift(1).fillna(False).astype(bool) & (C > H.rolling(20).max().shift(1)) & (V >= v20 * 1.5)
    sq = I["bw"] <= I["bw"].rolling(125, min_periods=100).min() * 1.001
    S["squeeze"] = liq & (sq.astype(float).rolling(5).max().shift(1) > 0) & (I["pctb"] > 1) & (V >= v20 * 1.5)
    e20 = C.ewm(span=20, adjust=False).mean()
    S["grail"] = liq & (I["adx"] > 30) & (I["pdi"] > I["mdi"]) & (L.shift(1) <= e20.shift(1)) & (L.shift(2) > e20.shift(2)) & (C > H.shift(1))
    e = lambda n: C.ewm(span=n, adjust=False).mean()      # 주봉 MACD 히스토그램을 5배 기간으로 근사
    mac = e(60) - e(130); hist = mac - mac.ewm(span=45, adjust=False).mean()
    fi = (C.diff() * V).ewm(span=2, adjust=False).mean()
    S["elder"] = liq & (hist > hist.shift(5)) & (C > e(130)) & (fi.shift(1) < 0) & (C > H.shift(1))
    r = H - L
    nr = (r <= r.rolling(7).min()) & (H < H.shift()) & (L > L.shift())
    S["nr7"] = liq & nr.shift(1).fillna(False).astype(bool) & (C > H.shift(1)) & (C > m50)
    mid = lambda n: (H.rolling(n).max() + L.rolling(n).min()) / 2
    tk, kj = mid(9), mid(26)
    top = np.maximum(((tk + kj) / 2).shift(26), mid(52).shift(26))
    S["ichi"] = liq & (C > top) & (C.shift(1) <= top.shift(1)) & (tk > kj) & (C > C.shift(26))
    return S


def install():
    """sim20을 불러오기 전에 호출: 새 기법을 기법 목록·신호에 더한다."""
    old = SX._signals
    for k, (nm, rule, _) in NEW.items():
        SX.SETUPS[k] = {"name": nm, "rule": rule, "desc": nm}

    def sig(P):
        X = old(P)
        X["S"].update(signals(P, X))
        return X
    SX._signals = sig
