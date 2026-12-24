"""매매 기법(셋업) 기반 추천 — 한국 시장에서 쓰이는 차트 기법을 매일 10년 실데이터로 다시 검증하고,
지금 시장 국면에서 '아무 날이나 산 경우(무작위 진입)'보다 확실히 나았던 기법의 오늘 신호만 추천한다.

- 매수: 신호가 뜬 다음 날 시가
- 청산: 기법마다 정해진 규칙(예: 종가가 5일선 위로 올라오면 다음 날 시가 매도) + 손절 상한
- 손절 상한: 단기 기법 −10%, 20일 이상 기법 −15% (ATR 기준 손절이 이보다 넓으면 상한으로 좁힘)
- 비용: 0.3% (수수료·세금·슬리피지)
"""
from __future__ import annotations
import numpy as np, pandas as pd

COST = 0.003

# 청산 규칙: (종류, 최대 보유일, 손절 ATR 배수, 손절 상한)
RULES = {
    "mr5": ("ma5", 10, 3.0, 0.10, "종가가 5일선 위로 올라오면 다음 날 시가 매도 · 최대 10거래일"),
    "h20": ("hold", 20, 3.0, 0.15, "20거래일 보유 후 매도"),
    "tr10": ("ma10", 30, 2.5, 0.15, "종가가 10일선 아래로 내려가면 다음 날 시가 매도 · 최대 30거래일"),
    "tr20": ("ma20", 60, 3.0, 0.15, "종가가 20일선 아래로 내려가면 다음 날 시가 매도 · 최대 60거래일 (추세 끝까지 보유)"),
}

# 기법: 이름, 설명, 청산 규칙, 순위 키(작을수록 우선이면 음수)
SETUPS = {
    "dip": {"name": "낙폭과대 반등", "rule": "mr5",
            "desc": "대형주가 20일선 대비 12% 이상 떨어졌을 때 사서 5일선 회복 시 판다 (이격도 매매). 이격도 85% 이하·외국인 순매수·거래 감소가 겹친 종목을 먼저 고른다"},
    "rsi2": {"name": "과매도 반등", "rule": "mr5",
             "desc": "200일선 위 상승 추세 종목이 2일 RSI 10 아래로 급락했을 때 사서 5일선 회복 시 판다"},
    "pull": {"name": "기준봉 눌림목", "rule": "mr5",
             "desc": "최근 10일 안에 거래량 3배 장대양봉(기준봉)이 나온 뒤, 기준봉 시가 위에서 거래가 줄며 5일선 아래로 눌렸을 때"},
    "high52": {"name": "52주 신고가 돌파", "rule": "tr20",
               "desc": "거래대금이 평소의 1.5배 이상 늘며 1년 최고가를 양봉으로 넘었을 때 사서, 20일선이 깨질 때까지 추세를 따라간다. O'Neil의 주도주 조건대로 상대강도(RS) 80 이상인 종목만. 이기는 횟수는 적지만 이길 때 크게 먹는 추세 매매"},
    # ── Bulkowski 『Encyclopedia of Chart Patterns』 상승 돌파 순위 2위
    "pipe": {"name": "파이프 바닥", "rule": "tr20",
             "desc": "주봉에서 나란한 두 주가 앞뒤 주보다 크게 아래로 꼬리를 내렸다가(파이프) 다시 올라와 두 주의 최고가를 종가로 넘을 때. 20일선이 깨질 때까지 보유"},
    "flow": {"name": "외국인·기관 쌍끌이", "rule": "h20",
             "desc": "최근 5일 중 4일 이상 외국인과 기관이 함께 순매수하고 20일선 위에 있을 때"},
    # ── Murphy 『Technical Analysis of the Financial Markets』 규칙 중 10년 검증에서 우위가 있었던 것
    "flag": {"name": "깃발형 돌파", "rule": "tr20",
             "desc": "10일 동안 15% 넘게 오른 뒤(깃대) 거래가 줄며 깃대 절반 위에서 쉬다가(깃발) 깃발 상단을 넘을 때. 20일선이 깨질 때까지 보유"},
    "gap": {"name": "돌파 갭", "rule": "tr20",
            "desc": "20일 동안 15% 안에서 횡보하던 종목이 거래량 2배와 함께 전날 고가보다 1% 넘게 갭 상승해 갭을 메우지 않고 마감할 때. 20일선이 깨질 때까지 보유"},
    "tri": {"name": "상승 삼각형 돌파", "rule": "tr20",
            "desc": "같은 높이의 고점이 두 번 막히는 동안 저점은 계속 높아지다가(상승 삼각형) 거래량을 실어 상단을 넘을 때. 20일선이 깨질 때까지 보유"},
    "rs": {"name": "상대강도 선행", "rule": "h20",
           "desc": "주가는 아직 60일 고점 아래인데 시장 대비 상대강도는 60일 신고가를 찍었을 때 (주가보다 상대강도가 먼저 오름). 20거래일 보유"},
    # ── Edwards & Magee 『Technical Analysis of Stock Trends』
    "saucer": {"name": "원형 바닥 돌파", "rule": "tr20",
               "desc": "3~4개월 전 고점(왼쪽 테두리)에서 25% 넘게 빠졌다가 둥글게 바닥을 다지고 20일선이 고개를 든 뒤, 거래량 1.5배로 왼쪽 테두리를 넘을 때. 20일선이 깨질 때까지 보유"},
    # ── 웹 공개 자료로 확인한 유명 기법 중 10년 검증 통과
    "darvas": {"name": "다바스 박스 돌파", "rule": "h20",
               "desc": "최근 20일 안에 52주 신고가를 낸 종목이 10일 동안 폭 12% 안의 박스를 만들고 거래량 1.5배로 박스 위를 넘을 때 (Nicolas Darvas). 20거래일 보유"},
    "stage2": {"name": "2단계 진입 (와인스타인)", "rule": "tr20",
               "desc": "30주선(150일선) 아래에 오래 머물던 종목이 평평해진 30주선 위로 거래량 2배와 함께 60일 고점을 넘을 때 (Stan Weinstein). 20일선이 깨질 때까지 보유"},
    "rsi30": {"name": "상승 추세 속 RSI 30 회복", "rule": "mr5",
              "desc": "200일선 위 종목의 14일 RSI가 30 아래로 빠졌다가 다시 30 위로 올라올 때. 5일선 회복 시 매도"},
    # ── Connors & Alvarez: 저서 14개 기법의 20년 검증(당시 시가총액 기준)에서 유일하게 운용 성적까지 개선한 기법
    "crsi": {"name": "단기 급락 반등", "rule": "mr5",
             "desc": "200일선 위 종목의 코너스 RSI가 10 아래로 떨어졌을 때 사서 5일선 회복 시 판다"},
}


def _panel(prices: dict, caps: dict, flows: dict | None):
    codes = [c for c in prices if prices[c] is not None and len(prices[c]) > 260]
    C = pd.DataFrame({c: prices[c].Close for c in codes}).sort_index()
    idx = C.index
    g = lambda k: pd.DataFrame({c: prices[c][k] for c in codes}).reindex(idx)
    O, H, L, V = g("Open"), g("High"), g("Low"), g("Volume")
    C = C.where(C > 0); O = O.where(O > 0).fillna(C)
    H = H.where(H > 0).fillna(C); L = L.where(L > 0).fillna(C)
    cap = np.array([caps.get(c, 0) or 0 for c in codes], float)
    P = {"codes": codes, "idx": idx, "C": C, "O": O, "H": H, "L": L, "V": V, "cap": cap}
    P["capT"] = C * (cap / C.ffill().iloc[-1].values)          # 그날의 시가총액(지금 상장주식수 × 그날 수정주가). 현재 시총으로 과거를 고르면 미래를 보는 셈
    if flows:
        P["fr"] = pd.DataFrame({c: flows[c]["외국인"] for c in flows if "외국인" in flows[c]}).reindex(idx).reindex(columns=codes)
        P["ins"] = pd.DataFrame({c: flows[c]["기관합계"] for c in flows if "기관합계" in flows[c]}).reindex(idx).reindex(columns=codes)
    return P


def _rsi(C, n):
    d = C.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def _crsi(C):
    """코너스 RSI: 3일 RSI, 연속 상승·하락 일수의 2일 RSI, 하루 등락률의 최근 100일 백분위를 평균한 값."""
    chg = np.sign(C.diff()).fillna(0).values
    st = np.zeros(C.shape)
    for t in range(1, len(st)):
        st[t] = np.where(chg[t] == 0, 0, np.where(np.sign(st[t - 1]) == chg[t], st[t - 1] + chg[t], chg[t]))
    pr = C.pct_change(fill_method=None).rolling(100, min_periods=80).rank(pct=True) * 100
    return (_rsi(C, 3) + _rsi(pd.DataFrame(st, C.index, C.columns), 2) + pr) / 3


def _signals(P):
    C, O, H, L, V, cap = P["C"], P["O"], P["H"], P["L"], P["V"], P["cap"]
    idx = C.index
    capT = P["capT"].values
    BIG = np.nan_to_num(capT) >= 1e12
    wT = np.nan_to_num(np.vstack([np.zeros((1, C.shape[1])), capT[:-1]]))      # 지수 가중치는 전날 시가총액
    _den = lambda w: (C.notna() * w).sum(axis=1).replace(0, np.nan)
    ma = {n: C.rolling(n, min_periods=n).mean() for n in (5, 10, 20, 60, 200)}
    amt = C * V
    amt20 = amt.rolling(20, min_periods=15).mean()
    vol20 = V.rolling(20, min_periods=15).mean()
    tr = pd.concat([H - L, (H - C.shift()).abs(), (L - C.shift()).abs()]).groupby(level=0).max().reindex(idx)
    atr = tr.rolling(14, min_periods=10).mean()
    rsi2 = _rsi(C, 2)
    ret1 = C.pct_change()
    body = (C - O) / O
    liq = amt20 >= 3e9
    dis = C / ma[20]
    hi250p = H.rolling(250, min_periods=200).max().shift(1)
    rsr = rs_rating(C, liq)
    kb = (ret1 >= .07) & (body >= .05) & (V >= vol20.shift(1) * 3)
    kb_recent = kb.rolling(10, min_periods=1).max().astype(bool) & ~kb
    kb_open = O.where(kb).ffill(limit=10)
    kb_vol = V.where(kb).ffill(limit=10)
    S = {
        "dip": liq & BIG & (dis <= .88),
        "rsi2": liq & (C > ma[200]) & (rsi2 < 10),
        "pull": liq & (ma[20] > ma[60]) & kb_recent & (C < ma[5]) & (C > kb_open) & (V < kb_vol / 3),
        "high52": liq & (C > hi250p) & (amt >= amt20.shift(1) * 1.5) & (body > 0) & (rsr >= 80),
        "pipe": _pipe_bottom(H, L, C, liq),
    }
    if "fr" in P:
        both = ((P["fr"] > 0) & (P["ins"] > 0)).astype(float).where(P["fr"].notna())
        S["flow"] = liq & (both.rolling(5).sum() >= 4) & (C > ma[20])
    # Murphy 규칙
    pole = C.shift(10) / C.shift(20) - 1
    hiF, loF = H.rolling(10).max().shift(1), L.rolling(10).min().shift(1)
    vF, vP = V.rolling(10).mean().shift(1), V.rolling(10).mean().shift(11)
    S["flag"] = liq & (pole >= .15) & (loF >= C.shift(20) + .5 * (C.shift(10) - C.shift(20))) & (vF < vP) & (C > hiF) & (V >= vol20)
    base20 = (H.rolling(20).max().shift(1) / L.rolling(20).min().shift(1) - 1) <= .15
    S["gap"] = liq & base20 & (O > H.shift(1) * 1.01) & (L > H.shift(1)) & (C > H.rolling(20).max().shift(1)) & (V >= vol20 * 2)
    S["tri"] = liq & _asc_triangle(H, L, C, V, vol20, liq)
    r_ = (ret1.fillna(0) * wT).sum(axis=1) / _den(wT)
    rs = C.div((1 + r_.fillna(0)).cumprod(), axis=0)
    S["rs"] = liq & (rs >= rs.rolling(60, min_periods=50).max().shift(1)) & (C < C.rolling(60).max().shift(1) * .97) & (C > ma[60])
    hi52_ = H.rolling(250, min_periods=200).max()
    rng10 = H.rolling(10).max().shift(1) / L.rolling(10).min().shift(1) - 1
    S["darvas"] = liq & (H >= hi52_.shift(1)).rolling(20).max().fillna(0).astype(bool) & (rng10 <= .12) & \
        (C > H.rolling(10).max().shift(1)) & (V >= vol20 * 1.5)
    ma150 = C.rolling(150, min_periods=150).mean()
    S["stage2"] = liq & ((C < ma150).astype(float).rolling(60).mean().shift(1) >= .6) & (C > ma150) & \
        (ma150 >= ma150.shift(20) * .99) & (C > H.rolling(60).max().shift(1)) & (V >= vol20 * 2)
    rim = H.rolling(30, min_periods=25).max().shift(90)
    bot = L.rolling(70, min_periods=60).min().shift(20)
    S["saucer"] = liq & (bot <= rim * .75) & (ma[20] > ma[20].shift(10)) & (C > rim) & ~(C.shift(1) > rim.shift(1)) & (V >= vol20 * 1.5)
    rsi14 = _rsi(C, 14)
    S["rsi30"] = liq & (C > ma[200]) & (rsi14 > 30) & (rsi14.shift(1) <= 30)
    crsi = _crsi(C)
    S["crsi"] = liq & (C > ma[200]) & (crsi < 10)
    rng = np.random.default_rng(7)
    S["_base"] = liq & pd.DataFrame(rng.random(C.shape) < 0.10, index=idx, columns=C.columns)   # 비교 기준: 거래 가능한 종목·날의 10% 표본
    # 시장 국면 (시가총액 가중 지수)
    r = (ret1.fillna(0) * wT).sum(axis=1) / _den(wT)
    kos = (1 + r.fillna(0)).cumprod()
    k20, k60 = kos.rolling(20).mean(), kos.rolling(60).mean()
    breadth = (C > ma[20]).sum(axis=1) / C.notna().sum(axis=1)
    kvolp = kos.pct_change().rolling(20).std().rolling(250, min_periods=120).rank(pct=True)
    gate = ((kos > k60) & (kos > k20) & (breadth >= .4) & (kvolp < .85)).values
    risk_off = ((kos < k60) & (kos < k20)).values
    regime = np.where(gate, "on", np.where(risk_off, "off", "mid"))
    q = (dis <= .85).astype(int) + (V < vol20).astype(int)
    if "fr" in P:
        q = q + (P["fr"] > 0).astype(int)
    return {"S": S, "rsr": rsr, "q": q, "hiF": hiF, "rsi14": rsi14, "crsi": crsi, "rim": rim, "fr": P.get("fr"), "vol20": vol20, "ma": ma, "atr": atr, "amt20": amt20, "dis": dis, "rsi2": rsi2, "regime": regime,
            "kb_open": kb_open, "hi250p": hi250p}


def rs_rating(C, liq):
    """O'Neil식 상대강도 등급(1~99): 최근 분기에 가중을 둔 12개월 수익률의 종목 간 백분위."""
    r = .4 * (C / C.shift(63) - 1) + .2 * (C / C.shift(126) - 1) + .2 * (C / C.shift(189) - 1) + .2 * (C / C.shift(252) - 1)
    return r.where(liq).rank(axis=1, pct=True) * 99


def _pipe_bottom(H, L, C, liq):
    """Bulkowski 파이프 바닥(주봉): 나란한 두 주의 저점이 3% 안, 가격 겹침이 크고, 앞뒤 주보다 1년 주간 변동폭 중앙값 이상
    아래로 튄 두 꼬리 → 이후 20거래일 안에 두 주 최고가를 일봉 종가로 넘는 첫날."""
    idx = C.index
    out = pd.DataFrame(False, index=idx, columns=C.columns)
    lq = liq.fillna(False)
    for code in C.columns:
        d = pd.DataFrame({"h": H[code], "l": L[code], "c": C[code]}).dropna()
        if len(d) < 300:
            continue
        w = d.resample("W-FRI").agg({"h": "max", "l": "min", "c": "last"}).dropna()
        wh, wl = w.h.values, w.l.values
        rngw = pd.Series(wh - wl).rolling(52, min_periods=30).median().values
        for i in range(53, len(w) - 1):
            a, b = i - 1, i
            if abs(wl[a] / wl[b] - 1) > .03:
                continue
            if min(wh[a], wh[b]) - max(wl[a], wl[b]) < .5 * min(wh[a] - wl[a], wh[b] - wl[b]):
                continue
            if min(wl[a - 1], wl[b + 1]) - max(wl[a], wl[b]) < rngw[b]:
                continue
            top = max(wh[a], wh[b])
            after = d[d.index > w.index[b]].iloc[:20]
            hit = after.index[after.c > top]
            if len(hit) and lq.at[hit[0], code]:
                out.at[hit[0], code] = True
    return out


def market_m(C, V, cap):
    """O'Neil 시장 방향(M): 지수(시가총액 가중)가 0.2% 넘게 내리면서 거래대금이 전날보다 많으면 분산일.
    최근 25일 분산일 5일 이상이거나 반등 저점을 깨면 '조정', 반등 4일째 이후 +1.7% 이상·거래 증가(팔로스루)면 '상승 추세 확인'."""
    ret1 = C.pct_change()
    w = np.nan_to_num(cap)
    ir = (ret1.fillna(0) * w).sum(axis=1) / (C.notna() * w).sum(axis=1).replace(0, np.nan)
    ix = (1 + ir.fillna(0)).cumprod().values
    tv = (C * V).sum(axis=1).values
    irv = ir.values
    dist = ((ir < -.002) & ((C * V).sum(axis=1) > (C * V).sum(axis=1).shift(1))).astype(int).rolling(25).sum().values
    up, low_i, rd, since = False, None, 0, None
    for t in range(60, len(ix)):
        if up:
            if dist[t] >= 5 or (low_i is not None and ix[t] < ix[low_i]):
                up, rd, low_i, since = False, 0, t, t
        else:
            if low_i is None or ix[t] < ix[low_i]:
                low_i, rd = t, 0
            else:
                rd += 1
                if rd >= 3 and irv[t] >= .017 and tv[t] > tv[t - 1]:
                    up, low_i, since = True, t, t
    return {"up": bool(up), "dist": int(dist[-1]) if np.isfinite(dist[-1]) else None,
            "since": str(C.index[since].date()) if since is not None else None}


def _asc_triangle(H, L, C, V, vol20, liq, K=5):
    """상승 삼각형 돌파일: 2% 안의 평평한 두 고점(10~60일 간격) + 높아지는 저점 → 거래량 1.5배로 상단 종가 돌파 (돌파 첫날만)."""
    Hn, Ln, Cn, Vn = (x.values.astype(float) for x in (H, L, C, V))
    v20, lq = vol20.values, liq.fillna(False).values
    nd, nc = Cn.shape
    out = np.zeros((nd, nc), bool)
    for j in range(nc):
        h, l = Hn[:, j], Ln[:, j]
        if np.isnan(l).all():
            continue
        lmin = pd.Series(l).rolling(2 * K + 1, center=True).min().values
        hmax = pd.Series(h).rolling(2 * K + 1, center=True).max().values
        pl = np.flatnonzero((l == lmin) & np.isfinite(l))
        ph = np.flatnonzero((h == hmax) & np.isfinite(h))
        for a, b in zip(ph[:-1], ph[1:]):
            if not (10 <= b - a <= 60) or abs(h[b] / h[a] - 1) > .02:
                continue
            lows = [p for p in pl if a < p < b + K * 2]
            if len(lows) < 2 or not all(l[x] < l[y] for x, y in zip(lows[:-1], lows[1:])):
                continue
            top = max(h[a], h[b])
            for t in range(b + K, min(b + K + 20, nd)):
                if Cn[t, j] > top and Vn[t, j] >= v20[t, j] * 1.5 and lq[t, j]:
                    out[t, j] = True
                    break
                if Cn[t, j] < top * .85:
                    break
    return pd.DataFrame(out, index=H.index, columns=H.columns)


def _exits(P, X, d, c, rule):
    """다음 날 시가 매수 후 청산 규칙으로 판 수익률·보유일 (손절 상한 반영)."""
    kind, hmax, ks, cap_s = RULES[rule][:4]
    Cn, On, Hn, Ln = (P[k].values.astype(float) for k in ("C", "O", "H", "L"))
    nd = Cn.shape[0]
    atrn = X["atr"].values
    e = On[d + 1, c]
    a = np.nan_to_num(atrn[d, c], nan=np.nanmedian(atrn))
    stop = np.maximum(e - ks * a, e * (1 - cap_s))
    w = np.minimum(d[:, None] + np.arange(1, hmax + 1)[None, :], nd - 1)
    cl, op, lo = Cn[w, c[:, None]], On[w, c[:, None]], Ln[w, c[:, None]]
    hs = cl <= stop[:, None]
    if kind == "ma5":
        ht = cl > X["ma"][5].values[w, c[:, None]]
    elif kind == "ma10":
        ht = cl < X["ma"][10].values[w, c[:, None]]
    elif kind == "ma20":
        ht = cl < X["ma"][20].values[w, c[:, None]]
    else:
        ht = np.zeros_like(hs)
    B = hmax + 1
    fs = np.where(hs.any(1), hs.argmax(1), B)
    ft = np.where(ht.any(1), ht.argmax(1), B)
    r = np.arange(len(d))
    nxt = lambda k: np.where(k + 1 < hmax, op[r, np.minimum(k + 1, hmax - 1)], cl[r, np.minimum(k, hmax - 1)])
    stopped = (fs < B) & (fs <= ft)
    hit = (ft < B) & ~stopped
    px = np.where(stopped, nxt(fs), np.where(hit, nxt(ft), cl[:, -1]))
    days = np.where(stopped, fs + 2, np.where(hit, ft + 2, hmax))
    return px / e - 1 - COST, np.minimum(days, hmax)


def _stat(r, dy):
    if len(r) < 40:
        return None
    g, l = r[r > 0].sum(), -r[r < 0].sum()
    return {"n": int(len(r)), "win": round(float((r > 0).mean()) * 100, 1), "avg": round(float(r.mean()) * 100, 2),
            "pf": round(float(g / l), 2) if l > 0 else None, "days": round(float(dy.mean()), 1),
            "worst": round(float(np.percentile(r, 5)) * 100, 1)}


# 운용 정책 — 20년(2007~2026) 재연 결과: 상장폐지 종목·연도별 거래세·상하한가를 넣고 3,000가지 경우를 비교해
# 두 반쪽(2007~2016, 2017~2026) 모두에서 나았던 설정만 골랐다 (tools/sim_grid.py, tools/sim_final.py)
# · 기법: 반등형(낙폭과대·2일 RSI·RSI 30 회복·기준봉 눌림목)만. 돌파·패턴형은 20년 평균이 무작위보다 못했음
# · 종목: 유가증권시장(코스피)만. 코스닥을 넣으면 최대 낙폭이 두 배로 커졌음
# · 반등형은 가격 손절을 좁게 두지 않음(5일선 회복·최대 15거래일로 정리, 재난 대비 -35%만)
# · 2026-12-24 당시 시가총액 기준으로 바로잡아 재검증: 코너스 RSI 추가 + 종목당 5% → 연 8.6%, 최대 낙폭 -18.0% (이전 설정은 8.2%, -26.7%)
# · 종목당 순자산 5%, 최대 5종목, 매수는 전날 종가 +1% 지정가
# · 지수 ETF: 코스피 60일 +5% 넘게 오르고, 20일선 위 종목이 절반 이상이며, 코스피가 200일선 위일 때만 남는 현금을 담음
# · 그 밖의 남는 현금은 CD금리 ETF에 둠 (20년 낙폭 한도 -20% 안에서 수익이 가장 컸던 설정, tools/sim_grid2.py)
POLICY = {"families": {"dip", "rsi2", "rsi30", "crsi", "pull"}, "rev_keys": {"dip", "rsi2", "rsi30", "crsi"}, "kospi_only": True,
          "rev_stop": .35, "hmax_rev": 15, "per": .05, "risk": None, "slots": 5, "limit": .01, "etf": "069500", "etf_name": "KODEX 200",
          "cash_etf": "357870", "cash_etf_name": "TIGER CD금리투자KIS(합성)"}
REV_EXIT = "종가가 5일선 위로 올라오면 다음 날 시가 매도 · 최대 15거래일"


def etf_state(kospi, C=None):
    """지수 ETF를 담을 때인지: 코스피 60거래일 수익률 > +5%, 20일선 위 종목 비율 ≥ 50%, 코스피 > 200일선."""
    try:
        k = pd.Series(kospi).dropna().astype(float)
        r60 = float(k.iloc[-1] / k.iloc[-61] - 1)
        ma200 = float(k.iloc[-200:].mean())
        br = None
        if C is not None:
            m20 = C.rolling(20, min_periods=20).mean()
            br = float((C.iloc[-1] > m20.iloc[-1]).sum() / max(1, C.iloc[-1].notna().sum()))
        on = bool(r60 > .05 and k.iloc[-1] > ma200 and (br is None or br >= .5))
        return {"on": on, "r60": round(r60 * 100, 1), "above200": bool(k.iloc[-1] > ma200), "breadth": None if br is None else round(br * 100),
                "code": POLICY["etf"], "name": POLICY["etf_name"]}
    except Exception:
        return None


def build(prices: dict, caps: dict, names: dict, flows: dict | None = None, ops: dict | None = None, log=print, top=12,
          markets: dict | None = None, kospi=None):
    P = _panel(prices, caps, flows)
    X = _signals(P)
    nd = len(P["idx"])
    reg = X["regime"]
    years = P["idx"].year.values
    now_reg = str(reg[-1])
    amt20 = X["amt20"].values
    book, today = {}, []
    base_cache = {}
    for key, sig in X["S"].items():
        m = sig.fillna(False).values.copy()
        last = m[-1].copy()
        m[:250] = False
        m[nd - 31:] = False
        d, c = np.nonzero(m)
        if len(d) < 40:
            continue
        if key != "_base":                     # 하루 신호가 많으면 거래대금 상위 20개만 (실제 추천 형태). 비교 기준은 표본 그대로
            df = pd.DataFrame({"d": d, "c": c, "a": amt20[d, c]}).sort_values(["d", "a"], ascending=[True, False]).groupby("d").head(20)
            d, c = df.d.values, df.c.values
        rules = [SETUPS[key]["rule"]] if key != "_base" else list(RULES)
        for rule in rules:
            r, dy = _exits(P, X, d, c, rule)
            ok = np.isfinite(r)
            rg = reg[d]
            st = {"all": _stat(r[ok], dy[ok]), "now": _stat(r[ok & (rg == now_reg)], dy[ok & (rg == now_reg)]),
                  "recent": _stat(r[ok & (years[d] >= years[-1] - 1)], dy[ok & (years[d] >= years[-1] - 1)])}
            yy = {}
            for y in np.unique(years[d]):
                s = _stat(r[ok & (years[d] == y)], dy[ok & (years[d] == y)])
                if s:
                    yy[str(y)] = s["avg"]
            st["years"] = yy
            if key == "_base":
                base_cache[rule] = st
            else:
                book[key] = {**{k: SETUPS[key][k] for k in ("name", "desc", "rule")}, "exit": RULES[rule][4], "stat": st,
                             "today": [P["codes"][j] for j in np.flatnonzero(last)]}
    # 우위 판정: 지금 국면(표본이 적으면 전체)에서 같은 청산 규칙의 무작위 진입보다 평균 0.3%p 이상, 승률도 높고, 손익비 1.1 이상
    for key, b in book.items():
        base = base_cache.get(b["rule"], {})
        s = b["stat"]["now"] if (b["stat"]["now"] and b["stat"]["now"]["n"] >= 60) else b["stat"]["all"]
        bs = base.get("now") if (s is b["stat"]["now"] and base.get("now")) else base.get("all")
        b["basis"] = "now" if s is b["stat"]["now"] else "all"
        b["base"] = bs
        lose_y = sum(1 for v in b["stat"]["years"].values() if v < 0)
        b["lose_years"] = lose_y
        b["years_n"] = len(b["stat"]["years"])
        b["edge"] = round(s["avg"] - bs["avg"], 2) if (s and bs) else None
        b["ok"] = bool(s and bs and s["avg"] - bs["avg"] >= 0.3 and s["win"] >= bs["win"] - 5 and (s["pf"] or 0) >= 1.1
                       and (s["pf"] or 0) > (bs["pf"] or 0) and lose_y <= max(3, b["years_n"] // 3))
        log(f"    {b['name']}: {'채택' if b['ok'] else '제외'} · {b['basis']} {s} · 기준 {bs} · 손실 연도 {lose_y}/{b['years_n']} · 오늘 {len(b['today'])}")
    # 오늘 신호 → 추천
    C, ma, atr = P["C"], X["ma"], X["atr"]
    j_of = {c: j for j, c in enumerate(P["codes"])}
    seen = set()
    for k_, b_ in book.items():
        b_["policy"] = k_ in POLICY["families"]
        if k_ in POLICY["rev_keys"]:
            b_["exit"] = REV_EXIT
    order = sorted([k for k, b in book.items() if b["ok"] and b["policy"]], key=lambda k: -(book[k]["edge"] or 0))
    for key in order:
        b = book[key]
        kind, hmax, ks, cap_s = RULES[b["rule"]][:4]
        cand = []
        for code in b["today"]:
            if POLICY["kospi_only"] and markets and markets.get(code) != "KOSPI":
                continue
            j = j_of[code]
            px = float(C.iloc[-1, j])
            a = float(atr.iloc[-1, j]) if np.isfinite(atr.iloc[-1, j]) else px * .03
            stop = max(px - ks * a, px * (1 - cap_s))
            w = min(POLICY["per"], POLICY["risk"] / max(.02, 1 - stop / px)) if POLICY.get("risk") else POLICY["per"]   # 순자산 대비 비중
            if key in POLICY["rev_keys"]:
                stop = px * (1 - POLICY["rev_stop"])                             # 반등형: 재난 대비 손절만
            m5, m20 = float(ma[5].iloc[-1, j]), float(ma[20].iloc[-1, j])
            if kind == "ma5":
                tgt, tlab = max(m5, px * 1.01), "5일선"
                t2, t2lab = (m20, "20일선") if m20 > tgt * 1.01 else (None, None)
            elif kind == "hold":
                tgt, tlab, t2, t2lab = px + 2 * a, "ATR 2배", None, None
            else:                               # 추세 추종: 목표 없이 이동평균선 이탈까지 보유
                tgt, tlab, t2, t2lab = None, None, None, None
            why = []
            if key == "dip":
                why.append(f"20일선 대비 {(X['dis'].iloc[-1, j] - 1) * 100:.1f}% (이격도 {X['dis'].iloc[-1, j] * 100:.0f}%)")
                if X["dis"].iloc[-1, j] <= .85:
                    why.append("이격도 85% 이하의 깊은 낙폭")
                if X["fr"] is not None and X["fr"].iloc[-1, j] > 0:
                    why.append("급락 중에도 오늘 외국인 순매수")
                if P["V"].iloc[-1, j] < X["vol20"].iloc[-1, j]:
                    why.append("거래량이 20일 평균보다 줄어 투매가 잦아드는 모습")
            elif key == "rsi2":
                why.append(f"상승 추세 속 과매도 · 2일 RSI {X['rsi2'].iloc[-1, j]:.0f}")
            elif key == "crsi":
                why.append(f"상승 추세 속 단기 급락 · 코너스 RSI {X['crsi'].iloc[-1, j]:.0f}")
            elif key == "pull":
                why.append(f"기준봉 시가 {X['kb_open'].iloc[-1, j]:,.0f}원 위에서 눌림")
            elif key == "flag":
                why.append(f"깃발 상단 {X['hiF'].iloc[-1, j]:,.0f}원 돌파 · 지금 20일선 {m20:,.0f}원 아래로 종가 마감하면 매도")
            elif key == "gap":
                why.append(f"전날 고가 위로 갭 상승해 갭을 메우지 않고 마감 · 지금 20일선 {m20:,.0f}원 아래로 종가 마감하면 매도")
            elif key == "tri":
                why.append(f"평평한 고점 상단을 거래량 1.5배로 돌파 · 지금 20일선 {m20:,.0f}원 아래로 종가 마감하면 매도")
            elif key == "saucer":
                why.append(f"원형 바닥 왼쪽 테두리 {X['rim'].iloc[-1, j]:,.0f}원 돌파 · 지금 20일선 {m20:,.0f}원 아래로 종가 마감하면 매도")
            elif key == "darvas":
                why.append("52주 신고가 뒤 10일 박스(폭 12% 이내)를 거래량 1.5배로 상향 돌파")
            elif key == "stage2":
                why.append(f"30주선 위로 올라서며 60일 고점 돌파 · 지금 20일선 {m20:,.0f}원 아래로 종가 마감하면 매도")
            elif key == "rs":
                why.append("시장 대비 상대강도 60일 신고가 · 주가는 아직 60일 고점 아래")
            elif key == "rsi30":
                why.append(f"14일 RSI {X['rsi14'].iloc[-1, j]:.0f} · 30 아래에서 회복 · 200일선 위")
            elif key == "pipe":
                why.append(f"주봉 파이프 바닥 확인(두 주 최고가 종가 돌파) · 지금 20일선 {m20:,.0f}원 아래로 종가 마감하면 매도")
            elif key == "high52":
                why.append(f"1년 최고가 {X['hi250p'].iloc[-1, j]:,.0f}원 돌파 · 거래대금 {P['C'].iloc[-1, j] * P['V'].iloc[-1, j] / amt20[-2, j]:.1f}배 · RS {X['rsr'].iloc[-1, j]:.0f}")
                why.append(f"지금 20일선 {m20:,.0f}원 — 이 선 아래로 종가 마감하면 매도")
            op = (ops or {}).get(code) or {}
            score = op.get("score")
            cand.append({"code": code, "name": names.get(code, code), "setup": key, "close": round(px, 2),
                         "stop": round(stop), "stop_pct": round((stop / px - 1) * 100, 1),
                         "target": round(tgt) if tgt else None, "target_lab": tlab,
                         "target_pct": round((tgt / px - 1) * 100, 1) if tgt else None,
                         "target2": round(t2) if t2 else None, "target2_lab": t2lab,
                         "why": why, "score": score, "amt": float(amt20[-1, j]), "q": int(X["q"].iloc[-1, j]), "w": round(w * 100, 1)})
        if key == "dip":
            cand.sort(key=lambda x: (-x["q"], -(x["score"] or 0), -x["amt"]))
        else:
            cand.sort(key=lambda x: (-(x["score"] or 0), -x["amt"]))
        k = 0
        for x in cand:
            if x["code"] in seen:
                continue
            seen.add(x["code"]); x.pop("amt"); x.pop("q")
            today.append(x); k += 1
            if k >= 5:
                break
    today = today[:top]
    for b in book.values():
        b["count"] = len(b.pop("today"))
    try:
        mm = market_m(P["C"], P["V"], P["cap"])
    except Exception:
        mm = None
    return {"asof": str(P["idx"][-1].date()), "regime": now_reg, "m": mm,
            "regime_lab": {"on": "상승장", "mid": "혼조", "off": "하락장"}[now_reg],
            "book": book, "base": base_cache, "picks": today, "policy": {k: (sorted(v) if isinstance(v, set) else v) for k, v in POLICY.items()},
            "etf": etf_state(kospi, C) if kospi is not None else None,
            "rules": {k: v[4] for k, v in RULES.items()}}
