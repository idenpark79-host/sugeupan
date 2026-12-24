"""빠른 재연 엔진 (numba). 시세는 (일, 종목) float64, 신호는 날짜별 목록(CSR)."""
import numpy as np
from numba import njit

@njit(cache=True)
def _tick(p):
    t = 1.0 if p < 2000 else 5.0 if p < 5000 else 10.0 if p < 20000 else 50.0 if p < 50000 else 100.0 if p < 200000 else 500.0 if p < 500000 else 1000.0
    return np.floor(p / t) * t

@njit(cache=True)
def sim(O, H, L, C, LV, HX, LU, LD, EX, XP, cs, cj, cw, cg, clim, per, slots, orders, day_cap, hmax, stop_pct, lim, entry, exitm, slip, sell_t, buy_c, cash_d,
        R, TW, ac, atax, band, t0, t1, cap0, fallback, lots):
    """O..C 시세, LV 마지막 유효가, LU/LD 상·하한가 잠김, EX[t,j] 종가에 정리 신호, XP[t,j] 장중 지정가 매도 가격(0이면 없음)
    cs/cj/cw/cg: t일 종가에 뜬 신호(우선순위순), 비중 배수, 종류
    entry 0=다음 날 지정가(전일 종가×(1+lim)), 1=신호 당일 종가(±slip), 2=다음 날 시가 무조건
    exitm 0=다음 날 시가, 1=신호 당일 종가(-slip)
    R[t,a] 자산별 하루 수익률, TW[t,a] t일 종가에 정한 남는 돈의 목표 비중(합 1 이하, 나머지는 현금)"""
    nd = C.shape[0]; A = R.shape[1]
    eq = np.full(nd, np.nan); inv = np.zeros(nd); park = np.zeros((nd, A))
    cash = cap0
    v = np.zeros(A); b = np.zeros(A)                      # 자산별 평가액·취득가
    M = 64
    pj = np.full(M, -1, np.int64); pq = np.zeros(M); pp = np.zeros(M); pt = np.zeros(M, np.int64); ps = np.zeros(M); pn = np.zeros(M, np.int64)
    pg = np.zeros(M, np.int64); psell = np.zeros(M, np.int64)      # psell: 0 없음, 1 매도 예정, 2 거래중단 강제
    TR = np.zeros((60000, 8)); nt = 0
    bj = np.zeros(M, np.int64); bl = np.zeros(M); ba = np.zeros(M); bg = np.zeros(M, np.int64); nb = 0
    taxpaid = 0.0
    for t in range(t0 - 1, t1 + 1):
        if t >= t0:
            cash *= 1 + cash_d[t]
            for a in range(A):
                if v[a] > 0:
                    v[a] *= 1 + R[t, a]
            # 매도(시가)
            for p in range(M):
                if pj[p] < 0 or psell[p] == 0:
                    continue
                j = pj[p]
                if LD[t, j] and psell[p] != 2:
                    continue
                if psell[p] == 2:
                    px = HX[t, j]
                else:
                    px = O[t, j] if np.isfinite(O[t, j]) else HX[t, j]
                cash += pq[p] * px * (1 - sell_t[t])
                TR[nt, 0] = pt[p]; TR[nt, 1] = t; TR[nt, 2] = j; TR[nt, 3] = px * (1 - sell_t[t]) / (pp[p] * (1 + buy_c)) - 1; TR[nt, 4] = pg[p]
                TR[nt, 5] = pq[p] * (px * (1 - sell_t[t]) - pp[p] * (1 + buy_c)); TR[nt, 6] = pp[p]; TR[nt, 7] = px; nt += 1
                pj[p] = -1; psell[p] = 0
            # 매수
            day_buy = 0.0
            ep = eq[t - 1] if np.isfinite(eq[t - 1]) else cap0
            npos = 0
            for p in range(M):
                if pj[p] >= 0:
                    npos += 1
            for i in range(nb):
                j = bj[i]
                o = O[t, j]; l = L[t, j]
                if not np.isfinite(o) or LU[t, j]:
                    continue
                if entry == 2:
                    fill = o
                elif o <= bl[i]:
                    fill = o
                elif l <= bl[i]:
                    fill = bl[i]
                elif fallback and np.isfinite(C[t, j]):
                    fill = C[t, j]
                else:
                    continue
                q = np.floor(ba[i] / fill)
                cost = q * fill * (1 + buy_c)
                if q < 1:
                    continue
                if cost > cash:                               # 남는 현금 자산을 팔아 마련
                    need = cost - cash
                    tot = 0.0                                 # 비용과 세금을 뺀 실수령액 기준으로 판다
                    for a in range(A):
                        tot += v[a] * (1 - ac[a]) - atax[a] * max(0.0, v[a] - b[a])
                    if tot > 0:
                        f = min(1.0, need / tot * 1.0005)
                        for a in range(A):
                            if v[a] > 0:
                                s = v[a] * f
                                g = s - b[a] * f
                                tx = atax[a] * g if g > 0 else 0.0
                                cash += s * (1 - ac[a]) - tx; taxpaid += tx
                                v[a] -= s; b[a] *= 1 - f
                if cost > cash or day_buy + q * fill > day_cap * ep or npos >= slots:
                    continue
                cash -= cost; day_buy += q * fill
                for p in range(M):
                    if pj[p] < 0:
                        pj[p] = j; pq[p] = q; pp[p] = fill; pt[p] = t; ps[p] = fill * (1 - stop_pct); pn[p] = 0; pg[p] = bg[i]; psell[p] = 0
                        npos += 1
                        break
            # 장중 지정가 매도(목표가)
            if XP.shape[0] > 1:
                for p in range(M):
                    if pj[p] < 0 or psell[p] != 0 or pt[p] == t:
                        continue
                    j = pj[p]; x = XP[t, j]
                    if x > 0 and np.isfinite(H[t, j]) and H[t, j] >= x:
                        px = max(x, O[t, j])
                        cash += pq[p] * px * (1 - sell_t[t])
                        TR[nt, 0] = pt[p]; TR[nt, 1] = t; TR[nt, 2] = j; TR[nt, 3] = px * (1 - sell_t[t]) / (pp[p] * (1 + buy_c)) - 1; TR[nt, 4] = pg[p]
                        TR[nt, 5] = pq[p] * (px * (1 - sell_t[t]) - pp[p] * (1 + buy_c)); TR[nt, 6] = pp[p]; TR[nt, 7] = px; nt += 1
                        pj[p] = -1
        nb = 0
        # 종가 판단: 정리 신호
        for p in range(M):
            if pj[p] < 0 or psell[p] != 0 or t >= t1:
                continue
            j = pj[p]; c = C[t, j]
            if not np.isfinite(c):
                pn[p] += 1
                if pn[p] >= 5:
                    psell[p] = 2
                continue
            pn[p] = 0
            held = t - pt[p] + 1
            why = c <= ps[p] or EX[t, j] or held >= hmax
            if entry == 1 and pt[p] == t:
                why = False
            if why:
                if exitm == 1 and not LD[t, j]:
                    px = c * (1 - slip)
                    cash += pq[p] * px * (1 - sell_t[t])
                    TR[nt, 0] = pt[p]; TR[nt, 1] = t; TR[nt, 2] = j; TR[nt, 3] = px * (1 - sell_t[t]) / (pp[p] * (1 + buy_c)) - 1; TR[nt, 4] = pg[p]
                    TR[nt, 5] = pq[p] * (px * (1 - sell_t[t]) - pp[p] * (1 + buy_c)); TR[nt, 6] = pp[p]; TR[nt, 7] = px; nt += 1
                    pj[p] = -1
                else:
                    psell[p] = 1
        val = 0.0; selling = 0.0; npos = 0; nsell = 0
        for p in range(M):
            if pj[p] >= 0:
                c = C[t, pj[p]]
                if not np.isfinite(c):
                    c = LV[t, pj[p]]
                    if not np.isfinite(c):
                        c = pp[p]
                val += pq[p] * c; npos += 1
                if psell[p] != 0:
                    selling += pq[p] * c; nsell += 1
        pv = 0.0
        for a in range(A):
            pv += v[a]
        e = cash + pv + val
        # 새 매수
        if t < t1:
            room = max(0.0, e - (val - selling)); sl = (slots - (npos - nsell)) if orders <= 0 else (orders if npos - nsell < slots else 0)
            day_buy = 0.0
            for i in range(cs[t], cs[t + 1]):
                if sl <= 0 or room <= 0:
                    break
                j = cj[i]
                k = 0; low = 1e18                             # 이미 산 종목: 처음 산 값보다 싸졌을 때만, lots 몫까지
                for p in range(M):
                    if pj[p] == j:
                        k += 1; low = min(low, pp[p]) if psell[p] == 0 else 0.0
                if k >= lots or (k > 0 and not C[t, j] <= low):
                    continue
                amt = min(per * cw[i] * e, room)
                if amt <= 0:
                    continue
                if entry == 1:
                    if LU[t, j] or not np.isfinite(C[t, j]):
                        continue
                    fill = C[t, j] * (1 + slip)
                    q = np.floor(amt / fill)
                    cost = q * fill * (1 + buy_c)
                    if q < 1 or day_buy + q * fill > day_cap * e:
                        continue
                    if cost > cash:
                        need = cost - cash; tot = 0.0
                        for a in range(A):
                            tot += v[a] * (1 - ac[a]) - atax[a] * max(0.0, v[a] - b[a])
                        if tot > 0:
                            f = min(1.0, need / tot * 1.0005)
                            for a in range(A):
                                if v[a] > 0:
                                    s = v[a] * f; g = s - b[a] * f
                                    tx = atax[a] * g if g > 0 else 0.0
                                    cash += s * (1 - ac[a]) - tx; taxpaid += tx
                                    v[a] -= s; b[a] *= 1 - f
                    if cost > cash:
                        continue
                    cash -= cost; day_buy += q * fill
                    for p in range(M):
                        if pj[p] < 0:
                            pj[p] = j; pq[p] = q; pp[p] = fill; pt[p] = t; ps[p] = fill * (1 - stop_pct); pn[p] = 0; pg[p] = cg[i]; psell[p] = 0
                            break
                    val += q * C[t, j]
                    room -= amt; sl -= 1
                else:
                    li = _tick(C[t, j] * (1 + (lim if lim < 5 else clim[i])))
                    if np.floor(amt / li) < 1:
                        continue
                    bj[nb] = j; bl[nb] = li; ba[nb] = amt; bg[nb] = cg[i]; nb += 1
                    room -= amt; sl -= 1
        res = 0.0
        for i in range(nb):
            res += ba[i]
        res *= 1.01
        # 남는 돈 배분
        pv = 0.0
        for a in range(A):
            pv += v[a]
        idle = max(0.0, cash + pv - res)
        for a in range(A):
            tgt = TW[t, a] * idle
            d = tgt - v[a]
            if tgt <= 0 and v[a] > 0:
                g = v[a] - b[a]
                tx = atax[a] * g if g > 0 else 0.0
                cash += v[a] * (1 - ac[a]) - tx; taxpaid += tx
                v[a] = 0.0; b[a] = 0.0
            elif d < -band * e:
                f = -d / v[a]
                g = -d - b[a] * f
                tx = atax[a] * g if g > 0 else 0.0
                cash += -d * (1 - ac[a]) - tx; taxpaid += tx
                v[a] += d; b[a] *= 1 - f
        for a in range(A):
            tgt = TW[t, a] * idle
            d = tgt - v[a]
            if d > band * e and cash > 0:
                d = min(d, cash)
                cash -= d; v[a] += d * (1 - ac[a]); b[a] += d
        pv = 0.0
        for a in range(A):
            pv += v[a]; park[t, a] = v[a]
        eq[t] = cash + pv + val; inv[t] = val
    return eq, inv, park, TR[:nt], taxpaid
