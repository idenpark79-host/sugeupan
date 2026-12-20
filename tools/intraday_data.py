"""분봉 단타 연구용 데이터: 야후 파이낸스 5분봉(최근 60거래일)·60분봉(최근 2년), 유동성 상위 종목 + KODEX 200.
cache_intra/{5m,60m}/{code}.pkl 로 저장 (GitHub Actions 캐시로 재사용). 시간은 한국 시간(tz 없음)."""
from __future__ import annotations
import os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CI = ROOT / "cache_intra"
ETF = "069500"
log = lambda *a: print(*a, flush=True)


def universe_codes(n=600):
    import site_build as sb, universe
    src = sb.Source(False)
    lst = src.listing()
    u = lst[lst.Code.str.endswith("0") & ~lst.Name.str.contains("스팩|리츠|ETN") & (lst.Marcap >= 5e10)]
    pr = universe.fetch_all(list(u.Code), 1, False)
    amt = {c: float((d.Close * d.Volume).tail(20).mean()) for c, d in pr.items() if d is not None and len(d) >= 20}
    top = sorted(amt, key=lambda c: -amt[c])[:n]
    mk = dict(zip(lst.Code, lst.Market))
    names = dict(zip(lst.Code, lst.Name))
    return top, mk, names


def fetch(codes, mk, interval, period):
    import yfinance as yf
    d = CI / interval
    d.mkdir(parents=True, exist_ok=True)
    todo = [c for c in codes if not (d / f"{c}.pkl").exists() or os.environ.get("REFRESH")]
    sym = {c: f"{c}.{'KQ' if 'KOSDAQ' in str(mk.get(c, '')) else 'KS'}" for c in todo}
    for i in range(0, len(todo), 40):
        chunk = todo[i:i + 40]
        for a in range(3):
            try:
                df = yf.download([sym[c] for c in chunk], interval=interval, period=period, group_by="ticker", auto_adjust=False,
                                 threads=True, progress=False)
                break
            except Exception as e:
                log("야후 실패", interval, i, a, str(e)[:80]); time.sleep(10)
        else:
            continue
        for c in chunk:
            try:
                x = df[sym[c]] if isinstance(df.columns, pd.MultiIndex) else df
                x = x[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
                if len(x) < 50:
                    continue
                idx = pd.to_datetime(x.index)
                if idx.tz is not None:
                    idx = idx.tz_convert("Asia/Seoul").tz_localize(None)
                x.index = idx
                x.to_pickle(d / f"{c}.pkl")
            except Exception:
                pass
        log(" ", interval, i + len(chunk), "/", len(todo))
        time.sleep(1)


def load(interval):
    d = CI / interval
    return {p.stem: pd.read_pickle(p) for p in sorted(d.glob("*.pkl"))}


def tick(p):
    """코스피·코스닥 공통 호가 단위(2023년 이후)."""
    return np.select([p < 2000, p < 5000, p < 20000, p < 50000, p < 200000, p < 500000], [1, 5, 10, 50, 100, 500], 1000)


def cost(entry_px, exit_px, etf=False):
    """왕복 비용(수익률): 수수료·세금·호가 절반씩·슬리피지."""
    sp = (tick(entry_px) if not etf else 5) / entry_px / 2 + (tick(exit_px) if not etf else 5) / exit_px / 2
    return .00015 * 2 + (0 if etf else .0020) + sp + .0002


if __name__ == "__main__":
    top, mk, names = universe_codes(int(os.environ.get("INTRA_N", 600)))
    mk[ETF] = "KOSPI"
    log("종목", len(top))
    fetch(top + [ETF], mk, "5m", "60d")
    fetch(top + [ETF], mk, "60m", "730d")
    pd.Series({c: names.get(c, c) for c in top}).to_pickle(CI / "names.pkl")
    pd.Series(mk).to_pickle(CI / "market.pkl")
    for iv in ("5m", "60m"):
        L = load(iv)
        n_days = {c: x.index.normalize().nunique() for c, x in list(L.items())[:20]}
        log(iv, "받은 종목", len(L), "· 예시 일수", list(n_days.values())[:5])
