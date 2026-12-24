"""스캔 대상 종목(코스피·코스닥, 시가총액 기준) 목록과 일괄 시세 수집."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
import hashlib
import threading
import time

import numpy as np
import pandas as pd

import data

CACHE = Path(__file__).resolve().parent / "cache"


def fresh_day() -> pd.Timestamp:
    """캐시가 최신인지 판단할 기준일: 오늘(한국시간 16시 이후) 또는 직전 평일."""
    now = pd.Timestamp.now(tz="Asia/Seoul").tz_localize(None)
    d = now.normalize() if now.hour >= 16 else now.normalize() - pd.Timedelta(days=1)
    while d.weekday() >= 5:
        d -= pd.Timedelta(days=1)
    return d


_LOCK, _WAITED = threading.Lock(), [0.0]


def krx():
    """pykrx. 거래소가 몇 분씩 막혀 오류 화면만 줄 때가 잦아서(2026-12-21부터), 쉬었다가 다시 묻게 고쳐 쓴다.
    한 번 실행에서 기다리는 시간은 모두 합쳐 20분까지."""
    from pykrx import stock
    from pykrx.website.comm import webio
    if not getattr(webio.Post, "patient", False):
        org = webio.Post.read

        def read(self, **p):
            for w in (0, 5, 15, 40, 90, 150):
                if w:
                    with _LOCK:                                    # 여러 줄이 함께 막히면 차례로 쉰다
                        if _WAITED[0] + w > 1200:
                            break
                        _WAITED[0] += w
                        time.sleep(w)
                r = org(self, **p)
                try:
                    r.json()
                    return r
                except ValueError:
                    pass
            return r
        webio.Post.read, webio.Post.patient = read, True
    return stock


def admin_codes(day: str) -> set:
    """관리종목·투자주의환기종목 코드. 코스닥은 그날 전종목 목록의 소속부(FinanceDataReader가 쓰는 공개 사본, 없으면 거래소에 직접),
    코스피는 KIND의 관리종목 목록에서 읽는다."""
    import io
    import requests
    out, got = set(), False
    pick = lambda x, c, d: set(x[c][x[d].astype(str).str.contains("관리|환기")].astype(str))
    for k in range(5):                                             # 당일 목록이 아직 없으면 며칠 전 것
        d = pd.Timestamp(day) - pd.Timedelta(days=k)
        try:
            r = requests.get(f"https://raw.githubusercontent.com/FinanceData/fdr_krx_data_cache/refs/heads/master/data/listing/krx/{d:%Y-%m-%d}.csv", timeout=20)
            if r.status_code == 200:
                out |= pick(pd.read_csv(io.StringIO(r.text), dtype={"Code": str}), "Code", "Dept")
                got = True
                break
        except Exception:
            continue
    if not got:
        try:
            krx()
            from pykrx.website.krx.market.core import 전종목시세
            out |= pick(전종목시세().fetch(day, "KSQ"), "ISU_SRT_CD", "SECT_TP_NM")
        except Exception as e:
            print("    코스닥 소속부 실패", str(e)[:80], flush=True)
    try:
        import FinanceDataReader as fdr
        out |= {str(c).zfill(6) for c in fdr.StockListing("KRX-ADMINISTRATIVE")["Symbol"]}
    except Exception as e:
        print("    관리종목 목록(KIND) 실패", str(e)[:80], flush=True)
    return out


def _read_cache(f: Path):
    try:
        df = pd.read_csv(f, index_col=0, parse_dates=True)
        return df if len(df) else None
    except Exception:
        return None


def _pick(df: pd.DataFrame, *names):
    for n in names:
        if n in df.columns:
            return n
    raise KeyError(f"열을 찾을 수 없음: {names} / 실제: {list(df.columns)}")


def get_universe(min_marcap: float, markets: list[str], demo: bool = False) -> pd.DataFrame:
    """Code, Name, Market, Marcap(원) 반환. 우선주·스팩·리츠 제외."""
    if demo:
        rng = np.random.default_rng(7)
        n = 60
        return pd.DataFrame({
            "Code": [f"9{i:05d}" for i in range(n)],
            "Name": [f"데모종목{i + 1:02d}" for i in range(n)],
            "Market": rng.choice(["KOSPI", "KOSDAQ"], n, p=[0.7, 0.3]),
            "Marcap": rng.uniform(1e12, 8e13, n)})

    CACHE.mkdir(exist_ok=True)
    cache = CACHE / f"universe_{date.today():%Y%m%d}.csv"
    if cache.exists():
        u = pd.read_csv(cache, dtype={"Code": str})
    else:
        try:
            import FinanceDataReader as fdr
            raw = fdr.StockListing("KRX")
            u = pd.DataFrame({
                "Code": raw[_pick(raw, "Code", "Symbol", "종목코드")].astype(str).str.zfill(6),
                "Name": raw[_pick(raw, "Name", "종목명")],
                "Market": raw[_pick(raw, "Market", "시장구분")].astype(str),
                "Marcap": pd.to_numeric(raw[_pick(raw, "Marcap", "시가총액")], errors="coerce")})
        except Exception:
            u = krx_listing()[["Code", "Name", "Market", "Marcap"]]
        u.to_csv(cache, index=False)

    mk = u["Market"].str.upper()
    u = u[mk.apply(lambda m: any(m.startswith(x.upper()) for x in markets))]
    u = u[u["Marcap"] >= min_marcap]
    u = u[u["Code"].str.endswith("0")]                       # 우선주 제외
    u = u[~u["Name"].str.contains("스팩|리츠|우$|우B$", regex=True)]
    return u.sort_values("Marcap", ascending=False).reset_index(drop=True)


def krx_listing(day: str | None = None) -> pd.DataFrame:
    """pykrx로 코스피·코스닥 전 종목 당일 시세·시총 조회."""
    stock = krx()
    day = day or stock.get_nearest_business_day_in_a_week()
    rows = []
    for mk in ("KOSPI", "KOSDAQ"):
        df = stock.get_market_ohlcv(day, market=mk)
        need = [c for c in ("시가총액", "거래대금") if c not in df.columns]
        if need:                                          # pykrx 버전에 따라 시세표에 이미 포함됨
            cap = stock.get_market_cap(day, market=mk)
            df = df.join(cap[[c for c in need if c in cap.columns]], how="left")
        if "등락률" not in df.columns:
            df["등락률"] = 0.0
        df["Market"] = mk
        rows.append(df)
    df = pd.concat(rows)
    df.index = df.index.astype(str)
    pct = df["등락률"].astype(float)
    close = df["종가"].astype(float)
    out = pd.DataFrame({
        "Code": df.index, "Name": [stock.get_market_ticker_name(t) for t in df.index], "Market": df["Market"].values,
        "Open": df["시가"].values, "High": df["고가"].values, "Low": df["저가"].values, "Close": close.values,
        "Change": (close - close / (1 + pct / 100)).round().values, "ChangePct": pct.values,
        "Volume": df["거래량"].values, "Amount": df["거래대금"].values, "Marcap": df["시가총액"].values})
    out.attrs["day"] = day
    return out.reset_index(drop=True)


def _fetch_one(code: str, years: int, demo: bool) -> pd.DataFrame:
    if demo:
        return data.demo_series(code, 252 * years)
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"{code}.csv"
    old = _read_cache(f) if f.exists() else None
    if old is not None and old.index.max() >= fresh_day():
        return old
    import FinanceDataReader as fdr
    full_start = (pd.Timestamp.today() - pd.DateOffset(years=years, days=10))
    for attempt in range(3):
        try:
            if old is not None and old.index.min() <= full_start + pd.Timedelta(days=30):
                # 이어받기: 마지막 저장일 10일 전부터만 받고, 겹치는 날 가격이 다르면(액면분할 등 수정주가) 전체 다시 받기
                new = data._normalize(fdr.DataReader(code, (old.index.max() - pd.Timedelta(days=10)).strftime("%Y-%m-%d")))
                ov = old.index.intersection(new.index)
                if len(ov) and (abs(new.loc[ov, "Close"] / old.loc[ov, "Close"] - 1) > 0.005).any():
                    df = data._normalize(fdr.DataReader(code, full_start.strftime("%Y-%m-%d")))
                else:
                    df = pd.concat([old, new])
                    df = df[~df.index.duplicated(keep="last")].sort_index()
                    df = df[df.index >= full_start]
            else:
                df = data._normalize(fdr.DataReader(code, full_start.strftime("%Y-%m-%d")))
            df = df[(df["Close"] > 0) & (df["Volume"] > 0)]
            df.to_csv(f)
            return df
        except Exception:
            time.sleep(1 + attempt)
    raise RuntimeError(f"{code} 수집 실패")


def fetch_all(codes: list[str], years: int, demo: bool = False, workers: int = 8,
              progress=None) -> dict[str, pd.DataFrame]:
    out, total, done = {}, len(codes), 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_fetch_one, c, years, demo): c for c in codes}
        for fu in as_completed(futs):
            done += 1
            try:
                df = fu.result()
                if len(df) >= 200:
                    out[futs[fu]] = df
            except Exception:
                pass
            if progress:
                progress(done, total)
            elif done % 25 == 0 or done == total:
                print(f"    시세 수집 {done}/{total}", flush=True)
    return out


# ── 투자자별 매매동향 (pykrx, KRX 로그인 필요) ───────────────────
INST_PARTS = ["금융투자", "보험", "투신", "사모", "은행", "기타금융", "연기금"]


def normalize_flow(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        raise RuntimeError("KRX에서 투자자별 데이터를 받지 못했습니다 (KRX 로그인 확인)")
    out = pd.DataFrame(index=pd.to_datetime(df.index))
    v = lambda c: df[c].values if c in df else 0
    out["개인"] = v("개인")
    out["외국인"] = (v("외국인") + v("기타외국인")) if "외국인" in df else v("외국인합계")
    out["기관합계"] = sum(v(c) for c in INST_PARTS) if "연기금" in df else v("기관합계")
    for c in ["연기금", "금융투자", "투신", "사모", "보험", "은행", "기타법인"]:
        out[c] = v(c)
    return out.astype(float)


def _demo_flow(code: str, idx) -> pd.DataFrame:
    r = np.random.default_rng(int(hashlib.md5(f"flow{code}".encode()).hexdigest()[:8], 16))
    px = data.demo_series(code, len(idx)).Close.pct_change().fillna(0).values
    frg = (px * 3 + r.normal(0, 0.02, len(idx))) * 1e10
    inst = (px * 1.5 + r.normal(0, 0.02, len(idx))) * 6e9
    pen = (px * 1.0 + r.normal(0, 0.02, len(idx))) * 2e9
    return pd.DataFrame({"개인": -(frg + inst), "외국인": frg, "기관합계": inst, "연기금": pen}, index=idx)


def _fetch_flow_one(code: str, years: int, demo: bool, index=None) -> pd.DataFrame:
    if demo:
        return _demo_flow(code, index)
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"flow_{code}.csv"
    prev = _read_cache(f) if f.exists() else None
    if prev is not None and prev.index.max() >= fresh_day():
        return prev
    stock = krx()
    end = pd.Timestamp.today()
    start = end - pd.DateOffset(days=int(years * 365) + 10)
    first = max(start, index.min()) if index is not None and len(index) else start      # 상장한 지 10년이 안 된 종목은 상장일부터면 충분
    if prev is not None and prev.index.min() <= first + pd.Timedelta(days=30):
        start = prev.index.max() - pd.Timedelta(days=7)            # 이어받기: 최근 며칠만
    parts, a = ([prev] if prev is not None and start > end - pd.DateOffset(days=int(years * 365)) else []), start
    while a < end:                                        # 긴 기간은 2년 단위로 나눠 조회
        b = min(a + pd.DateOffset(years=2), end)
        for attempt in range(3):
            try:
                parts.append(normalize_flow(stock.get_market_trading_value_by_date(
                    a.strftime("%Y%m%d"), b.strftime("%Y%m%d"), code, detail=True)))
                break
            except Exception:
                time.sleep(1 + attempt)
        a = b + pd.Timedelta(days=1)
    if parts:
        df = pd.concat(parts)
        df = df[~df.index.duplicated(keep="last")].sort_index()
        df = df[df.index >= end - pd.DateOffset(days=int(years * 365) + 10)]
        (df if _settled(df.index.max()) else df.iloc[:-1]).to_csv(f)
        return df
    raise RuntimeError(f"{code} 매매동향 수집 실패")


# ── 하루치 전 종목을 한 번에 ─────────────────────────────────────
# 종목마다 따로 물으면 하루 수천 번이라 거래소가 중간부터 막는다(2026-12-21부터 절반쯤 실패). 날짜별 전 종목 조회는 하루 10여 번이면 된다.
FLOW_INV = INST_PARTS + ["기타법인", "개인", "외국인", "기타외국인"]


def _ask(fn, *a, tries: int = 2) -> pd.DataFrame:
    """거래소 조회 한 번. 비어 있으면 쉬었다가 다시 묻고, 끝내 비면 빈 표."""
    for k in range(tries):
        try:
            d = fn(*a)
            if d is not None and len(d):
                return d
        except Exception:
            pass
        if k < tries - 1:
            time.sleep(2 * (k + 1))
    return pd.DataFrame()


def _settled(day) -> bool:
    """그날 투자자별 매매가 확정됐나(저녁 6시 반 이후)."""
    return pd.Timestamp.now(tz="Asia/Seoul").tz_localize(None) >= pd.Timestamp(day).normalize() + pd.Timedelta(hours=18, minutes=30)


def flow_day(day):
    """(종목 × 투자자 순매수 금액, 확정 여부). 받지 못하면 None."""
    f = CACHE / "byday" / f"flow_{pd.Timestamp(day):%Y%m%d}.pkl"
    if f.exists():
        return pd.read_pickle(f), True
    stock, s, out = krx(), f"{pd.Timestamp(day):%Y%m%d}", {}
    for inv in FLOW_INV:
        d = _ask(stock.get_market_net_purchases_of_equities_by_ticker, s, s, "ALL", inv)
        if len(d):
            out[inv] = d["순매수거래대금"].astype(float)
        elif inv in ("개인", "외국인", "금융투자"):
            return None
        time.sleep(.2)
    X = pd.DataFrame(out).fillna(0.0)
    X = pd.DataFrame({"개인": X["개인"], "외국인": X["외국인"] + X.get("기타외국인", 0.0), "기관합계": sum(X.get(c, 0.0) for c in INST_PARTS),
                      **{c: X.get(c, pd.Series(0.0, X.index)) for c in ("연기금", "금융투자", "투신", "사모", "보험", "은행", "기타법인")}})
    if _settled(day):
        f.parent.mkdir(parents=True, exist_ok=True)
        X.to_pickle(f)
    return X, _settled(day)


def extend(prefix: str, prices: dict, day_fn, full, back: int = 15) -> tuple[dict, list]:
    """종목별로 저장해 둔 자료에 빠진 거래일만 이어 붙인다. full(코드, 표): 앞쪽 기간이 충분한가.
    돌려줌: ({코드: 표}, 처음부터 다시 받아야 하는 코드)"""
    cal = [d for d in sorted(set().union(*[d.index[-back:] for d in list(prices.values())[:80]]))[-back:] if d <= fresh_day()]
    old = {c: _read_cache(CACHE / f"{prefix}_{c}.csv") for c in prices}
    ok = {c: v for c, v in old.items() if v is not None and cal and v.index.max() >= cal[0] and full(c, v)}
    days, low = {}, min((v.index.max() for v in ok.values()), default=None)
    for d in cal if ok else []:                                    # 최근 날짜는 통째로 다시 덮는다(장 직후에 받은 잠정치를 확정치로)
        r = day_fn(d)
        if r is not None:
            days[d] = r
        elif d > low:                                              # 중간이 비지 않게, 새로 붙일 날을 못 받으면 거기서 멈춘다
            break
    out = {}
    for c, v in ok.items():
        L = [d for d in days if d >= v.index.min()]
        if L:
            add = pd.DataFrame([days[d][0].loc[c] if c in days[d][0].index else pd.Series(0.0, days[d][0].columns) for d in L], index=pd.DatetimeIndex(L)).reindex(columns=v.columns).fillna(0.0)
            v = pd.concat([v[~v.index.isin(add.index)], add]).sort_index()
            v[~v.index.isin([d for d in L if not days[d][1]])].to_csv(CACHE / f"{prefix}_{c}.csv")
        out[c] = v
    print(f"    {prefix} 이어받기: 거래일 {len(days)}일 · {len(out)}종목, 처음부터 {len(prices) - len(out)}종목", flush=True)
    return out, [c for c in prices if c not in out]


def fetch_flows(prices: dict, years: float, demo: bool = False, workers: int = 2,
                progress=None) -> dict[str, pd.DataFrame]:
    if demo:
        return {c: _demo_flow(c, df.index) for c, df in prices.items()}
    if not prices:
        return {}
    start = pd.Timestamp.today() - pd.DateOffset(days=int(years * 365) + 10)
    out, rest = extend("flow", prices, flow_day, lambda c, v: v.index.min() <= max(start, prices[c].index.min()) + pd.Timedelta(days=30))
    total, done = len(rest), 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_fetch_flow_one, c, years, demo, prices[c].index): c for c in rest}
        for fu in as_completed(futs):
            done += 1
            try:
                out[futs[fu]] = fu.result()
            except Exception:
                pass
            if progress:
                progress(done, total)
            elif done % 50 == 0 or done == total:
                print(f"    매매동향 수집 {done}/{total}", flush=True)
    return out
