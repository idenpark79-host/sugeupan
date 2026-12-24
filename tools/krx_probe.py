"""거래소 로그인 없이 어떤 자료가 열리는지 한 번씩만 천천히 확인. 결과: research/krx_probe.json"""
import json, os, time
from pathlib import Path
os.environ.pop("KRX_ID", None); os.environ.pop("KRX_PW", None)
from pykrx import stock
D, D0 = "20261224", "20261201"
T = {
    "시세": lambda: stock.get_market_ohlcv(D, market="KOSPI"),
    "시총": lambda: stock.get_market_cap(D, market="KOSPI"),
    "투자지표": lambda: stock.get_market_fundamental(D, market="ALL"),
    "외국인지분": lambda: stock.get_exhaustion_rates_of_foreign_investment(D, "ALL"),
    "업종": lambda: stock.get_market_sector_classifications(D, "KOSPI"),
    "지수": lambda: stock.get_index_ohlcv(D0, D, "1001"),
    "시장수급": lambda: stock.get_market_trading_value_by_date(D0, D, "KOSPI", detail=True),
    "종목수급": lambda: stock.get_market_trading_value_by_date(D0, D, "005930", detail=True),
    "순매수상위": lambda: stock.get_market_net_purchases_of_equities(D0, D, "KOSPI", "외국인"),
    "공매도": lambda: stock.get_shorting_balance_by_date(D0, D, "005930"),
    "ETF": lambda: stock.get_etf_ohlcv_by_date(D0, D, "069500"),
}
out = {}
for k, f in T.items():
    try:
        d = f(); out[k] = {"rows": int(len(d)), "sum": float(d.select_dtypes("number").abs().to_numpy().sum()) if len(d) else 0, "last": str(d.index[-1]) if len(d) else None}
    except Exception as e:
        out[k] = {"error": repr(e)[:160]}
    print("자료 점검", k, out[k], flush=True)
    time.sleep(4)
Path("research").mkdir(exist_ok=True)
json.dump(out, open("research/krx_probe.json", "w"), ensure_ascii=False)
