"""오늘 신호가 추천까지 이어지는지 점검: 기법별 신호 종목과 시장 구분, 최종 추천. 결과: research/today.json"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import FinanceDataReader as fdr, universe, setups as SX
lst = fdr.StockListing('KRX-DESC'); lst['Marcap'] = 2e11        # 거래소 시세 화면이 막혀도 되는 목록(시총은 임의값: dip은 이 점검에서 의미 없음)
have = {f.stem for f in universe.CACHE.rglob("*.csv")}
u = lst[lst.Code.isin(have) & lst.Code.str.endswith("0") & ~lst.Name.str.contains("스팩|리츠")]
pr = universe.fetch_all(list(u.Code), 10, False)
caps, mk, nm = (dict(zip(lst.Code, lst[c])) for c in ("Marcap", "Market", "Name"))
P = SX._panel(pr, caps, None); X = SX._signals(P)
print("점검 시장값", lst.Market.value_counts().to_dict(), "마지막 날", P["idx"][-1], flush=True)
T = {}
for k in SX.POLICY["families"]:
    v = X["S"][k].fillna(False).values[-1]
    T[k] = [(c, nm.get(c), mk.get(c)) for c, x in zip(P["codes"], v) if x]
    print("점검", k, T[k], flush=True)
Path("research").mkdir(exist_ok=True); json.dump(T, open("research/today.json", "w"), ensure_ascii=False)
