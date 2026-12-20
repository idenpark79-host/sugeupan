"""코스피·코스닥 지수 최근 1년 종가 → research/indices.json"""
import json
from pathlib import Path
import FinanceDataReader as fdr
Path("research").mkdir(exist_ok=True)
out = {}
for k, s in (("KOSPI", "KS11"), ("KOSDAQ", "KQ11")):
    d = fdr.DataReader(s, "2025-12-01")
    out[k] = {str(i.date()): [round(float(r.Close), 2), round(float(r.Open), 2), round(float(r.High), 2), round(float(r.Low), 2)] for i, r in d.iterrows()}
    print(k, list(out[k].items())[-3:], flush=True)
json.dump(out, open("research/indices.json", "w"))
