"""유튜브 채널의 공개 영상 목록과, 자동 자막에서 매매 용어·설정값이 언급된 횟수만 집계한다.
자막 원문은 저장하지 않는다 (저작권). 결과: research/yt_meta.json"""
import json, re, subprocess, sys, time, os, glob, collections
from pathlib import Path
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "yt-dlp"], check=True)
CH = os.environ.get("YT_CH", "https://www.youtube.com/@chart_pro/videos")
OUT = Path("research"); OUT.mkdir(exist_ok=True)
TMP = Path("/tmp/yt"); TMP.mkdir(exist_ok=True)
log = lambda *a: print(*a, flush=True)
r = subprocess.run(["yt-dlp", "--flat-playlist", "-J", CH], capture_output=True, text=True)
if r.returncode:
    log("목록 실패", r.stderr[-2000:])
    json.dump({"error": r.stderr[-2000:]}, open(OUT / "yt_meta.json", "w"), ensure_ascii=False); sys.exit()
ent = json.loads(r.stdout).get("entries", [])
log("영상", len(ent))
TERMS = ["기준봉", "기준가", "세력가", "기준선", "기준마디", "눌림", "돌파", "지지", "저항", "추세선", "빗각", "수평선", "거래량", "대량거래", "장대양봉",
         "윗꼬리", "아랫꼬리", "도지", "망치", "역망치", "장악형", "적삼병", "정배열", "역배열", "골든크로스", "데드크로스", "이격", "손절", "익절", "분할",
         "물타기", "불타기", "박스", "횡보", "쌍바닥", "삼중바닥", "헤드앤숄더", "삼각수렴", "갭", "시가", "종가", "고가", "저가", "전고점", "전저점",
         "매물대", "되돌림", "피보나치", "볼린저", "RSI", "MACD", "스토캐스틱", "일목", "전환선", "기준선", "후행", "구름", "엔벨로프", "OBV",
         "주봉", "월봉", "일봉", "분봉", "스캘핑", "단타", "스윙", "추세", "상승추세", "하락추세", "고점", "저점", "AF", "N자", "W자", "컵"]
NUM = [(r"(\d{1,3})\s*일\s*선", "일선"), (r"(\d{1,3})\s*이평", "이평"), (r"(\d{1,3})\s*분\s*봉", "분봉"), (r"(\d{1,3})\s*일\s*이동평균", "일선"),
       (r"(\d{1,3})\s*(?:퍼센트|프로|%)", "퍼센트")]
res = []
tot = collections.Counter(); totn = collections.Counter()
fails = 0
if os.environ.get("YT_SUBS", "1") == "0" or True:
    # 자막은 유튜브 봇 차단으로 받을 수 없어 목록만 저장
    json.dump({"channel": CH, "n": len(ent), "videos": [{"id": e.get("id"), "title": e.get("title"), "dur": e.get("duration"), "views": e.get("view_count")} for e in ent]},
              open(OUT / "yt_meta.json", "w"), ensure_ascii=False, indent=1)
    log("목록 저장", len(ent)); sys.exit()
for i, e in enumerate(ent):
    vid, title = e.get("id"), e.get("title")
    row = {"id": vid, "title": title, "dur": e.get("duration"), "views": e.get("view_count")}
    for f in glob.glob(str(TMP / "*")):
        os.remove(f)
    s = subprocess.run(["yt-dlp", "--skip-download", "--write-auto-subs", "--write-subs", "--sub-langs", "ko.*,ko", "--sub-format", "vtt",
                        "--sleep-requests", "1", "-o", str(TMP / "%(id)s"), f"https://www.youtube.com/watch?v={vid}"], capture_output=True, text=True)
    fs = glob.glob(str(TMP / "*.vtt"))
    if not fs:
        fails += 1
        row["sub"] = False
        row["err"] = (s.stderr or "")[-300:]
        if fails >= 15 and not any(x.get("sub") for x in res):
            log("자막 연속 실패 — 중단", row["err"]); res.append(row); break
    else:
        txt = open(fs[0], encoding="utf-8").read()
        lines = [l for l in txt.splitlines() if l and "-->" not in l and not l.startswith(("WEBVTT", "Kind:", "Language:"))]
        t = re.sub(r"<[^>]+>", "", " ".join(dict.fromkeys(lines)))
        c = {k: t.count(k) for k in TERMS if t.count(k)}
        nums = collections.Counter()
        for pat, lab in NUM:
            for m in re.findall(pat, t):
                nums[f"{m}{lab}"] += 1
        row.update({"sub": True, "chars": len(t), "terms": c, "nums": dict(nums.most_common(15))})
        tot.update(c); totn.update(nums)
    res.append(row)
    if i % 20 == 0:
        log(i, title, row.get("sub"))
    time.sleep(1)
out = {"channel": CH, "n": len(ent), "with_sub": sum(1 for x in res if x.get("sub")), "terms": dict(tot.most_common()),
       "nums": dict(totn.most_common(60)), "videos": res}
json.dump(out, open(OUT / "yt_meta.json", "w"), ensure_ascii=False, indent=1)
log("끝", out["n"], out["with_sub"])
