// Wake 주문 도우미 (Vercel 서버리스 함수) — 한국투자증권 '모의투자' 계좌 전용, 본인 전용
// · 주문은 사이트에서 본인이 종목마다 승인한 것만 보낸다(이 서버가 스스로 주문을 내는 일은 없음).
// · 실전 계좌 주문 기능은 들어 있지 않다. 모의투자 도메인(openapivts)만 호출한다.
// · 키·계좌번호는 Vercel 환경변수에만 둔다(사이트·GitHub에 넣지 않음).
//
// 환경변수
//   KIS_MOCK_APP_KEY, KIS_MOCK_APP_SECRET : KIS Developers에서 '모의투자'용으로 발급받은 앱키·시크릿
//   KIS_MOCK_ACCOUNT                      : 모의투자 계좌번호 "12345678-01" 형식
//   WAKE_PASS, ALLOW_ORIGIN               : 실시간 시세 중계와 같은 값
//   TRADE_MAX_ORDER (기본 1,000,000원)     : 한 번 주문 최대 금액
//   TRADE_MAX_DAY   (기본 3,000,000원)     : 하루 종목 매수 주문 합계 최대 금액
//   TRADE_MAX_POS   (기본 6)               : 동시에 들고 있을 최대 몫 수
//   TRADE_MAX_ETF   (기본 20,000,000원)    : 하루 ETF(한국·미국·금·CD금리) 매수 합계 최대 금액
const VTS = "https://openapivts.koreainvestment.com:29443";
const SITE = process.env.SITE_URL || "https://idenpark79-host.github.io/sugeupan";
const KEY = () => process.env.KIS_MOCK_APP_KEY, SECRET = () => process.env.KIS_MOCK_APP_SECRET;
const LIM = () => ({
  order: Number(process.env.TRADE_MAX_ORDER || 1000000),
  day: Number(process.env.TRADE_MAX_DAY || 3000000),
  pos: Number(process.env.TRADE_MAX_POS || 6),
  etf: Number(process.env.TRADE_MAX_ETF || 20000000),
});
let TOKEN = null, EXP = 0, PENDING = null;
const sleep = ms => new Promise(r => setTimeout(r, ms));

function acct() {
  const m = String(process.env.KIS_MOCK_ACCOUNT || "").replace(/\s/g, "").match(/^(\d{8})-?(\d{2})$/);
  if (!m) throw new Error("KIS_MOCK_ACCOUNT(모의투자 계좌번호, 12345678-01 형식)가 설정되지 않았습니다");
  return { CANO: m[1], ACNT_PRDT_CD: m[2] };
}

async function token() {
  if (TOKEN && Date.now() < EXP - 10 * 60 * 1000) return TOKEN;      // 접근토큰 24시간 — 재사용(1분에 1번만 발급 가능)
  if (PENDING) return PENDING;
  PENDING = (async () => {
    if (!KEY() || !SECRET()) throw new Error("KIS_MOCK_APP_KEY / KIS_MOCK_APP_SECRET가 설정되지 않았습니다");
    const r = await fetch(`${VTS}/oauth2/tokenP`, {
      method: "POST", headers: { "content-type": "application/json; charset=utf-8" },
      body: JSON.stringify({ grant_type: "client_credentials", appkey: KEY(), appsecret: SECRET() }),
    });
    const j = await r.json();
    if (!j.access_token) throw new Error(j.error_description || j.msg1 || "모의투자 토큰 발급 실패");
    TOKEN = j.access_token; EXP = Date.now() + (Number(j.expires_in) || 86400) * 1000;
    return TOKEN;
  })();
  try { return await PENDING; } finally { PENDING = null; }
}

async function kis(path, trId, { query, body } = {}) {
  const t = await token();
  const h = { "content-type": "application/json; charset=utf-8", authorization: `Bearer ${t}`, appkey: KEY(), appsecret: SECRET(), tr_id: trId, custtype: "P" };
  const url = `${VTS}${path}${query ? "?" + new URLSearchParams(query) : ""}`;
  const r = await fetch(url, body ? { method: "POST", headers: h, body: JSON.stringify(body) } : { headers: h });
  const j = await r.json();
  await sleep(550);                                                  // 모의투자 초당 호출 한도 보호
  if (j.rt_cd !== "0") throw new Error(`${j.msg1 || "요청 실패"} (${j.msg_cd || r.status})`);
  return j;
}

async function balance() {
  const a = acct();
  const j = await kis("/uapi/domestic-stock/v1/trading/inquire-balance", "VTTC8434R", { query: {
    ...a, AFHR_FLPR_YN: "N", OFL_YN: "", INQR_DVSN: "02", UNPR_DVSN: "01", FUND_STTL_ICLD_YN: "N",
    FNCG_AMT_AUTO_RDPT_YN: "N", PRCS_DVSN: "00", CTX_AREA_FK100: "", CTX_AREA_NK100: "" } });
  const hold = (j.output1 || []).filter(x => Number(x.hldg_qty) > 0).map(x => ({
    code: x.pdno, name: x.prdt_name, qty: Number(x.hldg_qty), sellable: Number(x.ord_psbl_qty ?? x.hldg_qty),
    avg: Number(x.pchs_avg_pric), price: Number(x.prpr), value: Number(x.evlu_amt), pl: Number(x.evlu_pfls_amt), plPct: Number(x.evlu_pfls_rt) }));
  const o2 = (j.output2 || [])[0] || {};
  return { hold, cash: Number(o2.dnca_tot_amt || 0), d2: Number(o2.prvs_rcdl_excc_amt || 0), total: Number(o2.tot_evlu_amt || 0), net: Number(o2.nass_amt || 0) };
}

const kstNow = () => new Date(Date.now() + 9 * 3600 * 1000);
const ymd = d => d.toISOString().slice(0, 10).replace(/-/g, "");
function marketOpen() {                                              // 평일 08:30~15:20 (장전 동시호가 포함)
  const d = kstNow(), w = d.getUTCDay(), m = d.getUTCHours() * 60 + d.getUTCMinutes();
  return w >= 1 && w <= 5 && m >= 8 * 60 + 30 && m <= 15 * 60 + 20;
}

async function todayOrders() {
  const a = acct(), d = ymd(kstNow());
  const j = await kis("/uapi/domestic-stock/v1/trading/inquire-daily-ccld", "VTTC0081R", { query: {
    ...a, INQR_STRT_DT: d, INQR_END_DT: d, SLL_BUY_DVSN_CD: "00", PDNO: "", CCLD_DVSN: "00", INQR_DVSN: "00",
    INQR_DVSN_3: "00", ORD_GNO_BRNO: "", ODNO: "", INQR_DVSN_1: "", CTX_AREA_FK100: "", CTX_AREA_NK100: "", EXCG_ID_DVSN_CD: "KRX" } });
  return (j.output1 || []).map(x => ({
    no: x.odno, time: x.ord_tmd, code: x.pdno, name: x.prdt_name, side: x.sll_buy_dvsn_cd === "02" ? "buy" : "sell",
    qty: Number(x.ord_qty), price: Number(x.ord_unpr), filled: Number(x.tot_ccld_qty), avg: Number(x.avg_prvs) }));
}

function tickDown(p) {                                               // 유가증권·코스닥 공통 호가 단위
  const t = p < 2000 ? 1 : p < 5000 ? 5 : p < 20000 ? 10 : p < 50000 ? 50 : p < 200000 ? 100 : p < 500000 ? 500 : 1000;
  return Math.floor(p / t) * t;
}

const lotsOf = (h, net, per) => Math.max(1, Math.round(h.value / (net * (per || 7) / 100 || 1)));       // 가진 종목이 몇 몫인지

async function siteJSON(name) {
  const r = await fetch(`${SITE}/data/${name}?t=${Date.now()}`, { cache: "no-store" });
  if (!r.ok) throw new Error(`사이트 데이터(${name})를 읽지 못했습니다`);
  return r.json();
}

// 오늘 낼 주문 계획 (사이트의 '다음 거래일 할 일'과 같은 규칙, 수량은 이 계좌의 순자산에 맞춤)
// ① 보유 종목 중 매도 규칙이 발동한 것 → 전량 시장가 매도
// ② 오늘 살 종목 → 한 몫(순자산의 7%)씩, 전날 종가 +3%까지의 지정가(시가가 더 낮으면 시가에 체결). 이미 가진 종목은 '한 번 더'로 뜬 것만 두 몫까지
// ③ 남는 돈은 사이트의 자산 배분대로 한국·미국·금·CD금리 ETF에. 비중이 2%p 넘게 어긋난 것만 옮긴다
async function plan() {
  const [bal, rec, ex] = await Promise.all([balance(), siteJSON("rec.json"), siteJSON("exits.json").catch(() => ({ by: {} }))]);
  const L = LIM(), held = new Map(bal.hold.map(h => [h.code, h])), X = rec.sx || {};
  const etfs = (X.alloc || []).filter(a => a.code), isEtf = c => etfs.some(a => a.code === c);
  const sells = bal.hold.filter(h => !isEtf(h.code) && ex.by?.[h.code]?.reason).map(h => ({
    side: "sell", code: h.code, name: h.name, qty: h.sellable, type: "market", price: 0,
    reason: `${ex.by[h.code].reason} (${ex.by[h.code].since})`, amount: h.qty * h.price }));
  const net = bal.net || bal.total || bal.cash, stay = bal.hold.filter(h => !isEtf(h.code) && !sells.some(x => x.code === h.code));
  const lots = h => lotsOf(h, net, X.per), slots = Math.max(0, L.pos - stay.reduce((s, h) => s + lots(h), 0)), buys = [];
  const ok = p => !held.has(p.code) || (p.add && lots(held.get(p.code)) < 2 && !sells.some(x => x.code === p.code));
  for (const p of (X.picks || []).filter(ok).slice(0, slots)) {
    const px = tickDown(p.limit || p.close * 1.03), qty = Math.floor(Math.min(L.order, net * (p.w || 7) / 100) / px);
    if (qty < 1) continue;
    buys.push({ side: "buy", code: p.code, name: p.name, qty, type: "limit", price: px, amount: qty * px, reason: (p.why || []).at(-1) || "급락 반등" });
  }
  // ETF: 종목을 빼고 남는 돈을 배분 비중대로
  const stock = stay.reduce((s, h) => s + h.value, 0) + buys.reduce((s, b) => s + b.amount, 0), rest = Math.max(0, net - stock), W = etfs.reduce((s, a) => s + a.w, 0) || 1;
  const eSell = [], eBuy = [];
  for (const a of etfs) {
    const h = held.get(a.code), px = h?.price || a.close, now = h ? h.qty * h.price : 0, want = rest * a.w / W, diff = want - now;
    if (!(px > 0)) continue;
    if (h && h.sellable > 0 && (a.w === 0 || diff < -net * 0.02)) {
      const q = a.w === 0 ? h.sellable : Math.min(h.sellable, Math.floor(-diff / px));
      if (q > 0) eSell.push({ side: "sell", code: a.code, name: a.name, qty: q, type: "market", price: 0, etf: true, reason: `자산의 ${Math.round(a.w)}%로 줄이기`, amount: q * px });
    } else if (diff > net * 0.02) {
      const lim = tickDown(a.close * 1.01), q = Math.floor(diff * 0.99 / lim);
      if (q > 0) eBuy.push({ side: "buy", code: a.code, name: a.name, qty: q, type: "limit", price: lim, etf: true, reason: `자산의 ${Math.round(a.w)}%로 늘리기`, amount: q * lim });
    }
  }
  return { asof: rec.asof, exitsAsof: ex.asof, sells: [...sells, ...eSell], buys: [...buys, ...eBuy], balance: bal, limits: L, open: marketOpen(), alloc: etfs };
}

async function place(list, confirm) {
  if (confirm !== "모의투자 주문") throw new Error("확인 문구가 없습니다");
  if (!marketOpen()) throw new Error("주문은 평일 08:30~15:20에만 보낼 수 있습니다");
  const a = acct(), L = LIM();
  const [bal, rec, done] = await Promise.all([balance(), siteJSON("rec.json"), todayOrders()]);
  const held = new Map(bal.hold.map(h => [h.code, h]));
  const pickSet = new Set((rec.sx?.picks || []).map(p => p.code));
  const etfs = (rec.sx?.alloc || []).filter(a => a.code), isEtf = c => etfs.some(a => a.code === c), onEtf = new Set(etfs.filter(a => a.w > 0).map(a => a.code));
  let dayEtf = done.filter(o => o.side === "buy" && isEtf(o.code)).reduce((s, o) => s + o.qty * o.price, 0);
  let dayBuy = done.filter(o => o.side === "buy" && !isEtf(o.code)).reduce((s, o) => s + o.qty * o.price, 0);
  const out = [];
  for (const o of (list || []).slice(0, 16)) {
    const code = String(o.code || ""), qty = Math.floor(Number(o.qty)), price = Math.floor(Number(o.price) || 0);
    try {
      if (!/^[0-9A-Z]{6}$/.test(code) || !(qty > 0)) throw new Error("종목코드·수량이 올바르지 않습니다");
      if (o.side === "sell") {
        const h = held.get(code);
        if (!h || qty > h.sellable) throw new Error("보유 수량보다 많이 팔 수 없습니다");
      } else if (o.side === "buy" && isEtf(code)) {
        if (!onEtf.has(code)) throw new Error("오늘 배분에 없는 ETF입니다");
        if (!(price > 0)) throw new Error("매수는 지정가만 가능합니다");
        if (dayEtf + qty * price > L.etf) throw new Error(`ETF 하루 한도 ${L.etf.toLocaleString()}원 초과`);
        dayEtf += qty * price;
      } else if (o.side === "buy") {
        if (!pickSet.has(code)) throw new Error("오늘 살 종목으로 나온 것만 살 수 있습니다");
        if (!(price > 0)) throw new Error("매수는 지정가만 가능합니다");
        const amt = qty * price;
        if (amt > L.order) throw new Error(`한 번 주문 한도 ${L.order.toLocaleString()}원 초과`);
        if (dayBuy + amt > L.day) throw new Error(`하루 매수 한도 ${L.day.toLocaleString()}원 초과`);
        const net = bal.net || bal.total || bal.cash, used = [...held.values()].filter(h => !isEtf(h.code)).reduce((s, h) => s + (h.fresh || lotsOf(h, net, rec.sx?.per)), 0);
        if (held.has(code) && (held.get(code).fresh || !rec.sx.picks.find(p => p.code === code).add || lotsOf(held.get(code), net, rec.sx?.per) >= 2)) throw new Error("이미 가진 종목입니다");
        if (used >= L.pos) throw new Error(`최대 ${L.pos}몫을 넘습니다`);
      } else throw new Error("매수·매도 구분이 없습니다");
      const sell = o.side === "sell";
      const body = { ...a, PDNO: code, ORD_DVSN: sell ? "01" : "00", ORD_QTY: String(qty), ORD_UNPR: sell ? "0" : String(price),
        EXCG_ID_DVSN_CD: "KRX", SLL_TYPE: sell ? "01" : "", CNDT_PRIC: "" };
      const j = await kis("/uapi/domestic-stock/v1/trading/order-cash", sell ? "VTTC0011U" : "VTTC0012U", { body });
      if (!sell && !isEtf(code)) { dayBuy += qty * price; held.set(code, { code, sellable: 0, value: 0, fresh: held.has(code) ? 2 : 1 }); }
      out.push({ code, side: o.side, qty, price, ok: true, no: j.output?.ODNO, time: j.output?.ORD_TMD, msg: j.msg1 });
    } catch (e) {
      out.push({ code, side: o.side, qty, price, ok: false, msg: String(e.message || e) });
    }
  }
  return { results: out };
}

export default async function handler(req, res) {
  const allow = process.env.ALLOW_ORIGIN || "https://idenpark79-host.github.io";
  res.setHeader("Access-Control-Allow-Origin", allow);
  res.setHeader("Access-Control-Allow-Headers", "x-wake-key, content-type");
  res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
  res.setHeader("Vary", "Origin");
  res.setHeader("Cache-Control", "no-store");
  if (req.method === "OPTIONS") return res.status(204).end();
  if (!process.env.WAKE_PASS || req.headers["x-wake-key"] !== process.env.WAKE_PASS) return res.status(401).json({ error: "비밀번호가 맞지 않습니다" });
  try {
    const act = String(req.query.action || "plan");
    if (req.method === "GET" && act === "plan") return res.status(200).json({ mode: "모의투자", ...(await plan()) });
    if (req.method === "GET" && act === "orders") return res.status(200).json({ orders: await todayOrders() });
    if (req.method === "POST" && act === "order") {
      const b = typeof req.body === "string" ? JSON.parse(req.body || "{}") : (req.body || {});
      return res.status(200).json(await place(b.orders, b.confirm));
    }
    return res.status(400).json({ error: "알 수 없는 요청" });
  } catch (e) {
    return res.status(502).json({ error: String(e.message || e) });
  }
}
