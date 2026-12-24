# Wake 실시간 시세 중계 (본인 전용)

한국투자증권 Open API 키를 숨겨 두고, 비밀번호를 아는 사람(본인)에게만 현재가를 전달하는 작은 서버입니다.
Vercel에 이 `realtime` 폴더만 올리면 됩니다.

환경변수(Vercel → Settings → Environment Variables)
- `KIS_APP_KEY`, `KIS_APP_SECRET` : 한국투자증권 KIS Developers에서 발급받은 앱키·시크릿
- `WAKE_PASS` : 사이트 '실시간 설정'에 입력할 비밀번호(아무 문자열)
- `ALLOW_ORIGIN` : `https://idenpark79-host.github.io`

주소: `https://<프로젝트 이름>.vercel.app/api/quote`

## 주문 도우미 (모의투자 전용) — `api/trade`

사이트의 '주문 도우미' 화면에서 본인이 고른 주문만 한국투자증권 **모의투자** 계좌로 보냅니다.
이 서버가 스스로 주문을 내는 일은 없고, 실전 계좌로 주문하는 기능은 들어 있지 않습니다.

추가 환경변수
- `KIS_MOCK_APP_KEY`, `KIS_MOCK_APP_SECRET` : KIS Developers에서 **모의투자용**으로 발급받은 앱키·시크릿 (실전용과 다름)
- `KIS_MOCK_ACCOUNT` : 모의투자 계좌번호, `12345678-01` 형식
- (선택) `TRADE_MAX_ORDER` 한 번 최대 금액(기본 1,000,000) · `TRADE_MAX_DAY` 하루 매수 합계(기본 3,000,000) · `TRADE_MAX_POS` 최대 보유 종목 수(기본 8) · `TRADE_MAX_ETF` 하루 ETF 매수 합계(기본 20,000,000)

서버가 지키는 규칙
- `WAKE_PASS`를 아는 사람만, 평일 08:30~15:20에만, 확인 문구가 있는 요청만 주문
- 매수는 그날 사이트의 '살 종목'과 자산 배분에 있는 ETF만, 지정가로, 위 한도 안에서
- 매도는 보유 수량까지만, 시장가 (매도 신호는 사이트의 `data/exits.json`)

### 매매 규칙 (2026-12-25 변경)
- 종목: 급락 신호가 매수선을 넘은 다음 거래일 시가에, 종목당 순자산 5%, 최대 8종목. 전날 종가 +3%까지의 지정가라 시가가 더 낮으면 시가에 체결
- 매도: 2일 RSI가 65를 넘은 다음 거래일 시가, 늦어도 15거래일. 재난 대비 -35%
- 남는 돈: 사이트의 자산 배분대로 KODEX 200, TIGER 미국S&P500, ACE KRX금현물, TIGER CD금리투자KIS(합성). 비중이 2%p 넘게 어긋난 것만 옮김
