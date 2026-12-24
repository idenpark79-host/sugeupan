# Wake 웹사이트 배포 (GitHub, 무료)

매일 장 마감 후 GitHub가 KRX 데이터를 받아 웹사이트를 갱신합니다.
방문자는 링크만 열면 되고 로그인이 필요 없습니다. 터미널 없이 웹 화면에서만 진행합니다.

## 1. GitHub 가입
github.com 에서 회원가입 (아이디가 사이트 주소에 들어갑니다).

## 2. 저장소 만들기
오른쪽 위 + → New repository → Repository name: `sugeupan` → **Public** 선택 → Create repository

## 3. 파일 올리기
1. 만들어진 저장소 화면에서 **uploading an existing file** 클릭
2. Finder에서 stock_analyzer 폴더를 열고 `⌘ + Shift + .` 를 눌러 숨김 폴더(.github)가 보이게 함
3. 아래를 **제외한** 모든 파일·폴더를 선택해 브라우저 창에 끌어다 놓기
   `.venv` · `cache` · `data` · `reports`
4. 아래쪽 **Commit changes** 클릭
5. 저장소에 `.github/workflows/update.yml` 이 보이는지 확인
   (안 보이면 Add file → Create new file → 이름 칸에 `.github/workflows/update.yml` 입력 →
   이 폴더의 같은 파일 내용을 복사해 붙여넣고 Commit)

## 4. KRX 계정 (이제 필요 없음)
한국거래소가 2026-12-25부터 통계 조회의 로그인을 없앴습니다. 예전에 등록한 `KRX_ID`, `KRX_PW` 시크릿은 지워도 됩니다.

## 5. 웹사이트 켜기
Settings → Pages → Build and deployment → Source: **GitHub Actions**

## 6. 첫 실행
Actions 탭 → (안내가 나오면 워크플로 사용 허용) → 왼쪽 **Wake 데이터 갱신·배포** →
오른쪽 **Run workflow** → 초록색 버튼
- 첫 실행은 30~60분 걸립니다. 초록 체크가 뜨면 완료.
- 이후에는 평일 16시 7분(장 마감 자료)과 20시 20분(투자자별 매매 확정)에 맞춰 자동 갱신됩니다. 화면에 반영되기까지 40~60분 걸립니다.
  GitHub 예약 실행이 몇 시간씩 늦게 시작되는 일이 잦아, 일찍 여러 번 걸어 두고 `tools/gate.py`가 시각을 맞춥니다.
- 장중 시세(20분 지연)는 **Wake 장중 시세** 실행 하나가 09시부터 15시 50분까지 10분마다 올립니다.
- 화면만 고쳤을 때는 Run workflow의 mode에 `ui`를 넣으면 2분 안에 끝납니다.

## 7. 주소
`https://아이디.github.io/sugeupan/`
휴대폰에서는 브라우저 공유 메뉴의 **홈 화면에 추가**를 누르면 앱처럼 쓸 수 있습니다.

## 해마다 한 번: 모형 다시 학습 (1월)
Actions → **Wake 연구** → Run workflow → script에 `tools/rebound_study.py`, out에 `rebound-2028`처럼 새 이름을 넣고 실행합니다(1시간 안팎).
결과 브랜치의 `research/rebound_*.txt`와 `rebound.json`을 `models/`에, `curve20.json`을 `research_static/`에 덮어쓰면 끝입니다.

## 문제가 생기면
Actions 탭에서 빨간 X가 뜬 실행을 열어 **데이터 생성** 단계의 마지막 메시지를 캡처해 보내 주세요.
