import base64
import requests
import sys
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from openai import OpenAI

# ===============================
# Home Assistant 연동 기본 정보
# ===============================
HA_URL = "http://192.168.219.xxx:8123"   # Home Assistant 서버 주소
HA_TOKEN = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..."  
                                         # HA 장기 액세스 토큰
HA_SENSOR_ENTITY = "sensor.vision_bridge_result"
                                         # Vision 분석 결과를 저장할 센서 ID

# ===============================
# FastAPI & OpenAI 클라이언트 초기화
# ===============================
app = FastAPI()                           # Vision Bridge API 서버
client = OpenAI()                        # OpenAI API 클라이언트

# 서버 실행 시 콘솔에 표시되는 안내 메시지
print("=" * 50, file=sys.stderr)
print("Vision Bridge - 자세한 한글 설명 모드", file=sys.stderr)
print("=" * 50, file=sys.stderr)

# ===============================
# /analyze 요청 Body 정의
# ===============================
class AnalyzeRequest(BaseModel):
    image_url: str                       # 분석할 이미지 URL (HA www 경로)
    context: str | None = None           # (확장용) 추가 상황 설명

# ===============================
# 이미지 URL → base64 변환 함수
# ===============================
def fetch_image_base64(url: str) -> str:
    r = requests.get(url, timeout=5)     # 이미지 다운로드
    r.raise_for_status()                 # HTTP 오류 시 예외 발생
    return base64.b64encode(r.content).decode("utf-8")
                                          # OpenAI Vision 입력용 base64 변환

# ===============================
# Vision 결과를 HA 센서로 업데이트
# ===============================
def update_ha_sensor(text: str):
    url = f"{HA_URL}/api/states/{HA_SENSOR_ENTITY}"
    headers = {
        "Authorization": f"Bearer {HA_TOKEN}",  # HA 인증 토큰
        "Content-Type": "application/json",
    }
    payload = {
        "state": text[:240],              # 센서 state는 255자 제한 → 안전 컷
        "attributes": {
            "full_summary": text          # 전체 설명은 attributes에 저장
        },
    }
    r = requests.post(url, headers=headers, json=payload, timeout=10)
    r.raise_for_status()                 # 센서 업데이트 실패 시 예외 발생

# ===============================
# Vision 분석 메인 엔드포인트
# ===============================
@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    print("Vision 분석 시작", file=sys.stderr)

    try:
        # 1️⃣ Home Assistant에 저장된 이미지 로드
        image_b64 = fetch_image_base64(req.image_url)

        # 2️⃣ Vision 모델에 전달할 프롬프트 구성
        prompt = (
            "이 영상을 한국어 존댓말로 자세히 설명하세요.\n\n"
            "다음을 포함하세요:\n"
            "- 사람이 있다면: 몇 명, 위치, 자세, 행동\n"
            "- 사람이 없다면: 주요 물체, 환경, 상태\n"
            "- 조명이나 분위기\n\n"
            "40-50자 이내로 자연스럽게 한 문장으로 설명하세요."
        )

        # 3️⃣ OpenAI Vision 호출
        response = client.chat.completions.create(
            model="gpt-4o-mini",          # 빠르고 비용 효율적인 Vision 모델
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_b64}"
                            }
                        },
                    ],
                }
            ],
            max_tokens=120,               # 요약 문장만 필요하므로 제한
            temperature=0.3,              # 설명 일관성 중시
        )

        # 4️⃣ 결과 요약 추출
        summary = response.choices[0].message.content.strip()

        # 5️⃣ TTS 친화적 길이로 재차 제한
        if len(summary) > 55:
            summary = summary[:53] + ".."

        print(f"결과: {summary} ({len(summary)}자)", file=sys.stderr)

        # 6️⃣ Home Assistant 센서 업데이트
        update_ha_sensor(summary)

        # 7️⃣ REST 호출 응답 반환
        return {"summary": summary}

    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        raise HTTPException(status_code=500, detail=str(e))

