# 요구사항
`mp_server.py`에 사용자가 "불 켜" 라고 STT 입력하면 json type 값을 3,
"불 꺼" 라고 STT 입력하면 json type 값을 1로 전송하는 내용을 추가해줘.

## 조건
- openai 의 whisper 모델을 허깅페이스에서 내려받아 로컬 whisper api 를 사용할 수 있도록 해줘.
- faster-whisper 기본 모델을 base로 해줘.
- 사용자의 STT 값을 분석할 때 공백을 제거해서 "불꺼", "불 꺼", "불켜", "불 켜"를 인식 할 수 있도록 해줘.