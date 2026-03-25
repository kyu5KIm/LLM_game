from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Literal

import streamlit as st
from dotenv import load_dotenv
from pydantic import BaseModel, Field

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

POSITION_OPTIONS = {
    "아웃사이드 히터": "OH",
    "아포짓 스파이커": "OP",
    "미들 블로커": "MB",
}

POSITION_LANES = {
    "OH": ["LEFT", "PIPE"],
    "OP": ["RIGHT", "PIPE"],
    "MB": ["CENTER"],
}

LANE_LABELS = {
    "LEFT": "왼쪽",
    "CENTER": "중앙",
    "RIGHT": "오른쪽",
    "PIPE": "파이프",
    "NONE": "판단 불가",
}

DEFENSE_EMOJI = {"약": "🟢", "보통": "🟡", "강": "🔴"}
DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "openai:gpt-4.1-mini")
MAX_TURNS = 5
START_SCORE = 20


class SituationResponse(BaseModel):
    opponent_name: str = Field(description="상대 대학 이름")
    turn_no: int = Field(ge=1, le=5)
    score_us: int = Field(ge=0, le=30)
    score_them: int = Field(ge=0, le=30)
    pressure_label: Literal["초반", "중반", "클러치"]
    situation_summary: str
    tactical_goal: str
    available_lanes: List[Literal["LEFT", "CENTER", "RIGHT", "PIPE"]]
    block_left: int = Field(ge=0, le=3)
    block_center: int = Field(ge=0, le=3)
    block_right: int = Field(ge=0, le=3)
    defense_left: Literal["약", "보통", "강"]
    defense_center: Literal["약", "보통", "강"]
    defense_right: Literal["약", "보통", "강"]
    hint: str


class EvaluationResponse(BaseModel):
    parsed_tactic: str
    tactic_keywords: List[str]
    chosen_lane: Literal["LEFT", "CENTER", "RIGHT", "PIPE", "NONE"]
    risk_level: Literal["낮음", "보통", "높음"]
    success_probability: int = Field(ge=0, le=100)
    best_alternative: str
    best_alternative_probability: int = Field(ge=0, le=100)
    likely_outcome: str
    rally_winner: Literal["우리팀", "상대팀"]
    commentary: str
    coach_feedback: str


class FinalReportResponse(BaseModel):
    overall_grade: Literal["A", "B", "C", "D"]
    set_summary: str
    strength: str
    weakness: str
    next_focus: str


def normalize_model_name(model_name: str) -> str:
    if model_name.startswith("openai:"):
        return model_name.split(":", 1)[1]
    return model_name


@st.cache_data(show_spinner=False)
def load_prompt_text() -> str:
    return (BASE_DIR / "prompt.txt").read_text(encoding="utf-8")


@st.cache_resource(show_spinner=False)
def get_openai_client():
    if OpenAI is None:
        raise RuntimeError("openai 패키지가 설치되어 있지 않습니다. requirements를 먼저 설치하세요.")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY가 없습니다. .env 파일을 확인하세요.")
    return OpenAI(api_key=api_key)


def normalize_blocks(left: int, center: int, right: int) -> tuple[int, int, int]:
    counts = [max(0, int(left)), max(0, int(center)), max(0, int(right))]
    if sum(counts) == 0:
        return 1, 1, 1
    while sum(counts) > 3:
        counts[counts.index(max(counts))] -= 1
    while sum(counts) < 3:
        counts[counts.index(min(counts))] += 1
    return counts[0], counts[1], counts[2]


def normalize_situation(situation: SituationResponse, focus_position: str) -> SituationResponse:
    data = situation.model_dump()
    allowed_lanes = POSITION_LANES.get(focus_position, ["LEFT"])
    normalized_lanes = [lane for lane in data["available_lanes"] if lane in allowed_lanes]
    if not normalized_lanes:
        normalized_lanes = allowed_lanes
    data["available_lanes"] = normalized_lanes
    bl, bc, br = normalize_blocks(data["block_left"], data["block_center"], data["block_right"])
    data["block_left"] = bl
    data["block_center"] = bc
    data["block_right"] = br
    return SituationResponse(**data)


def normalize_evaluation(evaluation: EvaluationResponse) -> EvaluationResponse:
    data = evaluation.model_dump()
    data["success_probability"] = max(0, min(100, int(data["success_probability"])))
    data["best_alternative_probability"] = max(0, min(100, int(data["best_alternative_probability"])))
    if data["best_alternative_probability"] < data["success_probability"]:
        data["best_alternative_probability"] = min(100, data["success_probability"] + 5)
    return EvaluationResponse(**data)


def call_structured_llm(schema_model, payload: dict):
    client = get_openai_client()
    try:
        response = client.responses.parse(
            model=normalize_model_name(DEFAULT_MODEL),
            input=[
                {"role": "system", "content": load_prompt_text()},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            text_format=schema_model,
        )
    except Exception as exc:
        raise RuntimeError(f"LLM 호출에 실패했습니다: {exc}") from exc

    if response.output_parsed is None:
        raise RuntimeError("LLM이 구조화된 응답을 반환하지 않았습니다.")

    return response.output_parsed


def generate_situation(coach_profile: dict, set_state: dict, history: list[dict]) -> SituationResponse:
    payload = {
        "phase": "generate_situation",
        "coach_profile": coach_profile,
        "set_state": set_state,
        "history": history[-2:],
    }
    result = call_structured_llm(SituationResponse, payload)
    return normalize_situation(result, coach_profile["focus_position"])


def evaluate_tactic(coach_profile: dict, set_state: dict, situation: SituationResponse, tactic_text: str) -> EvaluationResponse:
    payload = {
        "phase": "evaluate_tactic",
        "coach_profile": coach_profile,
        "set_state": set_state,
        "situation": situation.model_dump(),
        "tactic_text": tactic_text,
    }
    result = call_structured_llm(EvaluationResponse, payload)
    return normalize_evaluation(result)


def generate_final_report(coach_profile: dict, set_state: dict, history: list[dict]) -> FinalReportResponse:
    payload = {
        "phase": "final_report",
        "coach_profile": coach_profile,
        "set_state": set_state,
        "history": history,
    }
    return call_structured_llm(FinalReportResponse, payload)


def init_state() -> None:
    defaults = {
        "game_started": False,
        "coach_profile": None,
        "set_state": {"turn_no": 1, "score_us": START_SCORE, "score_them": START_SCORE},
        "current_situation": None,
        "last_evaluation": None,
        "history": [],
        "final_report": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_game() -> None:
    st.session_state["game_started"] = False
    st.session_state["coach_profile"] = None
    st.session_state["set_state"] = {"turn_no": 1, "score_us": START_SCORE, "score_them": START_SCORE}
    st.session_state["current_situation"] = None
    st.session_state["last_evaluation"] = None
    st.session_state["history"] = []
    st.session_state["final_report"] = None


def render_lane_board(situation: SituationResponse) -> None:
    st.markdown("### 상대 수비 배치")
    cols = st.columns(3)
    lane_order = [
        ("LEFT", "왼쪽", situation.block_left, situation.defense_left),
        ("CENTER", "중앙", situation.block_center, situation.defense_center),
        ("RIGHT", "오른쪽", situation.block_right, situation.defense_right),
    ]
    for col, (lane_code, title, block_count, defense_level) in zip(cols, lane_order):
        with col:
            st.markdown(f"**{title}**")
            st.write(f"블로킹: {'🧱' * block_count if block_count else '없음'} ({block_count})")
            st.write(f"수비 강도: {DEFENSE_EMOJI[defense_level]} {defense_level}")
            available = lane_code in situation.available_lanes
            st.write(f"주요 공략 가능: {'가능' if available else '낮음'}")

    available_text = ", ".join(LANE_LABELS[lane] for lane in situation.available_lanes)
    st.info(f"이번 턴 주요 전개 가능 코스: {available_text}")

def set_background():
    bg_path = BASE_DIR / "img" / "background.webp"

    # 파일을 base64로 인코딩
    import base64
    with open(bg_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()

    st.markdown(
        f"""
        <style>
        .stApp {{
            background: linear-gradient(rgba(0,0,0,0.6), rgba(0,0,0,0.6)),
                        url("data:image/webp;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}

        /* 텍스트 가독성 개선 */
        .stApp, .stMarkdown, .stText {{
            color: white;
        }}

        /* 카드/컨테이너 배경 살짝 투명 */
        .block-container {{
            background-color: rgba(0, 0, 0, 0.3);
            padding: 1.5rem;
            border-radius: 12px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
set_background()
def render_history() -> None:
    st.markdown("### 전술 기록")
    history = st.session_state["history"]
    if not history:
        st.caption("아직 기록이 없습니다.")
        return

    rows = [
        {
            "턴": item["turn_no"],
            "전술": item["tactic_text"],
            "결과": item["rally_winner"],
            "성공 확률": f"{item['success_probability']}%",
            "최고 대안": f"{item['best_alternative_probability']}%",
        }
        for item in history
    ]
    st.dataframe(rows, use_container_width=True, hide_index=True)


st.set_page_config(page_title="LLM 배구 전술 게임", page_icon="🏐", layout="wide")
init_state()

st.title("🏐 LLM 기반 배구 전술 게임")
st.caption("플레이어 조작 대신 감독의 전술 문장으로 5개의 클러치 상황을 푸는 간단한 배구판 FM 게임입니다.")

try:
    get_openai_client()
except RuntimeError as exc:
    st.error(str(exc))
    st.stop()

with st.sidebar:
    st.markdown("### 실행 정보")
    st.write(f"모델: {normalize_model_name(DEFAULT_MODEL)}")
    st.write("프롬프트: prompt.txt")
    st.write("세트 길이: 5턴")
    if st.button("게임 초기화"):
        reset_game()
        st.rerun()

if not st.session_state["game_started"]:
    st.markdown("## 감독 설정")
    with st.form("coach_form"):
        coach_name = st.text_input("감독 이름", value="서울대 전술 코치")
        focus_position_name = st.selectbox("전술 중점 포지션", list(POSITION_OPTIONS.keys()))
        team_style = st.text_input("팀 스타일", value="빠른 템포와 빈 코스 공략")
        submit = st.form_submit_button("게임 시작")

    if submit:
        st.session_state["coach_profile"] = {
            "coach_name": coach_name,
            "team_name": "서울대학교",
            "focus_position_name": focus_position_name,
            "focus_position": POSITION_OPTIONS[focus_position_name],
            "team_style": team_style,
        }
        st.session_state["game_started"] = True
        st.rerun()

else:
    coach_profile = st.session_state["coach_profile"]
    set_state = st.session_state["set_state"]

    if set_state["turn_no"] > MAX_TURNS and st.session_state["final_report"] is None:
        st.session_state["final_report"] = generate_final_report(coach_profile, set_state, st.session_state["history"])

    left, right = st.columns([1, 2])

    with left:
        st.markdown("### 우리 팀 설정")
        st.write(f"감독: {coach_profile['coach_name']}")
        st.write(f"팀: {coach_profile['team_name']}")
        st.write(f"중점 포지션: {coach_profile['focus_position_name']}")
        st.write(f"팀 스타일: {coach_profile['team_style']}")

        st.markdown("### 세트 상태")
        st.metric("현재 점수", f"{set_state['score_us']} : {set_state['score_them']}")
        st.metric("현재 턴", f"{min(set_state['turn_no'], MAX_TURNS)} / {MAX_TURNS}")
        render_history()

    with right:
        st.markdown("## 전술 상황")

        if st.session_state["final_report"] is None:
            if st.session_state["current_situation"] is None:
                if st.button("새 상황 생성", use_container_width=True):
                    st.session_state["current_situation"] = generate_situation(
                        coach_profile,
                        set_state,
                        st.session_state["history"],
                    )
                    st.rerun()

            current_situation = st.session_state["current_situation"]
            if current_situation is not None:
                st.success(
                    f"{current_situation.opponent_name}전 · {current_situation.pressure_label} · 점수 {current_situation.score_us}:{current_situation.score_them}"
                )
                st.write(current_situation.situation_summary)
                st.caption(f"전술 목표: {current_situation.tactical_goal}")
                st.caption(f"힌트: {current_situation.hint}")
                render_lane_board(current_situation)

                with st.form("tactic_form"):
                    tactic_text = st.text_area(
                        "전술 지시 입력",
                        placeholder="예: 왼쪽에 시선을 끈 뒤 파이프를 빠르게 사용해서 중앙 수비를 흔들자.",
                        height=110,
                    )
                    submit_tactic = st.form_submit_button("전술 제출")

                if submit_tactic and tactic_text.strip():
                    evaluation = evaluate_tactic(
                        coach_profile=coach_profile,
                        set_state=set_state,
                        situation=current_situation,
                        tactic_text=tactic_text.strip(),
                    )
                    st.session_state["last_evaluation"] = evaluation

                    if evaluation.rally_winner == "우리팀":
                        set_state["score_us"] += 1
                    else:
                        set_state["score_them"] += 1

                    st.session_state["history"].append(
                        {
                            "turn_no": set_state["turn_no"],
                            "tactic_text": tactic_text.strip(),
                            "parsed_tactic": evaluation.parsed_tactic,
                            "rally_winner": evaluation.rally_winner,
                            "success_probability": evaluation.success_probability,
                            "best_alternative": evaluation.best_alternative,
                            "best_alternative_probability": evaluation.best_alternative_probability,
                            "commentary": evaluation.commentary,
                        }
                    )
                    set_state["turn_no"] += 1
                    st.session_state["current_situation"] = None
                    st.rerun()

            last_evaluation = st.session_state["last_evaluation"]
            if last_evaluation is not None:
                st.markdown("## 직전 피드백")
                badge = "✅ 우리팀 득점" if last_evaluation.rally_winner == "우리팀" else "❌ 상대팀 득점"
                st.write(badge)
                st.write(f"해석된 전술: {last_evaluation.parsed_tactic}")
                st.write(f"공략 코스: {LANE_LABELS.get(last_evaluation.chosen_lane, last_evaluation.chosen_lane)}")
                st.write(f"선택 전술 확률: {last_evaluation.success_probability}%")
                st.write(
                    f"가장 높은 대안: {last_evaluation.best_alternative} ({last_evaluation.best_alternative_probability}%)"
                )
                st.write(f"예상 흐름: {last_evaluation.likely_outcome}")
                st.write(f"중계: {last_evaluation.commentary}")
                st.info(last_evaluation.coach_feedback)
                with st.expander("직전 평가 JSON"):
                    st.json(last_evaluation.model_dump())

        else:
            report = st.session_state["final_report"]
            st.markdown("## 세트 종료 리포트")
            st.metric("평가 등급", report.overall_grade)
            st.write(report.set_summary)
            st.write(f"강점: {report.strength}")
            st.write(f"약점: {report.weakness}")
            st.write(f"다음 과제: {report.next_focus}")
            with st.expander("세트 기록 JSON"):
                st.json(
                    {
                        "history": st.session_state["history"],
                        "report": report.model_dump(),
                        "final_score": f"{set_state['score_us']}:{set_state['score_them']}",
                    }
                )
