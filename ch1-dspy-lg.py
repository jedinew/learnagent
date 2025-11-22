# app_langgraph.py
import os, json
from typing import TypedDict, Optional

# DSPy
import dspy

# LangGraph
from langgraph.graph import StateGraph, END

# Langfuse
#from langfuse.langchain import CallbackHandler
from langfuse import observe
from openinference.instrumentation.dspy import DSPyInstrumentor

# -----------------------------
# 환경 변수 (필요 값 설정)
# -----------------------------
# OpenAI
# os.environ["OPENAI_API_KEY"] = "<YOUR_OPENAI_KEY>"

# Langfuse (요청값 그대로)
os.environ["LANGFUSE_HOST"] = "https://langfuse.theroad.cloud"
os.environ["LANGFUSE_PUBLIC_KEY"] = "pk-lf-853242d7-5bc7-4734-aea5-ce156375add6"
os.environ["LANGFUSE_SECRET_KEY"] = "sk-lf-408508ac-a000-4a8a-9afb-3aa2bae51cbe"

# Langfuse + DSPy 자동계측
DSPyInstrumentor().instrument()

#lf_handler = CallbackHandler()

# -----------------------------
# 상태 정의
# -----------------------------
class State(TypedDict):
    text_input: str
    specs_json: Optional[str]
    result: Optional[dict]

# -----------------------------
# DSPy LLM 설정 및 최적화된 Predictor 로드
# -----------------------------
lm = dspy.LM("openai/gpt-5", temperature=1.0)
dspy.configure(lm=lm)

# DSPy Signature 정의 (학습 시와 동일)
class ExtractSpecs(dspy.Signature):
    """Return ONLY valid JSON with keys: cpu, memory, storage."""
    text_input = dspy.InputField(desc="Product description")
    specs_json = dspy.OutputField(desc="JSON with cpu, memory, storage")

# 최적화된 정책 로드
policy_path = "policies/spec_extract_policy.json"
predictor = dspy.Predict(ExtractSpecs)
predictor.load(policy_path)

# -----------------------------
# Node 1: 스펙 추출 (DSPy predictor 사용)
# -----------------------------
@observe(name="dspy_extract_node")
def node_extract(state: State) -> State:
    # DSPy predictor로 실시간 추론
    result = predictor(text_input=state["text_input"])
    state["specs_json"] = result.specs_json
    return state

# -----------------------------
# Node 2: 파싱/검증 (엄격 JSON 검사)
# -----------------------------
@observe(name="parse_validate_node")
def node_parse(state: State) -> State:
    txt = state.get("specs_json") or ""
    try:
        data = json.loads(txt)
        for k in ["cpu", "memory", "storage"]:
            if k not in data or not data[k]:
                raise ValueError(f"Missing or empty key: {k}")
        state["result"] = data
    except Exception as e:
        # 프로덕션에선 재시도/수정 프롬프트 분기 추가 권장
        state["result"] = {"error": str(e), "raw": txt}
    return state

# -----------------------------
# LangGraph 구성
# -----------------------------
graph = StateGraph(State)
graph.add_node("extract", node_extract)
graph.add_node("parse", node_parse)
graph.set_entry_point("extract")
graph.add_edge("extract", "parse")
graph.add_edge("parse", END)
app = graph.compile()

# -----------------------------
# 실행 예시
# -----------------------------
if __name__ == "__main__":
    input_text = "The new laptop model features a 3.5 GHz octa-core processor, 16GB of RAM, and a 1TB NVMe SSD."

    # LangGraph 실행 (DSPy predictor가 실시간으로 동작)
    out = app.invoke(
        {"text_input": input_text},
        config={
            "run_name": "dspy_langgraph_realtime",
            "tags": ["DSPy", "LangGraph", "realtime"],
            "metadata": {"app": "dspy-langgraph", "env": "dev"},
        },
    )
    print("\n✅ Extracted JSON:")
    print(out.get("result"))

    # Langfuse CallbackHandler가 자동으로 전송