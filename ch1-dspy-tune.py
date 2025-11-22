# ch1_dspy_tune_traced.py
import os
import dspy
#import litellm
from langfuse import observe

# 1) Langfuse 자격증명 (환경변수) - 먼저 설정
os.environ["LANGFUSE_HOST"] = "https://langfuse.theroad.cloud"
os.environ["LANGFUSE_PUBLIC_KEY"] = "pk-lf-853242d7-5bc7-4734-aea5-ce156375add6"
os.environ["LANGFUSE_SECRET_KEY"] = "sk-lf-408508ac-a000-4a8a-9afb-3aa2bae51cbe"

# 2) Langfuse + DSPy 자동계측
from openinference.instrumentation.dspy import DSPyInstrumentor
DSPyInstrumentor().instrument()  # ✅ DSPy 내부 호출 자동 추적

# 3) OpenAI 자격증명
# os.environ["OPENAI_API_KEY"] = "sk-..."

# 4) GPT-5 제약 대응
#litellm.drop_params = True      # 미지원 파라미터 자동 제거(예: stop, temperature≠1 등)
lm = dspy.LM("openai/gpt-5", temperature=1.0)  # ✅ GPT-5는 1.0만 허용
dspy.configure(lm=lm)

# 5) DSPy Signature
class ExtractSpecs(dspy.Signature):
    """Return ONLY valid JSON with keys: cpu, memory, storage."""
    text_input = dspy.InputField(desc="Product description")
    specs_json = dspy.OutputField(desc="JSON with cpu, memory, storage")

# 6) 학습 예시
TRAIN = [
    dspy.Example(
        text_input="The new laptop has a 3.5 GHz octa-core CPU, 16GB RAM, and 1TB PCI SSD.",
        specs_json='{"cpu":"3.5 GHz octa-core","memory":"16GB","storage":"1TB PCI SSD"}',
    ).with_inputs("text_input"),
    dspy.Example(
        text_input="Equipped with 4.2GHz quad-core processor, 32 GB memory, 512GB SSD.",
        specs_json='{"cpu":"4.2GHz quad-core","memory":"32GB","storage":"512GB SSD"}',
    ).with_inputs("text_input"),
]

# 7) 부트스트랩-Few-Shot 튜닝 with Langfuse tracking
@observe(name="dspy_bootstrap_training")
def train_and_save():
    predictor = dspy.Predict(ExtractSpecs)
    teleprompter = dspy.teleprompt.BootstrapFewShot()
    compiled = teleprompter.compile(predictor, trainset=TRAIN)

    # 정책 저장
    import pathlib
    pathlib.Path("policies").mkdir(exist_ok=True)
    policy_path = "policies/spec_extract_policy.json"
    compiled.save(policy_path)
    print(f"✅ DSPy policy saved → {policy_path}")

    # 메타데이터는 @observe 데코레이터가 자동으로 추적

    return compiled

# 실행
compiled = train_and_save()