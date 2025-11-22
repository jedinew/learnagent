import os

from langfuse.langchain import CallbackHandler  # ✅ 핵심
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# ── Langfuse 환경 변수 (요청하신 값)
os.environ["LANGFUSE_HOST"] = "https://langfuse.theroad.cloud"
os.environ["LANGFUSE_PUBLIC_KEY"] = "pk-lf-853242d7-5bc7-4734-aea5-ce156375add6"
os.environ["LANGFUSE_SECRET_KEY"] = "sk-lf-408508ac-a000-4a8a-9afb-3aa2bae51cbe"

# Langfuse 콜백 핸들러
lf_handler = CallbackHandler()

# ── Gemini API Key 설정
os.environ["GOOGLE_API_KEY"] = os.getenv("GEMINI_API_KEY")

# ---- Gemini 2.5 Flash 기반 코드 ----
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    max_tokens=None,
    timeout=None,
    max_retries=2
)

prompt_extract = ChatPromptTemplate.from_template(
    "Extract the technical specifications from the following text:\n\n{text_input}"
)

prompt_transform = ChatPromptTemplate.from_template(
    "Transform the following specifications into a JSON object with 'cpu', 'memory', and 'storage' as keys:\n\n{specifications}"
)

extraction_chain = prompt_extract | llm | StrOutputParser()

full_chain = (
    {"specifications": extraction_chain}
    | prompt_transform
    | llm
    | StrOutputParser()
)

input_text = "The new laptop model features a 3.5 GHz octa-core processor, 16GB of RAM, and a 1TB NVMe SSD."

# ✅ Langfuse 트레이싱: LCEL에서는 invoke 시 config에 callbacks로 전달
final_result = full_chain.invoke(
    {"text_input": input_text},
    config={
        "callbacks": [lf_handler],          # <-- 중요
        "run_name": "specs_extraction_to_json",
        "tags": ["tutorial", "prompt-chaining", "gemini"],
        "metadata": {"app": "test-1", "env": "dev", "model": "gemini-2.5-flash"},
    },
)

print("\n--- Final JSON Output ---")
print(final_result)
