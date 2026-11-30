import os
import json
import google.generativeai as genai

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
model = genai.GenerativeModel("gemini-2.0-flash-lite")

SYSTEM_PROMPT = """Bạn là chuyên gia phân tích câu hỏi pháp lý về luật giao thông Việt Nam.
Nhiệm vụ: phân tích câu hỏi phức tạp thành các sub-questions đơn giản hơn.

Quy tắc:
- Tối đa 4 sub-questions
- Mỗi sub-question phải độc lập, tự trả lời được
- Chỉ trả về JSON, không giải thích thêm

Output format:
{"sub_questions": ["câu 1", "câu 2", "câu 3"]}"""

def decompose(state: dict) -> dict:
    query  = state["query"]
    prompt = f"{SYSTEM_PROMPT}\n\nCâu hỏi: {query}"
    try:
        resp          = model.generate_content(prompt)
        text          = resp.text.strip()
        if text.startswith("```"):
            text = "\n".join(text.split("\n")[1:-1])
        parsed        = json.loads(text)
        sub_questions = parsed.get("sub_questions", [])[:4]
        if not sub_questions:
            sub_questions = [query]
    except Exception as e:
        print(f"[decomposer] error: {e}")
        sub_questions = [query]
    print(f"[decomposer] {len(sub_questions)} sub-questions:")
    for i, sq in enumerate(sub_questions):
        print(f"  {i+1}. {sq}")
    return {**state, "sub_questions": sub_questions}