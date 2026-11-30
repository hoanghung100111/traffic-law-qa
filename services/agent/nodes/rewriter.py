import os
import google.generativeai as genai

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
model       = genai.GenerativeModel("gemini-2.0-flash-lite")
MAX_REWRITES = 2

SYSTEM_PROMPT = """Viết lại câu hỏi pháp lý về luật giao thông theo góc độ khác, dùng thuật ngữ pháp lý chính xác hơn.
Chỉ trả về câu hỏi mới, không giải thích."""

def rewrite(state: dict) -> dict:
    needs_rewrite  = state.get("needs_rewrite", [])
    rewrite_counts = state.get("rewrite_counts", {})
    sub_questions  = list(state.get("sub_questions", []))

    for sq in needs_rewrite:
        count = rewrite_counts.get(sq, 0)
        if count >= MAX_REWRITES:
            print(f"[rewriter] '{sq[:40]}' đã rewrite {count} lần, bỏ qua")
            continue
        try:
            resp   = model.generate_content(f"{SYSTEM_PROMPT}\n\nCâu hỏi gốc: {sq}")
            new_sq = resp.text.strip()
        except Exception as e:
            print(f"[rewriter] error: {e}")
            new_sq = sq
        print(f"[rewriter] '{sq[:40]}' → '{new_sq[:40]}'")
        if sq in sub_questions:
            sub_questions[sub_questions.index(sq)] = new_sq
        rewrite_counts[new_sq] = count + 1

    return {**state, "sub_questions": sub_questions, "rewrite_counts": rewrite_counts,
            "needs_rewrite": [], "rewritten": []}