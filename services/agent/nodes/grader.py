# services/agent/nodes/grader.py
import os
import json
import google.generativeai as genai

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
model = genai.GenerativeModel("gemini-2.0-flash-lite")

SYSTEM_PROMPT = """Cho danh sách các đoạn văn bản, đánh giá từng đoạn có liên quan đến câu hỏi không.
Chỉ trả về JSON array: [true, false, true, ...]
Không giải thích thêm."""

def grade(state: dict) -> dict:
    retrieved       = state.get("retrieved_chunks", {})
    relevant_chunks: dict[str, list] = {}
    needs_rewrite:   list[str]       = []

    for sq, chunks in retrieved.items():
        if not chunks:
            relevant_chunks[sq] = []
            needs_rewrite.append(sq)
            continue

        chunks_text = "\n\n".join([
            f"[{i+1}] {c.get('text_preview', '')[:300]}"
            for i, c in enumerate(chunks)
        ])
        prompt = f"{SYSTEM_PROMPT}\n\nCâu hỏi: {sq}\n\nCác đoạn ({len(chunks)} đoạn):\n{chunks_text}"

        try:
            resp    = model.generate_content(prompt)
            text    = resp.text.strip()
            if text.startswith("```"):
                text = "\n".join(text.split("\n")[1:-1])
            results = json.loads(text)
            if not isinstance(results, list):
                results = [True] * len(chunks)
            while len(results) < len(chunks):
                results.append(True)
            kept = [c for c, r in zip(chunks, results) if r]
        except Exception as e:
            print(f"[grader] error: {e}, giữ tất cả")
            kept = chunks

        relevant_chunks[sq] = kept
        print(f"[grader] '{sq[:40]}...' → {len(kept)}/{len(chunks)} relevant")
        if len(kept) < 2:
            needs_rewrite.append(sq)

    return {**state, "relevant_chunks": relevant_chunks, "needs_rewrite": needs_rewrite}