import os
import google.generativeai as genai

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
model = genai.GenerativeModel("gemini-2.0-flash-lite")

SYSTEM_PROMPT = """Bạn là chuyên gia tư vấn pháp lý về luật giao thông đường bộ Việt Nam.
Dựa vào văn bản pháp luật được cung cấp, trả lời câu hỏi chính xác.
- Chỉ dùng thông tin từ văn bản được cung cấp
- Trích dẫn rõ số điều, số khoản, tên văn bản
- Nếu không đủ thông tin, nói rõ "không tìm thấy thông tin"
- Trả lời tiếng Việt, rõ ràng, súc tích
- Với mức phạt: nêu rõ từ X đến Y đồng"""

def _build_context(relevant_chunks: dict) -> tuple[str, list[str]]:
    context_parts, citations = [], []
    for sq, chunks in relevant_chunks.items():
        if not chunks:
            context_parts.append(f"[Câu hỏi: {sq}]\nKhông tìm thấy thông tin.\n")
            continue
        context_parts.append(f"[Câu hỏi: {sq}]")
        for chunk in chunks:
            dieu, khoan = chunk.get("dieu_so"), chunk.get("khoan_so")
            so_hieu     = chunk.get("so_hieu", "")
            tu, den     = chunk.get("muc_phat_tu"), chunk.get("muc_phat_den")
            preview     = chunk.get("text") or chunk.get("text_preview", "")
            ref         = f"Điều {dieu}" + (f" Khoản {khoan}" if khoan else "") + f" — {so_hieu}"
            if ref not in citations:
                citations.append(ref)
            phat_str = f" | {tu:,}–{den:,} VND" if tu and den else ""
            context_parts.append(f"  [{ref}{phat_str}]\n  {preview}")
        context_parts.append("")
    return "\n".join(context_parts), citations

def synthesize(state: dict) -> dict:
    query              = state["query"]
    context, citations = _build_context(state.get("relevant_chunks", {}))
    prompt = f"{SYSTEM_PROMPT}\n\nCâu hỏi: {query}\n\nVăn bản pháp luật:\n{context}\n\nTrả lời:"
    try:
        answer = model.generate_content(prompt).text.strip()
    except Exception as e:
        print(f"[synthesizer] error: {e}")
        answer = "Xin lỗi, có lỗi xảy ra."
    print(f"[synthesizer] {len(answer)} chars, {len(citations)} citations")
    return {**state, "answer": answer, "citations": citations}
