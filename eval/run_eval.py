# eval/run_eval.py
# Chạy test cases qua gateway, đánh giá kết quả
# Không cần LLM — chỉ check retrieval correctness

import json
import httpx
import time
import os

GATEWAY_URL     = os.getenv("GATEWAY_URL", "http://localhost:8000")
TEST_CASES_FILE = "eval/test_cases.json"
RESULTS_FILE    = "eval/results.json"

def load_test_cases() -> list[dict]:
    with open(TEST_CASES_FILE, encoding="utf-8") as f:
        return json.load(f)

def call_gateway(query: str) -> dict:
    body = json.dumps({"query": query}).encode("utf-8")
    resp = httpx.post(
        f"{GATEWAY_URL}/query",
        content=body,
        headers={"Content-Type": "application/json; charset=utf-8"},
        timeout=30.0
    )
    resp.raise_for_status()
    return resp.json()

def evaluate_case(tc: dict, response: dict) -> dict:
    result = {
        "id":             tc["id"],
        "query":          tc["query"],
        "expected_path":  tc["path"],
        "actual_path":    response.get("query_class", ""),
        "cache_hit":      response.get("cache_hit", False),
        "path_correct":   False,
        "dieu_found":     False,
        "so_hieu_found":  False,
        "phat_in_range":  False,
        "score":          0.0,
    }

    # 1. path correct
    result["path_correct"] = (result["expected_path"] == result["actual_path"])

    # out_of_scope không cần check thêm
    if tc["path"] == "out_of_scope":
        result["score"] = 1.0 if result["path_correct"] else 0.0
        return result

    # parse citations từ response
    citations = response.get("citations", [])
    answer    = response.get("answer", "")

    # 2. dieu found — check trong citations hoặc answer
    expected_dieus = tc.get("expected_dieu", [])
    if expected_dieus:
        for d in expected_dieus:
            if any(f"điều {d}" in c.casefold() for c in citations) or f"điều {d}" in answer.casefold():
                result["dieu_found"] = True
                break
    else:
        result["dieu_found"] = True

    # 3. so_hieu found
    expected_hieu = tc.get("expected_so_hieu", "")
    if expected_hieu:
        result["so_hieu_found"] = (
            any(expected_hieu in c for c in citations) or
            expected_hieu in answer
        )
    else:
        result["so_hieu_found"] = True

    # 4. phat in range — check answer có đề cập mức phạt đúng không
    phat_tu  = tc.get("expected_phat_tu")
    phat_den = tc.get("expected_phat_den")
    if phat_tu and phat_den:
        # check nếu bất kỳ số nào trong range xuất hiện trong answer
        for amount in range(phat_tu, phat_den + 1, 100000):
            amount_str = f"{amount:,}".replace(",", ".")
            if amount_str in answer or str(amount) in answer:
                result["phat_in_range"] = True
                break
        # fallback: check formatted VND strings
        if not result["phat_in_range"]:
            tu_str  = f"{phat_tu:,}"
            den_str = f"{phat_den:,}"
            result["phat_in_range"] = (tu_str in answer or den_str in answer)
    else:
        result["phat_in_range"] = True   # không cần check

    # tính score
    checks = [
        result["path_correct"],
        result["dieu_found"],
        result["so_hieu_found"],
        result["phat_in_range"],
    ]
    result["score"] = sum(checks) / len(checks)

    return result

def run_eval():
    test_cases = load_test_cases()
    results    = []
    scores     = []

    print(f"Running {len(test_cases)} test cases...\n")
    print(f"{'ID':<10} {'Path':>15} {'Score':>8}  Query")
    print("-" * 70)

    for tc in test_cases:
        try:
            response = call_gateway(tc["query"])
            result   = evaluate_case(tc, response)
        except Exception as e:
            print(f"{tc['id']:<10} ERROR: {e}")
            result = {"id": tc["id"], "score": 0.0, "error": str(e)}

        results.append(result)
        scores.append(result.get("score", 0.0))

        path_ok = "✓" if result.get("path_correct") else "✗"
        print(
            f"{result['id']:<10} "
            f"{result.get('actual_path', '?'):>15} "
            f"{result.get('score', 0):.2f}  "
            f"{path_ok} {tc['query'][:45]}"
        )

        time.sleep(0.3)   # tránh rate limit gateway

    avg_score = sum(scores) / len(scores) if scores else 0.0

    print("\n" + "=" * 70)
    print(f"Average score: {avg_score:.3f} ({avg_score*100:.1f}%)")
    print(f"Pass (score >= 0.75): {sum(1 for s in scores if s >= 0.75)}/{len(scores)}")

    # lưu kết quả
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump({
            "avg_score":   avg_score,
            "total":       len(scores),
            "passed":      sum(1 for s in scores if s >= 0.75),
            "results":     results,
        }, f, ensure_ascii=False, indent=2)

    print(f"\nResults saved to {RESULTS_FILE}")
    return avg_score

if __name__ == "__main__":
    run_eval()
