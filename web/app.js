"use strict";

const form = document.querySelector("#query-form");
const query = document.querySelector("#query");
const submit = document.querySelector("#submit");
const message = document.querySelector("#message");
const result = document.querySelector("#result");
const answer = document.querySelector("#answer");
const citations = document.querySelector("#citations");
const citationsWrap = document.querySelector("#citations-wrap");

document.querySelectorAll(".suggestion").forEach((button) => {
  button.addEventListener("click", () => { query.value = button.textContent; query.focus(); });
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = query.value.trim();
  if (!text) { message.textContent = "Vui lòng nhập câu hỏi."; query.focus(); return; }
  submit.disabled = true;
  message.textContent = "Đang tìm thông tin liên quan…";
  result.hidden = true;
  try {
    const response = await fetch("/query", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ query: text }) });
    if (!response.ok) throw new Error("request failed");
    const data = await response.json();
    document.querySelector("#result-query").textContent = text;
    document.querySelector("#result-status").textContent = data.cache_hit ? "Kết quả đã lưu" : "Tra cứu mới";
    answer.textContent = data.answer || "Không có nội dung trả lời.";
    citations.replaceChildren();
    const references = Array.isArray(data.citations) ? data.citations : [];
    references.forEach((reference) => { const item = document.createElement("li"); item.textContent = reference; citations.appendChild(item); });
    citationsWrap.hidden = references.length === 0;
    message.textContent = "";
    result.hidden = false;
  } catch (error) {
    message.textContent = "Chưa thể tra cứu lúc này. Vui lòng thử lại sau.";
  } finally { submit.disabled = false; }
});
