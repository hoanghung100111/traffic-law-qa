"use strict";

const form = document.querySelector("#query-form");
const query = document.querySelector("#query");
const submit = document.querySelector("#submit");
const message = document.querySelector("#message");
const result = document.querySelector("#result");
const answer = document.querySelector("#answer");
const citations = document.querySelector("#citations");
const citationsWrap = document.querySelector("#citations-wrap");
const resultStatus = document.querySelector("#result-status");
const resultQuery = document.querySelector("#result-query");

let activeController = null;
let rafId = null;

document.querySelectorAll(".suggestion").forEach((button) => {
  button.addEventListener("click", () => {
    query.value = button.textContent;
    query.focus();
  });
});

function renderCitations(list) {
  citations.replaceChildren();
  const refs = Array.isArray(list) ? list : [];
  refs.forEach((ref) => {
    const item = document.createElement("li");
    item.textContent = ref;
    citations.appendChild(item);
  });
  citationsWrap.hidden = refs.length === 0;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (activeController) {
    activeController.abort();
    activeController = null;
    submit.textContent = "Tra cứu ⌕";
    resultStatus.textContent = "Đã dừng theo yêu cầu";
    message.textContent = "";
    return;
  }

  const text = query.value.trim();
  if (!text) {
    message.textContent = "Vui lòng nhập câu hỏi.";
    query.focus();
    return;
  }

  activeController = new AbortController();
  submit.textContent = "Dừng tạo ■";
  message.textContent = "Đang đối chiếu căn cứ pháp lý…";
  result.hidden = false;
  resultQuery.textContent = text;
  resultStatus.textContent = "Đang tra cứu…";
  answer.textContent = "";
  renderCitations([]);

  let fullText = "";
  let frameBuf = "";
  const flushDom = () => {
    rafId = null;
    answer.textContent = fullText;
  };

  try {
    const response = await fetch("/query/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify({ query: text }),
      signal: activeController.signal,
    });
    if (!response.ok || !response.body) throw new Error("request failed");

    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");

    const processFrames = (finalFlush) => {
      frameBuf = frameBuf.replace(/\r\n/g, "\n");
      let sep = frameBuf.indexOf("\n\n");
      while (sep !== -1) {
        const raw = frameBuf.slice(0, sep);
        frameBuf = frameBuf.slice(sep + 2);
        if (raw && !raw.startsWith(":")) {
          const dataLines = raw
            .split("\n")
            .filter((l) => l.startsWith("data:"))
            .map((l) => l.slice(5).trimStart());
          if (dataLines.length > 0) {
            const payload = JSON.parse(dataLines.join("\n"));
            if (payload.event === "metadata") {
              resultStatus.textContent = payload.cache_hit ? "Kết quả đã lưu" : "Đang truyền trực tiếp…";
              renderCitations(payload.citations);
            } else if (payload.event === "delta" && payload.content) {
              message.textContent = "";
              fullText += payload.content;
              if (!rafId) rafId = requestAnimationFrame(flushDom);
            } else if (payload.event === "error") {
              resultStatus.textContent = "Phản hồi chưa hoàn chỉnh";
              message.textContent = payload.message || "Luồng trả lời bị gián đoạn.";
            } else if (payload.event === "done") {
              resultStatus.textContent = payload.cache_hit ? "Kết quả đã lưu" : "Tra cứu hoàn tất";
            }
          }
        }
        sep = frameBuf.indexOf("\n\n");
      }
      if (finalFlush && rafId) {
        cancelAnimationFrame(rafId);
        flushDom();
      }
    };

    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        frameBuf += decoder.decode();
        processFrames(true);
        break;
      }
      frameBuf += decoder.decode(value, { stream: true });
      processFrames(false);
    }
    answer.textContent = fullText || "Không có nội dung trả lời.";
    message.textContent = "";
  } catch (err) {
    if (err && err.name === "AbortError") return;
    if (!fullText) result.hidden = true;
    message.textContent = "Chưa thể tra cứu lúc này. Vui lòng thử lại sau.";
  } finally {
    activeController = null;
    submit.textContent = "Tra cứu ⌕";
  }
});
