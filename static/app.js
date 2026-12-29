// Chat UI for the /ask endpoint. All text goes in with textContent (never innerHTML),
// so nothing the model or the user writes can be interpreted as HTML.

const chat = document.getElementById("chat");
const form = document.getElementById("form");
const input = document.getElementById("question");
const sendButton = document.getElementById("send");

// Small helper: create an element with a class and optional text.
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function addMessage(className, label) {
  const box = el("article", "message " + className);
  box.appendChild(el("p", "label", label));
  chat.appendChild(box);
  box.scrollIntoView({ block: "nearest" });
  return box;
}

function showQuestion(text) {
  addMessage("user", "You").appendChild(el("p", "text", text));
}

function showCitations(box, citations) {
  box.appendChild(el("h2", "citations-title", "Sources"));
  const list = el("ul", "citations");
  for (const c of citations) {
    list.appendChild(el("li", "", `[${c.n}] ${c.source}`));
  }
  box.appendChild(list);
}

function showAnswer(result) {
  if (result.abstained) {
    // The abstain state: unmistakable, with the reason, and no citations to show.
    const box = addMessage("abstain", "I don't know");
    box.appendChild(el("p", "text", "I couldn't find a reliable, cited answer in the sources, so I won't guess."));
    box.appendChild(el("p", "meta", "Reason: " + result.abstain_reason));
    return;
  }
  const box = addMessage("assistant", "Answer");
  box.appendChild(el("p", "text", result.answer));
  showCitations(box, result.citations);
  box.appendChild(el("p", "meta", `Confidence: ${result.confidence} · ${result.latency_ms} ms`));
}

function showError(message) {
  const box = addMessage("error", "Error");
  box.appendChild(el("p", "text", message));
}

// FastAPI returns {"detail": "text"} for our own errors and {"detail": [{"msg": ...}]} for validation errors.
function errorText(status, body) {
  if (typeof body.detail === "string") return body.detail;
  if (Array.isArray(body.detail) && body.detail.length) return body.detail[0].msg;
  return `The request failed (HTTP ${status}).`;
}

async function ask(question) {
  const response = await fetch("/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(errorText(response.status, body));
  return body;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = input.value.trim();
  if (question.length < 3) {
    showError("Please enter a question of at least 3 characters.");
    return;
  }
  showQuestion(question);
  input.value = "";
  sendButton.disabled = true;
  sendButton.textContent = "Thinking…";
  try {
    showAnswer(await ask(question));
  } catch (err) {
    // fetch() itself throws a TypeError when the server can't be reached.
    showError(err instanceof TypeError ? "Could not reach the server. Is it running?" : err.message);
  } finally {
    sendButton.disabled = false;
    sendButton.textContent = "Ask";
    input.focus();
  }
});

// Enter sends; Shift+Enter inserts a new line.
input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});
