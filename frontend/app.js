// ============================================================================
// Config
// ============================================================================
// Same-origin by default (works when served by FastAPI's StaticFiles mount).
// Override by opening this file from a different host and editing API_BASE.
const API_BASE = window.location.origin.includes("file://")
  ? "http://localhost:8000"
  : window.location.origin;

const API_KEY = localStorage.getItem("rag_api_key") || "";

// ============================================================================
// State
// ============================================================================
let messages = [];       // {role, content, sources?, error?}
let documents = [];      // {name, chunks}
let settings = { useReranker: true, topK: 4 };

// ============================================================================
// DOM refs
// ============================================================================
const $ = (id) => document.getElementById(id);

const chatScroll = $("chatScroll");
const messagesEl = $("messages");
const emptyState = $("emptyState");
const questionInput = $("questionInput");
const sendBtn = $("sendBtn");
const fileInput = $("fileInput");
const uploadDrop = $("uploadDrop");
const docList = $("docList");
const docEmpty = $("docEmpty");
const statusDot = $("statusDot");
const statusText = $("statusText");
const rerankToggle = $("rerankToggle");
const topKValue = $("topKValue");
const newChatBtn = $("newChatBtn");
const chunkOverlay = $("chunkOverlay");
const chunkModal = $("chunkModal");
const chunkModalTitle = $("chunkModalTitle");
const chunkModalBody = $("chunkModalBody");
const chunkModalClose = $("chunkModalClose");

// ============================================================================
// API helpers
// ============================================================================
function authHeaders(extra = {}) {
  const headers = { ...extra };
  if (API_KEY) headers["X-API-Key"] = API_KEY;
  return headers;
}

async function apiHealth() {
  const res = await fetch(`${API_BASE}/api/v1/health`);
  if (!res.ok) throw new Error(`Health check failed (${res.status})`);
  return res.json();
}

async function apiIngest(files) {
  const form = new FormData();
  for (const f of files) form.append("files", f);
  const res = await fetch(`${API_BASE}/api/v1/ingest`, {
    method: "POST",
    headers: authHeaders(),
    body: form,
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `Ingestion failed (${res.status})`);
  }
  return res.json();
}

async function apiQuery(question, topK, useReranker) {
  const res = await fetch(`${API_BASE}/api/v1/query`, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ question, top_k: topK, use_reranker: useReranker }),
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `Query failed (${res.status})`);
  }
  return res.json();
}

// ============================================================================
// Connection status
// ============================================================================
async function checkHealth() {
  try {
    const health = await apiHealth();
    statusDot.className = "status-dot ok";
    statusText.textContent = health.llm_configured
      ? `Connected · ${health.vectorstore_documents} chunks indexed`
      : "Connected · no Groq key set";
  } catch (e) {
    statusDot.className = "status-dot error";
    statusText.textContent = "Can't reach API";
  }
}

// ============================================================================
// Rendering
// ============================================================================
function renderEmptyState() {
  emptyState.style.display = messages.length === 0 ? "flex" : "none";
}

function scrollToBottom() {
  chatScroll.scrollTop = chatScroll.scrollHeight;
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}

function renderAnswerText(text) {
  // Minimal markdown-ish rendering: paragraphs + bold
  return escapeHtml(text)
    .split(/\n\s*\n/)
    .map((p) => `<p>${p.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/\n/g, "<br>")}</p>`)
    .join("");
}

function scoreToPercent(score) {
  if (score === null || score === undefined) return null;
  // Cross-encoder logits aren't bounded [0,1]; squash for a readable bar.
  const squashed = 1 / (1 + Math.exp(-score));
  return Math.round(squashed * 100);
}

function renderMessages() {
  messagesEl.innerHTML = "";

  messages.forEach((msg, i) => {
    const wrap = document.createElement("div");
    wrap.className = `msg msg-${msg.role}`;

    if (msg.role === "user") {
      wrap.innerHTML = `<div class="msg-bubble">${escapeHtml(msg.content)}</div>`;
    } else if (msg.pending) {
      wrap.innerHTML = `
        <div class="msg-bubble">
          <div class="msg-thinking"><span></span><span></span><span></span></div>
        </div>`;
    } else if (msg.error) {
      wrap.innerHTML = `<div class="err-banner">${escapeHtml(msg.content)}</div>`;
    } else {
      const sourcesHtml = (msg.sources && msg.sources.length)
        ? `<div class="sources">${msg.sources.map((s, idx) => sourceChipHtml(s, idx, i)).join("")}</div>`
        : "";
      wrap.innerHTML = `
        <div class="msg-bubble">${renderAnswerText(msg.content)}</div>
        ${sourcesHtml}
        <div class="msg-meta">${msg.latency ? `${Math.round(msg.latency)}ms` : ""}</div>
      `;
    }

    messagesEl.appendChild(wrap);

    if (!msg.pending && !msg.error && msg.sources) {
      msg.sources.forEach((s, idx) => {
        const chip = wrap.querySelector(`[data-msg="${i}"][data-src="${idx}"]`);
        if (chip) chip.addEventListener("click", () => openChunkModal(s));
      });
    }
  });

  renderEmptyState();
  scrollToBottom();
}

function sourceChipHtml(source, idx, msgIndex) {
  const pct = scoreToPercent(source.score);
  return `
    <button class="source-chip" data-src="${idx}" data-msg="${msgIndex}">
      <span class="source-index">${idx + 1}</span>
      <span class="source-name">${escapeHtml(source.source)}</span>
      ${pct !== null ? `<span class="source-score">${pct}%</span>` : ""}
    </button>
  `;
}

function openChunkModal(source) {
  chunkModalTitle.textContent = source.source;
  chunkModalBody.textContent = source.content;
  chunkOverlay.classList.add("open");
}

function closeChunkModal() {
  chunkOverlay.classList.remove("open");
}

function renderDocList() {
  const items = docList.querySelectorAll(".doc-item");
  items.forEach((el) => el.remove());
  docEmpty.style.display = documents.length === 0 ? "block" : "none";

  documents.forEach((doc) => {
    const li = document.createElement("li");
    li.className = "doc-item";
    li.innerHTML = `
      <span class="doc-dot"></span>
      <span class="doc-name" title="${escapeHtml(doc.name)}">${escapeHtml(doc.name)}</span>
      <span class="doc-chunks">${doc.chunks}</span>
    `;
    docList.appendChild(li);
  });
}

// ============================================================================
// Actions
// ============================================================================
async function handleSend() {
  const question = questionInput.value.trim();
  if (!question) return;

  questionInput.value = "";
  autoResize();
  updateSendState();

  messages.push({ role: "user", content: question });
  messages.push({ role: "assistant", pending: true });
  renderMessages();

  try {
    const result = await apiQuery(question, settings.topK, settings.useReranker);
    messages[messages.length - 1] = {
      role: "assistant",
      content: result.answer,
      sources: result.sources || [],
      latency: result.latency_ms,
    };
  } catch (e) {
    messages[messages.length - 1] = {
      role: "assistant",
      error: true,
      content: e.message || "Something went wrong reaching the API.",
    };
  }
  renderMessages();
}

async function handleFiles(fileList) {
  const files = Array.from(fileList);
  if (!files.length) return;

  uploadDrop.querySelector("span:last-child").textContent = "Uploading…";
  try {
    const result = await apiIngest(files);
    files.forEach((f) => {
      const existing = documents.find((d) => d.name === f.name);
      if (!existing) documents.push({ name: f.name, chunks: "" });
    });
    renderDocList();
    await checkHealth();
    uploadDrop.querySelector("span:last-child").textContent =
      `Added ${result.documents_processed} file${result.documents_processed > 1 ? "s" : ""}`;
  } catch (e) {
    uploadDrop.querySelector("span:last-child").textContent = "Upload failed";
    messages.push({ role: "assistant", error: true, content: e.message });
    renderMessages();
  } finally {
    setTimeout(() => {
      uploadDrop.querySelector("span:last-child").textContent = "Upload documents";
    }, 2200);
  }
}

function startNewChat() {
  messages = [];
  renderMessages();
  questionInput.focus();
}

function autoResize() {
  questionInput.style.height = "auto";
  questionInput.style.height = Math.min(questionInput.scrollHeight, 160) + "px";
}

function updateSendState() {
  sendBtn.disabled = questionInput.value.trim().length === 0;
}

// ============================================================================
// Event wiring
// ============================================================================
sendBtn.addEventListener("click", handleSend);

questionInput.addEventListener("input", () => {
  autoResize();
  updateSendState();
});

questionInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    if (!sendBtn.disabled) handleSend();
  }
});

fileInput.addEventListener("change", (e) => handleFiles(e.target.files));

uploadDrop.addEventListener("dragover", (e) => {
  e.preventDefault();
  uploadDrop.classList.add("dragover");
});
uploadDrop.addEventListener("dragleave", () => uploadDrop.classList.remove("dragover"));
uploadDrop.addEventListener("drop", (e) => {
  e.preventDefault();
  uploadDrop.classList.remove("dragover");
  handleFiles(e.dataTransfer.files);
});

document.querySelectorAll(".example-chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    questionInput.value = chip.textContent;
    autoResize();
    updateSendState();
    handleSend();
  });
});

rerankToggle.addEventListener("change", () => {
  settings.useReranker = rerankToggle.checked;
});

$("topKMinus").addEventListener("click", () => {
  settings.topK = Math.max(1, settings.topK - 1);
  topKValue.textContent = settings.topK;
});
$("topKPlus").addEventListener("click", () => {
  settings.topK = Math.min(10, settings.topK + 1);
  topKValue.textContent = settings.topK;
});

newChatBtn.addEventListener("click", startNewChat);

chunkModalClose.addEventListener("click", closeChunkModal);
chunkOverlay.addEventListener("click", (e) => {
  if (e.target === chunkOverlay) closeChunkModal();
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeChunkModal();
  if ((e.metaKey || e.ctrlKey) && e.key === "k") {
    e.preventDefault();
    startNewChat();
  }
});

// ============================================================================
// Init
// ============================================================================
renderEmptyState();
checkHealth();
setInterval(checkHealth, 15000);
