/* LawLens Interactive Frontend — PDF.js Viewer + Clickable Citations + Grounded Q&A */

if (window.pdfjsLib) {
  pdfjsLib.GlobalWorkerOptions.workerSrc =
    "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js";
}

const state = {
  docId: null,
  filename: "",
  chunks: [],
  chunkMap: {},
  pdfDoc: null,
  currentPage: 1,
  scale: 1.25,
  provider: localStorage.getItem("lawlens_provider") || "auto",
  serverProvider: "local",
  apiKey: localStorage.getItem("lawlens_api_key") || "",
};

const els = {
  pdfInput: document.getElementById("pdfInput"),
  loadSampleBtn: document.getElementById("loadSampleBtn"),
  emptySampleBtn: document.getElementById("emptySampleBtn"),
  settingsBtn: document.getElementById("settingsBtn"),
  providerBadge: document.getElementById("providerBadge"),
  statsBar: document.getElementById("statsBar"),
  docTitle: document.getElementById("docTitle"),
  statPages: document.getElementById("statPages"),
  statParas: document.getElementById("statParas"),
  statWords: document.getElementById("statWords"),
  statStatutes: document.getElementById("statStatutes"),
  statCues: document.getElementById("statCues"),
  leftEmpty: document.getElementById("leftEmpty"),
  pdfViewPane: document.getElementById("pdfViewPane"),
  paragraphsViewPane: document.getElementById("paragraphsViewPane"),
  paragraphsList: document.getElementById("paragraphsList"),
  pdfControls: document.getElementById("pdfControls"),
  prevPageBtn: document.getElementById("prevPageBtn"),
  nextPageBtn: document.getElementById("nextPageBtn"),
  pageIndicator: document.getElementById("pageIndicator"),
  pdfCanvas: document.getElementById("pdfCanvas"),
  highlightBox: document.getElementById("highlightBox"),
  activeCitationBanner: document.getElementById("activeCitationBanner"),
  chatMessages: document.getElementById("chatMessages"),
  quickPrompts: document.getElementById("quickPrompts"),
  askForm: document.getElementById("askForm"),
  questionInput: document.getElementById("questionInput"),
  askBtn: document.getElementById("askBtn"),
  auditStatutes: document.getElementById("auditStatutes"),
  auditCues: document.getElementById("auditCues"),
  settingsModal: document.getElementById("settingsModal"),
  closeSettingsBtn: document.getElementById("closeSettingsBtn"),
  saveSettingsBtn: document.getElementById("saveSettingsBtn"),
  providerSelect: document.getElementById("providerSelect"),
  apiKeyInput: document.getElementById("apiKeyInput"),
};

function updateProviderUI() {
  const names = { local: "Local", gemini: "Gemini", groq: "Groq" };
  if (state.provider === "auto") {
    els.providerBadge.textContent =
      state.serverProvider !== "local"
        ? `${names[state.serverProvider]} (.env)`
        : "Local";
  } else {
    els.providerBadge.textContent = names[state.provider] || "Local";
  }
  els.providerSelect.value = state.provider;
  els.apiKeyInput.value = state.apiKey;
}
updateProviderUI();

fetch("/api/health")
  .then((r) => r.json())
  .then((d) => {
    if (d && d.configured_provider) {
      state.serverProvider = d.configured_provider;
      updateProviderUI();
    }
  })
  .catch(() => {});

/* TAB SWITCHING */
document.querySelectorAll("[data-left-tab]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-left-tab]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    if (!state.docId) return;
    const tab = btn.dataset.leftTab;
    els.pdfViewPane.classList.toggle("hidden", tab !== "pdf");
    els.paragraphsViewPane.classList.toggle("hidden", tab !== "paragraphs");
  });
});

document.querySelectorAll("[data-right-tab]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-right-tab]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const tab = btn.dataset.rightTab;
    document.getElementById("chatTab").classList.toggle("hidden", tab !== "chat");
    document.getElementById("auditTab").classList.toggle("hidden", tab !== "audit");
    document.getElementById("predictionTab").classList.toggle("hidden", tab !== "prediction");
  });
});

/* SETTINGS MODAL */
els.settingsBtn.addEventListener("click", () => els.settingsModal.classList.remove("hidden"));
els.closeSettingsBtn.addEventListener("click", () => els.settingsModal.classList.add("hidden"));
els.saveSettingsBtn.addEventListener("click", () => {
  state.provider = els.providerSelect.value;
  state.apiKey = els.apiKeyInput.value.trim();
  localStorage.setItem("lawlens_provider", state.provider);
  localStorage.setItem("lawlens_api_key", state.apiKey);
  updateProviderUI();
  els.settingsModal.classList.add("hidden");
});

/* DOCUMENT LOADING */
async function onDocumentLoaded(data) {
  state.docId = data.doc_id;
  state.filename = data.filename;
  state.chunks = data.chunks;
  state.chunkMap = {};
  data.chunks.forEach((c) => {
    state.chunkMap[`${c.page}:${c.paragraph}`] = c;
  });

  // Update stats bar
  els.statsBar.classList.remove("hidden");
  els.docTitle.textContent = data.filename;
  els.statPages.textContent = data.metadata.page_count;
  els.statParas.textContent = data.metadata.paragraph_count;
  els.statWords.textContent = data.metadata.total_words.toLocaleString();
  els.statStatutes.textContent = data.metadata.statutes_detected.length;
  els.statCues.textContent = data.metadata.ruling_cue_count;

  // Enable UI
  els.leftEmpty.classList.add("hidden");
  els.pdfViewPane.classList.remove("hidden");
  els.pdfControls.classList.remove("hidden");
  els.quickPrompts.classList.remove("hidden");
  els.questionInput.disabled = false;
  els.askBtn.disabled = false;
  els.activeCitationBanner.classList.add("hidden");
  els.highlightBox.classList.add("hidden");

  renderParagraphsList();
  renderAuditTab(data.metadata);

  // Load PDF into PDF.js
  if (window.pdfjsLib) {
    try {
      state.pdfDoc = await pdfjsLib.getDocument(`/api/documents/${state.docId}/pdf`).promise;
      state.currentPage = 1;
      await renderPdfPage(1, null);
    } catch (err) {
      console.warn("PDF.js render fallback:", err);
      switchLeftTab("paragraphs");
    }
  } else {
    switchLeftTab("paragraphs");
  }

  addMessage(
    "system",
    `Loaded <strong>${escapeHtml(data.filename)}</strong> (${data.metadata.page_count} pages, ${data.metadata.paragraph_count} indexed paragraphs). Ask any question below!`
  );
}

function switchLeftTab(tab) {
  document.querySelectorAll("[data-left-tab]").forEach((b) => {
    b.classList.toggle("active", b.dataset.leftTab === tab);
  });
  els.pdfViewPane.classList.toggle("hidden", tab !== "pdf");
  els.paragraphsViewPane.classList.toggle("hidden", tab !== "paragraphs");
}

async function renderPdfPage(pageNum, highlightChunk = null) {
  if (!state.pdfDoc) return;
  state.currentPage = Math.max(1, Math.min(pageNum, state.pdfDoc.numPages));
  els.pageIndicator.textContent = `Page ${state.currentPage} / ${state.pdfDoc.numPages}`;

  const page = await state.pdfDoc.getPage(state.currentPage);
  const viewport = page.getViewport({ scale: state.scale });
  const canvas = els.pdfCanvas;
  const ctx = canvas.getContext("2d");
  canvas.width = viewport.width;
  canvas.height = viewport.height;

  await page.render({ canvasContext: ctx, viewport }).promise;

  if (highlightChunk && highlightChunk.bbox && highlightChunk.page === state.currentPage) {
    const [x0, y0, x1, y1] = highlightChunk.bbox;
    const scaleX = canvas.clientWidth / (viewport.width / state.scale);
    const scaleY = canvas.clientHeight / (viewport.height / state.scale);
    els.highlightBox.style.left = `${x0 * scaleX}px`;
    els.highlightBox.style.top = `${y0 * scaleY}px`;
    els.highlightBox.style.width = `${Math.max(20, (x1 - x0) * scaleX)}px`;
    els.highlightBox.style.height = `${Math.max(16, (y1 - y0) * scaleY)}px`;
    els.highlightBox.classList.remove("hidden");
  } else {
    els.highlightBox.classList.add("hidden");
  }
}

els.prevPageBtn.addEventListener("click", () => renderPdfPage(state.currentPage - 1, null));
els.nextPageBtn.addEventListener("click", () => renderPdfPage(state.currentPage + 1, null));

function renderParagraphsList() {
  els.paragraphsList.innerHTML = "";
  state.chunks.forEach((ch) => {
    const card = document.createElement("div");
    card.className = "para-card";
    card.id = `para-${ch.page}-${ch.paragraph}`;
    card.innerHTML = `
      <div class="para-meta">
        <span>[Page ${ch.page}, &para;${ch.paragraph}]</span>
        ${ch.has_ruling_cue ? '<span class="cue-tag">Post-Ruling Cue</span>' : ""}
      </div>
      <p class="para-text">${escapeHtml(ch.text)}</p>
    `;
    card.addEventListener("click", () => jumpToCitation(ch.page, ch.paragraph));
    els.paragraphsList.appendChild(card);
  });
}

function renderAuditTab(meta) {
  if (!meta.statutes_detected.length) {
    els.auditStatutes.innerHTML = '<span class="muted">No standard Indian statutes matched.</span>';
  } else {
    els.auditStatutes.innerHTML = meta.statutes_detected
      .map((s) => `<span class="statute-pill">${escapeHtml(s.name)} (${s.mentions})</span>`)
      .join("");
  }

  const cueChunks = state.chunks.filter((c) => c.has_ruling_cue);
  if (!cueChunks.length) {
    els.auditCues.innerHTML =
      '<div class="meta-chip grounded">No explicit post-ruling verdict cues detected (Pre-ruling clean).</div>';
  } else {
    els.auditCues.innerHTML = "";
    cueChunks.forEach((ch) => {
      const div = document.createElement("div");
      div.className = "para-card";
      div.innerHTML = `
        <div class="para-meta">
          <span>[Page ${ch.page}, &para;${ch.paragraph}]</span>
          <span class="cue-tag">Verdict / Decision Language</span>
        </div>
        <p class="para-text">${escapeHtml(ch.text.slice(0, 260))}${ch.text.length > 260 ? "..." : ""}</p>
      `;
      div.addEventListener("click", () => jumpToCitation(ch.page, ch.paragraph));
      els.auditCues.appendChild(div);
    });
  }
}

async function jumpToCitation(page, paragraph) {
  const ch = state.chunkMap[`${page}:${paragraph}`];
  if (!ch) return;

  // Highlight in PDF view
  if (state.pdfDoc) {
    switchLeftTab("pdf");
    await renderPdfPage(page, ch);
    els.activeCitationBanner.innerHTML = `<strong>[Page ${page}, &para;${paragraph}]</strong> &mdash; ${escapeHtml(ch.text)}`;
    els.activeCitationBanner.classList.remove("hidden");
    els.pdfViewPane.scrollTo({ top: 0, behavior: "smooth" });
  } else {
    switchLeftTab("paragraphs");
  }

  // Also highlight in paragraph list
  document.querySelectorAll(".para-card.highlighted").forEach((el) => el.classList.remove("highlighted"));
  const card = document.getElementById(`para-${page}-${paragraph}`);
  if (card) {
    card.classList.add("highlighted");
    if (!state.pdfDoc) card.scrollIntoView({ behavior: "smooth", block: "center" });
  }
}

/* UPLOAD & SAMPLE HANDLERS */
els.pdfInput.addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  try {
    const resp = await fetch("/api/upload", { method: "POST", body: form });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Upload failed");
    await onDocumentLoaded(data);
  } catch (err) {
    alert(`Upload Error: ${err.message}`);
  } finally {
    e.target.value = "";
  }
});

async function loadSample() {
  els.loadSampleBtn.disabled = true;
  try {
    const resp = await fetch("/api/load-sample", { method: "POST" });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Failed to load sample");
    await onDocumentLoaded(data);
  } catch (err) {
    alert(`Error: ${err.message}`);
  } finally {
    els.loadSampleBtn.disabled = false;
  }
}
els.loadSampleBtn.addEventListener("click", loadSample);
els.emptySampleBtn.addEventListener("click", loadSample);

/* Q&A SUBMISSION */
document.querySelectorAll(".quick-prompts .chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    els.questionInput.value = chip.textContent;
    els.askForm.dispatchEvent(new Event("submit"));
  });
});

els.askForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = els.questionInput.value.trim();
  if (!question || !state.docId) return;

  addMessage("user", escapeHtml(question));
  els.questionInput.value = "";
  els.askBtn.disabled = true;

  const loadingEl = addMessage("assistant", "<em>Retrieving relevant paragraphs and verifying citations...</em>");

  try {
    const resp = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        doc_id: state.docId,
        question,
        top_k: 5,
        provider: state.provider,
        api_key: state.apiKey || null,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Query failed");

    loadingEl.remove();
    renderAssistantAnswer(data);
  } catch (err) {
    loadingEl.innerHTML = `<span style="color:#b91c1c">Error: ${escapeHtml(err.message)}</span>`;
  } finally {
    els.askBtn.disabled = false;
    els.questionInput.focus();
  }
});

document.getElementById("loadSampleCaseBtn").addEventListener("click", () => {
  document.getElementById("predictionCaseText").value =
    "Facts: A cooperative bank in Pune lodged FIR No. 89 of 2016 alleging fraudulent electronic fund transfers of Rs. 42.5 lakhs using forged debit vouchers. The Trial Court convicted both accused under Section 420 IPC relying on server logs tendered without a contemporaneous Section 65B(4) certificate. The High Court of Bombay acquitted the accused citing Arjun Panditrao Khotkar (2020) and handwriting mismatch.\nIssues: Whether electronic server logs without a mandatory Section 65B(4) certificate are admissible.\nStatute: Section 420 IPC; Section 65B(4) Indian Evidence Act, 1872.";
  document.getElementById("predictionStatutesText").value =
    "Section 420 Indian Penal Code (Cheating); Section 65B(4) Indian Evidence Act, 1872 (Admissibility of electronic records); Section 120B IPC (Criminal conspiracy).";
});

document.getElementById("predictOutcomeBtn").addEventListener("click", async () => {
  const caseText = document.getElementById("predictionCaseText").value.trim();
  const statutesText = document.getElementById("predictionStatutesText").value.trim();
  const engine = document.getElementById("predictionEngineSelect").value;
  const resultBox = document.getElementById("predictionResult");
  const button = document.getElementById("predictOutcomeBtn");
  if (caseText.length < 20) {
    resultBox.className = "prediction-result error";
    resultBox.textContent = "Enter a case summary of at least 20 characters.";
    return;
  }
  button.disabled = true;
  resultBox.className = "prediction-result muted";
  resultBox.textContent =
    engine === "base_paper_llama"
      ? "Running Base Paper Llama-3.1-8B prompt..."
      : "Running Proposed Stage B1 (CaseText + Statutes) classifier...";
  try {
    const response = await fetch("/api/predict-outcome", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ case_text: caseText, statutes_text: statutesText, engine }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Prediction failed");
    resultBox.className = `prediction-result ${data.prediction === 1 ? "accepted" : "rejected"}`;
    const probLine =
      typeof data.accepted_probability === "number"
        ? `<div class="small"><strong>P(Accepted):</strong> ${(data.accepted_probability * 100).toFixed(1)}% &nbsp;|&nbsp; <strong>P(Rejected):</strong> ${(data.rejected_probability * 100).toFixed(1)}%</div>`
        : "";
    resultBox.innerHTML = `
      <strong>Predicted outcome: ${escapeHtml(data.label)}</strong>
      ${probLine}
      <p>${escapeHtml(data.explanation || "")}</p>
      <div class="small">Method: ${escapeHtml(data.method || "NyayaRAG")}</div>
      <p class="small">${escapeHtml(data.warning)}</p>
    `;
  } catch (err) {
    resultBox.className = "prediction-result error";
    resultBox.textContent = err.message;
  } finally {
    button.disabled = false;
  }
});

function renderAssistantAnswer(data) {
  const div = document.createElement("div");
  div.className = "msg msg-assistant";

  const statusChip = data.grounded
    ? `<span class="meta-chip grounded">Grounded &bull; Top Score ${data.top_score.toFixed(2)}</span>`
    : `<span class="meta-chip ungrounded">Refusal Guard &bull; Not in Document</span>`;

  const warnHtml = data.warning
    ? `<div class="muted small" style="color:#b45309;margin-bottom:6px">${escapeHtml(data.warning)}</div>`
    : "";

  // Turn [Page X, ¶Y] into clickable citation buttons
  let htmlAnswer = escapeHtml(data.answer).replace(/\n/g, "<br/>");
  htmlAnswer = htmlAnswer.replace(
    /[【\[]Page\s+(\d+),\s*(?:¶|&para;|P|Para\.?)\s*(\d+)[】\]]/gi,
    (_, p, para) =>
      `<button type="button" class="cite-btn" data-page="${p}" data-para="${para}">[Page ${p}, &para;${para}]</button>`
  );

  const sourceButtons = (data.citations || [])
    .slice(0, 4)
    .map(
      (c) =>
        `<button type="button" class="cite-btn" data-page="${c.page}" data-para="${c.paragraph}">[Page ${c.page}, &para;${c.paragraph}] (${Math.round(c.score * 100)}%)</button>`
    )
    .join("");

  div.innerHTML = `
    <div class="msg-meta">
      ${statusChip}
      <span class="meta-chip">Engine: ${escapeHtml(data.provider_used)}</span>
    </div>
    ${warnHtml}
    <div class="msg-body">${htmlAnswer}</div>
    ${sourceButtons ? `<div class="sources-drawer"><span>Sources:</span> ${sourceButtons}</div>` : ""}
  `;

  div.querySelectorAll(".cite-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      jumpToCitation(Number(btn.dataset.page), Number(btn.dataset.para));
    });
  });

  els.chatMessages.appendChild(div);
  els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
}

function addMessage(role, html) {
  const div = document.createElement("div");
  div.className = `msg msg-${role}`;
  div.innerHTML = `<div class="msg-body">${html}</div>`;
  els.chatMessages.appendChild(div);
  els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
  return div;
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}
