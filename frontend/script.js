const pageTitles = {
  upload: "Upload Notes",
  ask: "Ask Questions",
  summary: "Summarize Notes",
  exam: "Generate Exam Answers",
  short: "Generate Short Notes",
  mcq: "Generate MCQs",
  viva: "Generate Viva Questions",
};

const providerLabels = {
  gemini: "Gemini",
  openai: "OpenAI",
};

const providerKeyStorage = {
  gemini: "scholarMateGeminiApiKey",
  openai: "scholarMateOpenAiApiKey",
};

const legacyApiKeyStorage = "scholarMateApiKey";

const providerInput = document.querySelector("#providerInput");
const apiKeyInput = document.querySelector("#apiKeyInput");
const messageArea = document.querySelector("#messageArea");
const notesStatus = document.querySelector("#notesStatus");
const keyStatus = document.querySelector("#keyStatus");
const pageTitle = document.querySelector("#pageTitle");
const pdfInput = document.querySelector("#pdfInput");
const fileList = document.querySelector("#fileList");
const processButton = document.querySelector("#processButton");
const askButton = document.querySelector("#askButton");
const startPageInput = document.querySelector("#startPageInput");
const endPageInput = document.querySelector("#endPageInput");
const ocrModeInput = document.querySelector("#ocrModeInput");
const ocrEngineInput = document.querySelector("#ocrEngineInput");
const smartBackgroundInput = document.querySelector("#smartBackgroundInput");
const initialBatchInput = document.querySelector("#initialBatchInput");
const backgroundBatchInput = document.querySelector("#backgroundBatchInput");
const progressPanel = document.querySelector("#progressPanel");
const progressBar = document.querySelector("#progressBar");
const progressText = document.querySelector("#progressText");

let currentJobId = "";
let progressTimer = null;
let providerChangedByUser = false;

providerInput.value = localStorage.getItem("scholarMateProvider") || "openai";
apiKeyInput.value = loadProviderApiKey(providerInput.value);

providerInput.addEventListener("change", () => {
  providerChangedByUser = true;
  localStorage.setItem("scholarMateProvider", providerInput.value);
  apiKeyInput.value = loadProviderApiKey(providerInput.value);
  refreshStatus();
});

apiKeyInput.addEventListener("input", () => {
  localStorage.setItem(providerKeyStorage[providerInput.value], apiKeyInput.value.trim());
});

document.querySelectorAll(".nav-button").forEach((button) => {
  button.addEventListener("click", () => showPage(button.dataset.page));
});

pdfInput.addEventListener("change", renderSelectedFiles);
processButton.addEventListener("click", uploadNotes);
askButton.addEventListener("click", askQuestion);

document.querySelectorAll(".task-button").forEach((button) => {
  button.addEventListener("click", () => runStudyTask(button.dataset.task));
});

refreshStatus();

function showPage(pageName) {
  document.querySelectorAll(".nav-button").forEach((button) => {
    button.classList.toggle("active", button.dataset.page === pageName);
  });

  document.querySelectorAll(".page").forEach((page) => {
    page.classList.toggle("active", page.id === pageName);
  });

  pageTitle.textContent = pageTitles[pageName];
  clearMessage();
}

function showMessage(text, type = "success") {
  messageArea.innerHTML = `<div class="message ${type}">${escapeHtml(text)}</div>`;
}

function clearMessage() {
  messageArea.innerHTML = "";
}

function setLoading(button, isLoading, labelWhenDone) {
  button.disabled = isLoading;
  button.textContent = isLoading ? "Working..." : labelWhenDone;
}

async function requestJson(url, options = {}) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));

  if (!response.ok) {
    throw new Error(data.detail || "Something went wrong.");
  }

  return data;
}

async function refreshStatus() {
  try {
    const data = await requestJson("/api/status");

    if (!providerChangedByUser && data.providers?.openai?.has_api_key) {
      providerInput.value = "openai";
      localStorage.setItem("scholarMateProvider", "openai");
      apiKeyInput.value = loadProviderApiKey(providerInput.value);
    }

    notesStatus.textContent = data.notes_ready
      ? `Ready (${data.chunk_count} chunks)`
      : "No notes processed";
    keyStatus.textContent = data.has_api_key
      ? formatProviderStatus(data.providers)
      : "API key: paste in sidebar or add to .env";

    if (data.indexing_status) {
      renderProgress(data.indexing_status);
    }
  } catch (error) {
    notesStatus.textContent = "Status unavailable";
    keyStatus.textContent = "API key: unknown";
  }
}

function renderSelectedFiles() {
  const files = Array.from(pdfInput.files || []);

  if (!files.length) {
    fileList.innerHTML = "";
    return;
  }

  fileList.innerHTML = files
    .map((file) => `<div class="file-item">${escapeHtml(file.name)}</div>`)
    .join("");
}

async function uploadNotes() {
  const files = Array.from(pdfInput.files || []);

  if (!files.length) {
    showMessage("Please choose at least one PDF file.", "error");
    return;
  }

  const formData = new FormData();
  files.forEach((file) => formData.append("files", file));

  if (startPageInput.value.trim()) {
    formData.append("start_page", startPageInput.value.trim());
  }

  if (endPageInput.value.trim()) {
    formData.append("end_page", endPageInput.value.trim());
  }

  formData.append("ocr_mode", ocrModeInput.value);
  formData.append("ocr_engine", ocrEngineInput.value);
  formData.append("smart_background", smartBackgroundInput.checked ? "true" : "false");
  formData.append("initial_batch_size", initialBatchInput.value || "5");
  formData.append("background_batch_size", backgroundBatchInput.value || "5");

  setLoading(processButton, true, "Process uploaded notes");
  clearMessage();
  stopProgressPolling();

  try {
    const data = await requestJson("/api/upload", {
      method: "POST",
      body: formData,
    });

    showMessage(formatUploadMessage(data), "success");

    if (data.job_id) {
      currentJobId = data.job_id;
      renderProgress({
        job_id: data.job_id,
        status: "running",
        indexed_pages: data.indexed_pages,
        total_pages: data.end_page || data.total_pdf_pages,
        current_page: data.indexed_pages,
        message: "First batch is ready. Background indexing is running.",
      });
      startProgressPolling(data.job_id);
    }

    await refreshStatus();
  } catch (error) {
    showMessage(error.message, "error");
  } finally {
    setLoading(processButton, false, "Process uploaded notes");
  }
}

async function askQuestion() {
  const question = document.querySelector("#questionInput").value.trim();
  const answerOutput = document.querySelector("#answerOutput");
  const sourcesOutput = document.querySelector("#sourcesOutput");

  if (!question) {
    showMessage("Please enter a question first.", "error");
    return;
  }

  setLoading(askButton, true, "Generate answer");
  clearMessage();
  answerOutput.textContent = "Retrieving relevant chunks and generating answer...";
  sourcesOutput.innerHTML = "";

  try {
    const data = await requestJson("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        provider: providerInput.value,
        api_key: apiKeyInput.value.trim(),
      }),
    });

    answerOutput.textContent = formatAnswerWithIndexingNote(data.answer, data.indexing_status);
    renderSources(data.sources || []);
    if (data.indexing_status) {
      renderProgress(data.indexing_status);
    }
  } catch (error) {
    answerOutput.textContent = "Your answer will appear here.";
    showMessage(error.message, "error");
  } finally {
    setLoading(askButton, false, "Generate answer");
  }
}

function formatAnswerWithIndexingNote(answer, indexingStatus) {
  if (!indexingStatus) {
    return answer;
  }

  const note = indexingStatus.status === "complete"
    ? `\n\nIndexing status: complete (${indexingStatus.indexed_pages}/${indexingStatus.total_pages} pages indexed).`
    : `\n\nIndexing status: ${indexingStatus.status} (${indexingStatus.indexed_pages}/${indexingStatus.total_pages} pages indexed so far). This answer is based on currently indexed chunks.`;

  return `${answer}${note}`;
}

function formatUploadMessage(data) {
  const lines = [
    data.message,
    `Files: ${data.file_count}`,
    `Processed pages with text: ${data.page_count}`,
    `Pages read using OCR fallback: ${data.ocr_page_count}`,
    `OCR engine: ${formatOcrEngine(data.ocr_engine)}`,
    `OCR mode: ${data.ocr_mode}`,
    `Chunks stored now: ${data.chunk_count}`,
  ];

  if (data.smart_background) {
    lines.push(`Background job: ${data.job_id}`);
    lines.push(`Indexed pages so far: ${data.indexed_pages} of ${data.end_page || data.total_pdf_pages}`);
  }

  return lines.join("\n");
}

function startProgressPolling(jobId) {
  stopProgressPolling();
  progressTimer = window.setInterval(() => pollJob(jobId), 3000);
}

function stopProgressPolling() {
  if (progressTimer) {
    window.clearInterval(progressTimer);
    progressTimer = null;
  }
}

async function pollJob(jobId) {
  try {
    const data = await requestJson(`/api/jobs/${jobId}`);
    renderProgress(data);
    await refreshStatus();

    if (data.status === "complete" || data.status === "failed") {
      stopProgressPolling();
    }
  } catch (error) {
    stopProgressPolling();
    showMessage(error.message, "error");
  }
}

function renderProgress(job) {
  if (!job) {
    return;
  }

  progressPanel.classList.remove("hidden");

  const totalPages = Math.max(Number(job.total_pages || 0), 1);
  const indexedPages = Math.min(Number(job.indexed_pages || 0), totalPages);
  const percent = Math.round((indexedPages / totalPages) * 100);

  progressBar.style.width = `${percent}%`;
  progressText.textContent = `${job.status.toUpperCase()} - ${percent}% - indexed ${indexedPages} of ${totalPages} pages. ${job.message || ""}`;
}

async function runStudyTask(taskName) {
  const button = document.querySelector(`[data-task="${taskName}"]`);
  const output = document.querySelector(`#${taskName}Output`);
  const instruction = buildInstruction(taskName);

  if (!instruction) {
    return;
  }

  setLoading(button, true, button.textContent);
  clearMessage();
  output.textContent = "Generating...";

  try {
    const data = await requestJson("/api/study-task", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        task_name: pageTitles[taskName],
        instruction,
        provider: providerInput.value,
        api_key: apiKeyInput.value.trim(),
      }),
    });

    output.textContent = data.answer;
  } catch (error) {
    output.textContent = "";
    showMessage(error.message, "error");
  } finally {
    setLoading(button, false, button.dataset.originalLabel || labelForTask(taskName));
  }
}

function loadProviderApiKey(provider) {
  const providerKey = localStorage.getItem(providerKeyStorage[provider]);

  if (providerKey !== null) {
    return providerKey;
  }

  return provider === "gemini" ? localStorage.getItem(legacyApiKeyStorage) || "" : "";
}

function formatProviderStatus(providers = {}) {
  const provider = providerInput.value;
  const selectedProvider = providers[provider] || {};
  const selectedLabel = providerLabels[provider] || provider;
  const source = selectedProvider.has_api_key ? ".env loaded" : "paste key";
  const model = selectedProvider.model ? ` (${selectedProvider.model})` : "";

  return `${selectedLabel}: ${source}${model}`;
}

function buildInstruction(taskName) {
  if (taskName === "summary") {
    return "Summarize the uploaded notes using headings and bullet points.";
  }

  if (taskName === "exam") {
    const question = document.querySelector("#examQuestionInput").value.trim();
    const style = document.querySelector("#examStyleInput").value;

    if (!question) {
      showMessage("Please enter an exam question.", "error");
      return "";
    }

    return `Write an exam-oriented ${style} answer for this question: ${question}. Include introduction, main points, and conclusion.`;
  }

  if (taskName === "short") {
    const topic = document.querySelector("#shortTopicInput").value.trim();

    if (!topic) {
      showMessage("Please enter a topic for short notes.", "error");
      return "";
    }

    return `Create short notes for the topic '${topic}'. Use concise bullet points and include important definitions.`;
  }

  if (taskName === "mcq") {
    const count = document.querySelector("#mcqCountInput").value;
    return `Generate ${count} multiple-choice questions from the notes. Each MCQ must have four options, the correct answer, and a short explanation.`;
  }

  if (taskName === "viva") {
    const count = document.querySelector("#vivaCountInput").value;
    return `Generate ${count} viva questions with short answers. Focus on definitions, concepts, comparisons, and practical understanding.`;
  }

  return "";
}

function labelForTask(taskName) {
  const labels = {
    summary: "Generate summary",
    exam: "Generate exam answer",
    short: "Generate short notes",
    mcq: "Generate MCQs",
    viva: "Generate viva questions",
  };

  return labels[taskName] || "Generate";
}

function renderSources(sources) {
  const sourcesOutput = document.querySelector("#sourcesOutput");

  if (!sources.length) {
    sourcesOutput.innerHTML = "<p class=\"muted\">No source chunks returned.</p>";
    return;
  }

  sourcesOutput.innerHTML = sources
    .map((source) => {
      const label = `${source.source_file} | Page ${source.page_number} | Chunk ${source.chunk_id}`;
      let method = "PDF text";

      if (source.extraction_method === "paddle_ocr") {
        method = `PaddleOCR (${source.ocr_mode || "balanced"})`;
      }

      if (source.extraction_method === "paddle_ocr_cache") {
        method = `PaddleOCR cache (${source.ocr_mode || "balanced"})`;
      }

      if (source.extraction_method === "openai_vision_ocr") {
        method = `OpenAI Vision OCR (${source.ocr_mode || "balanced"})`;
      }

      if (source.extraction_method === "openai_vision_ocr_cache") {
        method = `OpenAI Vision OCR cache (${source.ocr_mode || "balanced"})`;
      }
      return `
        <article class="source-item">
          <strong>${escapeHtml(label)}</strong>
          <small>${escapeHtml(method)}</small>
          <p>${escapeHtml(source.text)}</p>
        </article>
      `;
    })
    .join("");
}

function formatOcrEngine(engine) {
  const labels = {
    paddle: "PaddleOCR",
    openai_vision: "OpenAI Vision",
    auto: "Auto",
  };

  return labels[engine] || engine || "PaddleOCR";
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}
