const askForm = document.querySelector("#ask-form");
const queryInput = document.querySelector("#query-input");
const topKInput = document.querySelector("#top-k-input");
const cacheInput = document.querySelector("#cache-input");
const clearButton = document.querySelector("#clear-button");
const reindexButton = document.querySelector("#reindex-button");
const uploadForm = document.querySelector("#upload-form");
const uploadInput = document.querySelector("#upload-input");
const uploadState = document.querySelector("#upload-state");
const responseState = document.querySelector("#response-state");
const answerText = document.querySelector("#answer-text");
const reasonText = document.querySelector("#reason-text");
const routePill = document.querySelector("#route-pill");
const latencyValue = document.querySelector("#latency-value");
const confidenceValue = document.querySelector("#confidence-value");
const cacheValue = document.querySelector("#cache-value");
const sourcesList = document.querySelector("#sources-list");
const stepsList = document.querySelector("#steps-list");
const statusWorkflow = document.querySelector("#status-workflow");
const statusKnowledge = document.querySelector("#status-knowledge");
const statusWeb = document.querySelector("#status-web");
const statusProviders = document.querySelector("#status-providers");

function setRoute(route) {
  routePill.className = "route-pill";
  if (!route) {
    routePill.classList.add("route-idle");
    routePill.textContent = "Idle";
    return;
  }
  routePill.classList.add(`route-${route}`);
  routePill.textContent = route;
}

function setLoadingState(isLoading, message) {
  document.body.classList.toggle("loading", isLoading);
  responseState.textContent = message;
}

function renderSources(sources) {
  if (!sources.length) {
    sourcesList.className = "stack-list empty-state";
    sourcesList.textContent = "No sources returned.";
    return;
  }

  sourcesList.className = "stack-list";
  sourcesList.innerHTML = sources
    .map(
      (source) => `
        <article class="stack-item">
          <header>
            <strong>${source.title}</strong>
            <span>${source.source_type}</span>
          </header>
          <p>${source.snippet}</p>
          <div class="meta-row">
            <span>score ${source.score}</span>
            <a href="${source.uri}" target="_blank" rel="noreferrer">${source.uri}</a>
          </div>
        </article>
      `,
    )
    .join("");
}

function renderSteps(steps) {
  if (!steps.length) {
    stepsList.className = "stack-list empty-state";
    stepsList.textContent = "No step traces returned.";
    return;
  }

  stepsList.className = "stack-list";
  stepsList.innerHTML = steps
    .map(
      (step) => `
        <article class="stack-item">
          <header>
            <strong>${step.name}</strong>
            <span>${step.duration_ms} ms</span>
          </header>
          <p>${step.output_preview}</p>
          <div class="meta-row">
            <span>route ${step.route}</span>
            <span>tokens ${step.total_tokens}</span>
            <span>cost $${step.estimated_cost_usd}</span>
            <span>cache ${step.cache_hit ? "hit" : "miss"}</span>
          </div>
        </article>
      `,
    )
    .join("");
}

function renderResult(payload) {
  setRoute(payload.route);
  answerText.textContent = payload.answer;
  reasonText.textContent = payload.reason;
  latencyValue.textContent = `${payload.latency_ms} ms`;
  confidenceValue.textContent = payload.confidence;
  cacheValue.textContent = payload.cache_hit ? "Hit" : "Miss";
  renderSources(payload.sources);
  renderSteps(payload.steps);
  responseState.textContent = `Completed via ${payload.workflow_backend} with trace ${payload.trace_id}.`;
}

async function loadStatus() {
  const response = await fetch("/health/details");
  const payload = await response.json();
  statusWorkflow.textContent = payload.workflow_backend;
  statusKnowledge.textContent = `${payload.knowledge_store.backend} · ${payload.knowledge_store.chunk_count} chunks`;
  statusWeb.textContent = `${payload.web_search.backend}`;
  statusProviders.textContent = [
    payload.providers.pinecone.active ? "Pinecone" : null,
    payload.providers.tavily.active ? "Tavily" : null,
    payload.providers.langfuse.active ? "Langfuse" : null,
  ]
    .filter(Boolean)
    .join(" · ") || "Demo mode";

  const uploadEnabled = Boolean(payload.features?.document_upload);
  uploadInput.disabled = !uploadEnabled;
  document.querySelector("#upload-button").disabled = !uploadEnabled;
  if (!uploadEnabled) {
    uploadState.textContent = "Document upload is unavailable until multipart support is installed.";
  }
}

async function askQuestion(event) {
  event.preventDefault();
  const query = queryInput.value.trim();
  if (!query) {
    responseState.textContent = "Enter a question first.";
    return;
  }

  setLoadingState(true, "Running router, helpers, and final writer...");
  try {
    const response = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        top_k: Number(topKInput.value || 3),
        use_cache: cacheInput.checked,
      }),
    });

    if (!response.ok) {
      throw new Error(`Request failed with ${response.status}`);
    }

    const payload = await response.json();
    renderResult(payload);
  } catch (error) {
    setRoute(null);
    answerText.textContent = "The request failed before a response was returned.";
    reasonText.textContent = String(error);
    responseState.textContent = "Request failed.";
    renderSources([]);
    renderSteps([]);
  } finally {
    setLoadingState(false, responseState.textContent);
  }
}

async function reindexKnowledgeBase() {
  setLoadingState(true, "Refreshing the knowledge index...");
  try {
    const response = await fetch("/admin/reindex", { method: "POST" });
    if (!response.ok) {
      throw new Error(`Reindex failed with ${response.status}`);
    }
    const payload = await response.json();
    responseState.textContent = `Reindexed ${payload.chunk_count} chunks in ${payload.duration_ms} ms.`;
    await loadStatus();
  } catch (error) {
    responseState.textContent = `Reindex failed: ${String(error)}`;
  } finally {
    setLoadingState(false, responseState.textContent);
  }
}

async function uploadDocument(event) {
  event.preventDefault();
  const [file] = uploadInput.files || [];
  if (!file) {
    uploadState.textContent = "Choose a document first.";
    return;
  }

  setLoadingState(true, `Uploading ${file.name} and rebuilding the index...`);
  uploadState.textContent = `Uploading ${file.name}...`;
  try {
    const formData = new FormData();
    formData.append("file", file);
    const response = await fetch("/admin/upload", {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      const errorPayload = await response.json().catch(() => ({ detail: "Upload failed." }));
      throw new Error(errorPayload.detail || `Upload failed with ${response.status}`);
    }

    const payload = await response.json();
    uploadState.textContent = `Saved ${payload.filename} and indexed ${payload.reindex.chunk_count} chunks.`;
    responseState.textContent = `Upload complete: ${payload.filename}`;
    uploadInput.value = "";
    await loadStatus();
  } catch (error) {
    uploadState.textContent = String(error);
  } finally {
    setLoadingState(false, responseState.textContent);
  }
}

askForm.addEventListener("submit", askQuestion);

clearButton.addEventListener("click", () => {
  queryInput.value = "";
  answerText.textContent = "Responses will appear here.";
  reasonText.textContent = "The router explanation will appear here.";
  latencyValue.textContent = "-";
  confidenceValue.textContent = "-";
  cacheValue.textContent = "-";
  responseState.textContent = "Ready for a question.";
  setRoute(null);
  renderSources([]);
  renderSteps([]);
});

reindexButton.addEventListener("click", reindexKnowledgeBase);
uploadForm.addEventListener("submit", uploadDocument);

document.querySelectorAll(".example-chip").forEach((button) => {
  button.addEventListener("click", () => {
    queryInput.value = button.dataset.query || "";
    queryInput.focus();
  });
});

setRoute(null);
renderSources([]);
renderSteps([]);
loadStatus().catch(() => {
  statusWorkflow.textContent = "Unavailable";
  statusKnowledge.textContent = "Unavailable";
  statusWeb.textContent = "Unavailable";
  statusProviders.textContent = "Unavailable";
});
