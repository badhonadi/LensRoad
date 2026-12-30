/**
 * LensRoad – AI Road Damage Assessment Dashboard
 * Frontend Controller (Vanilla JavaScript)
 */

(function () {
  "use strict";

  const HISTORY_STORAGE_KEY = "lensroad_prediction_history_v1";
  const MAX_HISTORY_ITEMS = 25;
  const MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024; // 10 MB
  const ALLOWED_TYPES = new Set(["image/jpeg", "image/jpg", "image/png"]);
  const ALLOWED_EXTENSIONS = /\.(jpe?g|png)$/i;

  const VIEW_META = {
    dashboard: {
      title: "LensRoad",
      subtitle: "AI Road Damage Assessment",
    },
    detection: {
      title: "AI Detection",
      subtitle: "Upload or capture road imagery for MobileNetV2 inference",
    },
    history: {
      title: "Prediction History",
      subtitle: "Locally stored road damage assessments",
    },
    about: {
      title: "About Project",
      subtitle: "LensRoad – Smart Civic Complaint Routing System",
    },
  };

  const state = {
    selectedModel: "MobileNetV2",
    selectedFile: null,
    previewDataUrl: null,
    cameraStream: null,
    isPredicting: false,
    lastResult: null,
    history: [],
  };

  // DOM Elements
  const sidebar = document.getElementById("sidebar");
  const sidebarBackdrop = document.getElementById("sidebar-backdrop");
  const sidebarToggleBtn = document.getElementById("sidebar-toggle-btn");
  const sidebarCloseBtn = document.getElementById("sidebar-close-btn");
  const navItems = document.querySelectorAll(".nav-item");
  const viewSections = document.querySelectorAll(".view-section");
  const pageTitle = document.getElementById("page-title");
  const pageSubtitle = document.getElementById("page-subtitle");

  const statusPill = document.getElementById("system-status-pill");
  const statusText = document.getElementById("system-status-text");
  const kpiModelStatus = document.getElementById("kpi-model-status");
  const kpiTotalScans = document.getElementById("kpi-total-scans");
  const kpiDamageDetected = document.getElementById("kpi-damage-detected");
  const historyCountBadge = document.getElementById("history-count-badge");
  const dashboardRecentList = document.getElementById("dashboard-recent-list");

  const modelCards = document.querySelectorAll(".model-card");
  const detectionError = document.getElementById("detection-error");
  const detectionErrorText = document.getElementById("detection-error-text");

  const dropZone = document.getElementById("drop-zone");
  const fileInput = document.getElementById("file-input");
  const uploadBtn = document.getElementById("upload-btn");
  const cameraOpenBtn = document.getElementById("camera-open-btn");
  const cameraPanel = document.getElementById("camera-panel");
  const cameraVideo = document.getElementById("camera-video");
  const cameraCanvas = document.getElementById("camera-canvas");
  const cameraCaptureBtn = document.getElementById("camera-capture-btn");
  const cameraCloseBtn = document.getElementById("camera-close-btn");

  const previewPanel = document.getElementById("preview-panel");
  const previewImage = document.getElementById("preview-image");
  const previewFilename = document.getElementById("preview-filename");
  const previewFilesize = document.getElementById("preview-filesize");
  const previewModelChip = document.getElementById("preview-model-chip");
  const analyzeBtn = document.getElementById("analyze-btn");
  const analyzeSpinner = document.getElementById("analyze-spinner");
  const analyzeBtnText = document.getElementById("analyze-btn-text");
  const replaceImageBtn = document.getElementById("replace-image-btn");
  const removeImageBtn = document.getElementById("remove-image-btn");
  let compareAllBtn = null;
  let compareResultsPanel = null;

  const resultPanel = document.getElementById("result-panel");
  const resultTimestamp = document.getElementById("result-timestamp");
  const resultImage = document.getElementById("result-image");
  const resultModel = document.getElementById("result-model");
  const resultStatusBadge = document.getElementById("result-status-badge");
  const resultFilename = document.getElementById("result-filename");
  const detectedClassesList = document.getElementById("detected-classes-list");
  const probabilityBars = document.getElementById("probability-bars");

  const downloadHtmlBtn = document.getElementById("download-html-btn");
  const printPdfBtn = document.getElementById("print-pdf-btn");
  const analyzeAnotherBtn = document.getElementById("analyze-another-btn");
  const clearResultBtn = document.getElementById("clear-result-btn");

  const historyList = document.getElementById("history-list");
  const historyFilter = document.getElementById("history-filter");
  const clearHistoryBtn = document.getElementById("clear-history-btn");

  // =========================================================================
  // Initialization
  // =========================================================================

  function init() {
    loadHistoryFromStorage();
    bindNavigation();
    bindModelSelection();
    bindImageInputEvents();
    bindResultActions();
    bindHistoryEvents();
    checkSystemHealth();
    renderHistoryViews();
    bindCompareAllModels();
  }

  // =========================================================================
  // Navigation & Sidebar
  // =========================================================================

  function openSidebar() {
    sidebar.classList.add("open");
    sidebarBackdrop.classList.add("open");
  }

  function closeSidebar() {
    sidebar.classList.remove("open");
    sidebarBackdrop.classList.remove("open");
  }

  function switchView(viewName) {
    if (!VIEW_META[viewName]) return;

    if (viewName !== "detection") {
      stopCameraStream();
    }

    navItems.forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === viewName);
    });

    viewSections.forEach((section) => {
      section.classList.toggle("active", section.id === `view-${viewName}`);
    });

    pageTitle.textContent = VIEW_META[viewName].title;
    pageSubtitle.textContent = VIEW_META[viewName].subtitle;
    closeSidebar();
  }

  function bindNavigation() {
    navItems.forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });

    sidebarToggleBtn.addEventListener("click", openSidebar);
    sidebarCloseBtn.addEventListener("click", closeSidebar);
    sidebarBackdrop.addEventListener("click", closeSidebar);

    document.getElementById("hero-start-btn").addEventListener("click", () => {
      switchView("detection");
    });
    document.getElementById("hero-about-btn").addEventListener("click", () => {
      switchView("about");
    });
    document.getElementById("dash-view-history-btn").addEventListener("click", () => {
      switchView("history");
    });
  }

  // =========================================================================
  // System Health Check
  // =========================================================================

  async function checkSystemHealth() {
    try {
      const response = await fetch("/api/health");
      const data = await response.json();

      if (response.ok && data.model_loaded) {
        statusPill.className = "status-pill status-online";
        statusText.textContent = "System Online · MobileNetV2 Ready";
        kpiModelStatus.textContent = "Ready";
      } else {
        statusPill.className = "status-pill status-offline";
        statusText.textContent = "Model Not Loaded";
        kpiModelStatus.textContent = "Offline";
      }
    } catch (_err) {
      statusPill.className = "status-pill status-offline";
      statusText.textContent = "Backend Unreachable";
      kpiModelStatus.textContent = "Offline";
    }
  }

  // =========================================================================
  // Model Selection
  // =========================================================================

  function bindModelSelection() {
    modelCards.forEach((card) => {
      card.addEventListener("click", () => {
        if (card.disabled || card.classList.contains("disabled")) {
          return;
        }
        modelCards.forEach((c) => {
          c.classList.remove("selected");
          c.setAttribute("aria-pressed", "false");
        });
        card.classList.add("selected");
        card.setAttribute("aria-pressed", "true");
        state.selectedModel = card.dataset.model;
        previewModelChip.textContent = `Model: ${state.selectedModel}`;
      });
    });
  }


  function bindCompareAllModels() {
    // Create Compare All Models button
    compareAllBtn = document.createElement("button");
    compareAllBtn.type = "button";
    compareAllBtn.id = "compare-all-btn";
    compareAllBtn.className = analyzeBtn.className;
    compareAllBtn.textContent = "Compare All Models";
    compareAllBtn.disabled = true;
    compareAllBtn.style.marginTop = "10px";

    analyzeBtn.insertAdjacentElement("afterend", compareAllBtn);

    // Create comparison results panel
    compareResultsPanel = document.createElement("section");
    compareResultsPanel.id = "compare-results-panel";
    compareResultsPanel.className = "hidden";
    compareResultsPanel.style.marginTop = "24px";

    resultPanel.insertAdjacentElement("afterend", compareResultsPanel);

    compareAllBtn.addEventListener("click", runCompareAllModels);
  }

  async function runCompareAllModels() {
    if (!state.selectedFile || state.isPredicting) return;

    clearError();
    state.isPredicting = true;

    analyzeBtn.disabled = true;
    compareAllBtn.disabled = true;
    replaceImageBtn.disabled = true;
    removeImageBtn.disabled = true;

    compareAllBtn.textContent = "Comparing Models...";

    try {
      const formData = new FormData();
      formData.append("image", state.selectedFile);

      const response = await fetch("/api/compare", {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok || !data.success) {
        throw new Error(data.error || `Server error: ${response.status}`);
      }

      renderComparisonResults(data);

    } catch (err) {
      showError(err.message || "Model comparison failed.");
    } finally {
      state.isPredicting = false;

      analyzeBtn.disabled = false;
      compareAllBtn.disabled = !state.selectedFile;
      replaceImageBtn.disabled = false;
      removeImageBtn.disabled = false;

      compareAllBtn.textContent = "Compare All Models";
    }
  }

  function renderComparisonResults(data) {
    compareResultsPanel.innerHTML = "";

    const heading = document.createElement("h2");
    heading.textContent = "Model Comparison Results";
    compareResultsPanel.appendChild(heading);

    const summary = document.createElement("p");
    summary.textContent =
      `${data.available_model_count} of ${data.total_model_count} models available`;
    compareResultsPanel.appendChild(summary);

    data.results.forEach((modelResult) => {
      const card = document.createElement("div");

      card.style.border = "1px solid #d1d5db";
      card.style.borderRadius = "12px";
      card.style.padding = "16px";
      card.style.marginBottom = "14px";

      const title = document.createElement("h3");
      title.textContent = modelResult.model;
      card.appendChild(title);

      const status = document.createElement("p");

      if (modelResult.status === "success") {
        status.textContent = "Available · Prediction completed";
        status.style.color = "#15803d";
      } else {
        status.textContent = "Coming Soon · Not integrated";
        status.style.color = "#b45309";
      }

      card.appendChild(status);

      if (modelResult.status === "success") {
        const detected = document.createElement("p");

        detected.textContent = modelResult.any_detected
          ? `Detected: ${modelResult.detected_classes.join(", ")}`
          : "No damage detected above threshold.";

        card.appendChild(detected);

        modelResult.predictions.forEach((prediction) => {
          const line = document.createElement("p");

          line.textContent =
            `${prediction.display_name}: ` +
            `${prediction.probability_percent.toFixed(2)}% ` +
            `(${prediction.detected ? "Detected" : "Not detected"})`;

          card.appendChild(line);
        });
      } else {
        const message = document.createElement("p");
        message.textContent = modelResult.message;
        card.appendChild(message);
      }

      compareResultsPanel.appendChild(card);
    });

    const note = document.createElement("p");
    note.textContent = data.note;
    note.style.fontSize = "13px";
    compareResultsPanel.appendChild(note);

    compareResultsPanel.classList.remove("hidden");

    compareResultsPanel.scrollIntoView({
      behavior: "smooth",
      block: "start",
    });
  }


  // =========================================================================
  // Error & Validation Helpers
  // =========================================================================

  function showError(message) {
    detectionErrorText.textContent = message;
    detectionError.classList.remove("hidden");
  }

  function clearError() {
    detectionErrorText.textContent = "";
    detectionError.classList.add("hidden");
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function validateFile(file) {
    if (!file) {
      return "No image file selected.";
    }
    const validType = ALLOWED_TYPES.has(file.type) || ALLOWED_EXTENSIONS.test(file.name);
    if (!validType) {
      return "Invalid file type. Please select a JPG, JPEG, or PNG image.";
    }
    if (file.size === 0) {
      return "The selected file is empty.";
    }
    if (file.size > MAX_FILE_SIZE_BYTES) {
      return `File is too large (${formatBytes(file.size)}). Maximum allowed size is 10 MB.`;
    }
    return null;
  }

  function handleSelectedFile(file) {
    clearError();
    const validationError = validateFile(file);
    if (validationError) {
      showError(validationError);
      return;
    }

    stopCameraStream();
    state.selectedFile = file;

    if (compareAllBtn) {
      compareAllBtn.disabled = false;
    }

    const reader = new FileReader();
    reader.onload = (event) => {
      state.previewDataUrl = event.target.result;
      previewImage.src = state.previewDataUrl;
      previewFilename.textContent = file.name;
      previewFilesize.textContent = formatBytes(file.size);
      previewModelChip.textContent = `Model: ${state.selectedModel}`;

      dropZone.classList.add("hidden");
      previewPanel.classList.remove("hidden");
    };
    reader.onerror = () => {
      showError("Failed to read the selected image file.");
    };
    reader.readAsDataURL(file);
  }

  function resetSelectedImage() {
    state.selectedFile = null;
    state.previewDataUrl = null;
    fileInput.value = "";
    previewImage.src = "";
    previewPanel.classList.add("hidden");
    dropZone.classList.remove("hidden");

    if (compareAllBtn) {
      compareAllBtn.disabled = true;
    }

    if (compareResultsPanel) {
      compareResultsPanel.classList.add("hidden");
      compareResultsPanel.innerHTML = "";
    }
  }

  // =========================================================================
  // Upload, Drag & Drop, and Camera Access
  // =========================================================================

  function bindImageInputEvents() {
    uploadBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      fileInput.click();
    });

    dropZone.addEventListener("click", (e) => {
      if (e.target === cameraOpenBtn || cameraOpenBtn.contains(e.target)) return;
      fileInput.click();
    });

    dropZone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fileInput.click();
      }
    });

    fileInput.addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) {
        handleSelectedFile(e.target.files[0]);
      }
    });

    // Drag & Drop
    ["dragenter", "dragover"].forEach((evt) => {
      dropZone.addEventListener(evt, (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropZone.classList.add("drag-over");
      });
    });

    ["dragleave", "drop"].forEach((evt) => {
      dropZone.addEventListener(evt, (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropZone.classList.remove("drag-over");
      });
    });

    dropZone.addEventListener("drop", (e) => {
      const files = e.dataTransfer && e.dataTransfer.files;
      if (files && files[0]) {
        handleSelectedFile(files[0]);
      }
    });

    // Replace & Remove
    replaceImageBtn.addEventListener("click", () => {
      fileInput.click();
    });

    removeImageBtn.addEventListener("click", () => {
      clearError();
      resetSelectedImage();
    });

    // Camera controls
    cameraOpenBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      openCamera();
    });
    cameraCloseBtn.addEventListener("click", stopCameraStream);
    cameraCaptureBtn.addEventListener("click", captureCameraPhoto);

    // Analyze button
    analyzeBtn.addEventListener("click", runPrediction);
  }

  async function openCamera() {
    clearError();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showError(
        "Camera access is not supported in this browser or requires a secure (HTTPS / localhost) connection."
      );
      return;
    }

    try {
      // Prefer rear camera on mobile devices
      state.cameraStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "environment" } },
        audio: false,
      });
    } catch (primaryErr) {
      // Fallback to any available camera
      try {
        state.cameraStream = await navigator.mediaDevices.getUserMedia({
          video: true,
          audio: false,
        });
      } catch (err) {
        const msg = mapCameraError(err || primaryErr);
        showError(msg);
        return;
      }
    }

    cameraVideo.srcObject = state.cameraStream;
    cameraPanel.classList.remove("hidden");
  }

  function mapCameraError(err) {
    if (!err) return "Unable to access the camera.";
    switch (err.name) {
      case "NotAllowedError":
      case "PermissionDeniedError":
        return "Camera permission was denied. Please allow camera access in your browser settings.";
      case "NotFoundError":
      case "DevicesNotFoundError":
        return "No camera device was found on this system.";
      case "NotReadableError":
      case "TrackStartError":
        return "Camera is currently in use by another application.";
      case "SecurityError":
        return "Camera access requires HTTPS or localhost.";
      default:
        return `Camera error: ${err.message || err.name}`;
    }
  }

  function stopCameraStream() {
    if (state.cameraStream) {
      state.cameraStream.getTracks().forEach((track) => track.stop());
      state.cameraStream = null;
    }
    cameraVideo.srcObject = null;
    cameraPanel.classList.add("hidden");
  }

  function captureCameraPhoto() {
    if (!state.cameraStream || !cameraVideo.videoWidth) {
      showError("Camera stream is not ready yet. Please wait a moment and try again.");
      return;
    }

    cameraCanvas.width = cameraVideo.videoWidth;
    cameraCanvas.height = cameraVideo.videoHeight;
    const ctx = cameraCanvas.getContext("2d");
    ctx.drawImage(cameraVideo, 0, 0, cameraCanvas.width, cameraCanvas.height);

    cameraCanvas.toBlob(
      (blob) => {
        if (!blob) {
          showError("Failed to capture photo from camera.");
          return;
        }
        const timestamp = new Date().toISOString().replace(/[:.]/g, "-");
        const capturedFile = new File([blob], `camera_road_${timestamp}.jpg`, {
          type: "image/jpeg",
        });
        stopCameraStream();
        handleSelectedFile(capturedFile);
      },
      "image/jpeg",
      0.92
    );
  }

  // =========================================================================
  // Prediction API Integration
  // =========================================================================

  function setLoadingState(loading) {
    state.isPredicting = loading;
    analyzeBtn.disabled = loading;
    replaceImageBtn.disabled = loading;
    removeImageBtn.disabled = loading;
    analyzeSpinner.classList.toggle("hidden", !loading);
    analyzeBtnText.textContent = loading ? "Analyzing Road..." : "Analyze Road";
  }

  async function runPrediction() {
    if (!state.selectedFile || state.isPredicting) return;

    clearError();
    setLoadingState(true);

    try {
      const formData = new FormData();
      formData.append("image", state.selectedFile);
      formData.append("model", state.selectedModel);

      const response = await fetch("/api/predict", {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok || !data.success) {
        throw new Error(data.error || `Server returned status ${response.status}`);
      }

      const resultRecord = {
        ...data,
        imageDataUrl: state.previewDataUrl,
        formattedDate: formatDisplayDate(data.timestamp),
      };

      state.lastResult = resultRecord;
      renderResult(resultRecord);
      await saveToHistory(resultRecord);
    } catch (err) {
      showError(err.message || "Prediction request failed. Please try again.");
    } finally {
      setLoadingState(false);
    }
  }

  function formatDisplayDate(isoString) {
    const date = isoString ? new Date(isoString) : new Date();
    return date.toLocaleString(undefined, {
      year: "numeric",
      month: "short",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  }

  // =========================================================================
  // Render Prediction Result Dashboard
  // =========================================================================

  function renderResult(record) {
    resultTimestamp.textContent = `Analyzed on ${record.formattedDate}`;
    resultImage.src = record.imageDataUrl;
    resultModel.textContent = record.model;
    resultFilename.textContent = record.filename;

    if (record.any_detected) {
      resultStatusBadge.textContent = "Damage Detected";
      resultStatusBadge.className = "badge badge-detected";
    } else {
      resultStatusBadge.textContent = "No Damage Above Threshold";
      resultStatusBadge.className = "badge badge-none";
    }

    // Detected classes summary
    detectedClassesList.innerHTML = "";
    const detectedItems = record.predictions.filter((p) => p.detected);
    if (detectedItems.length > 0) {
      detectedItems.forEach((item) => {
        const tag = document.createElement("span");
        tag.className = "detected-tag";
        tag.textContent = `${item.class_name} – ${item.probability_percent.toFixed(2)}%`;
        detectedClassesList.appendChild(tag);
      });
    } else {
      const msg = document.createElement("p");
      msg.className = "no-damage-msg";
      msg.textContent = "No road damage class detected above its threshold.";
      detectedClassesList.appendChild(msg);
    }

    // All 5 class probability bars
    probabilityBars.innerHTML = "";
    record.predictions.forEach((item) => {
      const row = document.createElement("div");
      row.className = `prob-item ${item.detected ? "is-detected" : ""}`;

      const pct = Math.min(100, Math.max(0, item.probability_percent));
      const threshPct = Math.min(100, Math.max(0, item.threshold * 100));

      row.innerHTML = `
        <div class="prob-top">
          <span class="prob-name">${escapeHtml(item.class_name)}</span>
          <span class="prob-value">${pct.toFixed(2)}%</span>
        </div>
        <div class="prob-track" title="Threshold: ${item.threshold.toFixed(2)}">
          <div class="prob-fill" style="width: ${pct.toFixed(2)}%"></div>
          <div class="prob-threshold-marker" style="left: ${threshPct.toFixed(1)}%"></div>
        </div>
        <div class="prob-bottom">
          <span>Threshold: ${item.threshold.toFixed(2)}</span>
          <span class="badge ${item.detected ? "badge-detected" : "badge-none"}">
            ${item.detected ? "DETECTED" : "Not detected"}
          </span>
        </div>
      `;
      probabilityBars.appendChild(row);
    });

    resultPanel.classList.remove("hidden");
    resultPanel.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function bindResultActions() {
    analyzeAnotherBtn.addEventListener("click", () => {
      clearError();
      resetSelectedImage();
      resultPanel.classList.add("hidden");
      dropZone.scrollIntoView({ behavior: "smooth", block: "center" });
    });

    clearResultBtn.addEventListener("click", () => {
      clearError();
      state.lastResult = null;
      resultPanel.classList.add("hidden");
      resetSelectedImage();
    });

    printPdfBtn.addEventListener("click", () => {
      window.print();
    });

    downloadHtmlBtn.addEventListener("click", () => {
      if (!state.lastResult) return;
      downloadHtmlReport(state.lastResult);
    });
  }

  function downloadHtmlReport(record) {
    const detectedHtml = record.any_detected
      ? record.predictions
        .filter((p) => p.detected)
        .map(
          (p) =>
            `<span class="tag">${escapeHtml(p.class_name)} – ${p.probability_percent.toFixed(2)}%</span>`
        )
        .join(" ")
      : `<p class="muted">No road damage class detected above its threshold.</p>`;

    const barsHtml = record.predictions
      .map(
        (p) => `
      <div class="item">
        <div class="row"><strong>${escapeHtml(p.class_name)}</strong><span>${p.probability_percent.toFixed(2)}%</span></div>
        <div class="track"><div class="fill" style="width:${p.probability_percent.toFixed(2)}%;background:${p.detected ? "#16a34a" : "#2563eb"}"></div></div>
        <div class="meta"><span>Threshold: ${p.threshold.toFixed(2)}</span><span>${p.detected ? "DETECTED" : "Not detected"}</span></div>
      </div>`
      )
      .join("");

    const htmlDoc = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>LensRoad Prediction Report - ${escapeHtml(record.filename)}</title>
<style>
  body { font-family: Arial, sans-serif; background: #f1f5f9; color: #0f172a; margin: 0; padding: 28px; }
  main { max-width: 960px; margin: 0 auto; background: #fff; border-radius: 14px; padding: 24px; border: 1px solid #e2e8f0; }
  h1 { margin: 0 0 4px; font-size: 22px; }
  .sub { color: #64748b; font-size: 13px; margin-bottom: 20px; }
  .grid { display: grid; grid-template-columns: 1fr 1.2fr; gap: 20px; }
  img { width: 100%; max-height: 360px; object-fit: contain; background: #f8fafc; border-radius: 10px; border: 1px solid #e2e8f0; }
  .tag { display: inline-block; background: #f0fdf4; color: #15803d; border: 1px solid #bbf7d0; padding: 6px 12px; border-radius: 999px; font-weight: bold; font-size: 13px; margin: 4px 6px 0 0; }
  .item { margin-bottom: 14px; }
  .row, .meta { display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 5px; }
  .meta { color: #64748b; margin-top: 4px; }
  .track { height: 10px; background: #e2e8f0; border-radius: 999px; overflow: hidden; }
  .fill { height: 100%; border-radius: 999px; }
  .note { margin-top: 18px; padding: 12px; background: #fffbeb; border: 1px solid #fde68a; border-radius: 8px; font-size: 12.5px; color: #92400e; }
  @media (max-width: 720px) { .grid { grid-template-columns: 1fr; } }
</style>
</head>
<body>
  <main>
    <h1>LensRoad – Road Damage Assessment Report</h1>
    <div class="sub">Model: ${escapeHtml(record.model)} &middot; File: ${escapeHtml(record.filename)} &middot; Date: ${escapeHtml(record.formattedDate)}</div>
    <div class="grid">
      <div><img src="${record.imageDataUrl}" alt="Road image"></div>
      <div>
        <h3>Detected Road Damage</h3>
        <div>${detectedHtml}</div>
        <h3 style="margin-top:18px;">Class Probabilities</h3>
        ${barsHtml}
      </div>
    </div>
    <div class="note"><strong>Important:</strong> These percentages represent model classification probabilities, NOT the percentage of road surface damaged. LensRoad does not perform segmentation or damaged-road area estimation.</div>
  </main>
</body>
</html>`;

    const blob = new Blob([htmlDoc], { type: "text/html;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `lensroad_report_${Date.now()}.html`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  }

  // =========================================================================
  // LocalStorage Prediction History
  // =========================================================================

  function createThumbnail(dataUrl, maxWidth = 360) {
    return new Promise((resolve) => {
      const img = new Image();
      img.onload = () => {
        const scale = Math.min(1, maxWidth / img.width);
        const canvas = document.createElement("canvas");
        canvas.width = Math.round(img.width * scale);
        canvas.height = Math.round(img.height * scale);
        const ctx = canvas.getContext("2d");
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
        resolve(canvas.toDataURL("image/jpeg", 0.78));
      };
      img.onerror = () => resolve(dataUrl);
      img.src = dataUrl;
    });
  }

  function loadHistoryFromStorage() {
    try {
      const raw = localStorage.getItem(HISTORY_STORAGE_KEY);
      state.history = raw ? JSON.parse(raw) : [];
      if (!Array.isArray(state.history)) state.history = [];
    } catch (_err) {
      state.history = [];
    }
  }

  function persistHistory() {
    try {
      localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(state.history));
    } catch (_err) {
      // If quota exceeded, trim oldest entries and retry
      state.history = state.history.slice(0, 8);
      try {
        localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(state.history));
      } catch (_ignore) {
        // Ignore if storage unavailable
      }
    }
  }

  async function saveToHistory(record) {
    const thumbUrl = await createThumbnail(record.imageDataUrl);
    const entry = {
      id: `${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
      model: record.model,
      timestamp: record.timestamp,
      formattedDate: record.formattedDate,
      filename: record.filename,
      any_detected: record.any_detected,
      detected_classes: record.detected_classes,
      predictions: record.predictions,
      imageDataUrl: thumbUrl,
    };

    state.history.unshift(entry);
    if (state.history.length > MAX_HISTORY_ITEMS) {
      state.history = state.history.slice(0, MAX_HISTORY_ITEMS);
    }

    persistHistory();
    renderHistoryViews();
  }

  function bindHistoryEvents() {
    historyFilter.addEventListener("change", renderHistoryViews);
    clearHistoryBtn.addEventListener("click", () => {
      state.history = [];
      persistHistory();
      renderHistoryViews();
    });
  }

  function renderHistoryViews() {
    const total = state.history.length;
    const detectedCount = state.history.filter((h) => h.any_detected).length;

    kpiTotalScans.textContent = String(total);
    kpiDamageDetected.textContent = String(detectedCount);
    historyCountBadge.textContent = String(total);

    // Dashboard Recent Assessments (top 4)
    dashboardRecentList.innerHTML = "";
    if (total === 0) {
      dashboardRecentList.innerHTML =
        '<p class="empty-muted">No road assessments yet. Run your first scan in AI Detection.</p>';
    } else {
      state.history.slice(0, 4).forEach((entry) => {
        const item = document.createElement("div");
        item.className = "recent-item";
        const summaryText = entry.any_detected
          ? entry.detected_classes.join(", ")
          : "No damage above threshold";
        item.innerHTML = `
          <img class="recent-thumb" src="${entry.imageDataUrl}" alt="Road thumbnail" />
          <div style="min-width:0;flex:1;">
            <div style="font-weight:600;font-size:0.88rem;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">
              ${escapeHtml(summaryText)}
            </div>
            <div style="font-size:0.76rem;color:#64748b;">
              ${escapeHtml(entry.model)} &middot; ${escapeHtml(entry.formattedDate)}
            </div>
          </div>
        `;
        item.addEventListener("click", () => openHistoryEntry(entry));
        dashboardRecentList.appendChild(item);
      });
    }

    // Full History View
    const filterVal = historyFilter.value;
    const filtered = state.history.filter((entry) => {
      if (filterVal === "detected") return entry.any_detected;
      if (filterVal === "none") return !entry.any_detected;
      return true;
    });

    historyList.innerHTML = "";
    if (filtered.length === 0) {
      historyList.innerHTML =
        '<p class="empty-muted">No matching prediction records found.</p>';
      return;
    }

    filtered.forEach((entry) => {
      const card = document.createElement("div");
      card.className = "history-card";
      const summary = entry.any_detected
        ? entry.detected_classes.join(", ")
        : "No road damage class detected above its threshold.";

      card.innerHTML = `
        <img class="history-thumb" src="${entry.imageDataUrl}" alt="${escapeHtml(entry.filename)}" />
        <div class="history-info">
          <h4>${escapeHtml(entry.filename)}</h4>
          <div class="history-meta">${escapeHtml(entry.model)} &middot; ${escapeHtml(entry.formattedDate)}</div>
          <span class="badge ${entry.any_detected ? "badge-detected" : "badge-none"}">
            ${escapeHtml(summary)}
          </span>
        </div>
        <div class="history-actions">
          <button class="btn btn-secondary btn-sm view-entry-btn" type="button">View Result</button>
          <button class="btn btn-danger-outline btn-sm delete-entry-btn" type="button">Delete</button>
        </div>
      `;

      card.querySelector(".view-entry-btn").addEventListener("click", () => {
        openHistoryEntry(entry);
      });

      card.querySelector(".delete-entry-btn").addEventListener("click", () => {
        state.history = state.history.filter((h) => h.id !== entry.id);
        persistHistory();
        renderHistoryViews();
      });

      historyList.appendChild(card);
    });
  }

  function openHistoryEntry(entry) {
    state.lastResult = entry;
    switchView("detection");
    renderResult(entry);
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  document.addEventListener("DOMContentLoaded", init);
})();
