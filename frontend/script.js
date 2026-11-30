"use strict";

const fileInput = document.querySelector("#fileInput");
const dropZone = document.querySelector("#dropZone");
const chooseButton = document.querySelector("#chooseButton");
const removeButton = document.querySelector("#removeButton");
const uploadPrompt = document.querySelector("#uploadPrompt");
const previewWrap = document.querySelector("#previewWrap");
const imagePreview = document.querySelector("#imagePreview");
const fileName = document.querySelector("#fileName");
const modelSelect = document.querySelector("#modelSelect");
const predictButton = document.querySelector("#predictButton");
const buttonLabel = document.querySelector("#buttonLabel");
const buttonArrow = document.querySelector("#buttonArrow");
const buttonSpinner = document.querySelector("#buttonSpinner");
const errorMessage = document.querySelector("#errorMessage");
const successMessage = document.querySelector("#successMessage");
const resultsPanel = document.querySelector(".results-panel");
const resultsContent = document.querySelector("#resultsContent");
const resultsSubtitle = document.querySelector("#resultsSubtitle");

const MAX_FILE_SIZE = 5 * 1024 * 1024;
const ALLOWED_TYPES = new Set(["image/jpeg", "image/png", "image/webp"]);
let selectedFile = null;
let previewUrl = null;
let isPredicting = false;

function showError(message) {
  errorMessage.textContent = message;
  errorMessage.hidden = false;
  successMessage.hidden = true;
}

function clearMessages() {
  errorMessage.hidden = true;
  successMessage.hidden = true;
  errorMessage.textContent = "";
  successMessage.textContent = "";
}

function getErrorMessage(error, fallback) {
  if (error instanceof TypeError && /fetch|network/i.test(error.message)) {
    return "Không kết nối được máy chủ";
  }
  return error instanceof Error ? error.message : fallback;
}

function formatFileSize(size) {
  return size < 1024 * 1024
    ? `${Math.max(1, Math.round(size / 1024))} KB`
    : `${(size / (1024 * 1024)).toFixed(1)} MB`;
}

function updatePredictButton() {
  predictButton.disabled = isPredicting || !selectedFile || !modelSelect.value;
}

function clearPreview() {
  if (previewUrl) {
    URL.revokeObjectURL(previewUrl);
    previewUrl = null;
  }
  selectedFile = null;
  fileInput.value = "";
  imagePreview.removeAttribute("src");
  fileName.textContent = "";
  previewWrap.hidden = true;
  uploadPrompt.hidden = false;
  clearMessages();
  updatePredictButton();
}

function selectFile(file) {
  if (!file) {
    return;
  }

  const extension = file.name.split(".").pop().toLowerCase();
  const extensionTypes = {
    jpg: "image/jpeg",
    jpeg: "image/jpeg",
    png: "image/png",
    webp: "image/webp",
  };
  const expectedType = extensionTypes[extension];
  if (!expectedType || (file.type && !ALLOWED_TYPES.has(file.type))) {
    clearPreview();
    showError("Định dạng ảnh chưa được hỗ trợ. Vui lòng chọn ảnh JPG, PNG hoặc WEBP.");
    return;
  }
  if (file.type && file.type !== expectedType) {
    clearPreview();
    showError("Định dạng ảnh không khớp với phần mở rộng của tệp.");
    return;
  }
  if (file.size > MAX_FILE_SIZE) {
    clearPreview();
    showError("Ảnh vượt quá giới hạn 5 MB. Vui lòng chọn ảnh nhỏ hơn.");
    return;
  }

  clearMessages();
  if (previewUrl) {
    URL.revokeObjectURL(previewUrl);
  }
  selectedFile = file;
  previewUrl = URL.createObjectURL(file);
  imagePreview.src = previewUrl;
  imagePreview.alt = `Ảnh xem trước: ${file.name}`;
  fileName.textContent = `${file.name} · ${formatFileSize(file.size)}`;
  uploadPrompt.hidden = true;
  previewWrap.hidden = false;
  updatePredictButton();
}

function showPredictions(predictions) {
  resultsContent.replaceChildren();
  const list = document.createElement("ol");
  list.className = "prediction-list";
  list.setAttribute("aria-label", "Năm dự đoán có xác suất cao nhất");

  for (const [index, prediction] of predictions.entries()) {
    const probability = Number(prediction.prob);
    if (typeof prediction.label !== "string" || !Number.isFinite(probability)) {
      throw new Error("Dữ liệu dự đoán từ máy chủ không hợp lệ.");
    }

    const percent = Math.max(0, Math.min(100, probability * 100));
    const item = document.createElement("li");
    item.className = "prediction-item";

    const rank = document.createElement("span");
    rank.className = "prediction-rank";
    rank.textContent = String(index + 1).padStart(2, "0");

    const info = document.createElement("div");
    info.className = "prediction-info";

    const label = document.createElement("span");
    label.className = "prediction-label";
    label.textContent = prediction.label;

    const track = document.createElement("div");
    track.className = "probability-track";
    track.setAttribute("role", "meter");
    track.setAttribute("aria-label", `Xác suất ${prediction.label}`);
    track.setAttribute("aria-valuemin", "0");
    track.setAttribute("aria-valuemax", "100");
    track.setAttribute("aria-valuenow", percent.toFixed(1));

    const bar = document.createElement("div");
    bar.className = "probability-bar";
    bar.style.width = `${percent}%`;
    track.append(bar);
    info.append(label, track);

    const percentage = document.createElement("span");
    percentage.className = "prediction-percent";
    percentage.textContent = `${percent.toFixed(1)}%`;

    item.append(rank, info, percentage);
    list.append(item);
  }

  resultsContent.append(list);
  resultsSubtitle.textContent = "Các giống loài được xếp theo xác suất từ cao đến thấp";
  resultsPanel.setAttribute("aria-busy", "false");
}

async function loadModels() {
  modelSelect.disabled = true;
  try {
    const response = await fetch("/models");
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "Không thể tải danh sách mô hình.");
    }
    if (!Array.isArray(data.models) || data.models.some((name) => typeof name !== "string")) {
      throw new Error("Danh sách mô hình từ máy chủ không hợp lệ.");
    }
    if (data.models.length === 0) {
      throw new Error("Hiện chưa có mô hình nào sẵn sàng.");
    }

    modelSelect.replaceChildren();
    for (const name of data.models) {
      const option = document.createElement("option");
      option.value = name;
      option.textContent = name.replaceAll("_", " ");
      modelSelect.append(option);
    }
    modelSelect.disabled = false;
    updatePredictButton();
  } catch (error) {
    modelSelect.replaceChildren(new Option("Không tải được mô hình", ""));
    showError(getErrorMessage(error, "Không thể tải danh sách mô hình."));
  }
}

async function runPrediction() {
  if (!selectedFile || !modelSelect.value || isPredicting) {
    return;
  }

  clearMessages();
  isPredicting = true;
  updatePredictButton();
  buttonLabel.textContent = "Đang phân tích ảnh…";
  buttonArrow.hidden = true;
  buttonSpinner.hidden = false;
  resultsPanel.setAttribute("aria-busy", "true");

  const formData = new FormData();
  formData.append("file", selectedFile);
  formData.append("model", modelSelect.value);

  try {
    const response = await fetch("/predict", {
      method: "POST",
      body: formData,
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "Không thể dự đoán ảnh. Vui lòng thử lại.");
    }
    if (!Array.isArray(data.predictions) || data.predictions.length === 0) {
      throw new Error("Máy chủ chưa trả về kết quả dự đoán.");
    }

    showPredictions(data.predictions);
    successMessage.textContent = `Đã phân tích xong bằng mô hình ${data.model || modelSelect.value}.`;
    successMessage.hidden = false;
  } catch (error) {
    resultsPanel.setAttribute("aria-busy", "false");
    showError(getErrorMessage(error, "Không thể kết nối đến máy chủ."));
  } finally {
    isPredicting = false;
    buttonLabel.textContent = "Dự đoán giống loài";
    buttonArrow.hidden = false;
    buttonSpinner.hidden = true;
    updatePredictButton();
  }
}

chooseButton.addEventListener("click", (event) => {
  event.stopPropagation();
  fileInput.click();
});

dropZone.addEventListener("click", (event) => {
  if (event.target !== removeButton && !event.target.closest("button")) {
    fileInput.click();
  }
});

fileInput.addEventListener("change", () => selectFile(fileInput.files[0]));
removeButton.addEventListener("click", (event) => {
  event.stopPropagation();
  clearPreview();
});

for (const eventName of ["dragenter", "dragover"]) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.add("is-dragging");
  });
}

for (const eventName of ["dragleave", "drop"]) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.remove("is-dragging");
  });
}

dropZone.addEventListener("drop", (event) => {
  selectFile(event.dataTransfer.files[0]);
});

modelSelect.addEventListener("change", () => {
  clearMessages();
  updatePredictButton();
});
predictButton.addEventListener("click", runPrediction);

loadModels();
