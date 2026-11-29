const form = document.getElementById("assessment-form");
const imageInput = document.getElementById("image-input");
const statusNode = document.getElementById("form-status");
const previewNode = document.getElementById("image-preview");
const submitButton = document.getElementById("submit-button");
let previewObjectUrls = [];

function setStatus(message, type = "") {
  statusNode.textContent = message;
  statusNode.className = `status-text ${type}`.trim();
}

function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error("Не удалось прочитать изображение."));
    reader.readAsDataURL(file);
  });
}

function clearPreview() {
  previewObjectUrls.forEach((url) => URL.revokeObjectURL(url));
  previewObjectUrls = [];
  previewNode.replaceChildren();
  previewNode.classList.remove("has-images");
}

function renderPreview(files) {
  clearPreview();
  if (!files.length) {
    previewNode.textContent = "Предпросмотр появится здесь";
    return;
  }

  const gallery = document.createElement("div");
  gallery.className = "preview-gallery";
  files.forEach((file, index) => {
    const url = URL.createObjectURL(file);
    previewObjectUrls.push(url);
    const figure = document.createElement("figure");
    const caption = document.createElement("figcaption");
    const image = document.createElement("img");
    caption.textContent = `Ракурс ${index + 1}: ${file.name}`;
    image.src = url;
    image.alt = `Предпросмотр фотографии автомобиля, ракурс ${index + 1}`;
    figure.append(caption, image);
    gallery.append(figure);
  });
  previewNode.append(gallery);
  previewNode.classList.add("has-images");
}

imageInput?.addEventListener("change", () => {
  const files = Array.from(imageInput.files || []);
  if (files.length > 4) {
    clearPreview();
    imageInput.value = "";
    setStatus("Можно загрузить не более четырёх фотографий.", "error");
    return;
  }
  if (files.some((file) => !file.type.startsWith("image/"))) {
    clearPreview();
    imageInput.value = "";
    setStatus("Выберите фотографии в формате JPG, JPEG, PNG или WEBP.", "error");
    return;
  }
  renderPreview(files);
  setStatus("");
});

form?.addEventListener("submit", async (event) => {
  event.preventDefault();
  const files = Array.from(imageInput.files || []);
  if (!files.length) {
    setStatus("Загрузите хотя бы одну фотографию автомобиля.", "error");
    return;
  }
  if (files.length > 4) {
    setStatus("Можно загрузить не более четырёх фотографий.", "error");
    return;
  }

  try {
    submitButton.disabled = true;
    form.setAttribute("aria-busy", "true");
    submitButton.textContent = "Выполняется оценка...";
    setStatus("Фотографии кодируются и отправляются на сервер...");

    const formData = new FormData(form);
    const images = await Promise.all(
      files.map(async (file) => ({
        image_base64: await fileToBase64(file),
        image_name: file.name,
      })),
    );
    const payload = {
      brand: String(formData.get("brand") || "").trim(),
      model: String(formData.get("model") || "").trim(),
      year: Number(formData.get("year")),
      mileage: Number(formData.get("mileage")),
      body_type: String(formData.get("body_type") || "").trim(),
      engine_type: String(formData.get("engine_type") || "").trim(),
      transmission: String(formData.get("transmission") || "").trim(),
      region: String(formData.get("region") || "").trim(),
      engine_volume: formData.get("engine_volume") ? Number(formData.get("engine_volume")) : null,
      drivetrain: String(formData.get("drivetrain") || "").trim() || null,
      owners_count: formData.get("owners_count") ? Number(formData.get("owners_count")) : null,
      trim_level: String(formData.get("trim_level") || "").trim() || null,
      images,
    };

    const response = await fetch("/assessment", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "Сервер не смог выполнить оценку.");
    }

    setStatus("Оценка готова, открываю результат...", "success");
    window.location.href = data.result_url;
  } catch (error) {
    const message = error instanceof Error ? error.message : "Неизвестная ошибка.";
    setStatus(message, "error");
  } finally {
    submitButton.disabled = false;
    submitButton.textContent = "Получить оценку →";
    form.removeAttribute("aria-busy");
  }
});
