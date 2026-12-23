const get = (id) => document.getElementById(id);
const drop = get("drop");
const photo = get("photo");
const preview = get("preview");
const message = get("message");
const result = get("result");
let lastUpload = 0;

function percentage(value) {
  // The model is often too certain, so never show 100%.
  if (value > 0.99) return "> 99%";
  if (value < 0.01) return "< 1%";
  return `${Math.round(value * 100)}%`;
}

function element(tag, className, text = "") {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  return node;
}

function showMessage(text, isError = false) {
  message.textContent = text;
  message.classList.toggle("error", isError);
}

function showResult(prediction) {
  get("flower").textContent = prediction.flower;
  const sorted = Object.entries(prediction.probabilities)
    .sort((a, b) => b[1] - a[1]);
  get("bars").replaceChildren(...sorted.map(([name, value]) => {
    const row = document.createElement("li");
    const track = element("div", "track");
    const fill = element("div", "fill");
    fill.style.width = `${value * 100}%`;
    track.append(fill);
    row.append(
      element("span", "name", name), track,
      element("span", "value", percentage(value)),
    );
    return row;
  }));
  result.hidden = false;
}

async function classify(file) {
  // Ignore the answer for an earlier photo that arrives late.
  const upload = ++lastUpload;
  result.hidden = true;
  URL.revokeObjectURL(preview.src);
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
  get("hint").textContent = "Choose another photo";
  showMessage("Looking at your photo…");

  const body = new FormData();
  body.append("file", file);
  try {
    const response = await fetch("/predict", { method: "POST", body });
    const answer = await response.json();
    if (upload !== lastUpload) return;
    if (!response.ok) throw new Error(answer.detail);
    showMessage("");
    showResult(answer);
  } catch (error) {
    if (upload !== lastUpload) return;
    const known = error instanceof Error && error.name === "Error";
    showMessage(
      known ? error.message : "Something went wrong. Please try again.", true,
    );
  }
}

preview.addEventListener("error", () => { preview.hidden = true; });
photo.addEventListener("change", () => {
  if (photo.files.length) classify(photo.files[0]);
  photo.value = "";
});
for (const type of ["dragover", "dragleave", "drop"]) {
  drop.addEventListener(type, (event) => {
    event.preventDefault();
    drop.classList.toggle("over", type === "dragover");
  });
}
drop.addEventListener("drop", (event) => {
  if (event.dataTransfer.files.length) classify(event.dataTransfer.files[0]);
});
