// Shows the chosen photo before it is sent, and lets people drop a file on the box.
const input = document.getElementById("photo");
const drop = document.getElementById("drop");
const preview = document.getElementById("preview");
const prompt = document.getElementById("prompt");
const chosen = document.getElementById("chosen");
const go = document.getElementById("go");

input.addEventListener("change", () => {
  const file = input.files[0];
  if (!file) return;
  chosen.textContent = file.name;
  const isPhoto = file.type.startsWith("image/");
  preview.hidden = !isPhoto;
  prompt.hidden = isPhoto;
  if (isPhoto) preview.src = URL.createObjectURL(file);
});

for (const name of ["dragover", "dragleave", "drop"]) {
  drop.addEventListener(name, (event) => {
    event.preventDefault();
    drop.classList.toggle("over", name === "dragover");
  });
}
drop.addEventListener("drop", (event) => {
  if (!event.dataTransfer.files.length) return;
  input.files = event.dataTransfer.files;
  input.dispatchEvent(new Event("change"));
});

document.querySelector("form").addEventListener("submit", () => {
  go.textContent = "Sorting your photo";
});
window.addEventListener("pageshow", () => {
  go.textContent = "Sort this photo";
});
