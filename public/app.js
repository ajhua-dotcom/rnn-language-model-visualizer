import { NetworkDiagram, percent } from "./network.js";

const $ = (id) => document.getElementById(id);
const form = $("form"), prompt = $("prompt"), temperature = $("temperature"), length = $("length"), penalty = $("penalty");
const submit = $("submit"), errorBox = $("error"), output = $("tokens"), popover = $("options");
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const wide = matchMedia("(min-width: 80rem)"); // matches the layout in style.css
const REVEAL_MS = 60;

let diagram = null;
let run = null; // { data, spans, shown, settings }: the text on screen
let selected = -1;

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

// Controls

function describeTemperature(t) {
  if (t === 0) return "Always picks the likeliest token.";
  if (t <= 0.4) return "Mostly picks the likeliest tokens.";
  if (t <= 0.8) return "Picks unlikely tokens more often.";
  return "Close to random. Expect invented words.";
}

function describePenalty(p) {
  if (p === 1) return "Off. It can get stuck repeating itself.";
  if (p <= 1.2) return "Makes recent tokens less likely.";
  return "Makes recent tokens much less likely.";
}

function updateControls() {
  const t = Number(temperature.value), p = Number(penalty.value);
  $("temperature-value").textContent = t.toFixed(1);
  $("temperature-hint").textContent = describeTemperature(t);
  $("penalty-value").textContent = p === 1 ? "Off" : p.toFixed(1);
  penalty.setAttribute("aria-valuetext", $("penalty-value").textContent);
  $("penalty-hint").textContent = describePenalty(p);
  $("length-value").textContent = length.value;
}

// Probabilities and network for one generated token

function fillPopover(token) {
  const rows = token.options.map(([piece, p], i) => {
    const row = element("li", i === token.picked ? "picked" : "");
    const bar = element("span", "bar"), fill = element("i");
    fill.style.width = `${p * 100}%`;
    bar.append(fill);
    row.append(element("span", "", piece), bar, element("span", "value", percent(p)));
    return row;
  });
  const list = element("ol");
  list.append(...rows);
  popover.replaceChildren(
    element("h3", "", "Next-token probabilities"),
    list,
    element("p", "", "The picked token is blue. ▁ marks a space. Shaded text is where attention looked."),
  );
}

function placePopover(span) {
  popover.hidden = false;
  const at = span.getClientRects()[0] ?? span.getBoundingClientRect();
  const { offsetWidth: w, offsetHeight: h } = popover;
  const view = document.documentElement;
  if (wide.matches) {
    // Beside the text, so it covers neither the text nor the network.
    const text = output.getBoundingClientRect();
    popover.style.left = `${scrollX + text.right + 24}px`;
    popover.style.top = `${scrollY + Math.max(8, Math.min(text.top, view.clientHeight - h - 8))}px`;
    return;
  }
  const below = at.bottom + 8 + h <= view.clientHeight || at.top - 8 - h < 0;
  popover.style.left = `${scrollX + Math.max(8, Math.min(at.left, view.clientWidth - w - 8))}px`;
  popover.style.top = `${scrollY + (below ? at.bottom + 8 : at.top - 8 - h)}px`;
}

function clearMarks() {
  if (!run) return;
  for (const span of run.spans) {
    span.classList.remove("selected");
    span.style.backgroundColor = "";
  }
}

function showStep(index) {
  const { data, settings } = run;
  const token = data.tokens[index];
  diagram?.show(token);
  $("network-caption").textContent =
    `Token ${index + 1} of ${data.tokens.length}: "${token.options[token.picked][0]}". ` +
    `Probabilities at temperature ${settings.temperature.toFixed(1)}` +
    (settings.repetition_penalty > 1 ? `, repetition penalty ${settings.repetition_penalty.toFixed(1)}.` : ".");
}

function select(index) {
  if (!run || index === selected) return;
  clearMarks();
  selected = index;
  if (index < 0) {
    popover.hidden = true;
    if (run.shown) showStep(run.shown - 1);
    return;
  }
  const token = run.data.tokens[index], offset = run.data.prompt.length;
  const strongest = token.attention[0]?.[1] || 1;
  for (const [position, weight] of token.attention) {
    run.spans[position].style.backgroundColor = `rgb(51 140 237 / ${(0.6 * weight) / strongest})`;
  }
  const span = run.spans[offset + index];
  span.style.backgroundColor = "";
  span.classList.add("selected");
  for (const other of output.querySelectorAll('.token[tabindex="0"]')) other.tabIndex = -1;
  span.tabIndex = 0;
  showStep(index);
  fillPopover(token);
  placePopover(span);
}

const indexOf = (target) => Number(target.closest?.(".token")?.dataset.index ?? -1);

output.addEventListener("pointerover", (event) => {
  const index = indexOf(event.target);
  if (index >= 0) select(index);
});
output.addEventListener("pointerleave", (event) => {
  if (event.pointerType === "mouse") select(-1);
});
output.addEventListener("focusin", (event) => select(indexOf(event.target)));
output.addEventListener("focusout", (event) => {
  if (!output.contains(event.relatedTarget)) select(-1);
});
output.addEventListener("keydown", (event) => {
  const move = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
  if (!move || !run) return;
  event.preventDefault();
  const next = Math.max(0, Math.min(run.shown - 1, indexOf(event.target) + move));
  run.spans[run.data.prompt.length + next].focus();
});
document.addEventListener("pointerdown", (event) => {
  if (indexOf(event.target) < 0) select(-1);
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") select(-1);
});
let viewWidth = innerWidth;
addEventListener("resize", () => {
  if (innerWidth === viewWidth) return; // phones change only the height while scrolling
  viewWidth = innerWidth;
  select(-1);
});

// Running the model

async function api(path, options) {
  let response;
  try {
    response = await fetch(path, { ...options, signal: AbortSignal.timeout(60_000) });
  } catch {
    throw new Error("Couldn't reach the server. Check that it's running, then try again.");
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error ?? "Something went wrong. Try again.");
  return data;
}

// The whole result arrives at once; this steps through it so the network can be watched.
async function reveal(current) {
  const { data, spans } = current;
  spans.push(...data.prompt.map((text, i) => element("span", "given", i === 0 ? text.trimStart() : text)));
  output.replaceChildren(...spans);
  for (const [i, token] of data.tokens.entries()) {
    const span = element("span", "token", token.text || token.options[token.picked][0]);
    span.dataset.index = i;
    span.tabIndex = i === 0 ? 0 : -1;
    spans.push(span);
    output.append(span);
    current.shown = i + 1;
    if (reducedMotion.matches || document.hidden) continue;
    if (selected < 0) showStep(i);
    await new Promise((done) => setTimeout(done, REVEAL_MS));
    if (run !== current) return; // a newer run replaced this one
  }
  if (selected < 0 && data.tokens.length) showStep(data.tokens.length - 1);
  if (data.cut_off) output.append(element("span", "given", "…"));
  $("status").textContent = output.textContent;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (submit.disabled) return;
  errorBox.textContent = "";
  const text = prompt.value.trim();
  if (!text) {
    errorBox.textContent = "Write a prompt first, even just a few words.";
    prompt.focus();
    return;
  }

  submit.disabled = true;
  const settings = {
    temperature: Number(temperature.value),
    max_tokens: Number(length.value),
    repetition_penalty: Number(penalty.value),
  };
  try {
    const data = await api("api/story", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt: text, ...settings }),
    });
    select(-1);
    run = { data, settings, spans: [], shown: 0 };
    $("output-hint").textContent = "Hover over or tap a generated token, or use the arrow keys, to see what else it could have been.";
    reveal(run);
  } catch (error) {
    errorBox.textContent = error.message;
  } finally {
    submit.disabled = false;
  }
});

prompt.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) form.requestSubmit();
});

document.querySelector(".examples").addEventListener("click", (event) => {
  if (event.target.tagName !== "BUTTON") return;
  prompt.value = event.target.textContent;
  prompt.focus();
});

for (const input of [temperature, length, penalty]) input.addEventListener("input", updateControls);
updateControls();

try {
  const description = await api("api/network");
  diagram = new NetworkDiagram($("network"), description);
  const specs = { Parameters: description.parameters, Vocabulary: description.vocabulary, "Hidden units": description.sizes.hidden };
  for (const [name, value] of Object.entries(specs)) {
    $("specs").append(element("dt", "", name), element("dd", "", value.toLocaleString("en-US")));
  }
  if (run?.shown) showStep(run.shown - 1);
} catch (error) {
  $("network-caption").textContent = `The network diagram didn't load. ${error.message}`;
}
