// The form is built from /api/meta, so ranges and defaults come from the training data.
// Inputs are sent to /api/predict as JSON; the answer fills the two result cards.

const SLIDERS = [
  { col: "driver_age", step: 1, unit: "" },
  { col: "licence_years", step: 1, unit: "" },
  { col: "vehicle_age", step: 1, unit: "" },
  { col: "Power", step: 1, unit: " hp" },
  { col: "Weight", step: 10, unit: " kg" },
];
const SELECTS = ["Type_risk", "Area", "Type_fuel", "Payment", "Second_driver"];
const EXTRA_SLIDERS = [
  { col: "Value_vehicle", step: 500, unit: " €" },
  { col: "Cylinder_capacity", step: 50, unit: " cm³" },
  { col: "N_doors", step: 1, unit: "" },
  { col: "Length", step: 0.05, unit: " m" },
];
const EXTRA_SELECTS = ["Distribution_channel"];
const MIN_DRIVING_AGE = 18;
const XGB_FACTORS_SHOWN = 6;

const $ = (id) => document.getElementById(id);
const fmt = (x, d = 3) => x.toFixed(d);
const words = (s) => (s.charAt(0).toUpperCase() + s.slice(1)).replaceAll("_", " ").replace("Half yearly", "Half-yearly");

let meta = null;
let timer = null;

function sliderField(field, spec, container) {
  const lo = Math.floor(field.min);
  const hi = Math.ceil(field.max);
  const value = Math.round(field.median / spec.step) * spec.step;
  const id = `f-${field.api_name}`;
  const wrap = document.createElement("div");
  wrap.className = "field";
  wrap.innerHTML = `
    <label for="${id}">${field.label}<output id="${id}-out"></output></label>
    <input type="range" id="${id}" name="${field.api_name}" min="${lo}" max="${hi}" step="${spec.step}" value="${value}">`;
  container.appendChild(wrap);
  const input = wrap.querySelector("input");
  const out = wrap.querySelector("output");
  const show = () => {
    const v = Number(input.value);
    out.textContent = (v >= 1000 ? v.toLocaleString("en-US") : String(+v.toFixed(2))) + spec.unit;
  };
  input.addEventListener("input", show);
  show();
}

function selectField(field, container) {
  const id = `f-${field.api_name}`;
  const wrap = document.createElement("div");
  wrap.className = "field";
  const options = Object.keys(field.options)
    .map((w) => `<option value="${w}" ${w === field.default ? "selected" : ""}>${words(w)}</option>`)
    .join("");
  wrap.innerHTML = `<label for="${id}">${field.label}</label><select id="${id}" name="${field.api_name}">${options}</select>`;
  container.appendChild(wrap);
}

function buildForm() {
  SLIDERS.forEach((s) => sliderField(meta.fields[s.col], s, $("main-fields")));
  SELECTS.forEach((c) => selectField(meta.fields[c], $("main-fields")));
  EXTRA_SLIDERS.forEach((s) => sliderField(meta.fields[s.col], s, $("extra")));
  EXTRA_SELECTS.forEach((c) => selectField(meta.fields[c], $("extra")));

  // Licence years cannot be more than age - 18 (the API checks it too).
  const age = $("f-driver_age");
  const licence = $("f-licence_years");
  const clampLicence = () => {
    const max = Math.max(0, Math.floor(Number(age.value) - MIN_DRIVING_AGE));
    licence.max = max;
    if (Number(licence.value) > max) licence.value = max;
    licence.dispatchEvent(new Event("input"));
  };
  age.addEventListener("input", clampLicence);
  clampLicence();

  const form = $("policy-form");
  form.addEventListener("submit", (e) => { e.preventDefault(); predict(); });
  form.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(predict, 250); });
}

function readPolicy() {
  const policy = {};
  for (const el of $("policy-form").elements) {
    if (!el.name) continue;
    policy[el.name] = el.type === "range" ? Number(el.value) : el.value;
  }
  return policy;
}

function factorRow(label, level, factor) {
  // Bar from the middle: right = factor above 1, left = below 1 (log scale, full at x1.5 or x1/1.5).
  const x = Math.max(-1, Math.min(1, Math.log(factor) / Math.log(1.5)));
  const width = Math.abs(x) * 50;
  const left = x >= 0 ? 50 : 50 - width;
  const color = x >= 0 ? "var(--up)" : "var(--down)";
  return `<li><span>${label} <span class="lvl">· ${level}</span></span>
    <span class="bar"><span style="left:${left}%;width:${width}%;background:${color}"></span></span>
    <span class="num">×${fmt(factor, 2)}</span></li>`;
}

function showFactors(listId, model, limit) {
  const rows = model.factors.slice(0, limit).map((f) => factorRow(f.label, f.level, f.factor));
  $(listId).innerHTML =
    `<li class="base"><span>Base frequency</span><span></span><span class="num">${fmt(model.base)}</span></li>` +
    rows.join("");
}

function showResult(prefix, model) {
  $(`${prefix}-value`).textContent = fmt(model.frequency, 4);
  const years = 1 / model.frequency;
  $(`${prefix}-sub`).textContent = `≈ 1 claim every ${years.toFixed(1)} years`;
}

async function predict() {
  const button = document.querySelector(".predict");
  button.disabled = true;
  $("status").textContent = "";
  try {
    const r = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(readPolicy()),
    });
    const body = await r.json();
    if (!r.ok) {
      const detail = Array.isArray(body.detail) ? body.detail.map((d) => d.msg).join("; ") : r.statusText;
      throw new Error(detail);
    }
    showResult("glm", body.glm);
    showResult("xgb", body.xgboost);
    const d = body.xgb_vs_glm * 100;
    $("diff").textContent = `${d >= 0 ? "+" : ""}${d.toFixed(1)}%`;
    $("warnings").innerHTML = body.warnings.map((w) => `<li>${w}</li>`).join("");
    showFactors("glm-factors", body.glm, body.glm.factors.length);
    showFactors("xgb-factors", body.xgboost, XGB_FACTORS_SHOWN);
  } catch (err) {
    $("status").textContent = `Could not get a prediction: ${err.message}`;
  } finally {
    button.disabled = false;
  }
}

function showMeta() {
  const rows = meta.data.rows.toLocaleString("en-US");
  document.querySelectorAll('[data-meta="rows"]').forEach((el) => (el.textContent = rows));
  const t = meta.test_metrics;
  $("glm-dev").textContent = fmt(t.glm.mean_deviance);
  $("xgb-dev").textContent = fmt(t.xgboost.mean_deviance);
  $("glm-gini").textContent = fmt(t.glm.gini);
  $("xgb-gini").textContent = fmt(t.xgboost.gini);
  $("facts-text").textContent =
    `Metrics come from models fitted on 80% of the ${rows} policies and tested on the other ` +
    `${t.n_test_rows.toLocaleString("en-US")}. The two models are equal within bootstrap ` +
    `uncertainty. The models on this page were then refitted on all ${rows} policies with the ` +
    `same settings. Predictions are for one full policy year.`;
}

async function init() {
  try {
    const r = await fetch("/api/meta");
    meta = await r.json();
  } catch (err) {
    $("status").textContent = "The API is not available. Please reload the page in a minute.";
    return;
  }
  showMeta();
  buildForm();
  predict();
}

init();
