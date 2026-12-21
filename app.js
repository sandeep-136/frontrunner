/* Frontrunner — the last few hours of Hacker News, scored.
   No framework, no build step: the pipeline publishes api/v1/*.json and this
   reads it. Everything is static, so the page has nothing to run or pay for. */

const API = "api/v1";
const state = { live: null, model: null, backtest: null, error: null, filter: "all" };

const $ = (selector, root = document) => root.querySelector(selector);
const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function ago(iso) {
  if (!iso) return "";
  const then = new Date(iso).getTime();
  if (Number.isNaN(then)) return "";
  const minutes = Math.max(0, Math.round((Date.now() - then) / 60000));
  if (minutes < 60) return `${minutes}m ago`;
  const hours = Math.round(minutes / 60);
  return hours < 24 ? `${hours}h ago` : `${Math.round(hours / 24)}d ago`;
}

function pct(p) {
  const value = (p ?? 0) * 100;
  if (value >= 10) return `${Math.round(value)}%`;
  return `${value.toFixed(1)}%`;
}

async function getJson(path) {
  const response = await fetch(`${path}?v=${Date.now()}`, { cache: "no-cache" });
  if (!response.ok) throw new Error(`${path} responded ${response.status}`);
  return response.json();
}

async function load() {
  const [live, model, backtest] = await Promise.all([
    getJson(`${API}/live.json`), getJson(`${API}/model.json`), getJson(`${API}/backtest.json`),
  ]);
  state.live = live; state.model = model; state.backtest = backtest; state.error = null;
}

/* ---------- views ---------- */

function storyRow(item) {
  const height = Math.max(4, Math.round((item.probability || 0) * 100));
  const discussion = item.discussion || `https://news.ycombinator.com/item?id=${item.id}`;
  return `<li class="story">
    <div class="pbar" title="Model score, not a probability: higher means more likely to reach ${state.live?.threshold ?? 100} points">
      <span class="p">${Math.round((item.probability || 0) * 100)}</span>
      <span class="plabel">score</span>
      <span class="track"><span class="fill" style="height:${height}%"></span></span>
    </div>
    <div>
      <h2><a href="${esc(item.url)}" target="_blank" rel="noopener">${esc(item.title)}</a></h2>
      <div class="sub">
        <span class="tag">${esc(item.domain)}</span>
        <span>${item.points} points</span>
        <span>${item.comments} comments</span>
        <span>${esc(ago(item.created_at))}</span>
        <a href="${esc(discussion)}" target="_blank" rel="noopener">discussion</a>
      </div>
    </div>
  </li>`;
}

function viewLive() {
  if (!state.live) return `<div class="empty">No scores yet. The pipeline fills this on its next run.</div>`;
  const items = state.live.items || [];
  const threshold = state.live.threshold ?? 100;
  const top = [...items].sort((a, b) => b.probability - a.probability).slice(0, 10);
  const shown = state.filter === "top" ? top : items;
  const body = shown.length
    ? `<ul class="list">${shown.map(storyRow).join("")}</ul>`
    : `<div class="empty">No scores in this window yet.</div>`;
  return `
    <h1>What will take off</h1>
    <p class="lede">${items.length} stories submitted in the last ${state.live.window_hours} hours, scored by a model trained on ${state.model?.training?.stories ?? "thousands of"} settled stories. The ten highest scores are at the top of this list.</p>
    <div class="tabs" style="margin-bottom:14px">
      <a href="#/live" data-filter="all" aria-current="${state.filter === "all" ? "page" : "false"}">All ${items.length}</a>
      <a href="#/live" data-filter="top" aria-current="${state.filter === "top" ? "page" : "false"}">Top 10</a>
    </div>
    ${body}
    <p class="note" style="margin-top:14px">The score ranks stories; it is not a probability. Read the order, not the number, and see <a href="#/model">the model</a> for what this run measured.</p>`;
}

function meanPredicted(metrics) {
  const bins = (metrics && metrics.calibration) || [];
  const n = bins.reduce((sum, b) => sum + (b.n || 0), 0);
  return n ? bins.reduce((sum, b) => sum + (b.predicted || 0) * (b.n || 0), 0) / n : null;
}

function topBin(metrics) {
  const bins = (metrics && metrics.calibration) || [];
  return bins.length ? bins[bins.length - 1] : null;
}

function calibrationChart(table) {
  if (!table || !table.length) return "";
  const max = Math.max(...table.map((row) => Math.max(row.predicted, row.observed)), 0.001);
  const cols = table.map((row) => `
    <div class="col" title="predicted ${pct(row.predicted)}, observed ${pct(row.observed)}, n=${row.n}">
      <span class="bar pred" style="height:${Math.round((row.predicted / max) * 90)}%"></span>
      <span class="bar obs" style="height:${Math.round((row.observed / max) * 90)}%"></span>
      <span class="lbl">${Math.round(row.predicted * 100)}%</span>
    </div>`).join("");
  return `<div class="cal">${cols}</div>
    <div class="legend"><span><span class="swatch" style="background:var(--cool)"></span>predicted</span>
    <span><span class="swatch" style="background:var(--hot)"></span>actually happened</span></div>`;
}

function viewModel() {
  if (!state.model) return `<div class="empty">No model yet.</div>`;
  const model = state.model;
  const metrics = model.metrics || {};
  const features = model.features || { raises: [], lowers: [] };
  const metric = (value, label) => `<div class="metric"><div class="v">${value}</div><div class="k">${label}</div></div>`;
  return `
    <h1>The model</h1>
    <p class="lede">Logistic regression over title words, the submitting domain, the author's history and the hour. Trained on ${model.training.stories} stories from ${model.window.from} to ${model.window.to}; ${model.training.hits} of them reached ${model.label.replace("reached ", "")}.</p>
    <div class="metrics">
      ${metric(metrics.roc_auc ?? "—", "ROC AUC")}
      ${metric(metrics.average_precision ?? "—", "average precision")}
      ${metric(metrics.base_rate ?? "—", "base rate")}
      ${metric(metrics.brier ?? "—", "Brier score")}
    </div>
    <div class="panel">
      <h2>What that means</h2>
      <p class="note">Average precision ${metrics.average_precision} against a base rate of ${metrics.base_rate}: a story picked at random reaches the threshold ${pct(metrics.base_rate)} of the time, and the model's top of the list does about ${(metrics.average_precision / Math.max(metrics.base_rate, 0.0001)).toFixed(1)}× better. An AUC of ${metrics.roc_auc} is a real signal and a modest one — a title, a domain and an hour are not much to go on. On this run its average prediction on held-out stories is ${meanPredicted(metrics) == null ? "not available" : `${Math.round(meanPredicted(metrics) * 100)}%`} against ${pct(metrics.base_rate)} of stories that actually reached the threshold. The score is built to rank, so read the order first and the number second.</p>
    </div>
    <div class="panel">
      <h2>Calibration on ${metrics.held_out} held-out stories</h2>
      ${calibrationChart(metrics.calibration)}
      <p class="note" style="margin-top:10px">Bars close together would mean the percentages can be trusted. ${(() => { const b = topBin(metrics); return b ? `In the top bin the model predicts about ${Math.round(b.predicted * 100)}% and ${Math.round(b.observed * 100)}% actually reached the threshold, on ${b.n} stories. One held-out window is a small sample, so read these bars as a check for this run, not a promise about the next one.` : "Each bar compares what the model predicted with what happened."; })()}</p>
    </div>
    <div class="panel features">
      <h2>What moves the score</h2>
      <div>
        <strong>Raises the odds</strong>
        <ul class="up">${features.raises.map((f) => `<li><span>${esc(f.feature)}</span><span>+${f.weight}</span></li>`).join("")}</ul>
      </div>
      <div>
        <strong>Lowers the odds</strong>
        <ul class="down">${features.lowers.map((f) => `<li><span>${esc(f.feature)}</span><span>${f.weight}</span></li>`).join("")}</ul>
      </div>
    </div>
    <div class="panel">
      <h2>How it was trained</h2>
      <dl class="kv">
        <dt>Model</dt><dd>${esc(model.model.type)}, C=${model.model.C}</dd>
        <dt>Split</dt><dd>strictly by time: older stories train, newer ones test</dd>
        <dt>Train</dt><dd>${model.training.stories} stories</dd>
        <dt>Held out</dt><dd>${model.held_out.stories} stories</dd>
        <dt>Validation AUC</dt><dd>${model.model.validation_roc_auc} (used to pick C, never the test set)</dd>
        <dt>Source</dt><dd>${esc(model.source)}</dd>
        <dt>Generated</dt><dd>${esc(model.generated_at)}</dd>
      </dl>
    </div>
    <div class="panel">
      <h2>What it cannot do</h2>
      <p class="note">It never sees early engagement, so it cannot tell that a story is climbing. It knows nothing about the content beyond the title. It was trained on one 35-day stretch, so a change in what Hacker News likes will age it. And the label is a score threshold, not a judgement about whether a story is good.</p>
    </div>`;
}

function viewBacktest() {
  if (!state.backtest || !state.backtest.days?.length) return `<div class="empty">No held-out days yet.</div>`;
  const days = state.backtest.days;
  const totals = days.reduce((acc, d) => ({
    stories: acc.stories + d.stories, hits: acc.hits + d.hits,
    called: acc.called + d.called, called_hits: acc.called_hits + d.called_hits,
  }), { stories: 0, hits: 0, called: 0, called_hits: 0 });
  const precision = totals.called ? (totals.called_hits / totals.called) : 0;
  return `
    <h1>Backtest</h1>
    <p class="lede">The newest slice of the training window, never used for fitting: ${totals.stories} stories across ${days.length} days. The model called ${totals.called} of them above 50%, and ${totals.called_hits} of those calls were right (${pct(precision)}).</p>
    <table>
      <thead><tr><th>Day</th><th>Stories</th><th>Hit</th><th>Called</th><th>Right</th></tr></thead>
      <tbody>
        ${days.map((d) => `<tr><td>${esc(d.day)}</td><td>${d.stories}</td><td>${d.hits}</td><td>${d.called}</td><td>${d.called_hits}</td></tr>`).join("")}
      </tbody>
    </table>
    <p class="note" style="margin-top:12px">A quiet day can have no calls at all, which is the model being honest rather than a gap in the data.</p>`;
}

/* ---------- routing ---------- */

function route() {
  const hash = location.hash.replace(/^#\/?/, "");
  return ["model", "backtest"].includes(hash) ? hash : "live";
}

function render() {
  const name = route();
  const main = $("#main");
  main.innerHTML = name === "model" ? viewModel() : name === "backtest" ? viewBacktest() : viewLive();
  document.querySelectorAll(".topbar .tabs a").forEach((link) => {
    if (link.dataset.route === name) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  document.querySelectorAll("[data-filter]").forEach((link) => {
    link.addEventListener("click", (event) => {
      event.preventDefault();
      state.filter = link.dataset.filter;
      render();
    });
  });
  if (state.model) {
    $("#foot-meta").textContent = `Model generated ${state.model.generated_at} · ${state.model.training.stories} training stories · AUC ${state.model.metrics.roc_auc}`;
  }
}

async function boot() {
  window.addEventListener("hashchange", render);
  render();
  try {
    await load();
  } catch (error) {
    state.error = error.message;
  }
  render();
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("sw.js").catch(() => {});
  }
}

boot();
