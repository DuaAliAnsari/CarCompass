const $ = (id) => document.getElementById(id);
const CARS = [
  { make: "Toyota", model: "Corolla", year: 2016, mileage: 75000 },
  { make: "Suzuki", model: "Mehran", year: 2005, mileage: 150000 },
  { make: "Honda", model: "Civic", year: 2018, mileage: 40000 },
  { make: "Toyota", model: "Land Cruiser", year: 2012, mileage: 90000 },
];
const pkr = (n) => (n == null ? "n/a" : "PKR " + Math.round(n).toLocaleString());
const ms = (n) => (n == null ? "—" : n.toFixed(1) + " ms");

async function api(path, body, token) {
  const headers = { Accept: "application/json" };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  if (token) headers["X-Admin-Token"] = token;
  const res = await fetch(path, {
    method: body === undefined ? "GET" : "POST",
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  let data = null;
  try { data = await res.json(); } catch (e) { data = null; }
  return { status: res.status, data };
}

function paintVariant(prefix, v) {
  $(prefix + "-req").textContent = v.requests;
  $(prefix + "-lat").textContent = ms(v.avg_latency_ms);
  $(prefix + "-p95").textContent = ms(v.p95_latency_ms);
  $(prefix + "-err").textContent = (100 * v.error_rate).toFixed(1) + "%";
  $(prefix + "-mae").textContent = v.feedback_n
    ? pkr(v.mae_pkr) + " (" + v.mape_pct + "%, n=" + v.feedback_n + ")"
    : "no feedback yet";
}

async function refresh() {
  const { status, data } = await api("/canary/status").catch(() => ({ status: 0, data: null }));
  const badge = $("c-state");
  if (status !== 200 || !data) {
    badge.textContent = "Service unreachable";
    badge.className = "status bad";
    return;
  }
  const labels = {
    canary: "Canary running",
    promoted: "Promoted: candidate serves everyone",
    rolled_back: "Rolled back to stable",
    disabled: "No candidate loaded",
  };
  badge.textContent = labels[data.state] || data.state;
  badge.className = "status " + (data.state === "rolled_back" || data.state === "disabled" ? "bad" : "ok");
  $("c-weight-chip").textContent = data.weight_pct + "% to candidate";
  $("c-share").textContent = data.observed_candidate_share_pct + "%";
  $("c-share-sub").textContent = "Active weight " + data.weight_pct + "% · " + data.reason;
  const share = Math.min(100, Number(data.observed_candidate_share_pct) || 0);
  $("c-bar").style.width = share + "%";
  $("c-bar").dataset.pct = share + "%";
  $("c-name").textContent = data.candidate;
  paintVariant("s", data.stable);
  paintVariant("k", data.candidate_stats);
  $("g-gap").textContent = data.mean_divergence_pct == null ? "—" : data.mean_divergence_pct + "%";
  $("g-sub").textContent = "Shadow checks " + data.shadow_checks
    + " · limit " + (100 * data.guardrails.max_divergence).toFixed(0) + "%";
  $("g-fb").textContent = "Fallbacks to stable " + data.fallbacks;
  $("c-events").textContent = data.events
    .map((e) => new Date(e.time * 1000).toLocaleTimeString() + "  " + e.event + "  " + e.detail)
    .join("\n") || "No events yet";
  $("c-raw").textContent = JSON.stringify(data, null, 2);
}

$("send-btn").addEventListener("click", async () => {
  const btn = $("send-btn");
  btn.disabled = true;
  let cand = 0;
  for (let i = 0; i < 20; i++) {
    const car = CARS[i % CARS.length];
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Client-Id": "web-" + Math.random() },
      body: JSON.stringify(car),
    }).catch(() => null);
    if (res && res.headers.get("X-Canary-Variant") === "candidate") cand++;
  }
  $("send-note").textContent = "Sent 20 calls: " + cand + " answered by the candidate, " + (20 - cand) + " by stable.";
  btn.disabled = false;
  refresh();
});

document.querySelectorAll("[data-act]").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const act = btn.getAttribute("data-act");
    const body = act === "weight" ? { weight: Number($("w-in").value) } : {};
    const { status, data } = await api("/canary/" + act, body, $("tok").value);
    $("act-note").textContent = status === 200
      ? "Done: " + act
      : act + " failed (" + status + "): " + ((data && data.detail) || "error");
    refresh();
  });
});

refresh();
setInterval(refresh, 3000);
