/* Canary dashboard: poll /canary/status and drive the release controls. */
(function () {
  const CARS = [
    { make: "Toyota", model: "Corolla", year: 2016, mileage: 75000 },
    { make: "Suzuki", model: "Mehran", year: 2005, mileage: 150000 },
    { make: "Honda", model: "Civic", year: 2018, mileage: 40000 },
    { make: "Toyota", model: "Land Cruiser", year: 2012, mileage: 90000 },
  ];

  function el(id) {
    return document.getElementById(id);
  }

  function setText(id, value) {
    const node = el(id);
    if (node) node.textContent = value == null ? "—" : String(value);
  }

  function pkr(n) {
    return n == null ? "n/a" : "PKR " + Math.round(n).toLocaleString();
  }

  function ms(n) {
    return n == null || Number.isNaN(Number(n)) ? "—" : Number(n).toFixed(1) + " ms";
  }

  function paintVariant(prefix, stats) {
    const v = stats || {};
    const rate = Number(v.error_rate) || 0;
    setText(prefix + "-req", v.requests ?? 0);
    setText(prefix + "-lat", ms(v.avg_latency_ms));
    setText(prefix + "-p95", ms(v.p95_latency_ms));
    setText(prefix + "-err", (100 * rate).toFixed(1) + "%");
    setText(
      prefix + "-mae",
      v.feedback_n
        ? pkr(v.mae_pkr) + " (" + v.mape_pct + "%, n=" + v.feedback_n + ")"
        : "no feedback yet",
    );
  }

  function withTimeout(msLimit) {
    const ctrl = new AbortController();
    const timer = setTimeout(function () { ctrl.abort(); }, msLimit);
    return { signal: ctrl.signal, clear: function () { clearTimeout(timer); } };
  }

  async function api(path, body, token) {
    const headers = { Accept: "application/json" };
    if (body !== undefined) headers["Content-Type"] = "application/json";
    if (token) headers["X-Admin-Token"] = token;
    const t = withTimeout(12000);
    try {
      const res = await fetch(path, {
        method: body === undefined ? "GET" : "POST",
        headers: headers,
        body: body === undefined ? undefined : JSON.stringify(body),
        signal: t.signal,
        cache: "no-store",
      });
      let data = null;
      try { data = await res.json(); } catch (e) { data = null; }
      return { status: res.status, data: data };
    } finally {
      t.clear();
    }
  }

  async function refresh() {
    try {
      const result = await api("/canary/status").catch(function (err) {
        return { status: 0, data: null, error: err };
      });
      const status = result.status;
      const data = result.data;
      const badge = el("c-state");
      if (!badge) return;

      if (status !== 200 || !data) {
        badge.textContent = "Service unreachable — wait for Render wake, then refresh";
        badge.className = "status bad";
        setText("c-events", "Waiting for /canary/status…");
        setText("c-raw", "Waiting for /canary/status…");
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

      setText("c-weight-chip", data.weight_pct + "% to candidate");
      setText("c-share", data.observed_candidate_share_pct + "%");
      const total = ((data.stable && data.stable.requests) || 0)
        + ((data.candidate_stats && data.candidate_stats.requests) || 0);
      setText(
        "c-share-sub",
        total === 0
          ? "Active weight " + data.weight_pct + "% · no traffic yet — click Send 20 /predict"
          : "Active weight " + data.weight_pct + "% · " + data.reason,
      );

      const share = Math.min(100, Number(data.observed_candidate_share_pct) || 0);
      const bar = el("c-bar");
      if (bar) {
        bar.style.width = share + "%";
        bar.setAttribute("data-pct", share + "%");
      }

      setText("c-name", data.candidate);
      paintVariant("s", data.stable);
      paintVariant("k", data.candidate_stats);
      setText("g-gap", data.mean_divergence_pct == null ? "—" : data.mean_divergence_pct + "%");
      const maxDiv = (data.guardrails && data.guardrails.max_divergence) || 0.35;
      setText(
        "g-sub",
        "Shadow checks " + (data.shadow_checks || 0)
          + " · limit " + (100 * maxDiv).toFixed(0) + "%",
      );
      setText("g-fb", "Fallbacks to stable " + (data.fallbacks || 0));

      const events = Array.isArray(data.events) ? data.events : [];
      setText(
        "c-events",
        events.map(function (e) {
          const t = Number(e.time);
          const when = Number.isFinite(t) ? new Date(t * 1000).toLocaleTimeString() : "?";
          return when + "  " + e.event + "  " + e.detail;
        }).join("\n") || "No events yet",
      );
      setText("c-raw", JSON.stringify(data, null, 2));
    } catch (err) {
      setText("c-state", "Dashboard error");
      setText("c-events", String(err && err.message ? err.message : err));
      setText("c-raw", String(err && err.message ? err.message : err));
    }
  }

  function bind() {
    const sendBtn = el("send-btn");
    if (sendBtn) {
      sendBtn.addEventListener("click", async function () {
        sendBtn.disabled = true;
        let cand = 0;
        for (let i = 0; i < 20; i++) {
          const car = CARS[i % CARS.length];
          try {
            const res = await fetch("/predict", {
              method: "POST",
              headers: {
                "Content-Type": "application/json",
                "X-Client-Id": "web-" + Math.random(),
              },
              body: JSON.stringify(car),
              cache: "no-store",
            });
            if (res.headers.get("X-Canary-Variant") === "candidate") cand += 1;
          } catch (e) { /* ignore single call failure */ }
        }
        setText(
          "send-note",
          "Sent 20 calls: " + cand + " answered by the candidate, " + (20 - cand) + " by stable.",
        );
        sendBtn.disabled = false;
        refresh();
      });
    }

    document.querySelectorAll("[data-act]").forEach(function (btn) {
      btn.addEventListener("click", async function () {
        const act = btn.getAttribute("data-act");
        const body = act === "weight" ? { weight: Number(el("w-in") && el("w-in").value) } : {};
        const tok = el("tok") ? el("tok").value : "";
        const result = await api("/canary/" + act, body, tok);
        setText(
          "act-note",
          result.status === 200
            ? "Done: " + act
            : act + " failed (" + result.status + "): "
              + ((result.data && result.data.detail) || "error"),
        );
        refresh();
      });
    });

    refresh();
    setInterval(refresh, 3000);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", bind);
  } else {
    bind();
  }
})();
