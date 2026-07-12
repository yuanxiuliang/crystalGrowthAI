document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("predict-form");
  const input = document.getElementById("formula-input");
  const statusEl = document.getElementById("status");
  const resultText = document.getElementById("result-text");
  const predictButton = form ? form.querySelector('button[type="submit"]') : null;
  const PREDICT_COUNTDOWN_SECONDS = 7;

  const i18n =
    window.crystalI18n ||
    {
      getLang: () => "en",
      t: (key) => key,
      format: (template, params) => {
        let out = template;
        Object.keys(params || {}).forEach((k) => {
          out = out.replaceAll("{" + k + "}", String(params[k]));
        });
        return out;
      },
    };

  let lastPrediction = null;
  let predictTimer = null;
  let predictCountdownEndsAt = 0;
  let predictLoading = false;

  function t(key) {
    return i18n.t(key);
  }

  function fmt(template, params) {
    return i18n.format(template, params);
  }

  function highlight(value) {
    return `<span class="metric-highlight">${value}</span>`;
  }

  function escapeHtml(value) {
    return String(value == null ? "" : value)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll("\"", "&quot;")
      .replaceAll("'", "&#39;");
  }

  function setPredictButtonDisabled(disabled) {
    if (predictButton) {
      predictButton.disabled = disabled;
    }
  }

  function clearPredictTimer() {
    if (predictTimer != null) {
      clearInterval(predictTimer);
      predictTimer = null;
    }
  }

  function startPredictingStatus() {
    clearPredictTimer();
    predictLoading = true;
    predictCountdownEndsAt = Date.now() + PREDICT_COUNTDOWN_SECONDS * 1000;
    setPredictButtonDisabled(true);
    updatePredictingStatus();
    predictTimer = window.setInterval(updatePredictingStatus, 1000);
  }

  function stopPredictingStatus() {
    clearPredictTimer();
    predictLoading = false;
    predictCountdownEndsAt = 0;
    setPredictButtonDisabled(false);
  }

  function updatePredictingStatus() {
    if (!predictLoading) return;
    const remainingSeconds = Math.ceil((predictCountdownEndsAt - Date.now()) / 1000);
    if (remainingSeconds > 0) {
      statusEl.textContent = `${t("predict.status.predicting")} ${remainingSeconds}s`;
      return;
    }
    statusEl.textContent = t("predict.status.predicting");
    clearPredictTimer();
  }

  function methodLabel(method) {
    if (method === "Flux") return i18n.getLang() === "zh" ? "助熔剂法生长" : "flux growth";
    if (method === "CVT") return i18n.getLang() === "zh" ? "化学气相传输（CVT）" : "chemical vapor transport (CVT)";
    return method || t("predict.notAvailable");
  }

  function joinNames(items) {
    const list = Array.isArray(items) ? items : [];
    if (!list.length) return t("predict.none");
    const parts = list.map((x) => escapeHtml(x && x.name)).filter(Boolean);
    return parts.join(i18n.getLang() === "zh" ? "、" : ", ");
  }

  function summarizeCounter(counter, limit = 2) {
    const entries = Array.from(counter.entries()).sort((a, b) => {
      if (b[1] !== a[1]) {
        return b[1] - a[1];
      }
      return String(a[0]).localeCompare(String(b[0]));
    });
    if (!entries.length) {
      return t("predict.none");
    }
    return entries
      .slice(0, limit)
      .map(([name, count]) => `${escapeHtml(name)}${count > 1 ? ` (${count})` : ""}`)
      .join(i18n.getLang() === "zh" ? "、" : ", ");
  }

  function summarizeRoutes(routes) {
    const stats = {
      flux: 0,
      cvt: 0,
      covered: 0,
      rawCounter: new Map(),
      additiveCounter: new Map(),
      tempMin: null,
      tempMax: null,
    };

    routes.forEach((route) => {
      const method = String(route.method || "").trim();
      if (method === "Flux") {
        stats.flux += 1;
      } else if (method === "CVT") {
        stats.cvt += 1;
      }

      if (route.element_coverage_ok) {
        stats.covered += 1;
      }

      (Array.isArray(route.raw_reactants) ? route.raw_reactants : []).forEach((item) => {
        const name = String(item && item.name ? item.name : "").trim();
        if (!name) return;
        stats.rawCounter.set(name, (stats.rawCounter.get(name) || 0) + 1);
      });

      (Array.isArray(route.adtv_reactants) ? route.adtv_reactants : []).forEach((item) => {
        const name = String(item && item.name ? item.name : "").trim();
        if (!name) return;
        stats.additiveCounter.set(name, (stats.additiveCounter.get(name) || 0) + 1);
      });

      const growth = route && route.growth && typeof route.growth === "object" ? route.growth : {};
      const tempValues = [growth.T_s, growth.T_e, growth.T_src, growth.T_crys];
      tempValues.forEach((value) => {
        const num = typeof value === "number" && Number.isFinite(value) ? value : null;
        if (num == null) return;
        stats.tempMin = stats.tempMin == null ? num : Math.min(stats.tempMin, num);
        stats.tempMax = stats.tempMax == null ? num : Math.max(stats.tempMax, num);
      });
    });

    return stats;
  }

  function buildOverviewHtml(data, routes, unknownTokens) {
    if (!routes.length) {
      return `<p class="summary summary-overview">${t("predict.summary.empty")}</p>`;
    }

    const stats = summarizeRoutes(routes);
    const total = routes.length;
    const dominantMethod = stats.flux >= stats.cvt ? "Flux" : "CVT";
    const dominantCount = Math.max(stats.flux, stats.cvt);
    const topRaw = summarizeCounter(stats.rawCounter, 2);
    const topAdditive = summarizeCounter(stats.additiveCounter, 2);
    const tempRange =
      stats.tempMin != null && stats.tempMax != null
        ? `${Number(stats.tempMin).toFixed(0)}-${Number(stats.tempMax).toFixed(0)} ${t("predict.unit.celsius")}`
        : t("predict.notAvailable");

    const lead = fmt(t("predict.summary.lead"), {
      formula: escapeHtml(data.formula),
      count: total,
      beam: data.beam_size,
    });
    const dominantSentence = dominantCount > 0
      ? fmt(t("predict.summary.dominant"), {
          dominant: highlight(escapeHtml(methodLabel(dominantMethod))),
          count: dominantCount,
          total,
        })
      : "";
    const rawSentence = topRaw === t("predict.none")
      ? ""
      : fmt(t("predict.summary.raw"), { topRaw: highlight(topRaw) });
    const additiveSentence = topAdditive === t("predict.none")
      ? ""
      : fmt(t("predict.summary.additive"), { topAdditive: highlight(topAdditive) });
    const tempSentence = fmt(t("predict.summary.temp"), { tempRange: highlight(escapeHtml(tempRange)) });
    const coverageSentence =
      stats.covered === total
        ? t("predict.summary.coverageAll")
        : fmt(t("predict.summary.coverageSome"), {
            covered: stats.covered,
            total,
          });

    const segments = [lead, dominantSentence, rawSentence, additiveSentence, tempSentence, coverageSentence]
      .filter(Boolean)
      .join(" ");

    const unknownSentence = unknownTokens.length
      ? `<p class="summary summary-warning">${fmt(t("predict.summary.unknownTokens"), { tokens: highlight(escapeHtml(unknownTokens.join(", "))) })}</p>`
      : "";

    return `<p class="summary summary-overview">${segments}</p>${unknownSentence}`;
  }

  function formatTemp(route) {
    const g = route.growth || {};
    if (route.method === "Flux") {
      const ts = g.T_s != null ? `${Number(g.T_s).toFixed(0)} ${t("predict.unit.celsius")}` : t("predict.notAvailable");
      const te = g.T_e != null ? `${Number(g.T_e).toFixed(0)} ${t("predict.unit.celsius")}` : t("predict.notAvailable");
      return fmt(t("predict.temp.flux"), { ts, te });
    }
    const tSrc = g.T_src != null ? `${Number(g.T_src).toFixed(0)} ${t("predict.unit.celsius")}` : t("predict.notAvailable");
    const tCrys = g.T_crys != null ? `${Number(g.T_crys).toFixed(0)} ${t("predict.unit.celsius")}` : t("predict.notAvailable");
    return fmt(t("predict.temp.cvt"), { tSrc, tCrys });
  }

  function formatDuration(route) {
    const g = route.growth || {};
    if (g.dur == null) return t("predict.notAvailable");
    return `${Number(g.dur).toFixed(0)} ${t("predict.unit.hours")}`;
  }

  function renderPrediction(data) {
    const routes = Array.isArray(data.routes) ? data.routes : [];
    const unknownTokens = Array.isArray(data.unknown_formula_tokens) ? data.unknown_formula_tokens : [];

    const summaryHtml = buildOverviewHtml(data, routes, unknownTokens);

    const routeCards = routes
      .map((route) => {
        const rawText = joinNames(route.raw_reactants);
        const adtvText = joinNames(route.adtv_reactants);
        const additiveKey = route.method === "Flux" ? "predict.route.fluxLabel" : "predict.route.transportLabel";
        return `
          <article class="route-card" data-route-rank="${route.rank}">
            <div class="route-grid">
              <div class="route-key">${t("predict.route.method")}</div>
              <div class="route-val">${methodLabel(route.method)}</div>
              <div class="route-key">${t("predict.route.raw")}</div>
              <div class="route-val">${rawText}</div>
              <div class="route-key">${t(additiveKey)}</div>
              <div class="route-val">${adtvText}</div>
              <div class="route-key">${t("predict.route.temp")}</div>
              <div class="route-val">${formatTemp(route)}</div>
              <div class="route-key">${t("predict.route.duration")}</div>
              <div class="route-val">${formatDuration(route)}</div>
            </div>
          </article>
        `;
      })
      .join("");

    resultText.innerHTML = `${summaryHtml}${routeCards || `<p class="summary">${t("predict.none")}</p>`}`;
  }

  async function predict(formula) {
    if (predictLoading) return;

    startPredictingStatus();
    resultText.innerHTML = "";

    try {
      const resp = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ formula }),
      });

      if (!resp.ok) {
        const detail = await resp.json().catch(() => ({}));
        const msg = detail.detail || resp.statusText || "Unknown error";
        throw new Error(msg);
      }

      const data = await resp.json();
      lastPrediction = data;
      stopPredictingStatus();
      statusEl.textContent = "";
      renderPrediction(data);
    } catch (err) {
      console.error(err);
      stopPredictingStatus();
      statusEl.textContent = `${t("predict.status.failedPrefix")}${err.message}`;
    }
  }

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    const formula = input.value.trim();
    if (!formula) {
      statusEl.textContent = t("predict.status.empty");
      return;
    }
    predict(formula);
  });

  window.addEventListener("langchange", () => {
    if (lastPrediction) {
      renderPrediction(lastPrediction);
    }
    if (predictLoading) {
      updatePredictingStatus();
    }
  });
});
