document.addEventListener("DOMContentLoaded", () => {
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

  const MISSING_STRINGS = new Set(["", "null", "none", "nan", "n/a", "na", "-"]);
  const DATA_PATH = "/data/merged_cleaned_dedup.jsonl";

  const titleEl = document.getElementById("detail-page-title");
  const overviewEl = document.getElementById("detail-overview");
  const representativeTextEl = document.getElementById("detail-representative-text");
  const kvTableEl = document.getElementById("detail-kv-table");
  const referenceBodyEl = document.getElementById("detail-reference-body");
  const errorEl = document.getElementById("detail-error");
  const sortButtons = Array.from(document.querySelectorAll(".detail-sort-btn"));

  const NUMERIC_SORT_KEYS = new Set(["sourceIndex", "highTemp", "lowTemp", "completeness"]);

  let state = {
    formula: "",
    status: "idle", // idle | ok | missing_formula | empty | load_error
    errorMessage: "",
    candidates: [],
    references: [],
    representative: null,
    summary: null,
  };
  const sortState = {
    key: "sourceIndex",
    dir: "asc",
  };

  function t(key) {
    return i18n.t(key);
  }

  function fmt(template, params) {
    return i18n.format(template, params);
  }

  function setError(message) {
    errorEl.textContent = message || "";
  }

  function escapeHtml(value) {
    return String(value || "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll("\"", "&quot;")
      .replaceAll("'", "&#39;");
  }

  function formatFormulaWithSubscripts(formula) {
    const escaped = escapeHtml(formula);
    return escaped.replace(/(\d+(?:\.\d+)?)/g, "<sub>$1</sub>");
  }

  function isMissingScalar(value) {
    if (value == null) {
      return true;
    }
    if (typeof value === "string") {
      return MISSING_STRINGS.has(value.trim().toLowerCase());
    }
    return false;
  }

  function toFiniteNumber(value) {
    if (typeof value === "number" && Number.isFinite(value)) {
      return value;
    }
    if (typeof value === "string" && value.trim() !== "") {
      const n = Number(value);
      if (Number.isFinite(n)) {
        return n;
      }
    }
    return null;
  }

  function normalizeMethod(value) {
    const text = String(value || "").trim().toLowerCase();
    if (!text) {
      return "-";
    }
    if (text.includes("cvt")) {
      return "CVT";
    }
    if (text.includes("flux")) {
      return "Flux";
    }
    return String(value || "").trim() || "-";
  }

  function extractDoi(sampleId) {
    return String(sampleId || "").split("::", 1)[0].trim();
  }

  function leafFillStats(value) {
    if (Array.isArray(value)) {
      if (value.length === 0) {
        return [0, 1];
      }
      let filled = 0;
      let total = 0;
      value.forEach((child) => {
        const [f, tCnt] = leafFillStats(child);
        filled += f;
        total += tCnt;
      });
      return [filled, total];
    }

    if (value && typeof value === "object") {
      const values = Object.values(value);
      if (values.length === 0) {
        return [0, 1];
      }
      let filled = 0;
      let total = 0;
      values.forEach((child) => {
        const [f, tCnt] = leafFillStats(child);
        filled += f;
        total += tCnt;
      });
      return [filled, total];
    }

    return isMissingScalar(value) ? [0, 1] : [1, 1];
  }

  function formatTemp(value) {
    if (value == null || Number.isNaN(value)) {
      return "-";
    }
    if (Math.abs(value - Math.round(value)) < 1e-9) {
      return String(Math.round(value));
    }
    return value.toFixed(1);
  }

  function formatTempWithUnit(value) {
    if (value == null || Number.isNaN(value)) {
      return "-";
    }
    return `${formatTemp(value)} ${t("predict.unit.celsius")}`;
  }

  function formatDuration(value) {
    if (value == null || Number.isNaN(value)) {
      return "-";
    }
    const text = Math.abs(value - Math.round(value)) < 1e-9 ? String(Math.round(value)) : value.toFixed(1);
    return `${text} ${t("predict.unit.hours")}`;
  }

  function formatCompleteness(value) {
    if (value == null || Number.isNaN(value)) {
      return "-";
    }
    return `${value.toFixed(1)}%`;
  }

  function displayMethod(method) {
    if (method === "Flux") {
      return t("detail.method.flux");
    }
    if (method === "CVT") {
      return t("detail.method.cvt");
    }
    if (!method || method === "-") {
      return t("detail.method.unknown");
    }
    return method;
  }

  function summarizeAdditives(additives) {
    if (!additives || additives.length === 0) {
      return "-";
    }
    if (additives.length === 1) {
      return additives[0];
    }
    return `${additives[0]} (+${additives.length - 1})`;
  }

  function choosePrimaryAdditive(additiveEntries) {
    if (!Array.isArray(additiveEntries) || additiveEntries.length === 0) {
      return "-";
    }
    const bestByName = new Map();
    additiveEntries.forEach((item) => {
      const prev = bestByName.get(item.name);
      if (!prev) {
        bestByName.set(item.name, item);
        return;
      }
      const prevHasRatio = prev.ratio != null;
      const curHasRatio = item.ratio != null;
      if (curHasRatio && !prevHasRatio) {
        bestByName.set(item.name, item);
        return;
      }
      if (curHasRatio && prevHasRatio && item.ratio > prev.ratio) {
        bestByName.set(item.name, item);
      }
    });

    const candidates = Array.from(bestByName.values());
    candidates.sort((a, b) => {
      const aHasRatio = a.ratio != null ? 1 : 0;
      const bHasRatio = b.ratio != null ? 1 : 0;
      if (aHasRatio !== bHasRatio) {
        return bHasRatio - aHasRatio;
      }
      const aRatio = a.ratio == null ? -1 : a.ratio;
      const bRatio = b.ratio == null ? -1 : b.ratio;
      if (aRatio !== bRatio) {
        return bRatio - aRatio;
      }
      return a.index - b.index;
    });
    return candidates[0].name;
  }

  function buildCandidate(row) {
    const sampleId = String(row.sample_id || "").trim();
    const formula = String(row.formula || "").trim();
    const doi = extractDoi(sampleId);
    const method = normalizeMethod(row.method);

    const growth = row && typeof row.growth === "object" && row.growth ? row.growth : {};
    const tS = toFiniteNumber(growth.T_s);
    const tE = toFiniteNumber(growth.T_e);
    const tSrc = toFiniteNumber(growth.T_src);
    const tCrys = toFiniteNumber(growth.T_crys);
    const duration = toFiniteNumber(growth.dur);

    const allTemps = [tS, tE, tSrc, tCrys].filter((v) => v != null);
    const highTemp = allTemps.length > 0 ? Math.max(...allTemps) : null;
    const lowTemp = allTemps.length > 0 ? Math.min(...allTemps) : null;

    const reactants = Array.isArray(row.reactants) ? row.reactants : [];
    const rawSet = new Set();
    const additiveSet = new Set();
    const additiveEntries = [];
    reactants.forEach((reactant, index) => {
      if (!reactant || typeof reactant !== "object") {
        return;
      }
      const kind = String(reactant.type || "").trim().toLowerCase();
      const name = String(reactant.n || "").trim();
      if (isMissingScalar(name)) {
        return;
      }
      if (kind === "raw") {
        rawSet.add(name);
      }
      if (kind === "adtv" || kind === "raw_adtv") {
        additiveSet.add(name);
        additiveEntries.push({
          name,
          ratio: toFiniteNumber(reactant.r),
          index,
        });
      }
    });

    const rawNames = Array.from(rawSet).sort((a, b) => a.localeCompare(b));
    const additiveNames = Array.from(additiveSet).sort((a, b) => a.localeCompare(b));
    const additivePrimary = choosePrimaryAdditive(additiveEntries);

    const hasMethod = method !== "-";
    const hasRaw = rawNames.length > 0;
    const hasAdditive = additiveNames.length > 0;
    const completenessFields = [hasMethod, hasRaw, hasAdditive, highTemp != null, lowTemp != null, duration != null];
    const filled = completenessFields.filter(Boolean).length;
    const completeness = (filled / completenessFields.length) * 100;

    const [filledLeaves, totalLeaves] = leafFillStats(row);
    const fillRatio = totalLeaves > 0 ? filledLeaves / totalLeaves : 0;

    let methodHigh = null;
    let methodLow = null;
    if (method === "Flux") {
      methodHigh = tS;
      methodLow = tE;
    } else if (method === "CVT") {
      methodHigh = tSrc;
      methodLow = tCrys;
    }

    const thermalCompleteness = (methodHigh != null ? 1 : 0) + (methodLow != null ? 1 : 0);
    const tempRange = methodHigh != null && methodLow != null ? Math.abs(methodHigh - methodLow) : -1;

    return {
      row,
      sampleId,
      formula,
      doi,
      method,
      highTemp,
      lowTemp,
      duration,
      rawNames,
      additiveNames,
      additivePrimary,
      additiveDisplay: summarizeAdditives(additiveNames),
      completeness,
      filledLeaves,
      totalLeaves,
      fillRatio,
      methodHigh,
      methodLow,
      thermalCompleteness,
      tempRange,
    };
  }

  function dominantMethod(candidates) {
    let flux = 0;
    let cvt = 0;
    candidates.forEach((c) => {
      if (c.method === "Flux") {
        flux += 1;
      } else if (c.method === "CVT") {
        cvt += 1;
      }
    });

    if (flux === 0 && cvt === 0) {
      return { method: "-", count: 0 };
    }
    if (flux >= cvt) {
      return { method: "Flux", count: flux };
    }
    return { method: "CVT", count: cvt };
  }

  function chooseRepresentative(candidates) {
    if (candidates.length === 0) {
      return null;
    }

    const dom = dominantMethod(candidates);
    let pool = candidates;
    if (dom.method !== "-") {
      const methodMatched = candidates.filter((c) => c.method === dom.method);
      if (methodMatched.length > 0) {
        pool = methodMatched;
      }
    }

    const sorted = pool.slice().sort((a, b) => {
      let diff = b.completeness - a.completeness;
      if (diff !== 0) {
        return diff;
      }
      diff = b.filledLeaves - a.filledLeaves;
      if (diff !== 0) {
        return diff;
      }
      diff = b.fillRatio - a.fillRatio;
      if (diff !== 0) {
        return diff;
      }
      diff = b.thermalCompleteness - a.thermalCompleteness;
      if (diff !== 0) {
        return diff;
      }
      diff = b.tempRange - a.tempRange;
      if (diff !== 0) {
        return diff;
      }
      const bHigh = b.highTemp == null ? -1e9 : b.highTemp;
      const aHigh = a.highTemp == null ? -1e9 : a.highTemp;
      diff = bHigh - aHigh;
      if (diff !== 0) {
        return diff;
      }
      return a.sampleId.localeCompare(b.sampleId);
    });

    return sorted[0];
  }

  function buildSummary(candidates) {
    const dois = new Set();
    const additiveCounter = new Map();
    let tMin = null;
    let tMax = null;

    candidates.forEach((c) => {
      if (c.doi) {
        dois.add(c.doi);
      }
      c.additiveNames.forEach((name) => {
        additiveCounter.set(name, (additiveCounter.get(name) || 0) + 1);
      });
      if (c.lowTemp != null) {
        tMin = tMin == null ? c.lowTemp : Math.min(tMin, c.lowTemp);
      }
      if (c.highTemp != null) {
        tMax = tMax == null ? c.highTemp : Math.max(tMax, c.highTemp);
      }
    });

    let topAdditive = "-";
    const additivePairs = Array.from(additiveCounter.entries()).sort((a, b) => {
      if (b[1] !== a[1]) {
        return b[1] - a[1];
      }
      return a[0].localeCompare(b[0]);
    });
    if (additivePairs.length > 0) {
      topAdditive = additivePairs[0][0];
    }

    const dom = dominantMethod(candidates);

    return {
      recordCount: candidates.length,
      referenceCount: dois.size,
      dominantMethod: dom.method,
      dominantCount: dom.count,
      tempMin: tMin,
      tempMax: tMax,
      topAdditive,
    };
  }

  function setReferenceEmpty(message) {
    referenceBodyEl.innerHTML = "";
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.className = "search-empty";
    td.colSpan = 9;
    td.textContent = message;
    tr.appendChild(td);
    referenceBodyEl.appendChild(tr);
  }

  function compareReferenceValues(a, b, key, dir) {
    const direction = dir === "asc" ? 1 : -1;
    if (NUMERIC_SORT_KEYS.has(key)) {
      const va = a[key];
      const vb = b[key];
      const aMissing = va == null || Number.isNaN(va);
      const bMissing = vb == null || Number.isNaN(vb);
      if (aMissing && bMissing) {
        return 0;
      }
      if (aMissing) {
        return 1;
      }
      if (bMissing) {
        return -1;
      }
      const diff = va - vb;
      return diff === 0 ? 0 : direction * (diff > 0 ? 1 : -1);
    }

    const vaRaw = String(a[key] || "").trim();
    const vbRaw = String(b[key] || "").trim();
    const aMissing = vaRaw === "" || vaRaw === "-";
    const bMissing = vbRaw === "" || vbRaw === "-";
    if (aMissing && bMissing) {
      return 0;
    }
    if (aMissing) {
      return 1;
    }
    if (bMissing) {
      return -1;
    }
    const diff = vaRaw.localeCompare(vbRaw, undefined, { sensitivity: "base" });
    return direction * diff;
  }

  function sortReferences(rows) {
    return rows.slice().sort((a, b) => {
      let diff = compareReferenceValues(a, b, sortState.key, sortState.dir);
      if (diff !== 0) {
        return diff;
      }
      diff = compareReferenceValues(a, b, "sourceIndex", "asc");
      if (diff !== 0) {
        return diff;
      }
      return compareReferenceValues(a, b, "sampleId", "asc");
    });
  }

  function renderReferenceSortHeaders() {
    sortButtons.forEach((btn) => {
      const key = btn.dataset.sortKey || "";
      const labelKey = btn.getAttribute("data-i18n") || "";
      const label = labelKey ? t(labelKey) : btn.textContent || "";
      const active = key === sortState.key;
      btn.classList.toggle("sort-btn-active", active);
      if (active) {
        btn.textContent = `${label} ${sortState.dir === "asc" ? "↑" : "↓"}`;
      } else {
        btn.textContent = label;
      }
    });
  }

  function renderTitle() {
    if (!state.formula) {
      titleEl.textContent = t("detail.h1Fallback");
      document.title = t("detail.title");
      return;
    }
    const template = t("detail.h1Template");
    titleEl.innerHTML = template.replaceAll("{formula}", formatFormulaWithSubscripts(state.formula));
    document.title = fmt(t("detail.titleTemplate"), { formula: state.formula });
  }

  function renderOverview() {
    if (state.status === "missing_formula") {
      overviewEl.textContent = t("detail.missingFormula");
      return;
    }
    if (state.status === "load_error") {
      overviewEl.textContent = fmt(t("detail.loadFailedPrefix"), { error: state.errorMessage });
      return;
    }
    if (state.status === "empty") {
      overviewEl.textContent = t("detail.empty");
      return;
    }
    if (state.status !== "ok" || !state.summary) {
      overviewEl.textContent = t("detail.loading");
      return;
    }

    const summary = state.summary;
    const tempRange =
      summary.tempMin != null && summary.tempMax != null
        ? `${formatTemp(summary.tempMin)}-${formatTemp(summary.tempMax)} ${t("predict.unit.celsius")}`
        : t("detail.notReported");

    const additiveText = summary.topAdditive === "-" ? t("detail.notReported") : summary.topAdditive;

    overviewEl.textContent = fmt(t("detail.overviewTemplate"), {
      formula: state.formula,
      records: summary.recordCount,
      references: summary.referenceCount,
      dominant: displayMethod(summary.dominantMethod),
      dominantCount: summary.dominantCount,
      tempRange,
      topAdditive: additiveText,
    });
  }

  function representativeThermalText(rep) {
    if (!rep) {
      return t("detail.notReported");
    }

    if (rep.method === "Flux") {
      if (rep.methodHigh != null && rep.methodLow != null) {
        return `${formatTemp(rep.methodHigh)} -> ${formatTemp(rep.methodLow)} ${t("predict.unit.celsius")}`;
      }
      return t("detail.notReported");
    }

    if (rep.method === "CVT") {
      if (rep.methodHigh != null && rep.methodLow != null) {
        return `${formatTemp(rep.methodHigh)} -> ${formatTemp(rep.methodLow)} ${t("predict.unit.celsius")}`;
      }
      return t("detail.notReported");
    }

    if (rep.highTemp != null && rep.lowTemp != null) {
      return `${formatTemp(rep.highTemp)} -> ${formatTemp(rep.lowTemp)} ${t("predict.unit.celsius")}`;
    }

    return t("detail.notReported");
  }

  function renderRepresentativeBlock() {
    if (state.status === "missing_formula") {
      representativeTextEl.textContent = t("detail.missingFormula");
      kvTableEl.innerHTML = "";
      return;
    }
    if (state.status === "load_error") {
      representativeTextEl.textContent = fmt(t("detail.loadFailedPrefix"), { error: state.errorMessage });
      kvTableEl.innerHTML = "";
      return;
    }
    if (state.status === "empty") {
      representativeTextEl.textContent = t("detail.empty");
      kvTableEl.innerHTML = "";
      return;
    }
    if (state.status !== "ok" || !state.representative) {
      representativeTextEl.textContent = t("detail.loading");
      kvTableEl.innerHTML = "";
      return;
    }

    const rep = state.representative;
    const refItem = state.references.find((item) => item.sampleId === rep.sampleId);
    const refIndex = refItem ? refItem.sourceIndex : 1;

    const rawText = rep.rawNames.length > 0 ? rep.rawNames.join(", ") : t("detail.notReported");
    const additiveText = rep.additivePrimary && rep.additivePrimary !== "-" ? rep.additivePrimary : t("detail.notReported");
    const durationText = rep.duration != null ? formatDuration(rep.duration) : t("detail.notReported");

    representativeTextEl.textContent = fmt(t("detail.representativeTemplate"), {
      formula: rep.formula || state.formula,
      refIndex,
      doi: rep.doi || "-",
      method: displayMethod(rep.method),
      raw: rawText,
      additive: additiveText,
      thermal: representativeThermalText(rep),
      duration: durationText,
    });

    const kvRows = [
      { key: t("predict.kv.growthMethod"), value: displayMethod(rep.method) },
      { key: t("detail.kv.doi"), value: rep.doi || "-" },
      { key: t("detail.kv.rawFeed"), value: rawText },
      { key: t("search.col.additive"), value: additiveText },
      { key: t("search.col.highTemp"), value: formatTempWithUnit(rep.highTemp) },
      { key: t("search.col.lowTemp"), value: formatTempWithUnit(rep.lowTemp) },
      { key: t("predict.kv.duration"), value: rep.duration != null ? formatDuration(rep.duration) : "-" },
      { key: t("detail.kv.completeness"), value: formatCompleteness(rep.completeness) },
    ];

    kvTableEl.innerHTML = "";
    kvRows.forEach((item) => {
      const row = document.createElement("div");
      row.className = "kv-row";

      const key = document.createElement("span");
      key.className = "kv-key";
      key.textContent = item.key;

      const value = document.createElement("span");
      value.className = "kv-value";
      value.textContent = item.value;

      row.appendChild(key);
      row.appendChild(value);
      kvTableEl.appendChild(row);
    });
  }

  function renderReferences() {
    if (state.status === "missing_formula") {
      setReferenceEmpty(t("detail.missingFormula"));
      return;
    }
    if (state.status === "load_error") {
      setReferenceEmpty(fmt(t("detail.loadFailedPrefix"), { error: state.errorMessage }));
      return;
    }
    if (state.status === "empty") {
      setReferenceEmpty(t("detail.empty"));
      return;
    }
    if (state.status !== "ok") {
      setReferenceEmpty(t("detail.loading"));
      return;
    }

    renderReferenceSortHeaders();
    referenceBodyEl.innerHTML = "";
    const sortedRefs = sortReferences(state.references);
    sortedRefs.forEach((item) => {
      const tr = document.createElement("tr");
      if (item.doi) {
        tr.classList.add("search-row-clickable");
      }

      const cells = [
        String(item.sourceIndex),
        item.doi || "-",
        item.formula || "-",
        item.spaceGroup || "-",
        item.method || "-",
        item.additiveDisplay || "-",
        formatTemp(item.highTemp),
        formatTemp(item.lowTemp),
        formatCompleteness(item.completeness),
      ];

      cells.forEach((value) => {
        const td = document.createElement("td");
        td.textContent = value;
        tr.appendChild(td);
      });

      if (item.doi) {
        const openRef = () => {
          const url = encodeURI(`https://sci-hub.su/${item.doi}`);
          window.open(url, "_blank", "noopener,noreferrer");
        };
        tr.addEventListener("click", openRef);
      }

      referenceBodyEl.appendChild(tr);
    });
  }

  function renderAll() {
    renderTitle();
    renderOverview();
    renderRepresentativeBlock();
    renderReferences();

    if (state.status === "load_error") {
      setError(fmt(t("detail.loadFailedPrefix"), { error: state.errorMessage }));
    } else {
      setError("");
    }
  }

  function parseFormulaFromUrl() {
    const params = new URLSearchParams(window.location.search);
    return String(params.get("formula") || "").trim();
  }

  async function loadData() {
    const formula = parseFormulaFromUrl();
    state.formula = formula;

    if (!formula) {
      state.status = "missing_formula";
      renderAll();
      return;
    }

    state.status = "idle";
    renderAll();

    try {
      const response = await fetch(DATA_PATH, { cache: "no-store" });
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }

      const text = await response.text();
      const rows = [];
      text.split(/\r?\n/).forEach((line) => {
        const raw = line.trim();
        if (!raw) {
          return;
        }
        try {
          const obj = JSON.parse(raw);
          if (obj && typeof obj === "object") {
            rows.push(obj);
          }
        } catch (_err) {
          // Ignore malformed lines and continue.
        }
      });

      const matched = rows.filter((row) => String(row.formula || "").trim() === formula);
      if (matched.length === 0) {
        state.status = "empty";
        state.candidates = [];
        state.references = [];
        state.representative = null;
        state.summary = null;
        renderAll();
        return;
      }

      const candidates = matched.map((row) => buildCandidate(row));
      const references = candidates.slice().sort((a, b) => {
        const doiCmp = (a.doi || "").localeCompare(b.doi || "");
        if (doiCmp !== 0) {
          return doiCmp;
        }
        return (a.sampleId || "").localeCompare(b.sampleId || "");
      }).map((item, idx) => ({
        ...item,
        sourceIndex: idx + 1,
        spaceGroup: "-",
      }));

      state.status = "ok";
      state.candidates = candidates;
      state.references = references;
      state.representative = chooseRepresentative(candidates);
      state.summary = buildSummary(candidates);
      renderAll();
    } catch (err) {
      state.status = "load_error";
      state.errorMessage = err && err.message ? err.message : "unknown error";
      renderAll();
    }
  }

  window.addEventListener("langchange", () => {
    renderAll();
  });

  sortButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.dataset.sortKey || "";
      if (!key) {
        return;
      }
      if (sortState.key === key) {
        sortState.dir = sortState.dir === "asc" ? "desc" : "asc";
      } else {
        sortState.key = key;
        sortState.dir = NUMERIC_SORT_KEYS.has(key) ? "desc" : "asc";
        if (key === "sourceIndex") {
          sortState.dir = "asc";
        }
      }
      renderReferences();
    });
  });

  loadData();
});
