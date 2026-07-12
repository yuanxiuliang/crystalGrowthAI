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

  const PERIODIC_CELLS = [
    { z: 1, s: "H", r: 1, c: 1 },
    { z: 2, s: "He", r: 1, c: 18 },
    { z: 3, s: "Li", r: 2, c: 1 },
    { z: 4, s: "Be", r: 2, c: 2 },
    { z: 5, s: "B", r: 2, c: 13 },
    { z: 6, s: "C", r: 2, c: 14 },
    { z: 7, s: "N", r: 2, c: 15 },
    { z: 8, s: "O", r: 2, c: 16 },
    { z: 9, s: "F", r: 2, c: 17 },
    { z: 10, s: "Ne", r: 2, c: 18 },
    { z: 11, s: "Na", r: 3, c: 1 },
    { z: 12, s: "Mg", r: 3, c: 2 },
    { z: 13, s: "Al", r: 3, c: 13 },
    { z: 14, s: "Si", r: 3, c: 14 },
    { z: 15, s: "P", r: 3, c: 15 },
    { z: 16, s: "S", r: 3, c: 16 },
    { z: 17, s: "Cl", r: 3, c: 17 },
    { z: 18, s: "Ar", r: 3, c: 18 },
    { z: 19, s: "K", r: 4, c: 1 },
    { z: 20, s: "Ca", r: 4, c: 2 },
    { z: 21, s: "Sc", r: 4, c: 3 },
    { z: 22, s: "Ti", r: 4, c: 4 },
    { z: 23, s: "V", r: 4, c: 5 },
    { z: 24, s: "Cr", r: 4, c: 6 },
    { z: 25, s: "Mn", r: 4, c: 7 },
    { z: 26, s: "Fe", r: 4, c: 8 },
    { z: 27, s: "Co", r: 4, c: 9 },
    { z: 28, s: "Ni", r: 4, c: 10 },
    { z: 29, s: "Cu", r: 4, c: 11 },
    { z: 30, s: "Zn", r: 4, c: 12 },
    { z: 31, s: "Ga", r: 4, c: 13 },
    { z: 32, s: "Ge", r: 4, c: 14 },
    { z: 33, s: "As", r: 4, c: 15 },
    { z: 34, s: "Se", r: 4, c: 16 },
    { z: 35, s: "Br", r: 4, c: 17 },
    { z: 36, s: "Kr", r: 4, c: 18 },
    { z: 37, s: "Rb", r: 5, c: 1 },
    { z: 38, s: "Sr", r: 5, c: 2 },
    { z: 39, s: "Y", r: 5, c: 3 },
    { z: 40, s: "Zr", r: 5, c: 4 },
    { z: 41, s: "Nb", r: 5, c: 5 },
    { z: 42, s: "Mo", r: 5, c: 6 },
    { z: 43, s: "Tc", r: 5, c: 7 },
    { z: 44, s: "Ru", r: 5, c: 8 },
    { z: 45, s: "Rh", r: 5, c: 9 },
    { z: 46, s: "Pd", r: 5, c: 10 },
    { z: 47, s: "Ag", r: 5, c: 11 },
    { z: 48, s: "Cd", r: 5, c: 12 },
    { z: 49, s: "In", r: 5, c: 13 },
    { z: 50, s: "Sn", r: 5, c: 14 },
    { z: 51, s: "Sb", r: 5, c: 15 },
    { z: 52, s: "Te", r: 5, c: 16 },
    { z: 53, s: "I", r: 5, c: 17 },
    { z: 54, s: "Xe", r: 5, c: 18 },
    { z: 55, s: "Cs", r: 6, c: 1 },
    { z: 56, s: "Ba", r: 6, c: 2 },
    { kind: "placeholder", labelTop: "57-71", labelBottom: "La-Lu", r: 6, c: 3 },
    { z: 72, s: "Hf", r: 6, c: 4 },
    { z: 73, s: "Ta", r: 6, c: 5 },
    { z: 74, s: "W", r: 6, c: 6 },
    { z: 75, s: "Re", r: 6, c: 7 },
    { z: 76, s: "Os", r: 6, c: 8 },
    { z: 77, s: "Ir", r: 6, c: 9 },
    { z: 78, s: "Pt", r: 6, c: 10 },
    { z: 79, s: "Au", r: 6, c: 11 },
    { z: 80, s: "Hg", r: 6, c: 12 },
    { z: 81, s: "Tl", r: 6, c: 13 },
    { z: 82, s: "Pb", r: 6, c: 14 },
    { z: 83, s: "Bi", r: 6, c: 15 },
    { z: 84, s: "Po", r: 6, c: 16 },
    { z: 85, s: "At", r: 6, c: 17 },
    { z: 86, s: "Rn", r: 6, c: 18 },
    { z: 87, s: "Fr", r: 7, c: 1 },
    { z: 88, s: "Ra", r: 7, c: 2 },
    { kind: "placeholder", labelTop: "89-103", labelBottom: "Ac-Lr", r: 7, c: 3 },
    { z: 104, s: "Rf", r: 7, c: 4 },
    { z: 105, s: "Db", r: 7, c: 5 },
    { z: 106, s: "Sg", r: 7, c: 6 },
    { z: 107, s: "Bh", r: 7, c: 7 },
    { z: 108, s: "Hs", r: 7, c: 8 },
    { z: 109, s: "Mt", r: 7, c: 9 },
    { z: 110, s: "Ds", r: 7, c: 10 },
    { z: 111, s: "Rg", r: 7, c: 11 },
    { z: 112, s: "Cn", r: 7, c: 12 },
    { z: 113, s: "Nh", r: 7, c: 13 },
    { z: 114, s: "Fl", r: 7, c: 14 },
    { z: 115, s: "Mc", r: 7, c: 15 },
    { z: 116, s: "Lv", r: 7, c: 16 },
    { z: 117, s: "Ts", r: 7, c: 17 },
    { z: 118, s: "Og", r: 7, c: 18 },
    { z: 57, s: "La", r: 9, c: 3 },
    { z: 58, s: "Ce", r: 9, c: 4 },
    { z: 59, s: "Pr", r: 9, c: 5 },
    { z: 60, s: "Nd", r: 9, c: 6 },
    { z: 61, s: "Pm", r: 9, c: 7 },
    { z: 62, s: "Sm", r: 9, c: 8 },
    { z: 63, s: "Eu", r: 9, c: 9 },
    { z: 64, s: "Gd", r: 9, c: 10 },
    { z: 65, s: "Tb", r: 9, c: 11 },
    { z: 66, s: "Dy", r: 9, c: 12 },
    { z: 67, s: "Ho", r: 9, c: 13 },
    { z: 68, s: "Er", r: 9, c: 14 },
    { z: 69, s: "Tm", r: 9, c: 15 },
    { z: 70, s: "Yb", r: 9, c: 16 },
    { z: 71, s: "Lu", r: 9, c: 17 },
    { z: 89, s: "Ac", r: 10, c: 3 },
    { z: 90, s: "Th", r: 10, c: 4 },
    { z: 91, s: "Pa", r: 10, c: 5 },
    { z: 92, s: "U", r: 10, c: 6 },
    { z: 93, s: "Np", r: 10, c: 7 },
    { z: 94, s: "Pu", r: 10, c: 8 },
    { z: 95, s: "Am", r: 10, c: 9 },
    { z: 96, s: "Cm", r: 10, c: 10 },
    { z: 97, s: "Bk", r: 10, c: 11 },
    { z: 98, s: "Cf", r: 10, c: 12 },
    { z: 99, s: "Es", r: 10, c: 13 },
    { z: 100, s: "Fm", r: 10, c: 14 },
    { z: 101, s: "Md", r: 10, c: 15 },
    { z: 102, s: "No", r: 10, c: 16 },
    { z: 103, s: "Lr", r: 10, c: 17 },
  ];

  const MISSING_STRINGS = new Set(["", "null", "none", "nan", "n/a", "na", "-"]);
  const DATA_PATH = "/data/merged_cleaned_dedup.jsonl";
  const PAGE_SIZE = 50;
  const NUMERIC_SORT_KEYS = new Set(["highTemp", "lowTemp", "completeness", "refCount"]);

  const periodicElements = PERIODIC_CELLS.filter((cell) => cell.kind !== "placeholder");
  const symbolSet = new Set(periodicElements.map((cell) => cell.s));
  const periodicOrder = periodicElements.map((cell) => cell.s);
  const periodicButtons = new Map();

  let selectedElements = new Set();
  let wildcardCount = 0;
  let allMaterials = [];
  let filteredMaterials = [];
  let page = 1;
  let hasFiltered = false;
  let tableExpanded = true;
  let loading = true;
  let loadError = "";
  const sortState = {
    key: "completeness",
    dir: "desc",
  };

  const patternInput = document.getElementById("element-pattern-input");
  const filterBtn = document.getElementById("search-filter-btn");
  const toggleBtn = document.getElementById("pt-toggle-btn");
  const periodicPanel = document.getElementById("periodic-panel");
  const periodicBody = document.getElementById("periodic-body");
  const periodicTable = document.getElementById("periodic-table");
  const errorEl = document.getElementById("search-error");
  const resultCountEl = document.getElementById("search-result-count");
  const tbody = document.getElementById("search-table-body");
  const pagerEl = document.getElementById("search-pager");
  const prevBtn = document.getElementById("search-prev-btn");
  const nextBtn = document.getElementById("search-next-btn");
  const pageInfoEl = document.getElementById("search-page-info");
  const sortButtons = Array.from(document.querySelectorAll(".sort-btn"));

  function t(key) {
    return i18n.t(key);
  }

  function fmt(template, params) {
    return i18n.format(template, params);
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
    return String(value).trim();
  }

  function normalizeSymbol(token) {
    if (!token) {
      return "";
    }
    const clean = String(token).trim();
    if (!/^[A-Za-z]+$/.test(clean)) {
      return clean;
    }
    return clean[0].toUpperCase() + clean.slice(1).toLowerCase();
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

  function extractElementsFromFormula(formula) {
    const matches = String(formula || "").match(/[A-Z][a-z]?/g) || [];
    const unique = new Set();
    matches.forEach((symbol) => {
      if (symbolSet.has(symbol)) {
        unique.add(symbol);
      }
    });
    return periodicOrder.filter((symbol) => unique.has(symbol));
  }

  function parsePattern(rawValue) {
    const raw = String(rawValue || "").trim();
    const tokens = raw.split("-").map((x) => x.trim()).filter((x) => x !== "");
    const required = new Set();
    let wildcards = 0;
    const invalid = [];

    tokens.forEach((token) => {
      if (token === "*") {
        wildcards += 1;
        return;
      }
      const symbol = normalizeSymbol(token);
      if (!symbolSet.has(symbol)) {
        invalid.push(token);
        return;
      }
      required.add(symbol);
    });

    return {
      required,
      wildcards,
      invalid,
      isEmpty: tokens.length === 0,
    };
  }

  function buildPatternString(required, wildcards) {
    const ordered = periodicOrder.filter((symbol) => required.has(symbol));
    const stars = Array.from({ length: wildcards }, () => "*");
    return [...ordered, ...stars].join("-");
  }

  function renderPeriodicTable() {
    periodicTable.innerHTML = "";
    periodicButtons.clear();

    PERIODIC_CELLS.forEach((cell) => {
      if (cell.kind === "placeholder") {
        const slot = document.createElement("div");
        slot.className = "pt-cell pt-cell-placeholder";
        slot.style.gridColumn = String(cell.c);
        slot.style.gridRow = String(cell.r);

        const top = document.createElement("span");
        top.className = "pt-ph-top";
        top.textContent = cell.labelTop;

        const bottom = document.createElement("span");
        bottom.className = "pt-ph-bottom";
        bottom.textContent = cell.labelBottom;

        slot.appendChild(top);
        slot.appendChild(bottom);
        periodicTable.appendChild(slot);
        return;
      }

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "pt-cell";
      btn.textContent = cell.s;
      btn.dataset.symbol = cell.s;
      btn.title = `${cell.z} ${cell.s}`;
      btn.style.gridColumn = String(cell.c);
      btn.style.gridRow = String(cell.r);
      btn.addEventListener("click", () => {
        const parsed = parsePattern(patternInput.value);
        if (parsed.invalid.length === 0) {
          selectedElements = new Set(parsed.required);
          wildcardCount = parsed.wildcards;
        }
        if (selectedElements.has(cell.s)) {
          selectedElements.delete(cell.s);
        } else {
          selectedElements.add(cell.s);
        }
        patternInput.value = buildPatternString(selectedElements, wildcardCount);
        clearError();
        syncPeriodicSelection();
      });
      periodicButtons.set(cell.s, btn);
      periodicTable.appendChild(btn);
    });

    syncPeriodicSelection();
  }

  function syncPeriodicSelection() {
    periodicButtons.forEach((btn, symbol) => {
      if (selectedElements.has(symbol)) {
        btn.classList.add("pt-cell-selected");
      } else {
        btn.classList.remove("pt-cell-selected");
      }
    });
  }

  function setError(msg) {
    errorEl.textContent = msg || "";
  }

  function clearError() {
    setError("");
  }

  function countMapInc(counter, key) {
    const prev = counter.get(key) || 0;
    counter.set(key, prev + 1);
  }

  function deriveRowMetrics(row) {
    const growth = row && typeof row.growth === "object" && row.growth ? row.growth : {};
    const temps = [
      toFiniteNumber(growth.T_s),
      toFiniteNumber(growth.T_e),
      toFiniteNumber(growth.T_src),
      toFiniteNumber(growth.T_crys),
    ].filter((v) => v != null);

    const highTemp = temps.length > 0 ? Math.max(...temps) : null;
    const lowTemp = temps.length > 0 ? Math.min(...temps) : null;
    const duration = toFiniteNumber(growth.dur);

    const reactants = Array.isArray(row.reactants) ? row.reactants : [];
    let hasRaw = false;
    const additives = new Set();

    reactants.forEach((reactant) => {
      if (!reactant || typeof reactant !== "object") {
        return;
      }
      const type = String(reactant.type || "").trim().toLowerCase();
      const name = String(reactant.n || "").trim();
      if (type === "raw" && !isMissingScalar(name)) {
        hasRaw = true;
      }
      if ((type === "adtv" || type === "raw_adtv") && !isMissingScalar(name)) {
        additives.add(name);
      }
    });

    const method = normalizeMethod(row.method);
    const hasMethod = method !== "-";
    const hasAdditive = additives.size > 0;
    const completenessFields = [hasMethod, hasRaw, hasAdditive, highTemp != null, lowTemp != null, duration != null];
    const filled = completenessFields.filter(Boolean).length;
    const completeness = (filled / completenessFields.length) * 100;

    return {
      highTemp,
      lowTemp,
      completeness,
      additives,
    };
  }

  function aggregateMaterials(rows) {
    const byFormula = new Map();

    rows.forEach((row) => {
      if (!row || typeof row !== "object") {
        return;
      }
      const formula = String(row.formula || "").trim();
      if (!formula) {
        return;
      }

      const elements = extractElementsFromFormula(formula);
      if (elements.length === 0) {
        return;
      }

      if (!byFormula.has(formula)) {
        byFormula.set(formula, {
          formula,
          spaceGroup: "-",
          elements: new Set(elements),
          methodSet: new Set(),
          additiveCounter: new Map(),
          doiSet: new Set(),
          highTemp: null,
          lowTemp: null,
          completeness: 0,
        });
      }

      const item = byFormula.get(formula);
      const method = normalizeMethod(row.method);
      if (method !== "-") {
        item.methodSet.add(method);
      }

      const sampleId = String(row.sample_id || "");
      const doi = sampleId.split("::", 1)[0].trim();
      if (doi) {
        item.doiSet.add(doi);
      }

      const metrics = deriveRowMetrics(row);
      if (metrics.highTemp != null) {
        item.highTemp = item.highTemp == null ? metrics.highTemp : Math.max(item.highTemp, metrics.highTemp);
      }
      if (metrics.lowTemp != null) {
        item.lowTemp = item.lowTemp == null ? metrics.lowTemp : Math.min(item.lowTemp, metrics.lowTemp);
      }
      item.completeness = Math.max(item.completeness, metrics.completeness);

      metrics.additives.forEach((additive) => {
        countMapInc(item.additiveCounter, additive);
      });
    });

    return Array.from(byFormula.values()).map((item) => {
      const methodValues = Array.from(item.methodSet);
      methodValues.sort((a, b) => a.localeCompare(b));
      let method = "-";
      if (item.methodSet.has("CVT") && item.methodSet.has("Flux")) {
        method = "CVT/Flux";
      } else if (methodValues.length > 0) {
        method = methodValues[0];
      }

      const additivePairs = Array.from(item.additiveCounter.entries()).sort((a, b) => {
        if (b[1] !== a[1]) {
          return b[1] - a[1];
        }
        return a[0].localeCompare(b[0]);
      });

      let additive = "-";
      if (additivePairs.length > 0) {
        const top = additivePairs[0][0];
        if (additivePairs.length === 1) {
          additive = top;
        } else {
          additive = `${top} (+${additivePairs.length - 1})`;
        }
      }

      return {
        formula: item.formula,
        spaceGroup: item.spaceGroup,
        method,
        additive,
        highTemp: item.highTemp,
        lowTemp: item.lowTemp,
        completeness: item.completeness,
        refCount: item.doiSet.size,
        elementSet: item.elements,
      };
    });
  }

  function compareValues(a, b, key, dir) {
    const isNumeric = NUMERIC_SORT_KEYS.has(key);
    const direction = dir === "asc" ? 1 : -1;

    if (isNumeric) {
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
    const vaMissing = vaRaw === "" || vaRaw === "-";
    const vbMissing = vbRaw === "" || vbRaw === "-";
    if (vaMissing && vbMissing) {
      return 0;
    }
    if (vaMissing) {
      return 1;
    }
    if (vbMissing) {
      return -1;
    }
    const cmp = vaRaw.localeCompare(vbRaw, undefined, { sensitivity: "base" });
    return direction * cmp;
  }

  function sortMaterials(rows) {
    const key = sortState.key;
    const dir = sortState.dir;
    return rows.slice().sort((a, b) => {
      let cmp = compareValues(a, b, key, dir);
      if (cmp !== 0) {
        return cmp;
      }
      cmp = compareValues(a, b, "refCount", "desc");
      if (cmp !== 0) {
        return cmp;
      }
      return compareValues(a, b, "formula", "asc");
    });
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

  function formatCompleteness(value) {
    if (value == null || Number.isNaN(value)) {
      return "-";
    }
    return `${value.toFixed(1)}%`;
  }

  function setIdleTable() {
    tbody.innerHTML = "";
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.className = "search-empty";
    td.colSpan = 8;
    td.textContent = t("search.idleHint");
    tr.appendChild(td);
    tbody.appendChild(tr);
    pagerEl.hidden = true;
  }

  function setEmptyTable() {
    tbody.innerHTML = "";
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.className = "search-empty";
    td.colSpan = 8;
    td.textContent = t("search.empty");
    tr.appendChild(td);
    tbody.appendChild(tr);
    pagerEl.hidden = true;
  }

  function setMessageTable(message) {
    tbody.innerHTML = "";
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.className = "search-empty";
    td.colSpan = 8;
    td.textContent = message;
    tr.appendChild(td);
    tbody.appendChild(tr);
    pagerEl.hidden = true;
  }

  function renderResultCount() {
    if (loading) {
      resultCountEl.textContent = t("search.loadingData");
      return;
    }
    if (loadError) {
      resultCountEl.textContent = `${t("search.loadFailedPrefix")}${loadError}`;
      return;
    }
    if (!hasFiltered) {
      resultCountEl.textContent = t("search.idleHint");
      return;
    }
    resultCountEl.textContent = fmt(t("search.resultCount"), { count: filteredMaterials.length });
  }

  function renderSortHeaders() {
    sortButtons.forEach((btn) => {
      const key = btn.dataset.sortKey;
      const label = t(`search.col.${key}`);
      const active = key === sortState.key;
      btn.classList.toggle("sort-btn-active", active);
      if (active) {
        btn.textContent = `${label} ${sortState.dir === "asc" ? "↑" : "↓"}`;
      } else {
        btn.textContent = label;
      }
    });
  }

  function renderTable() {
    renderResultCount();
    renderSortHeaders();

    if (loadError) {
      setMessageTable(`${t("search.loadFailedPrefix")}${loadError}`);
      return;
    }

    if (!hasFiltered) {
      setIdleTable();
      return;
    }

    if (filteredMaterials.length === 0) {
      setEmptyTable();
      return;
    }

    const sorted = sortMaterials(filteredMaterials);
    const total = sorted.length;
    const pageCount = Math.max(1, Math.ceil(total / PAGE_SIZE));
    page = Math.min(Math.max(page, 1), pageCount);
    const start = (page - 1) * PAGE_SIZE;
    const end = Math.min(start + PAGE_SIZE, total);
    const rows = sorted.slice(start, end);

    tbody.innerHTML = "";
    rows.forEach((row) => {
      const tr = document.createElement("tr");
      tr.classList.add("search-row-clickable");
      tr.tabIndex = 0;
      tr.setAttribute("role", "link");
      tr.setAttribute("aria-label", `Open detail for ${row.formula}`);
      const cells = [
        row.formula,
        row.spaceGroup,
        row.method,
        row.additive,
        formatTemp(row.highTemp),
        formatTemp(row.lowTemp),
        formatCompleteness(row.completeness),
        String(row.refCount),
      ];
      cells.forEach((value) => {
        const td = document.createElement("td");
        td.textContent = value;
        tr.appendChild(td);
      });
      const openDetail = () => {
        const url = `/data_detail?formula=${encodeURIComponent(row.formula)}`;
        window.location.href = url;
      };
      tr.addEventListener("click", openDetail);
      tr.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          openDetail();
        }
      });
      tbody.appendChild(tr);
    });

    if (pageCount > 1) {
      pagerEl.hidden = false;
      prevBtn.disabled = page <= 1;
      nextBtn.disabled = page >= pageCount;
      pageInfoEl.textContent = fmt(t("search.pageInfo"), { page, total: pageCount });
    } else {
      pagerEl.hidden = true;
    }
  }

  function matchMaterialByPattern(material, parsed) {
    const targetCount = parsed.required.size + parsed.wildcards;
    if (material.elementSet.size !== targetCount) {
      return false;
    }
    for (const symbol of parsed.required) {
      if (!material.elementSet.has(symbol)) {
        return false;
      }
    }
    return true;
  }

  function applyFilter() {
    if (loading || loadError) {
      if (loadError) {
        setError(`${t("search.loadFailedPrefix")}${loadError}`);
      }
      return;
    }
    const parsed = parsePattern(patternInput.value);
    if (parsed.invalid.length > 0) {
      setError(fmt(t("search.invalidPatternPrefix"), { tokens: parsed.invalid.join(", ") }));
      return;
    }

    clearError();
    selectedElements = new Set(parsed.required);
    wildcardCount = parsed.wildcards;
    patternInput.value = buildPatternString(selectedElements, wildcardCount);
    syncPeriodicSelection();

    hasFiltered = true;
    page = 1;

    if (parsed.isEmpty) {
      filteredMaterials = allMaterials.slice();
    } else {
      filteredMaterials = allMaterials.filter((material) => matchMaterialByPattern(material, parsed));
    }
    renderTable();
  }

  function updateToggleAria() {
    toggleBtn.setAttribute("aria-expanded", tableExpanded ? "true" : "false");
  }

  function togglePeriodicPanel() {
    tableExpanded = !tableExpanded;
    periodicBody.hidden = !tableExpanded;
    periodicPanel.classList.toggle("periodic-panel-collapsed", !tableExpanded);
    toggleBtn.classList.toggle("search-icon-btn-collapsed", !tableExpanded);
    updateToggleAria();
  }

  function attachEvents() {
    filterBtn.addEventListener("click", applyFilter);
    patternInput.addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        event.preventDefault();
        applyFilter();
      }
    });
    toggleBtn.addEventListener("click", togglePeriodicPanel);
    prevBtn.addEventListener("click", () => {
      page -= 1;
      renderTable();
    });
    nextBtn.addEventListener("click", () => {
      page += 1;
      renderTable();
    });
    sortButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.dataset.sortKey;
        if (!key) {
          return;
        }
        if (sortState.key === key) {
          sortState.dir = sortState.dir === "asc" ? "desc" : "asc";
        } else {
          sortState.key = key;
          sortState.dir = NUMERIC_SORT_KEYS.has(key) ? "desc" : "asc";
        }
        page = 1;
        renderTable();
      });
    });

    window.addEventListener("langchange", () => {
      renderTable();
      updateToggleAria();
    });
  }

  async function loadData() {
    loading = true;
    loadError = "";
    renderResultCount();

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
          rows.push(obj);
        } catch (err) {
          // Ignore malformed lines and continue.
        }
      });
      allMaterials = aggregateMaterials(rows);
    } catch (err) {
      loadError = err && err.message ? err.message : "unknown error";
    } finally {
      loading = false;
      renderTable();
    }
  }

  function init() {
    renderPeriodicTable();
    attachEvents();
    updateToggleAria();
    setIdleTable();
    renderSortHeaders();
    loadData();
  }

  init();
});
