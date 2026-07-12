document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("predict-form");
  const input = document.getElementById("formula-input");
  const statusEl = document.getElementById("status");
  const resultText = document.getElementById("result-text");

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

  const strategyZhMap = {
    "elemental feed": "元素进料",
    "halide-rich feed": "富卤化物进料",
    "pre-reacted compound feed": "预反应化合物进料",
    "oxide-based feed": "氧化物体系进料",
    "metallic flux": "金属助熔剂体系",
    "precursor/salt feed": "前驱体/盐类进料",
    "unknown strategy": "未知策略",
  };

  const methodDisplayZhMap = {
    "chemical vapor transport (CVT)": "化学气相传输（CVT）",
    "flux growth": "助熔剂法生长",
  };

  const additiveRoleZhMap = {
    flux: "助熔剂",
    "transport agent": "传输剂",
  };

  let lastPrediction = null;

  function t(key) {
    return i18n.t(key);
  }

  function fmt(template, params) {
    return i18n.format(template, params);
  }

  function currentLang() {
    return i18n.getLang();
  }

  function maybeZh(text, zhMap) {
    if (currentLang() !== "zh") {
      return text;
    }
    return zhMap[text] || text;
  }

  function renderPrediction(data) {
    const isCVT = data.method === "CVT";

    const methodDisplay = maybeZh(data.method_display, methodDisplayZhMap);
    const strategyText = maybeZh(data.strategy_text, strategyZhMap);
    const additiveRole = maybeZh(data.additive_role, additiveRoleZhMap);

    const pFlux = data.method_probs.flux.toFixed(2);
    const pCVT = data.method_probs.CVT.toFixed(2);

    const T_high = data.thermal.T_high.toFixed(0);
    const T_low = data.thermal.T_low.toFixed(0);
    const duration = data.thermal.duration_h.toFixed(0);

    const highLabel = isCVT ? t("predict.kv.sourceTemp") : t("predict.kv.startTemp");
    const lowLabel = isCVT ? t("predict.kv.growthTemp") : t("predict.kv.endTemp");

    const rawSelectedList = data.raw_selected || [];
    const rawRatiosMap = data.raw_ratios || {};

    let rawRatiosSummary = t("predict.rawRatios.fallback");
    if (rawSelectedList.length > 0) {
      const formulas = rawSelectedList.map((r) => r.formula);
      const values = rawSelectedList.map((r) => {
        const v = rawRatiosMap[r.formula];
        return v != null ? Number(v).toFixed(1) : "?";
      });
      rawRatiosSummary = `${formulas.join(" : ")} = ${values.join(" : ")} ${t("predict.rawRatios.molar")}`;
    }

    const ratio = data.additive_ratio.toFixed(1);
    const additiveRatioSummary = fmt(t("predict.additiveRatio.summary"), {
      additive: data.additive_formula,
      formula: data.formula,
      ratio,
    });

    const summaryHtml = fmt(t("predict.summary.full"), {
      formula: data.formula,
      methodDisplay,
      pFlux,
      pCVT,
      strategyCode: data.strategy_code,
      strategyText,
      additiveRole,
      additiveFormula: data.additive_formula,
      additiveId: data.additive_class_id,
      ratio,
    });

    const html = `
      <p class="summary">${summaryHtml}</p>

      <hr class="divider" />

      <div class="kv-table">
        <div class="kv-row">
          <span class="kv-key">${t("predict.kv.growthMethod")}</span>
          <span class="kv-value">${methodDisplay} (P(flux) = ${pFlux}, P(CVT) = ${pCVT})</span>
        </div>
        <div class="kv-row">
          <span class="kv-key">${t("predict.kv.additiveRatio")}</span>
          <span class="kv-value">${additiveRatioSummary}</span>
        </div>
        <div class="kv-row">
          <span class="kv-key">${t("predict.kv.feedStrategy")}</span>
          <span class="kv-value">${data.strategy_code} - ${strategyText}</span>
        </div>
        <div class="kv-row">
          <span class="kv-key">${t("predict.kv.rawRatios")}</span>
          <span class="kv-value">${rawRatiosSummary}</span>
        </div>
        <div class="kv-row">
          <span class="kv-key">${highLabel}</span>
          <span class="kv-value">${T_high} ${t("predict.unit.celsius")}</span>
        </div>
        <div class="kv-row">
          <span class="kv-key">${lowLabel}</span>
          <span class="kv-value">${T_low} ${t("predict.unit.celsius")}</span>
        </div>
        <div class="kv-row">
          <span class="kv-key">${t("predict.kv.duration")}</span>
          <span class="kv-value">${duration} ${t("predict.unit.hours")}</span>
        </div>
      </div>

      <hr class="divider" />

      <p class="reference-block">
        <span class="kv-key">${t("predict.kv.reference")}</span>
        <span class="kv-value kv-muted">${t("predict.kv.referencePlaceholder")}</span>
      </p>
    `;

    resultText.innerHTML = html;
  }

  async function predict(formula) {
    statusEl.textContent = t("predict.status.predicting");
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
      statusEl.textContent = "";
      renderPrediction(data);
    } catch (err) {
      console.error(err);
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
  });
});
