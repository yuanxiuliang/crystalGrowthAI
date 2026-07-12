(function () {
  const STORAGE_KEY = "crystal_ai_lang";

  const dictionaries = {
    en: {
      "nav.logo": "AI for Crystal",
      "nav.home": "Home",
      "nav.model": "Model",
      "nav.database": "Database",
      "nav.blog": "Blog",
      "nav.contact": "Contact",
      "nav.menuAria": "Toggle navigation menu",

      "footer.note": "Note: this is a demonstration using a dummy-trained model. Predictions are for illustration only and are <strong>not</strong> experimental recommendations.",
      "footer.maintained": "Maintained by",

      "index.title": "Crystal AI Web",
      "index.h1": "Data-driven AI for single-crystal growth",
      "index.databaseTitle": "Database",
      "index.databaseBtn": "Database",
      "index.modelTitle": "Model",
      "index.modelBtn": "Model",

      "predictor.title": "Crystal Growth Method Demo",
      "predictor.h1": "Data-driven AI for single-crystal growth",
      "predictor.inputTitle": "Prediction input",
      "predictor.formulaLabel": "Target crystal formula",
      "predictor.inputPlaceholder": "e.g. FeSe, Bi2Se3, ZnS",
      "predictor.predictBtn": "Predict",
      "predictor.resultTitle": "Predicted growth recipe",
      "predictor.defaultSummary": "The predicted growth recipe will appear here after you enter a formula on the left and run a prediction.",
      "predictor.waitingKey": "Growth method",
      "predictor.waitingValue": "Waiting for input...",

      "search.title": "Crystal AI Database",
      "search.h1": "Database",
      "search.comingSoon": "Coming soon",
      "search.summary": "This module is reserved for compound-growth database retrieval.",

      "blog.title": "Crystal AI Blog",
      "blog.h1": "Blog",
      "blog.comingSoon": "Coming soon",
      "blog.summary": "Blog posts and updates will be published here.",

      "contact.title": "Crystal AI Contact",
      "contact.h1": "Contact",
      "contact.comingSoon": "Coming soon",
      "contact.summary": "Contact page details will be available soon.",

      "predict.status.predicting": "Predicting... Please wait.",
      "predict.status.empty": "Please enter a formula.",
      "predict.status.failedPrefix": "Prediction failed: ",

      "predict.summary.full": "For <strong>{formula}</strong>, the model suggests using <strong>{methodDisplay}</strong> as the primary growth method (P(flux) = {pFlux}, P(CVT) = {pCVT}). The inferred feed strategy is <strong>{strategyCode} - {strategyText}</strong>. The model's main <strong>{additiveRole}</strong> is <strong>{additiveFormula}</strong> (class id {additiveId}), with an estimated additive-to-target molar ratio of approximately <strong>{ratio}:1</strong>.",

      "predict.kv.growthMethod": "Growth method",
      "predict.kv.additiveRatio": "Additive ratio",
      "predict.kv.feedStrategy": "Feed strategy",
      "predict.kv.rawRatios": "Suggested raw ratios",
      "predict.kv.sourceTemp": "Source zone temperature",
      "predict.kv.growthTemp": "Growth zone temperature",
      "predict.kv.startTemp": "Start temperature",
      "predict.kv.endTemp": "End temperature",
      "predict.kv.duration": "Duration",
      "predict.kv.reference": "Reference crystals",
      "predict.kv.referencePlaceholder": "(not available in this demo)",

      "predict.additiveRatio.summary": "{additive} : {formula} = {ratio}:1 (molar)",
      "predict.rawRatios.fallback": "no suggestion (fallback)",
      "predict.rawRatios.molar": "(molar)",
      "predict.unit.celsius": "°C",
      "predict.unit.hours": "h"
    },

    zh: {
      "nav.logo": "AI for Crystal",
      "nav.home": "首页",
      "nav.model": "模型",
      "nav.database": "数据库",
      "nav.blog": "博客",
      "nav.contact": "联系我们",
      "nav.menuAria": "切换导航菜单",

      "footer.note": "说明：这是一个基于虚拟训练模型的演示系统。预测结果仅用于展示，<strong>不能</strong>作为实验建议。",
      "footer.maintained": "维护者",

      "index.title": "晶体 AI 网站",
      "index.h1": "数据驱动的单晶生长 AI",
      "index.databaseTitle": "数据库",
      "index.databaseBtn": "数据库",
      "index.modelTitle": "模型",
      "index.modelBtn": "模型",

      "predictor.title": "晶体生长方法演示",
      "predictor.h1": "数据驱动的单晶生长 AI",
      "predictor.inputTitle": "预测输入",
      "predictor.formulaLabel": "目标晶体化学式",
      "predictor.inputPlaceholder": "例如：FeSe、Bi2Se3、ZnS",
      "predictor.predictBtn": "开始预测",
      "predictor.resultTitle": "预测生长配方",
      "predictor.defaultSummary": "输入左侧化学式并执行预测后，结果会显示在此处。",
      "predictor.waitingKey": "生长方法",
      "predictor.waitingValue": "等待输入...",

      "search.title": "晶体 AI 数据库",
      "search.h1": "数据库",
      "search.comingSoon": "即将上线",
      "search.summary": "该模块将用于化合物生长数据库检索。",

      "blog.title": "晶体 AI 博客",
      "blog.h1": "博客",
      "blog.comingSoon": "即将上线",
      "blog.summary": "博客文章与更新将发布在这里。",

      "contact.title": "晶体 AI 联系我们",
      "contact.h1": "联系我们",
      "contact.comingSoon": "即将上线",
      "contact.summary": "联系方式页面内容将很快提供。",

      "predict.status.predicting": "正在预测，请稍候...",
      "predict.status.empty": "请输入化学式。",
      "predict.status.failedPrefix": "预测失败：",

      "predict.summary.full": "针对 <strong>{formula}</strong>，模型建议优先采用 <strong>{methodDisplay}</strong> 作为生长方法（P(flux) = {pFlux}, P(CVT) = {pCVT}）。推断的进料策略为 <strong>{strategyCode} - {strategyText}</strong>。模型给出的主要<strong>{additiveRole}</strong>是 <strong>{additiveFormula}</strong>（类别 id {additiveId}），估计添加剂与目标物质的摩尔比约为 <strong>{ratio}:1</strong>。",

      "predict.kv.growthMethod": "生长方法",
      "predict.kv.additiveRatio": "添加剂比例",
      "predict.kv.feedStrategy": "进料策略",
      "predict.kv.rawRatios": "建议原料配比",
      "predict.kv.sourceTemp": "源区温度",
      "predict.kv.growthTemp": "生长区温度",
      "predict.kv.startTemp": "起始温度",
      "predict.kv.endTemp": "终止温度",
      "predict.kv.duration": "时长",
      "predict.kv.reference": "参考晶体",
      "predict.kv.referencePlaceholder": "（此演示暂不可用）",

      "predict.additiveRatio.summary": "{additive} : {formula} = {ratio}:1（摩尔比）",
      "predict.rawRatios.fallback": "暂无建议（回退逻辑）",
      "predict.rawRatios.molar": "（摩尔比）",
      "predict.unit.celsius": "°C",
      "predict.unit.hours": "h"
    }
  };

  function detectInitialLang() {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved === "en" || saved === "zh") {
      return saved;
    }
    const browserLang = (navigator.language || "en").toLowerCase();
    return browserLang.startsWith("zh") ? "zh" : "en";
  }

  let currentLang = detectInitialLang();

  function t(key) {
    return dictionaries[currentLang][key] || dictionaries.en[key] || key;
  }

  function applyToDom() {
    document.documentElement.lang = currentLang === "zh" ? "zh-CN" : "en";

    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const key = el.getAttribute("data-i18n");
      el.textContent = t(key);
    });

    document.querySelectorAll("[data-i18n-html]").forEach((el) => {
      const key = el.getAttribute("data-i18n-html");
      el.innerHTML = t(key);
    });

    document.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
      const key = el.getAttribute("data-i18n-placeholder");
      el.setAttribute("placeholder", t(key));
    });

    document.querySelectorAll("[data-i18n-aria-label]").forEach((el) => {
      const key = el.getAttribute("data-i18n-aria-label");
      el.setAttribute("aria-label", t(key));
    });

    const toggle = document.getElementById("lang-toggle");
    if (toggle) {
      toggle.textContent = currentLang === "en" ? "中文" : "EN";
    }
  }

  function setLang(nextLang) {
    if (nextLang !== "en" && nextLang !== "zh") {
      return;
    }
    currentLang = nextLang;
    localStorage.setItem(STORAGE_KEY, currentLang);
    applyToDom();
    window.dispatchEvent(new CustomEvent("langchange", { detail: { lang: currentLang } }));
  }

  function format(template, params) {
    let out = template;
    Object.keys(params || {}).forEach((key) => {
      out = out.replaceAll("{" + key + "}", String(params[key]));
    });
    return out;
  }

  window.crystalI18n = {
    getLang: function () {
      return currentLang;
    },
    setLang,
    t,
    format
  };

  document.addEventListener("DOMContentLoaded", () => {
    applyToDom();

    const langToggle = document.getElementById("lang-toggle");
    if (langToggle) {
      langToggle.addEventListener("click", () => {
        setLang(currentLang === "en" ? "zh" : "en");
      });
    }

    const nav = document.querySelector(".global-nav");
    const menuToggle = document.getElementById("menu-toggle");
    const navLinks = document.getElementById("nav-links");

    function closeMenu() {
      if (!nav || !menuToggle) {
        return;
      }
      nav.classList.remove("nav-open");
      menuToggle.setAttribute("aria-expanded", "false");
    }

    if (menuToggle && nav) {
      menuToggle.addEventListener("click", () => {
        const open = nav.classList.toggle("nav-open");
        menuToggle.setAttribute("aria-expanded", open ? "true" : "false");
      });
    }

    if (navLinks) {
      navLinks.addEventListener("click", (event) => {
        const target = event.target;
        if (!(target instanceof Element)) {
          return;
        }
        if (target.closest(".nav-link")) {
          closeMenu();
        }
      });
    }

    document.addEventListener("click", (event) => {
      if (!nav || !menuToggle) {
        return;
      }
      const target = event.target;
      if (!(target instanceof Node)) {
        return;
      }
      if (nav.classList.contains("nav-open") && !nav.contains(target)) {
        closeMenu();
      }
    });

    window.addEventListener("resize", () => {
      if (window.innerWidth > 1024) {
        closeMenu();
      }
    });
  });
})();
