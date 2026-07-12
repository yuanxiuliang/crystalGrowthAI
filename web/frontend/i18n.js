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

      "footer.note": "Institution access summary is loading...",
      "footer.stats": "As of {date}, our data and model have served <span class=\"metric-highlight\">{userCount}</span> users from <span class=\"metric-highlight\">{institutionCount}</span> institutions worldwide, with continued growth.",
      "footer.maintained": "Maintained by",

      "index.title": "Crystal AI Web",
      "index.h1": "AI for single-crystal growth: Data & Model",
      "index.databaseTitle": "Database",
      "index.databaseBtn": "Database",
      "index.modelTitle": "Model",
      "index.modelBtn": "Model",

      "predictor.title": "Crystal Growth Method Demo",
      "predictor.h1": "Training data (<span class=\"metric-highlight\">8,000+</span> after cleaning) are sourced from <span class=\"metric-highlight\">10,000+</span> records extracted from <span class=\"metric-highlight\">150,000+</span> journal papers.",
      "predictor.inputTitle": "Prediction input",
      "predictor.formulaLabel": "Target crystal formula",
      "predictor.inputPlaceholder": "e.g. FeSe, Bi2Se3, ZnS",
      "predictor.predictBtn": "Predict",
      "predictor.resultTitle": "Predicted growth recipe",
      "predictor.defaultSummary": "The predicted growth recipe will appear here after you enter a formula on the left and run a prediction.",
      "predictor.waitingKey": "Growth method",
      "predictor.waitingValue": "Waiting for input...",

      "search.title": "Crystal AI Database",
      "search.h1": "Data are sourced from <span class=\"metric-highlight\">10,000+</span> records extracted from <span class=\"metric-highlight\">150,000+</span> journal papers and continue to grow. We expect to reach <span class=\"metric-highlight\">50,000+</span> records from <span class=\"metric-highlight\">1,500,000+</span> journal papers, and every record is traceable to source literature.",
      "search.comingSoon": "Coming soon",
      "search.summary": "This module is reserved for compound-growth database retrieval.",
      "search.filterTitle": "Element Filter",
      "search.patternPlaceholder": "e.g. Cu-Ni-*",
      "search.filterBtn": "Filter",
      "search.inputHelp": "Pattern example: Cu-O-Ba or Cu-Ni-*",
      "search.toggleTableAria": "Toggle periodic table",
      "search.resultTitle": "Materials",
      "search.idleHint": "Set element pattern and click Filter.",
      "search.loadingData": "Loading data...",
      "search.loadFailedPrefix": "Data load failed: ",
      "search.invalidPatternPrefix": "Invalid element token(s): {tokens}",
      "search.empty": "No materials found for current element pattern.",
      "search.resultCount": "Matched {count} materials",
      "search.pageInfo": "Page {page} / {total}",
      "search.prev": "Prev",
      "search.next": "Next",
      "search.col.formula": "formula",
      "search.col.spaceGroup": "space group",
      "search.col.method": "method",
      "search.col.additive": "additive",
      "search.col.highTemp": "high temp",
      "search.col.lowTemp": "low temp",
      "search.col.completeness": "completeness",
      "search.col.refCount": "reference count",

      "detail.title": "Crystal Growth Detail",
      "detail.titleTemplate": "Crystal Growth method for {formula}",
      "detail.h1Fallback": "Crystal Growth method",
      "detail.h1Template": "Crystal Growth method for {formula}",
      "detail.overviewTitle": "Overview",
      "detail.representativeTitle": "Representative Growth Record",
      "detail.referenceTitle": "References",
      "detail.loading": "Loading data...",
      "detail.missingFormula": "Please select a material from the database list.",
      "detail.empty": "No records found for this formula.",
      "detail.loadFailedPrefix": "Data load failed: {error}",
      "detail.notReported": "not reported",
      "detail.overviewTemplate": "For {formula}, the current dataset contains {records} growth records ({references} references). The dominant route is {dominant} ({dominantCount}/{records}). Reported temperatures mainly span {tempRange}. The most frequent additive is {topAdditive}.",
      "detail.representativeTemplate": "Representative record (Ref {refIndex}, DOI {doi}) reports a {method} route for {formula}. Feedstock includes {raw}; additive or transport agent: {additive}. Thermal profile: {thermal}. Duration: {duration}.",
      "detail.col.index": "#",
      "detail.col.doi": "doi",
      "detail.kv.doi": "Representative DOI",
      "detail.kv.rawFeed": "Raw feed",
      "detail.kv.completeness": "Completeness",
      "detail.method.flux": "flux growth",
      "detail.method.cvt": "chemical vapor transport (CVT)",
      "detail.method.unknown": "unknown",

      "blog.title": "Crystal AI Blog",
      "blog.h1": "Blog",
      "blog.comingSoon": "Coming soon",
      "blog.summary": "Blog posts and updates will be published here.",

      "contact.title": "Crystal AI Contact",
      "contact.h1": "Contact",
      "contact.message": "Thank you for visiting this project. I am X XX, the maintainer of this website and dataset pipeline. If you find any bug, please contact me by email at <a class=\"contact-email\" href=\"mailto:yuanxiuliang8@outlook.com\">yuanxiuliang8@outlook.com</a>.",

      "predict.status.predicting": "Predicting... Please wait.",
      "predict.status.empty": "Please enter a formula.",
      "predict.status.failedPrefix": "Prediction failed: ",

      "predict.summary.lead": "For <strong>{formula}</strong>, the model generated {count} candidate growth routes.",
      "predict.summary.dominant": "The dominant route family is {dominant} ({count}/{total}).",
      "predict.summary.raw": "Typical raw reactants include {topRaw}.",
      "predict.summary.additive": "The most frequent additive / transport agent is {topAdditive}.",
      "predict.summary.temp": "Predicted temperatures mainly span {tempRange}.",
      "predict.summary.coverageAll": "All candidate routes satisfy element coverage.",
      "predict.summary.coverageSome": "<strong>{covered}</strong> of <strong>{total}</strong> candidate routes satisfy element coverage.",
      "predict.summary.unknownTokens": "Input contains unseen formula tokens: <strong>{tokens}</strong>. Results are still generated using [UNK] fallback.",
      "predict.summary.empty": "No candidate route was generated for the current formula.",
      "predict.route.method": "Method",
      "predict.route.raw": "Raw reactants",
      "predict.route.fluxLabel": "Flux",
      "predict.route.transportLabel": "Transport agent",
      "predict.route.temp": "Temperature",
      "predict.route.duration": "Duration",
      "predict.temp.flux": "T_s {ts}; T_e {te}",
      "predict.temp.cvt": "T_src {tSrc}; T_crys {tCrys}",
      "predict.none": "none",
      "predict.notAvailable": "not reported",
      "predict.unit.celsius": "°C",
      "predict.unit.hours": "h",

      "visitor.modalTitle": "Institutional Email Required",
      "visitor.modalBody": "To use database search and model prediction, please provide your institutional email. We request this only once for each IP address.",
      "visitor.emailLabel": "Institutional email",
      "visitor.emailPlaceholder": "e.g. your.name@university.edu",
      "visitor.submit": "Submit",
      "visitor.submitting": "Submitting...",
      "visitor.invalidEmail": "Please enter a valid institutional email.",
      "visitor.requestFailedPrefix": "Submission failed: ",
      "visitor.privacyHint": "Collected information is used only for project maintenance and institutional usage statistics."
    },

    zh: {
      "nav.logo": "AI for Crystal",
      "nav.home": "首页",
      "nav.model": "模型",
      "nav.database": "数据库",
      "nav.blog": "博客",
      "nav.contact": "联系我们",
      "nav.menuAria": "切换导航菜单",

      "footer.note": "正在加载访问单位统计...",
      "footer.stats": "截至 {date}，本项目数据与模型已服务来自全球 <span class=\"metric-highlight\">{institutionCount}</span> 家单位的 <span class=\"metric-highlight\">{userCount}</span> 位用户，并持续增长。",
      "footer.maintained": "维护者",

      "index.title": "晶体 AI 网站",
      "index.h1": "AI for single-crystal growth: Data & Model",
      "index.databaseTitle": "数据库",
      "index.databaseBtn": "数据库",
      "index.modelTitle": "模型",
      "index.modelBtn": "模型",

      "predictor.title": "晶体生长方法演示",
      "predictor.h1": "训练数据（清洗后<span class=\"metric-highlight\">8000+</span>）来源于<span class=\"metric-highlight\">150,000+</span>期刊文献中提取的<span class=\"metric-highlight\">10,000+</span>数据条。",
      "predictor.inputTitle": "预测输入",
      "predictor.formulaLabel": "目标晶体化学式",
      "predictor.inputPlaceholder": "例如：FeSe、Bi2Se3、ZnS",
      "predictor.predictBtn": "开始预测",
      "predictor.resultTitle": "预测生长配方",
      "predictor.defaultSummary": "输入左侧化学式并执行预测后，结果会显示在此处。",
      "predictor.waitingKey": "生长方法",
      "predictor.waitingValue": "等待输入...",

      "search.title": "晶体 AI 数据库",
      "search.h1": "数据来源于<span class=\"metric-highlight\">150,000+</span>期刊文献的<span class=\"metric-highlight\">10,000+</span>数据条，目前持续增长中，预计将收集<span class=\"metric-highlight\">1500,000+</span>期刊文献的<span class=\"metric-highlight\">50,000+</span>条数据，所有数据条均可索引文献来源。",
      "search.comingSoon": "即将上线",
      "search.summary": "该模块将用于化合物生长数据库检索。",
      "search.filterTitle": "元素筛选",
      "search.patternPlaceholder": "例如：Cu-Ni-*",
      "search.filterBtn": "筛选",
      "search.inputHelp": "示例：Cu-O-Ba 或 Cu-Ni-*",
      "search.toggleTableAria": "展开或收起元素周期表",
      "search.resultTitle": "物质列表",
      "search.idleHint": "设置元素模式后点击筛选。",
      "search.loadingData": "正在加载数据...",
      "search.loadFailedPrefix": "数据加载失败：",
      "search.invalidPatternPrefix": "元素 token 无效：{tokens}",
      "search.empty": "当前元素模式下没有匹配物质。",
      "search.resultCount": "共匹配 {count} 条物质",
      "search.pageInfo": "第 {page} / {total} 页",
      "search.prev": "上一页",
      "search.next": "下一页",
      "search.col.formula": "formula",
      "search.col.spaceGroup": "space group",
      "search.col.method": "method",
      "search.col.additive": "添加剂",
      "search.col.highTemp": "高温",
      "search.col.lowTemp": "低温",
      "search.col.completeness": "完整度",
      "search.col.refCount": "参考文献数量",

      "detail.title": "晶体生长详情",
      "detail.titleTemplate": "{formula} 的晶体生长方法",
      "detail.h1Fallback": "晶体生长方法",
      "detail.h1Template": "{formula} 的晶体生长方法",
      "detail.overviewTitle": "总述",
      "detail.representativeTitle": "代表性生长记录",
      "detail.referenceTitle": "参考文献",
      "detail.loading": "正在加载数据...",
      "detail.missingFormula": "请先从数据库列表选择一个物质。",
      "detail.empty": "该化学式暂无可用记录。",
      "detail.loadFailedPrefix": "数据加载失败：{error}",
      "detail.notReported": "未报告",
      "detail.overviewTemplate": "对于 {formula}，当前数据集中共有 {records} 条生长记录（{references} 篇参考文献）。主导路径为 {dominant}（{dominantCount}/{records}）。已报告温度主要分布在 {tempRange}。最常见添加剂为 {topAdditive}。",
      "detail.representativeTemplate": "代表性记录（文献 {refIndex}，DOI {doi}）显示该样品主要采用 {method} 路线。原料包括：{raw}；添加剂或传输剂为：{additive}。温度信息：{thermal}。时长：{duration}。",
      "detail.col.index": "编号",
      "detail.col.doi": "doi",
      "detail.kv.doi": "代表 DOI",
      "detail.kv.rawFeed": "原料",
      "detail.kv.completeness": "完整度",
      "detail.method.flux": "助熔剂法生长",
      "detail.method.cvt": "化学气相传输（CVT）",
      "detail.method.unknown": "未知",

      "blog.title": "晶体 AI 博客",
      "blog.h1": "博客",
      "blog.comingSoon": "即将上线",
      "blog.summary": "博客文章与更新将发布在这里。",

      "contact.title": "晶体 AI 联系我们",
      "contact.h1": "联系我们",
      "contact.message": "感谢你访问这个项目。我是 X XX，负责本网站与数据流程维护。如果你发现任何 bug，请通过邮件联系我：<a class=\"contact-email\" href=\"mailto:yuanxiuliang8@outlook.com\">yuanxiuliang8@outlook.com</a>。",

      "predict.status.predicting": "正在预测，请稍候...",
      "predict.status.empty": "请输入化学式。",
      "predict.status.failedPrefix": "预测失败：",

      "predict.summary.lead": "针对 <strong>{formula}</strong>，模型生成了 {count} 条候选生长路线。",
      "predict.summary.dominant": "候选路线的主导方法是 {dominant}（{count}/{total}）。",
      "predict.summary.raw": "典型原料包括 {topRaw}。",
      "predict.summary.additive": "最常见的添加剂 / 传输剂是 {topAdditive}。",
      "predict.summary.temp": "预测温度主要分布在 {tempRange}。",
      "predict.summary.coverageAll": "所有候选路线都满足元素覆盖。",
      "predict.summary.coverageSome": "共有 <strong>{covered}</strong> / <strong>{total}</strong> 条候选路线满足元素覆盖。",
      "predict.summary.unknownTokens": "输入中包含未见过的化学式 token：<strong>{tokens}</strong>。系统已使用 [UNK] 回退继续生成结果。",
      "predict.summary.empty": "当前化学式未生成候选路线。",
      "predict.route.method": "方法",
      "predict.route.raw": "原料",
      "predict.route.fluxLabel": "Flux",
      "predict.route.transportLabel": "Transport agent",
      "predict.route.temp": "温度",
      "predict.route.duration": "时长",
      "predict.temp.flux": "T_s {ts}；T_e {te}",
      "predict.temp.cvt": "T_src {tSrc}；T_crys {tCrys}",
      "predict.none": "无",
      "predict.notAvailable": "未报告",
      "predict.unit.celsius": "°C",
      "predict.unit.hours": "h",

      "visitor.modalTitle": "请提供单位邮箱",
      "visitor.modalBody": "为支持数据库检索与模型预测功能，请提供单位邮箱地址。每个 IP 仅首次访问时需要填写一次。",
      "visitor.emailLabel": "单位邮箱",
      "visitor.emailPlaceholder": "例如：your.name@university.edu",
      "visitor.submit": "提交",
      "visitor.submitting": "提交中...",
      "visitor.invalidEmail": "请输入有效的单位邮箱地址。",
      "visitor.requestFailedPrefix": "提交失败：",
      "visitor.privacyHint": "所收集信息仅用于项目维护和单位访问统计。"
    }
  };

  function detectInitialLang() {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved === "en" || saved === "zh") {
      return saved;
    }
    return "en";
  }

  let currentLang = detectInitialLang();

  function t(key) {
    return dictionaries[currentLang][key] || dictionaries.en[key] || key;
  }

  let visitorStatsCache = null;

  function renderFooterStats() {
    if (!visitorStatsCache || typeof visitorStatsCache !== "object") {
      return;
    }
    const institutionCount = Number(visitorStatsCache.institution_count || 0);
    const userCount = Number(visitorStatsCache.user_count || 0);
    const date = String(visitorStatsCache.as_of_date || "").trim() || new Date().toISOString().slice(0, 10);
    const html = format(t("footer.stats"), {
      institutionCount: Number.isFinite(institutionCount) ? institutionCount : 0,
      userCount: Number.isFinite(userCount) ? userCount : 0,
      date,
    });
    document.querySelectorAll("[data-i18n-html='footer.note']").forEach((el) => {
      el.innerHTML = html;
    });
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
    renderFooterStats();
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

    function normalizedPathname() {
      const p = String(window.location.pathname || "/");
      const trimmed = p.replace(/\/+$/, "");
      return trimmed || "/";
    }

    function shouldGateInstitutionEmail() {
      const path = normalizedPathname();
      return path === "/predictor" || path === "/search";
    }

    function isValidEmail(email) {
      const text = String(email || "").trim();
      return /^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$/.test(text);
    }

    function removeVisitorModal() {
      const modal = document.getElementById("visitor-email-modal");
      if (modal) {
        modal.remove();
      }
    }

    function createVisitorModal() {
      removeVisitorModal();

      const backdrop = document.createElement("div");
      backdrop.id = "visitor-email-modal";
      backdrop.className = "visitor-modal-backdrop";
      backdrop.innerHTML = `
        <div class="visitor-modal" role="dialog" aria-modal="true" aria-labelledby="visitor-modal-title">
          <h3 id="visitor-modal-title" data-i18n="visitor.modalTitle">${t("visitor.modalTitle")}</h3>
          <p class="visitor-modal-desc" data-i18n="visitor.modalBody">${t("visitor.modalBody")}</p>
          <form id="visitor-email-form" class="visitor-modal-form">
            <label for="visitor-email-input" data-i18n="visitor.emailLabel">${t("visitor.emailLabel")}</label>
            <input
              id="visitor-email-input"
              type="email"
              required
              data-i18n-placeholder="visitor.emailPlaceholder"
              placeholder="${t("visitor.emailPlaceholder")}"
            />
            <button id="visitor-email-submit" type="submit" data-i18n="visitor.submit">${t("visitor.submit")}</button>
            <p id="visitor-email-error" class="visitor-modal-error" aria-live="polite"></p>
          </form>
          <p class="visitor-modal-hint" data-i18n="visitor.privacyHint">${t("visitor.privacyHint")}</p>
        </div>
      `;
      document.body.appendChild(backdrop);
      applyToDom();

      const formEl = document.getElementById("visitor-email-form");
      const inputEl = document.getElementById("visitor-email-input");
      const submitEl = document.getElementById("visitor-email-submit");
      const errEl = document.getElementById("visitor-email-error");
      if (!formEl || !inputEl || !submitEl || !errEl) {
        return;
      }
      inputEl.focus();

      formEl.addEventListener("submit", async (event) => {
        event.preventDefault();
        const email = inputEl.value.trim();
        if (!isValidEmail(email)) {
          errEl.textContent = t("visitor.invalidEmail");
          return;
        }

        errEl.textContent = "";
        submitEl.disabled = true;
        const oldText = submitEl.textContent || "";
        submitEl.textContent = t("visitor.submitting");

        try {
          const resp = await fetch("/visitor/register", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ email }),
          });
          if (!resp.ok) {
            const detail = await resp.json().catch(() => ({}));
            const msg = detail.detail || resp.statusText || "Unknown error";
            throw new Error(msg);
          }
          const payload = await resp.json();
          visitorStatsCache = payload;
          renderFooterStats();
          removeVisitorModal();
        } catch (error) {
          const msg = error && error.message ? String(error.message) : "Unknown error";
          errEl.textContent = `${t("visitor.requestFailedPrefix")}${msg}`;
        } finally {
          submitEl.disabled = false;
          submitEl.textContent = oldText || t("visitor.submit");
        }
      });
    }

    async function initVisitorStatsAndGate() {
      try {
        const resp = await fetch("/visitor/status", {
          method: "GET",
          cache: "no-store",
        });
        if (!resp.ok) {
          return;
        }
        const payload = await resp.json();
        visitorStatsCache = payload;
        renderFooterStats();

        if (shouldGateInstitutionEmail() && payload.needs_email) {
          createVisitorModal();
        }
      } catch (_error) {
        // Keep default footer text if stats endpoint is temporarily unavailable.
      }
    }

    initVisitorStatsAndGate();
  });
})();
