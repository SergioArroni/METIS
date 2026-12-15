/* METIS landing. Plain JS + GSAP/ScrollTrigger/SplitText + Lenis from CDN.
   Everything works without these libraries; they only add motion. */
(() => {
  "use strict";

  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const fmt = (x) => x.toFixed(2);

  // ------------------------------------------------------------------ language
  const LANGS = ["en", "es", "zh"];
  const DICT = { en: {}, es: (window.METIS_I18N && window.METIS_I18N.es) || {}, zh: (window.METIS_I18N && window.METIS_I18N.zh) || {} };
  let LANG = "en";
  const t = (key, fallback) => (DICT[LANG] && DICT[LANG][key]) || DICT.en[key] || fallback || key;

  // ------------------------------------------------------------------ taxonomy (from metis/domain/taxonomy.py, METIS)
  const TAXONOMY = {
    fidelity: {
      color: "var(--c-fid)", cls: "f",
      desc: { en: "Does the synthetic table look like the real one?", es: "¿Se parece la tabla sintética a la real?", zh: "合成表格与真实表格相似吗？" },
      cats: {
        global: { desc: { en: "The record as a whole", es: "El registro en su conjunto", zh: "整条记录" }, subs: {
          distances: ["mmd", "energy_distance"],
          detection: ["discriminator"] } },
        marginal: { desc: { en: "One column at a time", es: "Columna a columna", zh: "逐列比较" }, subs: {
          tails: ["ks", "wasserstein", "anderson_darling", "hellinger", "kde_ise", "delta_exceedance", "outliers_coverage"],
          scales: ["delta_mean", "delta_median", "delta_iqr", "delta_mad", "cohens_d"],
          coverage: ["tvd", "js", "kl", "psi", "entropy_delta", "gini_delta"] } },
        conditional: { desc: { en: "Pairs of columns", es: "Pares de columnas", zh: "列与列之间" }, subs: {
          num_num: ["pearson", "spearman", "dcor", "mi", "correlation_matrix"],
          num_cat: ["eta_squared", "point_biserial", "kruskal_epsilon"],
          cat_cat: ["cramers_v", "theils_u", "chi2_stat"] } },
      },
    },
    utility: {
      color: "var(--c-uti)", cls: "u",
      desc: { en: "Can it replace the real table for training a model?", es: "¿Puede sustituir a la tabla real para entrenar un modelo?", zh: "它能代替真实表格来训练模型吗？" },
      cats: {
        ml_efficiency: { desc: { en: "Models trained on synthetic, tested on real", es: "Modelos entrenados con lo sintético y probados con lo real", zh: "用合成数据训练，在真实数据上测试" }, subs: {
          standalone: ["tts", "tstr", "trts", "ttrs"],
          aggregate: ["ml_efficiency"] } },
        probabilistic: { desc: { en: "How sure the model is of the real labels", es: "Lo seguro que está el modelo de las etiquetas reales", zh: "模型对真实标签有多确定" }, subs: {
          "": ["log_loss"] } },
      },
    },
    privacy: {
      color: "var(--c-pri)", cls: "p",
      desc: { en: "Does it reveal the people in the training set?", es: "¿Revela a las personas del conjunto de entrenamiento?", zh: "它会暴露训练集中的个人吗？" },
      cats: {
        dataset_based: { desc: { en: "Measured on the tables, with a real holdout", es: "Medida sobre las tablas, con un holdout real", zh: "在表格上测量，使用真实留出集" }, subs: {
          attacks: ["mia", "inference_attack", "record_linkage"],
          syntactic: ["k_anonymity", "l_diversity", "t_closeness"],
          empirical_similarity: ["dcr", "nnaa"] } },
        mechanism_based: { desc: { en: "From the generation mechanism", es: "Según el mecanismo de generación", zh: "取决于生成机制" }, subs: {
          "": ["differential_privacy"] } },
      },
    },
  };
  const DIM_NAME = { fidelity: "dim.f", utility: "dim.u", privacy: "dim.p" };

  // ------------------------------------------------------------------ taxonomy explorer
  function buildTaxonomy() {
    const grid = $("#tax-grid");
    if (!grid) return;
    const open = new Set($$(".tax-cat > button[aria-expanded='true']", grid).map((b) => b.getAttribute("aria-controls")));
    const first = !grid.querySelector(".tax-col");
    grid.innerHTML = "";
    for (const [dim, d] of Object.entries(TAXONOMY)) {
      const col = document.createElement("article");
      col.className = "tax-col";
      col.style.setProperty("--dim", d.color);
      col.innerHTML = `<header><h3>${t(DIM_NAME[dim], dim)}</h3><p class="tax-desc">${d.desc[LANG] || d.desc.en}</p></header>`;
      Object.entries(d.cats).forEach(([cat, c], k) => {
        const id = `tax-${dim}-${cat}`;
        const isOpen = first ? k === 0 : open.has(id);
        const total = Object.values(c.subs).reduce((m, l) => m + l.length, 0);
        const wrap = document.createElement("div");
        wrap.className = "tax-cat";
        const subsHtml = Object.entries(c.subs).map(([sub, list]) =>
          `<div class="tax-sub">${sub ? `<h4>${sub.replace(/_/g, " ")}</h4>` : ""}<ul>${list.map((m) => `<li>${dim}.${m}</li>`).join("")}</ul></div>`
        ).join("");
        wrap.innerHTML =
          `<button type="button" aria-expanded="${isOpen}" aria-controls="${id}"><span>${cat.replace(/_/g, " ")}<small>${total}</small></span><span class="chev" aria-hidden="true">›</span></button>` +
          `<div class="tax-body" id="${id}" ${isOpen ? "" : "hidden"}><p class="tax-cat-desc">${c.desc[LANG] || c.desc.en}</p>${subsHtml}</div>`;
        const btn = wrap.querySelector("button");
        const body = wrap.querySelector(".tax-body");
        btn.addEventListener("click", () => {
          const wasOpen = btn.getAttribute("aria-expanded") === "true";
          btn.setAttribute("aria-expanded", String(!wasOpen));
          if (wasOpen) { body.hidden = true; }
          else {
            body.hidden = false;
            if (window.gsap && !reduceMotion) gsap.from(body.querySelectorAll("li"), { opacity: 0, y: 6, stagger: 0.015, duration: 0.3, ease: "power2.out" });
          }
          if (window.ScrollTrigger) ScrollTrigger.refresh();
        });
        col.appendChild(wrap);
      });
      grid.appendChild(col);
    }
  }

  // ------------------------------------------------------------------ hero tree (SVG, left to right)
  // composite (L4) → dimensions (L3) → categories (L2) → subcategories (L1) → metrics
  const SVGNS = "http://www.w3.org/2000/svg";
  function el(name, attrs, parent) {
    const e = document.createElementNS(SVGNS, name);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function buildHeroTree() {
    const svg = $("#hero-tree");
    if (!svg) return null;
    const X = { root: 44, dim: 160, cat: 292, sub: 452, leaf: 552 };
    const W = { root: 84, dim: 80, cat: 116, sub: 152 };
    const BOX = 26, ROW = 34, DIM_GAP = 20, TOP = 78;
    const gEdges = el("g", {}, svg), gRoutes = el("g", { class: "routes" }, svg), gPulse = el("g", { class: "pulses" }, svg);
    const gNodes = el("g", {}, svg), gLeaves = el("g", {}, svg);
    const mid = (a, b) => (a + b) / 2;

    // level headings
    [["L4", "tree.l4", "overall score", X.root], ["L3", "tree.l3", "dimensions", X.dim], ["L2", "tree.l2", "categories", X.cat],
     ["L1", "tree.l1", "subcategories", X.sub], ["", "tree.m", "metrics", X.leaf + 30]].forEach(([lv, key, en, x]) => {
      if (lv) { const a = el("text", { x, y: 22, "text-anchor": "middle", class: "lvl-num" }, svg); a.textContent = lv; }
      const b = el("text", { x, y: lv ? 38 : 30, "text-anchor": "middle", class: "lvl", "data-i18n": key }, svg);
      DICT.en[key] = en; b.textContent = t(key, en);
    });

    const node = (x, y, label, cls, w) => {
      const g = el("g", { class: `node ${cls}`, transform: `translate(${x},${y})` }, gNodes);
      el("rect", { x: -w / 2, y: -BOX / 2, width: w, height: BOX, rx: 8 }, g);
      const tx = el("text", { x: 0, y: 4, "text-anchor": "middle" }, g); tx.textContent = label;
      return g;
    };
    const link = (x1, y1, x2, y2, cls) => {
      const mx = (x1 + x2) / 2;
      return el("path", { d: `M${x1} ${y1} C${mx} ${y1} ${mx} ${y2} ${x2} ${y2}`, class: `edge ${cls}` }, gEdges);
    };

    // one row per subcategory (or per category that has none)
    let y = TOP;
    const dimY = [];
    const leafDots = [];
    Object.entries(TAXONOMY).forEach(([dim, d], i) => {
      if (i) y += DIM_GAP;
      const catYs = [];
      Object.entries(d.cats).forEach(([cat, c]) => {
        const rowYs = [];
        Object.entries(c.subs).forEach(([sub, list]) => {
          rowYs.push({ y, sub, list });
          y += ROW;
        });
        const cy = (rowYs[0].y + rowYs[rowYs.length - 1].y) / 2;
        catYs.push({ cat, y: cy, rows: rowYs });
      });
      const dy = (catYs[0].y + catYs[catYs.length - 1].y) / 2;
      dimY.push({ dim, d, y: dy, cats: catYs });
    });
    const rootY = (dimY[0].y + dimY[dimY.length - 1].y) / 2;
    const rootNode = node(X.root, rootY, "composite", "root", W.root);

    dimY.forEach(({ dim, d, y: dy, cats }) => {
      link(X.root + W.root / 2, rootY, X.dim - W.dim / 2, dy, d.cls);
      node(X.dim, dy, dim, d.cls, W.dim);
      cats.forEach(({ cat, y: cy, rows }) => {
        link(X.dim + W.dim / 2, dy, X.cat - W.cat / 2, cy, d.cls);
        node(X.cat, cy, cat.replace(/_/g, " "), d.cls, W.cat);
        rows.forEach(({ y: ry, sub, list }) => {
          let from;
          if (sub) {
            link(X.cat + W.cat / 2, cy, X.sub - W.sub / 2, ry, `${d.cls} edge-sub`);
            node(X.sub, ry, sub.replace(/_/g, " "), `${d.cls} sub`, W.sub);
            from = X.sub + W.sub / 2;
          } else {
            from = X.cat + W.cat / 2;   // no subcategory: the metrics hang from the category
            el("path", { d: `M${from} ${cy} L${X.leaf - 8} ${ry}`, class: `edge ${d.cls} edge-skip` }, gEdges);
            from = X.leaf - 8;
          }
          const last = X.leaf + (list.length - 1) * 13;
          el("path", { d: `M${from} ${ry} L${last} ${ry}`, class: `edge ${d.cls} edge-leaf` }, gEdges);
          // route of a metric's score up to the composite (right to left)
          const catR = X.cat + W.cat / 2, catL = X.cat - W.cat / 2, dimR = X.dim + W.dim / 2, dimL = X.dim - W.dim / 2, rootR = X.root + W.root / 2;
          const up = (sub
            ? `L${X.sub + W.sub / 2} ${ry} L${X.sub - W.sub / 2} ${ry} C${mid(catR, X.sub - W.sub / 2)} ${ry} ${mid(catR, X.sub - W.sub / 2)} ${cy} ${catR} ${cy}`
            : `L${X.leaf - 8} ${ry} L${catR} ${cy}`) +
            ` L${catL} ${cy} C${mid(dimR, catL)} ${cy} ${mid(dimR, catL)} ${dy} ${dimR} ${dy}` +
            ` L${dimL} ${dy} C${mid(rootR, dimL)} ${dy} ${mid(rootR, dimL)} ${rootY} ${rootR} ${rootY}`;
          list.forEach((m, j) => {
            const lx = X.leaf + j * 13;
            const dot = el("circle", { cx: lx, cy: ry, r: 3.4, class: `leaf ${d.cls}` }, gLeaves);
            const route = el("path", { d: `M${lx} ${ry} ${up}`, class: "route" }, gRoutes);
            leafDots.push({ dot, route, cls: d.cls });
          });
        });
      });
    });
    svg.setAttribute("viewBox", `0 0 660 ${Math.ceil(y + 6)}`);
    return { svg, edges: $$(".edge", svg), nodes: $$(".node", svg), leaves: leafDots, gPulse, rootNode };
  }

  // ------------------------------------------------------------------ calibration demo
  function setupCalibration() {
    const input = $("#calib-input");
    if (!input) return;
    const lower = 0.30, upper = 0.80;
    const raw = $("#calib-raw"), out = $("#calib-out"), thumb = $("#calib-thumb");
    const update = () => {
      const s = input.value / 100;
      const c = Math.min(1, Math.max(0, (s - lower) / (upper - lower)));
      raw.textContent = fmt(s);
      out.textContent = fmt(c);
      thumb.style.setProperty("--x", `${s * 100}%`);
      out.style.color = c >= 0.999 ? "var(--c-fid)" : c <= 0.001 ? "var(--c-pri)" : "";
    };
    input.addEventListener("input", update);
    update();
  }

  // ------------------------------------------------------------------ aggregation demo
  // ssd as in metis/infrastructure/metrics/aggregation/stochastic_dominance.py
  function ssd(xs, lambda = 3) {
    if (xs.every((x) => Math.abs(x - xs[0]) < 1e-12)) return xs[0];
    const mean = xs.reduce((a, b) => a + b, 0) / xs.length;
    const m = xs.reduce((a, x) => a + Math.exp(-lambda * x), 0) / xs.length;
    const ce = -Math.log(m) / lambda;
    return Math.min(mean, Math.max(Math.min(...xs), ce));
  }
  function setupAggregation() {
    const ids = ["af", "au", "ap"];
    const inputs = ids.map((id) => document.getElementById(id));
    if (inputs.some((i) => !i)) return;
    const meanOut = $("#agg-mean"), ssdOut = $("#agg-ssd");
    const update = () => {
      const xs = inputs.map((i) => i.value / 100);
      inputs.forEach((i, k) => { $(`output[data-for="${ids[k]}"]`).textContent = fmt(xs[k]); });
      meanOut.textContent = fmt(xs.reduce((a, b) => a + b, 0) / 3);
      ssdOut.textContent = fmt(ssd(xs));
    };
    inputs.forEach((i) => i.addEventListener("input", update));
    update();
  }

  // ------------------------------------------------------------------ tabs
  function setupTabs() {
    $$("[data-tabs]").forEach((root) => {
      const tabs = $$('[role="tab"]', root);
      const select = (t) => {
        tabs.forEach((x) => {
          const on = x === t;
          x.setAttribute("aria-selected", String(on));
          x.tabIndex = on ? 0 : -1;
          document.getElementById(x.getAttribute("aria-controls")).hidden = !on;
        });
      };
      tabs.forEach((t, i) => {
        t.addEventListener("click", () => select(t));
        t.addEventListener("keydown", (e) => {
          const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
          if (!d) return;
          const n = tabs[(i + d + tabs.length) % tabs.length];
          n.focus(); select(n);
        });
      });
    });
  }

  // ------------------------------------------------------------------ copy buttons
  const toast = $(".toast");
  let toastTimer;
  function notify(msg) {
    if (!toast) return;
    toast.textContent = msg;
    toast.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toast.classList.remove("show"), 1600);
  }
  async function copy(text) {
    try { await navigator.clipboard.writeText(text); notify(t("copied", "Copied to clipboard")); }
    catch { notify(t("copyfail", "Select the text to copy it")); }
  }
  function setupCopy() {
    $$("[data-copy]").forEach((b) => b.addEventListener("click", () => copy(b.dataset.copy)));
    $$("pre .copy").forEach((b) => b.addEventListener("click", () => copy(b.parentElement.querySelector("code").innerText)));
  }

  // ------------------------------------------------------------------ light syntax colouring
  function highlight(nodes) {
    (nodes || $$("pre.code code")).forEach((c) => {
      const lang = c.parentElement.dataset.lang;
      let h = c.innerHTML;
      if (lang === "bash" || lang === "yaml") {
        h = h.replace(/(^|\n)(\s*#[^\n]*)/g, '$1<span class="c">$2</span>');
      }
      if (lang === "python") {
        h = h.replace(/(#[^\n]*)/g, '<span class="c">$1</span>')
             .replace(/\b(import|from|as)\b/g, '<span class="k">$1</span>')
             .replace(/("[^"\n]*")/g, '<span class="s">$1</span>');
      }
      if (lang === "yaml") {
        h = h.replace(/(^|\n)(\s*-?\s*)([A-Za-z_]+)(:)/g, '$1$2<span class="k">$3</span>$4')
             .replace(/("[^"\n]*")/g, '<span class="s">$1</span>');
      }
      if (lang === "bash") {
        h = h.replace(/(^|\n)(pip|metis|python)\b/g, '$1<span class="k">$2</span>');
      }
      c.innerHTML = h;
    });
  }

  // ------------------------------------------------------------------ language switch
  function setupLanguage() {
    $$("[data-i18n]").forEach((n) => { DICT.en[n.dataset.i18n] = n.innerHTML; });
    DICT.en["doc.title"] = document.title;
    $$("a[data-docs]").forEach((a) => { a.dataset.hrefEn = a.getAttribute("href"); });
    let saved = null;
    try { saved = localStorage.getItem("metis-lang"); } catch { /* private mode */ }
    const wanted = new URLSearchParams(location.search).get("lang");
    const nav = (navigator.language || "").toLowerCase().slice(0, 2);
    const initial = [wanted, saved, nav].find((l) => LANGS.includes(l)) || "en";
    applyLanguage(initial, false);
    const btn = $(".lang");
    if (btn) btn.addEventListener("click", (e) => {
      const picked = e.target.closest("[data-lang]");
      const next = picked ? picked.dataset.lang : LANGS[(LANGS.indexOf(LANG) + 1) % LANGS.length];
      if (next === LANG) return;
      applyLanguage(next, true);
      try { localStorage.setItem("metis-lang", next); } catch { /* ignore */ }
    });
  }
  function applyLanguage(lang, rebuild) {
    LANG = lang;
    document.documentElement.lang = lang === "zh" ? "zh-Hans" : lang;
    document.title = t("doc.title");
    const codes = [];
    $$("[data-i18n]").forEach((n) => {
      const v = t(n.dataset.i18n, null);
      if (v === null) return;
      if (n instanceof SVGElement) n.textContent = v;
      else n.innerHTML = v;
      if (n.matches("pre.code code")) codes.push(n);
    });
    highlight(codes);
    // docs: English at docs/..., Spanish at docs/es/..., Chinese at docs/zh/...
    $$("a[data-docs]").forEach((a) => {
      const en = a.dataset.hrefEn;
      a.setAttribute("href", lang === "en" ? en : en.replace(/^docs\//, `docs/${lang}/`));
    });
    $$(".lang [data-lang]").forEach((s) => s.classList.toggle("on", s.dataset.lang === lang));
    if (rebuild) { buildTaxonomy(); setupAggregationLabels(); if (window.ScrollTrigger) ScrollTrigger.refresh(); }
  }
  function setupAggregationLabels() {
    // outputs inside translated labels are re-created: refresh their values
    const ev = new Event("input");
    $$(".agg-sliders input").forEach((i) => i.dispatchEvent(ev));
  }

  // ------------------------------------------------------------------ header state
  function setupHeader() {
    const header = $(".site-header");
    const onScroll = () => header.classList.toggle("scrolled", window.scrollY > 40);
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }

  // ------------------------------------------------------------------ motion
  function setupMotion(tree) {
    if (reduceMotion || !window.gsap || !window.ScrollTrigger) return;
    gsap.registerPlugin(ScrollTrigger);
    if (window.SplitText) gsap.registerPlugin(SplitText);

    // smooth scroll
    if (window.Lenis) {
      const lenis = new Lenis({ lerp: 0.1, smoothWheel: true });
      lenis.on("scroll", ScrollTrigger.update);
      gsap.ticker.add((t) => lenis.raf(t * 1000));
      gsap.ticker.lagSmoothing(0);
      $$('a[href^="#"]').forEach((a) => a.addEventListener("click", (e) => {
        const id = a.getAttribute("href");
        const target = id === "#top" ? 0 : $(id);
        if (target === null) return;
        e.preventDefault();
        lenis.scrollTo(target, { offset: -70 });
      }));
    }

    // hero intro
    const tl = gsap.timeline({ defaults: { ease: "power3.out" } });
    const title = $(".hero-title");
    if (window.SplitText && title) {
      const split = new SplitText(title, { type: "words", wordsClass: "w" });
      tl.from(split.words, { yPercent: 60, opacity: 0, rotate: 3, stagger: 0.09, duration: 1 });
    } else {
      tl.from(title, { y: 40, opacity: 0, duration: 0.9 });
    }
    tl.from([".eyebrow", ".lead", ".cta-row", ".install-pill"], { y: 22, opacity: 0, stagger: 0.08, duration: 0.7 }, "-=0.55");

    if (tree) {
      tree.edges.forEach((p) => {
        const len = p.getTotalLength();
        p.style.strokeDasharray = len;
        p.style.strokeDashoffset = len;
      });
      tl.from(tree.nodes, { opacity: 0, scale: 0.6, transformOrigin: "50% 50%", stagger: 0.04, duration: 0.5 }, 0.3)
        .to(tree.edges, { strokeDashoffset: 0, duration: 1.1, stagger: 0.004, ease: "power2.inOut" }, 0.4)
        .from(tree.leaves.map((l) => l.dot), { opacity: 0, scale: 0, transformOrigin: "50% 50%", stagger: 0.012, duration: 0.4 }, 1.0);
      // idle: metrics light up and their score travels to the composite
      const dots = tree.leaves.map((l) => l.dot);
      gsap.to(dots, { opacity: 0.4, duration: 0.6, delay: 1.8 });
      let running = true;
      const busy = new Set();
      ScrollTrigger.create({ trigger: ".hero", start: "top top", end: "bottom top", onToggle: (st) => { running = st.isActive || window.scrollY < 10; } });
      const fire = () => {
        const free = tree.leaves.filter((l) => !busy.has(l));
        const leaf = free[Math.floor(Math.random() * free.length)];
        if (!leaf) return;
        busy.add(leaf);
        const { dot, route } = leaf;
        const len = route.getTotalLength();
        const color = getComputedStyle(dot).fill;
        // the metric activates
        gsap.timeline()
          .to(dot, { opacity: 1, attr: { r: 6 }, duration: 0.25, ease: "power2.out" })
          .to(dot, { attr: { r: 3.4 }, duration: 0.5, ease: "power2.inOut" })
          .to(dot, { opacity: 0.4, duration: 1.2 }, "+=1.2");
        const ring = el("circle", { cx: dot.getAttribute("cx"), cy: dot.getAttribute("cy"), r: 4, class: "ring", stroke: color }, tree.gPulse);
        gsap.to(ring, { attr: { r: 14 }, opacity: 0, duration: 0.9, ease: "power2.out", onComplete: () => ring.remove() });
        // a white point leaves it and climbs to the composite
        const p = el("circle", { r: 4, class: "pulse" }, tree.gPulse);
        const tail = el("circle", { r: 2.8, class: "pulse tail" }, tree.gPulse);
        const o = { d: 0 };
        gsap.to(o, { d: len, duration: 1.6 + len / 600, ease: "power1.inOut", delay: 0.15,
          onUpdate: () => {
            const a = route.getPointAtLength(o.d), b = route.getPointAtLength(Math.max(0, o.d - 9));
            p.setAttribute("cx", a.x); p.setAttribute("cy", a.y);
            tail.setAttribute("cx", b.x); tail.setAttribute("cy", b.y);
          },
          onComplete: () => {
            p.remove(); tail.remove(); busy.delete(leaf);
            gsap.fromTo(tree.rootNode, { filter: "drop-shadow(0 0 0px rgba(255,255,255,0))" },
              { filter: "drop-shadow(0 0 9px rgba(255,255,255,.9))", duration: 0.22, yoyo: true, repeat: 1 });
          } });
      };
      const loop = () => { if (running && !document.hidden) fire(); gsap.delayedCall(0.38 + Math.random() * 0.35, loop); };
      gsap.delayedCall(2.4, () => { fire(); fire(); loop(); });
      // parallax on the background
      gsap.to(".hero-bg .blob", { yPercent: 18, ease: "none", scrollTrigger: { trigger: ".hero", start: "top top", end: "bottom top", scrub: true } });
      gsap.to(".hero-visual", { yPercent: -8, ease: "none", scrollTrigger: { trigger: ".hero", start: "top top", end: "bottom top", scrub: true } });
    }

    // counters
    $$(".stat-num[data-count]").forEach((n) => {
      const end = +n.dataset.count; const o = { v: 0 };
      gsap.to(o, { v: end, duration: 1.4, ease: "power2.out", delay: 0.6, onUpdate: () => { n.textContent = Math.round(o.v); } });
    });

    // section titles
    $$(".reveal-title").forEach((h) => {
      if (window.SplitText) {
        const s = new SplitText(h, { type: "lines,words", linesClass: "line" });
        gsap.from(s.words, { yPercent: 100, opacity: 0, stagger: 0.03, duration: 0.8, ease: "power3.out", scrollTrigger: { trigger: h, start: "top 85%" } });
      } else {
        gsap.from(h, { y: 30, opacity: 0, duration: 0.8, scrollTrigger: { trigger: h, start: "top 85%" } });
      }
    });
    // generic reveal
    gsap.set(".reveal", { opacity: 0, y: 36 });
    ScrollTrigger.batch(".reveal", {
      start: "top 88%",
      onEnter: (els) => gsap.fromTo(els, { y: 36, opacity: 0 }, { y: 0, opacity: 1, stagger: 0.08, duration: 0.8, ease: "power3.out", overwrite: true }),
      once: true,
    });

    // problem cards
    ScrollTrigger.create({ trigger: ".chips", start: "top 80%", once: true,
      onEnter: () => $$(".chip").forEach((c, i) => setTimeout(() => c.style.setProperty("--fill", c.dataset.to), 200 + i * 180)) });
    gsap.from(".tri-bar", { scaleY: 0, stagger: 0.15, duration: 0.9, ease: "power3.out", scrollTrigger: { trigger: ".tri", start: "top 80%" } });
    gsap.from(".gauge-mark", { left: "0%", duration: 1.2, ease: "power3.out", scrollTrigger: { trigger: ".gauge", start: "top 80%" } });

    // how it works: horizontal pinned scroll on wide screens
    const mm = gsap.matchMedia();
    mm.add("(min-width: 1024px)", () => {
      const how = $(".how"), track = $(".how-track");
      how.classList.add("is-horizontal");
      const dist = () => track.scrollWidth - window.innerWidth + 40;
      const tween = gsap.to(track, {
        x: () => -dist(), ease: "none",
        scrollTrigger: { trigger: how, start: "top top", end: () => `+=${dist()}`, pin: true, scrub: 0.6, invalidateOnRefresh: true, anticipatePin: 1 },
      });
      gsap.to(".how-progress span", { width: "100%", ease: "none", scrollTrigger: { trigger: how, start: "top top", end: () => `+=${dist()}`, scrub: true } });
      $$(".h-bar i").forEach((b) => gsap.from(b, { scaleX: 0, duration: 1, ease: "power3.out", scrollTrigger: { trigger: b, containerAnimation: tween, start: "left 85%" } }));
      return () => how.classList.remove("is-horizontal");
    });
    mm.add("(max-width: 1023px)", () => {
      $$(".step").forEach((s) => gsap.from(s, { y: 40, opacity: 0, duration: 0.8, ease: "power3.out", scrollTrigger: { trigger: s, start: "top 85%" } }));
      $$(".h-bar i").forEach((b) => gsap.from(b, { scaleX: 0, duration: 1, scrollTrigger: { trigger: b, start: "top 90%" } }));
    });

    // fonts change layout: refresh once loaded
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => ScrollTrigger.refresh());
  }

  // ------------------------------------------------------------------ boot
  function boot() {
    const tree = buildHeroTree();
    setupLanguage();
    buildTaxonomy();
    highlight($$("pre.code code:not([data-i18n])"));
    setupCalibration();
    setupAggregation();
    setupTabs();
    setupCopy();
    setupHeader();
    // SplitText measures lines: wait for the web fonts (at most 1.5 s)
    const fontsReady = document.fonts && document.fonts.ready ? document.fonts.ready : Promise.resolve();
    Promise.race([fontsReady, new Promise((r) => setTimeout(r, 1500))]).then(() => setupMotion(tree));
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();
