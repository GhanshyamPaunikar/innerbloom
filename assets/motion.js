/* Gentle motion for Innerbloom: charts grow in and numbers count up the first time
   a view shows them. Nothing moves for people who ask their computer for less motion. */
(() => {
  const still = matchMedia("(prefers-reduced-motion: reduce)");
  const HOSTS = "#stat-grid,#daily-rhythm,#heatmap,#writing-year,#emotion-bars,#tag-cloud,#mood-week-compare,#theme-count,#themes-summary,#wellbeing-row";
  const COUNT = ".stat-card .value,.month-totals strong,#mood-week-compare strong,#theme-count,.year-head strong,.year-foot strong,.feeling-donut figcaption strong,.feeling-ledger strong";
  const ITEMS = [".rhythm-day", ".writing-day", ".feeling-ledger>div", ".topic-ledger button", ".stat-card", ".donut-seg", ".stat-spark rect", ".stat-dots i", ".stat-mix i", ".wellbeing-card"];
  const shown = new Map(); // host id + content -> when it first animated during this visit
  const ANIMATING_MS = 1600;

  document.addEventListener("innerbloom:view", () => shown.clear());

  function stagger(host) {
    for (const sel of ITEMS) host.querySelectorAll(sel).forEach((el, i) => { if (!el.style.getPropertyValue("--i")) el.style.setProperty("--i", i); });
  }

  function countUp(host) {
    const els = host.matches(COUNT) ? [host] : [...host.querySelectorAll(COUNT)];
    for (const el of els) {
      const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
      let node; while ((node = walker.nextNode()) && !/\d/.test(node.data));
      if (!node) continue;
      const m = node.data.match(/^(\s*)(\d[\d,]*(?:\.\d+)?)([\s\S]*)$/);
      if (!m) continue;
      const raw = m[2], end = parseFloat(raw.replace(/,/g, ""));
      if (!isFinite(end) || end === 0) continue;
      const decimals = (raw.split(".")[1] || "").length, pad = /^0\d/.test(raw) ? raw.length : 0, commas = raw.includes(",");
      const fmt = v => { let s = commas ? v.toLocaleString(undefined, { minimumFractionDigits: decimals, maximumFractionDigits: decimals }) : v.toFixed(decimals); return pad ? s.padStart(pad, "0") : s; };
      const target = node, written = node.data, start = performance.now(), ms = Math.min(1100, 600 + end * 4);
      const tick = now => {
        if (!target.isConnected) return;
        const p = Math.min(1, (now - start) / ms), eased = 1 - Math.pow(1 - p, 3);
        target.data = p < 1 ? m[1] + fmt(decimals ? end * eased : Math.round(end * eased)) + m[3] : written;
        if (p < 1) requestAnimationFrame(tick);
      };
      target.data = m[1] + fmt(0) + m[3];
      requestAnimationFrame(tick);
      // A window that isn't on screen gets no frames, and a number must never stay wrong.
      setTimeout(() => { target.data = written; }, ms + 200);
    }
  }

  function settle(host) {
    const key = host.id + "|" + host.textContent.replace(/\s+/g, " ").trim();
    const first = shown.get(key), now = performance.now();
    host.style.removeProperty("--motion-offset");
    if (still.matches) { host.classList.add("motion-settled"); return; }
    if (first == null) {
      shown.set(key, now); host.classList.remove("motion-settled"); stagger(host); countUp(host);
    } else if (now - first < ANIMATING_MS) {
      // Drawn again mid-animation (the chart redraws when its box changes size): carry on from where it was.
      host.classList.remove("motion-settled"); stagger(host); host.style.setProperty("--motion-offset", `${-(now - first)}ms`);
    } else {
      host.classList.add("motion-settled");
    }
  }

  new MutationObserver(records => {
    const hosts = new Set();
    for (const r of records) {
      const el = r.target.nodeType === 1 ? r.target : r.target.parentElement;
      const host = el?.closest(HOSTS);
      if (host) hosts.add(host);
    }
    hosts.forEach(settle);
  }).observe(document.body, { childList: true, subtree: true });

  // Numbers already on the page when this file loads.
  document.querySelectorAll(HOSTS).forEach(h => { if (h.textContent.trim()) settle(h); });
})();
