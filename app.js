/* Shared Acoustic Visualization & Statistics Engine for KoreanConsonant */
(function (global) {
  "use strict";

  const LAR_COLORS = {
    "경음": { stroke: "#c2410c", fill: "rgba(234, 88, 12, 0.14)", text: "#c2410c", cls: "tag-fortis" },
    "평음": { stroke: "#1d4ed8", fill: "rgba(37, 99, 235, 0.13)", text: "#1d4ed8", cls: "tag-lenis" },
    "격음": { stroke: "#0f766e", fill: "rgba(13, 148, 136, 0.14)", text: "#0f766e", cls: "tag-aspirated" },
  };

  const LEARNER_COLORS = {
    "학습자 1|초기": "#2563eb",
    "학습자 1|후기": "#0f766e",
    "학습자 2|초기": "#ea580c",
    "학습자 2|후기": "#9333ea",
  };

  const CONSONANT_ORDER = ["ㅃ", "ㅂ", "ㅍ", "ㄸ", "ㄷ", "ㅌ", "ㄲ", "ㄱ", "ㅋ"];
  const CONSONANT_META = {
    "ㅃ": { place: "양순", laryngeal: "경음", ipa: "p*" },
    "ㅂ": { place: "양순", laryngeal: "평음", ipa: "p" },
    "ㅍ": { place: "양순", laryngeal: "격음", ipa: "pʰ" },
    "ㄸ": { place: "치조", laryngeal: "경음", ipa: "t*" },
    "ㄷ": { place: "치조", laryngeal: "평음", ipa: "t" },
    "ㅌ": { place: "치조", laryngeal: "격음", ipa: "tʰ" },
    "ㄲ": { place: "연구개", laryngeal: "경음", ipa: "k*" },
    "ㄱ": { place: "연구개", laryngeal: "평음", ipa: "k" },
    "ㅋ": { place: "연구개", laryngeal: "격음", ipa: "kʰ" },
  };

  const Y_MODES = {
    f0Semitone: {
      label: "후행 모음 onset F0 (Semitone, 화자 중앙값 기준)",
      short: "F0 (ST)",
      min: -6,
      max: 9,
      ticks: [-6, -4, -2, 0, 2, 4, 6, 8],
      zeroLine: 0,
      fmt: (v) => (v >= 0 ? "+" : "") + v.toFixed(2) + " ST",
    },
    onsetF0Hz: {
      label: "후행 모음 onset F0 (Hz, 원시값)",
      short: "F0 (Hz)",
      min: 140,
      max: 360,
      ticks: [140, 180, 220, 260, 300, 340],
      zeroLine: null,
      fmt: (v) => v.toFixed(1) + " Hz",
    },
    f0Z: {
      label: "후행 모음 onset F0 (화자 내 z-score)",
      short: "F0 (z)",
      min: -2.5,
      max: 3.5,
      ticks: [-2, -1, 0, 1, 2, 3],
      zeroLine: 0,
      fmt: (v) => (v >= 0 ? "+" : "") + v.toFixed(2) + " z",
    },
    h1h2Db: {
      label: "후행 모음 onset H1–H2 (dB, 성문 기식성 ↑ / 긴장성 ↓)",
      short: "H1–H2 (dB)",
      min: -10,
      max: 25,
      ticks: [-10, -5, 0, 5, 10, 15, 20, 25],
      zeroLine: 0,
      fmt: (v) => v.toFixed(1) + " dB",
    },
  };

  function mean(arr) {
    if (!arr.length) return null;
    return arr.reduce((a, b) => a + b, 0) / arr.length;
  }

  function sd(arr) {
    if (arr.length < 2) return 0;
    const m = mean(arr);
    return Math.sqrt(arr.reduce((acc, v) => acc + (v - m) ** 2, 0) / (arr.length - 1));
  }

  // Andrew's monotone chain convex hull for 2D points [{x, y}]
  function convexHull(pts) {
    if (pts.length < 3) return pts.slice();
    const sorted = pts.slice().sort((a, b) => (a.x === b.x ? a.y - b.y : a.x - b.x));
    const cross = (o, a, b) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
    const lower = [];
    for (const p of sorted) {
      while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
      lower.push(p);
    }
    const upper = [];
    for (let i = sorted.length - 1; i >= 0; i--) {
      const p = sorted[i];
      while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
      upper.push(p);
    }
    upper.pop();
    lower.pop();
    return lower.concat(upper);
  }

  // 2D Covariance ellipse (default 1.5 sigma) in data coordinates
  function covarianceEllipsePoints(pts, scale = 1.5, steps = 48) {
    if (pts.length < 4) return null;
    const mx = mean(pts.map((p) => p.x));
    const my = mean(pts.map((p) => p.y));
    let cxx = 0, cyy = 0, cxy = 0;
    for (const p of pts) {
      const dx = p.x - mx;
      const dy = p.y - my;
      cxx += dx * dx;
      cyy += dy * dy;
      cxy += dx * dy;
    }
    const denom = pts.length - 1;
    cxx /= denom;
    cyy /= denom;
    cxy /= denom;

    const trace = cxx + cyy;
    const det = cxx * cyy - cxy * cxy;
    const disc = Math.max(0, trace * trace / 4 - det);
    const l1 = Math.max(1e-6, trace / 2 + Math.sqrt(disc));
    const l2 = Math.max(1e-6, trace / 2 - Math.sqrt(disc));
    const angle = 0.5 * Math.atan2(2 * cxy, cxx - cyy);
    const rx = scale * Math.sqrt(l1);
    const ry = scale * Math.sqrt(l2);

    const out = [];
    const cosA = Math.cos(angle);
    const sinA = Math.sin(angle);
    for (let i = 0; i < steps; i++) {
      const t = (2 * Math.PI * i) / steps;
      const ex = rx * Math.cos(t);
      const ey = ry * Math.sin(t);
      out.push({
        x: mx + ex * cosA - ey * sinA,
        y: my + ex * sinA + ey * cosA,
      });
    }
    return { mx, my, points: out };
  }

  function svgEl(tag, attrs = {}, text = null) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) {
      el.setAttribute(k, String(v));
    }
    if (text !== null) el.textContent = text;
    return el;
  }

  function downloadFile(filename, content, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function toCsv(rows, columns) {
    const esc = (v) => {
      if (v === null || v === undefined) return "";
      const s = String(v);
      return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
    };
    const header = columns.map(esc).join(",");
    const body = rows.map((r) => columns.map((c) => esc(r[c])).join(",")).join("\n");
    return "\uFEFF" + header + "\n" + body;
  }

  function parseCsv(text) {
    const lines = text.replace(/^\uFEFF/, "").split(/\r?\n/).filter((l) => l.trim().length > 0);
    if (lines.length < 2) return [];
    const splitLine = (line) => {
      const out = [];
      let cur = "", inQ = false;
      for (let i = 0; i < line.length; i++) {
        const ch = line[i];
        if (ch === '"') {
          if (inQ && line[i + 1] === '"') { cur += '"'; i++; }
          else inQ = !inQ;
        } else if (ch === "," && !inQ) {
          out.push(cur.trim()); cur = "";
        } else cur += ch;
      }
      out.push(cur.trim());
      return out;
    };
    const headers = splitLine(lines[0]);
    return lines.slice(1).map((l) => {
      const vals = splitLine(l);
      const obj = {};
      headers.forEach((h, i) => { obj[h] = vals[i] ?? ""; });
      return obj;
    });
  }

  function showTooltip(tooltipEl, evt, html) {
    tooltipEl.innerHTML = html;
    tooltipEl.style.display = "block";
    const pad = 14;
    let x = evt.clientX + pad;
    let y = evt.clientY + pad;
    const rect = tooltipEl.getBoundingClientRect();
    if (x + rect.width > window.innerWidth - 12) x = evt.clientX - rect.width - pad;
    if (y + rect.height > window.innerHeight - 12) y = evt.clientY - rect.height - pad;
    tooltipEl.style.left = x + "px";
    tooltipEl.style.top = y + "px";
  }

  function hideTooltip(tooltipEl) {
    tooltipEl.style.display = "none";
  }

  // Main reusable SVG scatter / ellipse / hull / trajectory renderer
  function renderStopChart(opts) {
    const {
      svg,
      tooltipEl,
      refTokens,
      learnerTokens = [],
      yMode = "f0Semitone",
      showEllipses = true,
      showHulls = false,
      showCentroids = true,
      showRefGlyphs = true,
      showTrajectories = false,
    } = opts;

    const W = 980, H = 600;
    const margin = { top: 28, right: 34, bottom: 58, left: 76 };
    const plotW = W - margin.left - margin.right;
    const plotH = H - margin.top - margin.bottom;

    const xMin = 0, xMax = 150;
    const xTicks = [0, 20, 40, 60, 80, 100, 120, 140];
    const ySpec = Y_MODES[yMode] || Y_MODES.f0Semitone;

    const sx = (v) => margin.left + ((Math.max(xMin, Math.min(xMax, v)) - xMin) / (xMax - xMin)) * plotW;
    const sy = (v) => margin.top + plotH - ((Math.max(ySpec.min, Math.min(ySpec.max, v)) - ySpec.min) / (ySpec.max - ySpec.min)) * plotH;

    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.innerHTML = "";

    // Clip path & arrow marker
    const defs = svgEl("defs");
    const clip = svgEl("clipPath", { id: "plot-clip" });
    clip.appendChild(svgEl("rect", { x: margin.left, y: margin.top, width: plotW, height: plotH }));
    defs.appendChild(clip);

    Object.entries(LEARNER_COLORS).forEach(([k, col], idx) => {
      const marker = svgEl("marker", {
        id: `arrow-${idx}`,
        viewBox: "0 0 10 10",
        refX: "8",
        refY: "5",
        markerWidth: "6",
        markerHeight: "6",
        orient: "auto-start-reverse",
      });
      marker.appendChild(svgEl("path", { d: "M 0 1.5 L 10 5 L 0 8.5 z", fill: col }));
      defs.appendChild(marker);
    });
    svg.appendChild(defs);

    // Plot background
    svg.appendChild(svgEl("rect", {
      x: margin.left, y: margin.top, width: plotW, height: plotH,
      fill: "#ffffff", stroke: "#cbd5e1", "stroke-width": 1,
    }));

    // Grid & ticks
    xTicks.forEach((t) => {
      const px = sx(t);
      svg.appendChild(svgEl("line", { x1: px, y1: margin.top, x2: px, y2: margin.top + plotH, class: "grid-line" }));
      svg.appendChild(svgEl("text", { x: px, y: margin.top + plotH + 20, "text-anchor": "middle", class: "axis-tick" }, String(t)));
    });

    ySpec.ticks.forEach((t) => {
      const py = sy(t);
      const isZero = ySpec.zeroLine !== null && t === ySpec.zeroLine;
      svg.appendChild(svgEl("line", {
        x1: margin.left, y1: py, x2: margin.left + plotW, y2: py,
        class: isZero ? "zero-line" : "grid-line",
      }));
      svg.appendChild(svgEl("text", {
        x: margin.left - 10, y: py + 4, "text-anchor": "end", class: "axis-tick",
      }, t > 0 && ySpec.zeroLine === 0 ? "+" + t : String(t)));
    });

    // Axis titles
    svg.appendChild(svgEl("text", {
      x: margin.left + plotW / 2, y: H - 14, "text-anchor": "middle", class: "axis-title",
    }, "VOT (ms)  ← 짧은 기식 (경음)  /  긴 기식 (평음·격음) →"));

    svg.appendChild(svgEl("text", {
      x: 20, y: margin.top + plotH / 2,
      transform: `rotate(-90 20 ${margin.top + plotH / 2})`,
      "text-anchor": "middle", class: "axis-title",
    }, ySpec.label));

    const plotG = svgEl("g", { "clip-path": "url(#plot-clip)" });
    svg.appendChild(plotG);

    // Filter valid tokens for selected yMode
    const validRef = refTokens.filter((t) => typeof t.votMs === "number" && typeof t[yMode] === "number" && !Number.isNaN(t[yMode]));

    // Group reference by laryngeal category
    const byLar = { "경음": [], "평음": [], "격음": [] };
    validRef.forEach((t) => { if (byLar[t.laryngeal]) byLar[t.laryngeal].push(t); });

    // 1. Regions (convex hull / 1.5-sigma ellipse)
    ["평음", "경음", "격음"].forEach((lar) => {
      const arr = byLar[lar];
      if (!arr || arr.length < 3) return;
      const col = LAR_COLORS[lar];
      const pts = arr.map((t) => ({ x: t.votMs, y: t[yMode] }));

      if (showHulls) {
        const hull = convexHull(pts);
        const ptStr = hull.map((p) => `${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
        plotG.appendChild(svgEl("polygon", {
          points: ptStr,
          fill: col.fill,
          stroke: col.stroke,
          "stroke-width": 1.3,
          "stroke-dasharray": "4 3",
          "fill-opacity": 0.75,
        }));
      }

      if (showEllipses) {
        const ell = covarianceEllipsePoints(pts, 1.5);
        if (ell) {
          const ptStr = ell.points.map((p) => `${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
          plotG.appendChild(svgEl("polygon", {
            points: ptStr,
            fill: col.fill,
            stroke: col.stroke,
            "stroke-width": 2,
          }));
        }
      }
    });

    // 2. Reference glyph tokens
    if (showRefGlyphs) {
      const glyphOpacity = learnerTokens.length > 0 ? 0.42 : 0.82;
      validRef.forEach((t) => {
        const col = LAR_COLORS[t.laryngeal] || LAR_COLORS["평음"];
        const el = svgEl("text", {
          x: sx(t.votMs).toFixed(1),
          y: sy(t[yMode]).toFixed(1),
          fill: col.text,
          "font-size": learnerTokens.length > 0 ? "11" : "12.5",
          opacity: glyphOpacity,
          class: "ref-point",
        }, t.consonant);

        el.addEventListener("mousemove", (evt) => {
          const h12 = t.h1h2Db !== null && t.h1h2Db !== undefined ? `${t.h1h2Db.toFixed(1)} dB` : "N/A";
          showTooltip(tooltipEl, evt, `
            <div class="tt-title">${t.consonant} (${t.laryngeal} · ${t.place}) — "${t.wordOrtho}"</div>
            <div class="tt-meta">
              화자: ${t.speakerId} (${t.file}, ${t.startSec}s) · 선행: ${t.prevLabel}<br>
              후행 모음: ${t.nextVowel}<br>
              VOT: <b>${t.votMs.toFixed(1)} ms</b> · F0: <b>${t.onsetF0Hz.toFixed(1)} Hz</b> (${t.f0Semitone >= 0 ? "+" : ""}${t.f0Semitone.toFixed(2)} ST)<br>
              H1–H2: <b>${h12}</b>
            </div>
          `);
        });
        el.addEventListener("mouseleave", () => hideTooltip(tooltipEl));
        plotG.appendChild(el);
      });
    }

    // 3. Reference centroids
    if (showCentroids) {
      ["경음", "평음", "격음"].forEach((lar) => {
        const arr = byLar[lar];
        if (!arr || !arr.length) return;
        const col = LAR_COLORS[lar];
        const cx = sx(mean(arr.map((t) => t.votMs)));
        const cy = sy(mean(arr.map((t) => t[yMode])));
        plotG.appendChild(svgEl("circle", {
          cx, cy, r: 15, fill: "#ffffff", stroke: col.stroke, "stroke-width": 2.4, opacity: 0.94,
        }));
        plotG.appendChild(svgEl("text", {
          x: cx, y: cy, fill: col.stroke, class: "centroid-tag",
        }, lar));
      });
    }

    // 4. Learner tokens & optional Initial -> Late trajectories
    const validLearner = learnerTokens.filter((t) => typeof t.votMs === "number" && typeof t[yMode] === "number" && !Number.isNaN(t[yMode]));
    if (showTrajectories && validLearner.length > 0) {
      const groups = {};
      validLearner.forEach((t) => {
        const key = `${t.learner}|${t.laryngeal}`;
        if (!groups[key]) groups[key] = { "초기": [], "후기": [] };
        if (groups[key][t.phase]) groups[key][t.phase].push(t);
      });
      Object.entries(groups).forEach(([key, phases]) => {
        if (!phases["초기"].length || !phases["후기"].length) return;
        const [learner, lar] = key.split("|");
        const x1 = sx(mean(phases["초기"].map((d) => d.votMs)));
        const y1 = sy(mean(phases["초기"].map((d) => d[yMode])));
        const x2 = sx(mean(phases["후기"].map((d) => d.votMs)));
        const y2 = sy(mean(phases["후기"].map((d) => d[yMode])));
        const colKey = `${learner}|후기`;
        const colIdx = Object.keys(LEARNER_COLORS).indexOf(colKey);
        plotG.appendChild(svgEl("line", {
          x1, y1, x2, y2,
          stroke: LEARNER_COLORS[colKey] || "#111827",
          "stroke-width": 2.8,
          "marker-end": `url(#arrow-${Math.max(0, colIdx)})`,
        }));
        plotG.appendChild(svgEl("circle", { cx: x1, cy: y1, r: 4.5, fill: LEARNER_COLORS[`${learner}|초기`] || "#2563eb", stroke: "#fff", "stroke-width": 1.5 }));
        plotG.appendChild(svgEl("text", {
          x: x2, y: y2 - 11, fill: LEARNER_COLORS[colKey] || "#111827",
          "font-size": "10.5", "font-weight": "700", "text-anchor": "middle",
        }, `${learner.replace("학습자 ", "L")} ${lar}`));
      });
    }

    validLearner.forEach((t) => {
      const col = LEARNER_COLORS[`${t.learner}|${t.phase}`] || "#111827";
      const px = sx(t.votMs);
      const py = sy(t[yMode]);
      plotG.appendChild(svgEl("circle", {
        cx: px, cy: py, r: 9.5, fill: "#ffffff", stroke: col, "stroke-width": 1.8, opacity: 0.92,
      }));
      const el = svgEl("text", {
        x: px, y: py, fill: col, "font-size": "11", class: "learner-point",
      }, t.consonant);

      el.addEventListener("mousemove", (evt) => {
        showTooltip(tooltipEl, evt, `
          <div class="tt-title">${t.learner} · ${t.phase} · ${t.consonant} (${t.laryngeal})</div>
          <div class="tt-meta">
            VOT: <b>${t.votMs.toFixed(1)} ms</b> · F0: <b>${t.onsetF0Hz.toFixed(1)} Hz</b> (${t.f0Semitone >= 0 ? "+" : ""}${t.f0Semitone.toFixed(2)} ST)<br>
            ${t.note ? "메모: " + t.note : ""}
          </div>
        `);
      });
      el.addEventListener("mouseleave", () => hideTooltip(tooltipEl));
      plotG.appendChild(el);
    });
  }

  global.KoreanConsonant = {
    LAR_COLORS,
    LEARNER_COLORS,
    CONSONANT_ORDER,
    CONSONANT_META,
    Y_MODES,
    mean,
    sd,
    renderStopChart,
    downloadFile,
    toCsv,
    parseCsv,
  };
})(window);
