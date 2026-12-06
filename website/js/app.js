/**
 * RenewableAI - Solar and Wind Energy Prediction System
 * Frontend Client JavaScript with Analytics & Benchmarking
 * Pillars Active:
 * - Pillar 1: AI for Solar Power Output Forecasting based on Weather Data
 * - Pillar 2: Wind Turbine Energy Prediction using Ensemble Regression Models
 * Techno India University, Kolkata (CSE)
 */

const API_BASE =
  window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1"
    ? (window.location.port === "8000" ? "" : "http://localhost:8000")
    : "";
const historyItems = [];
let predictionTotal = 0;
let currentTrendTab = "hourly";
let solarMode = "weather"; // 'weather' (Pillar 1) | 'profile'
let windMode = "speed";    // 'speed' (Pillar 2) | 'profile'

// Utility selector
const $ = (id) => document.getElementById(id);

// Set footer year
if ($("year")) {
  $("year").textContent = new Date().getFullYear();
}

// Mobile navigation toggle
const menuToggle = $("menuToggle");
const mainNav = $("mainNav");
if (menuToggle && mainNav) {
  menuToggle.addEventListener("click", () => {
    const isOpen = mainNav.classList.toggle("open");
    menuToggle.setAttribute("aria-expanded", String(isOpen));
  });

  document.querySelectorAll("#mainNav a").forEach(link => {
    link.addEventListener("click", () => {
      mainNav.classList.remove("open");
      menuToggle.setAttribute("aria-expanded", "false");
    });
  });
}

// Preset button helpers
window.setPreset = function (inputId, value) {
  const input = $(inputId);
  if (input) {
    input.value = Number(value).toFixed(inputId.includes("Speed") ? 1 : 4);
    input.focus();
  }
};

window.setSolarMode = function (mode) {
  solarMode = mode;
  const btnW = $("btnSolarModeWeather");
  const btnP = $("btnSolarModeProfile");
  const boxW = $("solarWeatherContainer");
  const boxP = $("solarProfileContainer");
  const badge = $("solarBadge");

  if (mode === "weather") {
    if (btnW) btnW.classList.add("active");
    if (btnP) btnP.classList.remove("active");
    if (boxW) boxW.style.display = "block";
    if (boxP) boxP.style.display = "none";
    if (badge) badge.textContent = "Weather-Driven AI";
  } else {
    if (btnW) btnW.classList.remove("active");
    if (btnP) btnP.classList.add("active");
    if (boxW) boxW.style.display = "none";
    if (boxP) boxP.style.display = "block";
    if (badge) badge.textContent = "Capacity Profile";
  }
};

window.setWindMode = function (mode) {
  windMode = mode;
  const btnS = $("btnWindModeSpeed");
  const btnP = $("btnWindModeProfile");
  const boxS = $("windSpeedContainer");
  const boxP = $("windProfileContainer");
  const badge = $("windBadge");

  if (mode === "speed") {
    if (btnS) btnS.classList.add("active");
    if (btnP) btnP.classList.remove("active");
    if (boxS) boxS.style.display = "block";
    if (boxP) boxP.style.display = "none";
    if (badge) badge.textContent = "Wind Velocity (m/s)";
  } else {
    if (btnS) btnS.classList.remove("active");
    if (btnP) btnP.classList.add("active");
    if (boxS) boxS.style.display = "none";
    if (boxP) boxP.style.display = "block";
    if (badge) badge.textContent = "Capacity Profile";
  }
};

window.setSolarWeatherPreset = function (rad, temp, clouds, hour) {
  const rIn = $("solarRadiation");
  const tIn = $("solarTemperature");
  const cIn = $("solarCloudCover");
  const hIn = $("solarHour");

  if (rIn) rIn.value = rad;
  if (tIn) tIn.value = Number(temp).toFixed(1);
  if (cIn) cIn.value = clouds;
  if (hIn) hIn.value = hour;

  updateWeatherLabels();
};

function updateWeatherLabels() {
  const rIn = $("solarRadiation");
  const tIn = $("solarTemperature");
  const cIn = $("solarCloudCover");
  const hIn = $("solarHour");

  if (rIn && $("valSolarRad")) $("valSolarRad").textContent = `${rIn.value} W/m²`;
  if (tIn && $("valSolarTemp")) $("valSolarTemp").textContent = `${Number(tIn.value).toFixed(1)} °C`;
  if (cIn && $("valSolarCloud")) $("valSolarCloud").textContent = `${cIn.value}%`;
  if (hIn && $("valSolarHour")) {
    const h = parseInt(hIn.value);
    $("valSolarHour").textContent = `${h < 10 ? '0' : ''}${h}:00 IST`;
  }
}

// Hook live feedback on weather inputs
["solarRadiation", "solarTemperature", "solarCloudCover", "solarHour"].forEach(id => {
  const el = $(id);
  if (el) el.addEventListener("input", updateWeatherLabels);
});

/**
 * Check backend API health status
 */
async function checkApi() {
  const statusBadge = $("apiStatus");
  const statusText = $("apiStatusText");
  if (!statusBadge || !statusText) return;

  try {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 4000);
    const response = await fetch(`${API_BASE}/health`, { signal: controller.signal });
    clearTimeout(timeoutId);

    if (!response.ok) throw new Error("Health check failed");
    const data = await response.json();

    if (data.status === "healthy") {
      statusBadge.classList.remove("offline");
      statusText.textContent = API_BASE ? "API connected (port 8000)" : "API connected (Live)";
      return true;
    } else {
      throw new Error("Unhealthy status");
    }
  } catch (error) {
    statusBadge.classList.add("offline");
    statusText.textContent = API_BASE ? "API offline (FastAPI port 8000)" : "API offline";
    return false;
  }
}

/**
 * Set loading UI state for prediction buttons
 */
function setLoading(button, isLoading, originalText) {
  if (!button) return;
  button.disabled = isLoading;
  button.textContent = isLoading ? "Processing with model…" : originalText;
  button.style.opacity = isLoading ? "0.75" : "1";
  button.style.cursor = isLoading ? "wait" : "pointer";
}

/**
 * Escape HTML to prevent injection
 */
function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, char => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#039;"
  }[char]));
}

/**
 * Solar Prediction Handler (Pillar 1)
 */
async function submitSolarPrediction() {
  const resultBox = $("solarResult");
  const button = $("solarSubmitBtn");
  const originalText = "Forecast Solar Generation →";

  let payload = {};
  let displayInput = "";

  if (solarMode === "weather") {
    const rad = parseFloat($("solarRadiation").value);
    const temp = parseFloat($("solarTemperature").value);
    const clouds = parseFloat($("solarCloudCover").value);
    const hour = parseInt($("solarHour").value);

    if (isNaN(rad) || rad < 0 || rad > 1200) {
      resultBox.innerHTML = `<div class="result-error">⚠️ Please enter a valid GHI radiation between 0 and 1200 W/m².</div>`;
      return;
    }
    payload = {
      solar_radiation: rad,
      temperature: isNaN(temp) ? 20.0 : temp,
      cloud_cover: isNaN(clouds) ? 0.0 : clouds,
      hour: isNaN(hour) ? 12 : hour
    };
    displayInput = `${rad} W/m² (${temp}°C, ${clouds}% clouds)`;
  } else {
    const profile = parseFloat($("solarProfile").value);
    if (isNaN(profile) || profile < 0 || profile > 2) {
      resultBox.innerHTML = `<div class="result-error">⚠️ Please enter a valid profile between 0.0000 and 2.0000.</div>`;
      return;
    }
    payload = { solar_profile: profile };
    displayInput = `Profile: ${profile.toFixed(4)}`;
  }

  setLoading(button, true, originalText);
  resultBox.innerHTML = `<span class="result-placeholder">Executing AI Solar Weather Model (Random Forest)…</span>`;

  try {
    const res = await fetch(`${API_BASE}/predict/solar`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "Accept": "application/json"
      },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Prediction request failed");

    const predicted = Number(data.predicted_generation);
    const formattedPrediction = predicted.toLocaleString(undefined, {
      minimumFractionDigits: 2,
      maximumFractionDigits: 2
    });
    const homesPowered = Math.round(predicted * 700).toLocaleString();
    const co2Avoided = (predicted * 0.85).toLocaleString(undefined, { maximumFractionDigits: 1 });

    let telemetryHtml = "";
    let capFactorStr = "";

    if (data.mode === "meteorological_weather" && data.weather_telemetry) {
      const wt = data.weather_telemetry;
      capFactorStr = Number(wt.derived_capacity_factor).toFixed(4);
      telemetryHtml = `
        <div class="weather-telemetry-badge">
          <span class="weather-badge-item">☀️ GHI: <strong>${wt.solar_radiation_ghi} W/m²</strong></span>
          <span class="weather-badge-item">🌡️ Temp: <strong>${wt.temperature_celsius}°C (${wt.temperature_efficiency_pct})</strong></span>
          <span class="weather-badge-item">☁️ Clouds: <strong>${wt.cloud_cover_pct}%</strong></span>
          <span class="weather-badge-item">📐 Sun Elev: <strong>${wt.solar_elevation_deg}°</strong></span>
        </div>
      `;
    } else {
      capFactorStr = Number(data.input_profile).toFixed(4);
      if (data.derived_weather) {
        telemetryHtml = `
          <div class="weather-telemetry-badge">
            <span class="weather-badge-item">☀️ Est. GHI: <strong>${data.derived_weather.estimated_solar_radiation} W/m²</strong></span>
            <span class="weather-badge-item">☁️ Est. Clouds: <strong>${data.derived_weather.estimated_cloud_cover}%</strong></span>
          </div>
        `;
      }
    }

    resultBox.innerHTML = `
      <div class="output-value-row">
        <div>
          <span class="output-meta">SOLAR GENERATION (PILLAR 1: WEATHER AI)</span>
          <div class="output-stat">${formattedPrediction} <small>MW</small></div>
        </div>
        <div style="text-align: right;">
          <span class="output-meta">CAPACITY FACTOR</span>
          <div class="mono" style="font-weight: 700; font-size: 0.95rem; color: var(--ink-main);">${capFactorStr}</div>
        </div>
      </div>
      ${telemetryHtml}
      <div class="output-impact-bar">
        <span>⚡ <strong>${homesPowered}</strong> homes equiv.</span>
        <span>🌱 <strong>${co2Avoided} t</strong> CO₂ offset / hr</span>
      </div>
    `;

    // Update session ledger & chart
    predictionTotal += 1;
    if ($("predictionCount")) $("predictionCount").textContent = predictionTotal;

    historyItems.push({
      id: predictionTotal,
      label: "Solar",
      profile: displayInput,
      value: predicted,
      homes: homesPowered,
      co2: co2Avoided,
      time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })
    });
    if (historyItems.length > 20) historyItems.shift();

    drawChart();
    updateHistoryTable();
    checkApi();

  } catch (err) {
    resultBox.innerHTML = `
      <div class="result-error">
        <strong>Prediction Failed:</strong> ${escapeHtml(err.message)}<br>
        <small style="color: var(--text-muted); display: block; margin-top: 4px;">FastAPI server on <code>${API_BASE || window.location.origin}</code></small>
      </div>
    `;
    checkApi();
  } finally {
    setLoading(button, false, originalText);
  }
}

/**
 * Wind Prediction Handler (Pillar 2)
 */
async function submitWindPrediction() {
  const resultBox = $("windResult");
  const button = $("windSubmitBtn");
  const originalText = "Predict Wind Generation →";

  let payload = {};
  let displayInput = "";

  if (windMode === "speed") {
    const speed = parseFloat($("windSpeed").value);
    if (isNaN(speed) || speed < 0 || speed > 45) {
      resultBox.innerHTML = `<div class="result-error">⚠️ Please enter a valid wind speed between 0 and 45 m/s.</div>`;
      return;
    }
    payload = { wind_speed: speed };
    displayInput = `${speed.toFixed(1)} m/s`;
  } else {
    const profile = parseFloat($("windProfile").value);
    if (isNaN(profile) || profile < 0 || profile > 2) {
      resultBox.innerHTML = `<div class="result-error">⚠️ Please enter a valid profile between 0.0000 and 2.0000.</div>`;
      return;
    }
    payload = { wind_profile: profile };
    displayInput = `Profile: ${profile.toFixed(4)}`;
  }

  setLoading(button, true, originalText);
  resultBox.innerHTML = `<span class="result-placeholder">Executing Ensemble Wind Regressor (Random Forest)…</span>`;

  try {
    const res = await fetch(`${API_BASE}/predict/wind`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "Accept": "application/json"
      },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Prediction request failed");

    const predicted = Number(data.predicted_generation);
    const formattedPrediction = predicted.toLocaleString(undefined, {
      minimumFractionDigits: 2,
      maximumFractionDigits: 2
    });
    const homesPowered = Math.round(predicted * 700).toLocaleString();
    const co2Avoided = (predicted * 0.85).toLocaleString(undefined, { maximumFractionDigits: 1 });

    const capFactorStr = Number(data.input_profile).toFixed(4);

    resultBox.innerHTML = `
      <div class="output-value-row">
        <div>
          <span class="output-meta">WIND GENERATION (PILLAR 2: REGRESSOR)</span>
          <div class="output-stat">${formattedPrediction} <small>MW</small></div>
        </div>
        <div style="text-align: right;">
          <span class="output-meta">CAPACITY FACTOR</span>
          <div class="mono" style="font-weight: 700; font-size: 0.95rem; color: var(--ink-main);">${capFactorStr}</div>
        </div>
      </div>
      ${data.input_wind_speed_ms ? `
        <div class="weather-telemetry-badge" style="border-left-color: var(--accent-wind);">
          <span class="weather-badge-item">💨 Wind Velocity: <strong>${data.input_wind_speed_ms} m/s</strong></span>
          <span class="weather-badge-item">⚡ Equiv. Profile: <strong>${capFactorStr}</strong></span>
        </div>
      ` : ""}
      <div class="output-impact-bar">
        <span>⚡ <strong>${homesPowered}</strong> homes equiv.</span>
        <span>🌱 <strong>${co2Avoided} t</strong> CO₂ offset / hr</span>
      </div>
    `;

    predictionTotal += 1;
    if ($("predictionCount")) $("predictionCount").textContent = predictionTotal;

    historyItems.push({
      id: predictionTotal,
      label: "Wind",
      profile: displayInput,
      value: predicted,
      homes: homesPowered,
      co2: co2Avoided,
      time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })
    });
    if (historyItems.length > 20) historyItems.shift();

    drawChart();
    updateHistoryTable();
    checkApi();

  } catch (err) {
    resultBox.innerHTML = `
      <div class="result-error">
        <strong>Prediction Failed:</strong> ${escapeHtml(err.message)}<br>
        <small style="color: var(--text-muted); display: block; margin-top: 4px;">FastAPI server on <code>${API_BASE || window.location.origin}</code></small>
      </div>
    `;
    checkApi();
  } finally {
    setLoading(button, false, originalText);
  }
}

/**
 * Update the prediction history table
 */
function updateHistoryTable() {
  const tbody = $("historyTableBody");
  if (!tbody) return;

  if (historyItems.length === 0) {
    tbody.innerHTML = `
      <tr>
        <td colspan="5" style="text-align: center; color: var(--text-light); padding: 24px;">No predictions generated yet in this session.</td>
      </tr>
    `;
    return;
  }

  // Display newest items first
  const reversed = [...historyItems].reverse();
  tbody.innerHTML = reversed.map(item => `
    <tr>
      <td>#${item.id}</td>
      <td>
        <span class="badge-tag ${item.label === 'Solar' ? 'tag-solar' : 'tag-wind'}">
          ${item.label}
        </span>
      </td>
      <td><code>${item.profile}</code></td>
      <td><strong>${item.value.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })} MW</strong></td>
      <td><span style="color: var(--ink-faint);">${item.time}</span></td>
    </tr>
  `).join("");
}

/**
 * Export Prediction History to CSV
 */
window.exportHistoryCsv = function () {
  if (historyItems.length === 0) {
    alert("No predictions have been generated yet in this session. Please run a solar or wind prediction first!");
    return;
  }

  const headers = [
    "Prediction ID",
    "Energy Source",
    "Input Signal",
    "Generation (MW)",
    "Equiv. Homes Powered",
    "CO2 Offset (Tonnes/hr)",
    "Execution Time"
  ];

  const rows = historyItems.map(item => [
    item.id,
    item.label,
    `"${item.profile}"`,
    item.value.toFixed(2),
    Math.round(item.value * 700),
    (item.value * 0.85).toFixed(2),
    `"${item.time}"`
  ]);

  const csvContent = [headers.join(","), ...rows.map(r => r.join(","))].join("\r\n");
  const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `RenewableAI_Predictions_${new Date().toISOString().slice(0, 10)}.csv`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
};

/**
 * Render Session Canvas Line Chart
 */
function drawChart() {
  const canvas = $("predictionChart");
  const emptyMsg = $("chartEmpty");
  if (!canvas) return;

  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = rect.width > 0 ? rect.width : 500;
  const h = rect.height > 0 ? rect.height : 170;

  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  if (historyItems.length === 0) {
    if (emptyMsg) emptyMsg.style.display = "flex";
    return;
  }

  if (emptyMsg) emptyMsg.style.display = "none";

  const padding = { left: 45, right: 18, top: 15, bottom: 24 };
  const plotW = w - padding.left - padding.right;
  const plotH = h - padding.top - padding.bottom;

  const maxVal = Math.max(...historyItems.map(i => i.value), 2000) * 1.15;

  // Grid lines
  ctx.strokeStyle = "#e8efe9";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#8a9c91";
  ctx.font = "10px 'DM Sans', sans-serif";
  ctx.textAlign = "right";

  const ySteps = 3;
  for (let i = 0; i <= ySteps; i++) {
    const y = padding.top + (plotH * i) / ySteps;
    const val = maxVal * (1 - i / ySteps);
    ctx.beginPath();
    ctx.moveTo(padding.left, y);
    ctx.lineTo(w - padding.right, y);
    ctx.stroke();
    ctx.fillText(`${Math.round(val / 1000)}k`, padding.left - 6, y + 3);
  }

  // Draw points & lines
  const n = historyItems.length;
  const xStep = n > 1 ? plotW / (n - 1) : plotW / 2;

  const getPt = (idx) => ({
    x: n === 1 ? padding.left + plotW / 2 : padding.left + idx * xStep,
    y: padding.top + plotH - (historyItems[idx].value / maxVal) * plotH
  });

  if (n > 1) {
    ctx.beginPath();
    historyItems.forEach((_, idx) => {
      const pt = getPt(idx);
      if (idx === 0) ctx.moveTo(pt.x, pt.y);
      else ctx.lineTo(pt.x, pt.y);
    });
    ctx.strokeStyle = "#047857";
    ctx.lineWidth = 2;
    ctx.stroke();
  }

  // Draw individual nodes
  historyItems.forEach((item, idx) => {
    const pt = getPt(idx);
    const color = item.label === "Solar" ? "#b45309" : "#0369a1";

    ctx.beginPath();
    ctx.arc(pt.x, pt.y, 4.5, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.5;
    ctx.stroke();
  });
}

/**
 * Historical Data for Grid Dynamics Section (India National Grid - IST)
 */
const HISTORICAL_DATA = {
  hourly: {
    labels: ["00:00", "02:00", "04:00", "06:00", "08:00", "10:00", "12:00", "14:00", "16:00", "18:00", "20:00", "22:00"],
    solar: [443.12, 488.28, 476.89, 1555.62, 21592.46, 43510.47, 48929.48, 43384.70, 23619.20, 2652.30, 594.26, 453.89],
    wind: [10278.57, 9763.75, 9174.60, 8411.09, 7511.24, 7149.08, 7303.77, 8019.79, 8916.71, 9476.94, 10237.27, 10507.98]
  },
  monthly: {
    labels: ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
    solar: [13276.42, 15956.51, 19157.65, 18373.73, 17349.24, 15789.98, 12640.36, 12339.79, 14352.02, 14682.45, 13918.10, 13673.74],
    wind: [6054.75, 6260.90, 5908.94, 6989.08, 11101.97, 15844.19, 17622.75, 12418.29, 11588.41, 3614.51, 3820.46, 7877.43]
  }
};

window.switchTrendTab = function (mode) {
  currentTrendTab = mode;
  const tabHourly = $("tabHourly");
  const tabMonthly = $("tabMonthly");
  const title = $("analyticsTitle");
  const subtitle = $("analyticsSubtitle");

  if (mode === "hourly") {
    if (tabHourly) tabHourly.classList.add("active");
    if (tabMonthly) tabMonthly.classList.remove("active");
    if (title) title.textContent = "24-Hour Diurnal Generation Curve (IST)";
    if (subtitle) subtitle.textContent = "Average India power output by hour of the day (00:00 - 23:00 IST)";
  } else {
    if (tabHourly) tabHourly.classList.remove("active");
    if (tabMonthly) tabMonthly.classList.add("active");
    if (title) title.textContent = "12-Month Seasonal Complementarity Curve";
    if (subtitle) subtitle.textContent = "Monthly seasonal comparison demonstrating monsoon wind vs summer solar synergy";
  }
  drawTrendChart();
};

function drawTrendChart() {
  const canvas = $("trendsChart");
  if (!canvas) return;

  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const w = rect.width > 0 ? rect.width : 700;
  const h = rect.height > 0 ? rect.height : 280;

  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);

  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  const dataset = HISTORICAL_DATA[currentTrendTab];
  const padding = { left: 65, right: 28, top: 25, bottom: 35 };
  const plotW = w - padding.left - padding.right;
  const plotH = h - padding.top - padding.bottom;

  const allVals = [...dataset.solar, ...dataset.wind];
  const maxVal = Math.ceil(Math.max(...allVals) / 2000) * 2000;

  ctx.font = "11px 'DM Sans', sans-serif";
  ctx.strokeStyle = "#e8efe9";
  ctx.fillStyle = "#8a9c91";
  ctx.lineWidth = 1;

  const gridSteps = 4;
  for (let i = 0; i <= gridSteps; i++) {
    const y = padding.top + (plotH * i) / gridSteps;
    const val = maxVal * (1 - i / gridSteps);

    ctx.beginPath();
    ctx.moveTo(padding.left, y);
    ctx.lineTo(w - padding.right, y);
    ctx.stroke();

    ctx.textAlign = "right";
    ctx.fillText(`${Math.round(val).toLocaleString()} MW`, padding.left - 10, y + 4);
  }

  const n = dataset.labels.length;
  const step = plotW / (n - 1);

  function drawSeries(data, strokeColor, fillColor, isDashed = false) {
    const pts = data.map((v, i) => ({
      x: padding.left + i * step,
      y: padding.top + plotH - (v / maxVal) * plotH
    }));

    ctx.save();
    if (isDashed) ctx.setLineDash([4, 4]);
    ctx.beginPath();
    pts.forEach((p, i) => i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y));
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = 2.5;
    ctx.lineJoin = "round";
    ctx.stroke();

    ctx.setLineDash([]);
    ctx.lineTo(pts[pts.length - 1].x, padding.top + plotH);
    ctx.lineTo(pts[0].x, padding.top + plotH);
    ctx.closePath();
    ctx.fillStyle = fillColor;
    ctx.fill();
    ctx.restore();

    pts.forEach((p) => {
      ctx.beginPath();
      ctx.arc(p.x, p.y, 4, 0, Math.PI * 2);
      ctx.fillStyle = strokeColor;
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.stroke();
    });
  }

  // Wind series
  drawSeries(dataset.wind, "#0369a1", "rgba(3, 105, 161, 0.08)");
  // Solar series
  drawSeries(dataset.solar, "#b45309", "rgba(180, 83, 9, 0.10)");

  // X Axis
  ctx.fillStyle = "#697b71";
  ctx.font = "10px 'DM Sans', sans-serif";
  ctx.textAlign = "center";
  dataset.labels.forEach((label, i) => {
    if (n > 12 && i % 2 !== 0 && i !== n - 1) return;
    const x = padding.left + i * step;
    ctx.fillText(label, x, h - 12);
  });
}

// Form event listeners
const solarForm = $("solarForm");
if (solarForm) {
  solarForm.addEventListener("submit", (e) => {
    e.preventDefault();
    submitSolarPrediction();
  });
}

const windForm = $("windForm");
if (windForm) {
  windForm.addEventListener("submit", (e) => {
    e.preventDefault();
    submitWindPrediction();
  });
}

window.addEventListener("resize", () => {
  drawChart();
  drawTrendChart();
  if (currentSmartGridData) {
    drawSmartGridChart(currentSmartGridData.timeline);
  }
});

/* ==============================================================================
   PILLAR 3: SMART GRID REINFORCEMENT LEARNING SIMULATOR
   ============================================================================== */
let currentSmartGridData = null;

window.runSmartGridSimulation = async function () {
  const btn = $("btnRunGridSim");
  const scenario = $("gridScenario") ? $("gridScenario").value : "balanced";
  const initSocInput = $("gridInitSoc") ? $("gridInitSoc").value : "40";
  const initSoc = parseFloat(initSocInput) / 100.0;

  if (btn) {
    btn.disabled = true;
    btn.innerHTML = `<span>⏳</span> Simulating RL Dispatch…`;
  }

  try {
    const res = await fetch(`${API_BASE}/grid/simulate`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "Accept": "application/json"
      },
      body: JSON.stringify({
        initial_soc: isNaN(initSoc) ? 0.40 : initSoc,
        weather_scenario: scenario
      })
    });

    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Simulation failed");

    currentSmartGridData = data;

    // Update Telemetry Metrics
    if ($("rlMetricCost")) $("rlMetricCost").textContent = `€${Number(data.rl_managed_cost_eur).toLocaleString(undefined, {minimumFractionDigits: 2})}`;
    if ($("rlMetricSavings")) $("rlMetricSavings").textContent = `+€${Number(data.total_savings_eur).toFixed(2)} (${data.savings_percentage}%)`;
    if ($("rlMetricSelfCon")) $("rlMetricSelfCon").textContent = `${data.self_consumption_rate}%`;
    if ($("rlMetricCo2")) $("rlMetricCo2").textContent = `${data.co2_offset_tonnes} t CO₂`;
    if ($("rlMetricFinalSoc")) $("rlMetricFinalSoc").textContent = `${data.final_soc_pct}%`;

    // Update Battery Widget
    if ($("batteryLevelBar")) $("batteryLevelBar").style.height = `${data.final_soc_pct}%`;
    if ($("batterySocText")) $("batterySocText").textContent = `${data.final_soc_pct}%`;
    if ($("batteryStatusDesc")) {
      const soc = data.final_soc_pct;
      $("batteryStatusDesc").textContent = soc > 80 ? "Near Max Capacity" : (soc < 25 ? "Reserve Capacity" : "Nominal Operating Band");
    }

    // Render 24h Timeline Chart & Table
    drawSmartGridChart(data.timeline);
    renderSmartGridTable(data.timeline);

  } catch (err) {
    alert("Smart Grid Simulation error: " + err.message);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.innerHTML = `<span>⚡</span> Run 24h RL Dispatch Simulation`;
    }
  }
};

function drawSmartGridChart(timeline) {
  const canvas = $("smartGridChart");
  if (!canvas || !timeline || timeline.length === 0) return;

  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const w = rect.width > 0 ? rect.width : 700;
  const h = rect.height > 0 ? rect.height : 220;

  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  const padding = { left: 45, right: 20, top: 20, bottom: 25 };
  const plotW = w - padding.left - padding.right;
  const plotH = h - padding.top - padding.bottom;

  const maxVal = 45;
  const n = timeline.length;
  const step = plotW / (n - 1);

  // Grid
  ctx.font = "10px 'DM Sans', sans-serif";
  ctx.strokeStyle = "#e8efe9";
  ctx.fillStyle = "#8a9c91";
  ctx.lineWidth = 1;

  for (let i = 0; i <= 3; i++) {
    const y = padding.top + (plotH * i) / 3;
    const val = maxVal * (1 - i / 3);
    ctx.beginPath();
    ctx.moveTo(padding.left, y);
    ctx.lineTo(w - padding.right, y);
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.fillText(`${Math.round(val)} MW`, padding.left - 6, y + 3);
  }

  // Draw Battery Flow Bars
  timeline.forEach((item, i) => {
    const x = padding.left + i * step;
    const flow = item.battery_flow_mw;
    const barH = (Math.abs(flow) / maxVal) * plotH;
    const y = padding.top + plotH - barH;

    ctx.fillStyle = flow < 0 ? "rgba(16, 185, 129, 0.45)" : "rgba(3, 105, 161, 0.45)";
    ctx.fillRect(x - 4, y, 8, barH);
  });

  function plotLine(key, color, lineWidth = 2) {
    ctx.beginPath();
    timeline.forEach((item, i) => {
      const x = padding.left + i * step;
      const y = padding.top + plotH - (item[key] / maxVal) * plotH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth;
    ctx.stroke();
  }

  // Plot Demand Load (Red/Crimson)
  plotLine("load_mw", "#b91c1c", 2.2);
  // Plot Solar (Brass/Orange)
  plotLine("solar_mw", "#b45309", 1.8);
  // Plot Wind (Cyan/Blue)
  plotLine("wind_mw", "#0284c7", 1.8);

  // X Axis
  ctx.fillStyle = "#697b71";
  ctx.font = "10px 'DM Sans', sans-serif";
  ctx.textAlign = "center";
  timeline.forEach((item, i) => {
    if (i % 3 === 0 || i === n - 1) {
      const x = padding.left + i * step;
      ctx.fillText(item.hour, x, h - 8);
    }
  });
}

function renderSmartGridTable(timeline) {
  const tbody = $("smartGridTableBody");
  if (!tbody || !timeline) return;

  tbody.innerHTML = timeline.map(item => {
    const flow = item.battery_flow_mw;
    const flowBadge = flow < 0
      ? `<span style="color:#047857; font-weight:700;">+${Math.abs(flow).toFixed(1)} MW (Charge)</span>`
      : (flow > 0
        ? `<span style="color:#0369a1; font-weight:700;">-${flow.toFixed(1)} MW (Discharge)</span>`
        : `<span style="color:var(--ink-faint);">0.0 MW (Idle)</span>`);

    return `
      <tr>
        <td><strong>${item.hour}</strong></td>
        <td class="mono">${item.solar_mw.toFixed(1)}</td>
        <td class="mono">${item.wind_mw.toFixed(1)}</td>
        <td class="mono" style="color:#b91c1c; font-weight:700;">${item.load_mw.toFixed(1)}</td>
        <td class="mono">€${item.tariff_eur.toFixed(0)}</td>
        <td><span class="badge-tag ${item.action_id === 1 ? 'tag-solar' : (item.action_id >= 2 ? 'tag-wind' : '')}">${item.action_name}</span></td>
        <td class="mono">${flowBadge}</td>
        <td class="mono"><strong>${item.soc_pct}%</strong></td>
        <td class="mono">${item.grid_import_mw > 0 ? `<span style="color:#b91c1c;">${item.grid_import_mw.toFixed(1)} MW</span>` : `<span style="color:#047857;">Export ${item.grid_export_mw.toFixed(1)} MW</span>`}</td>
        <td class="mono" style="color:${item.cumulative_savings_eur >= 0 ? '#047857' : 'var(--ink-faint)'}; font-weight:700;">€${item.cumulative_savings_eur.toFixed(1)}</td>
      </tr>
    `;
  }).join("");
}

// Auto-run simulation on page load if API active
setTimeout(() => {
  if (typeof runSmartGridSimulation === "function") {
    runSmartGridSimulation();
  }
}, 1200);

/* ==============================================================================
   PILLAR 4: SOLAR PANEL COMPUTER VISION INSPECTION ENGINE
   ============================================================================== */
let currentCvSample = "clean";
let currentCvBase64 = null;

window.loadCvSample = function (sampleName) {
  currentCvSample = sampleName;
  currentCvBase64 = null;

  // Toggle active button style
  ["btnSampleClean", "btnSampleDust", "btnSampleCrack", "btnSampleHotspot", "btnSampleDelam"].forEach(id => {
    const btn = $(id);
    if (btn) btn.classList.remove("active");
  });

  const activeBtnMap = {
    clean: "btnSampleClean",
    dust: "btnSampleDust",
    crack: "btnSampleCrack",
    hotspot: "btnSampleHotspot",
    delamination: "btnSampleDelam"
  };
  const targetId = activeBtnMap[sampleName];
  if (targetId && $(targetId)) $(targetId).classList.add("active");

  const rawEl = $("cvRawPreview");
  if (rawEl) rawEl.src = `img/solar_panels/sample_${sampleName}.png`;

  runCvInspection();
};

window.handleCvFileUpload = function (event) {
  const file = event.target.files && event.target.files[0];
  if (!file) return;

  const reader = new FileReader();
  reader.onload = function (e) {
    currentCvBase64 = e.target.result;
    currentCvSample = null;

    ["btnSampleClean", "btnSampleDust", "btnSampleCrack", "btnSampleHotspot", "btnSampleDelam"].forEach(id => {
      const btn = $(id);
      if (btn) btn.classList.remove("active");
    });

    const rawEl = $("cvRawPreview");
    if (rawEl) rawEl.src = currentCvBase64;

    runCvInspection();
  };
  reader.readAsDataURL(file);
};

window.runCvInspection = async function () {
  const btn = $("btnRunCvInspect");
  const origText = "Run Computer Vision Diagnostic 🔍";

  if (btn) {
    btn.disabled = true;
    btn.textContent = "Inspecting Surface Features…";
  }

  let payload = {};
  if (currentCvBase64) {
    payload = { image_base64: currentCvBase64 };
  } else {
    payload = { sample_name: currentCvSample || "clean" };
  }

  try {
    const res = await fetch(`${API_BASE}/cv/inspect-panel`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "Accept": "application/json"
      },
      body: JSON.stringify(payload)
    });

    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Inspection analysis failed");

    // Update Annotated Image Preview
    const annoEl = $("cvAnnotatedPreview");
    if (annoEl && data.annotated_image_base64) {
      annoEl.src = data.annotated_image_base64;
    }

    // Telemetry Readouts
    if ($("cvDefectLabel")) $("cvDefectLabel").textContent = data.defect_label;
    if ($("cvConfidence")) {
      $("cvConfidence").textContent = `${data.confidence_pct}%`;
      $("cvConfidence").style.color = data.defect_code === "clean" ? "#047857" : "#b45309";
    }

    // Severity badge styling
    const sevBadge = $("cvSeverityBadge");
    if (sevBadge) {
      sevBadge.textContent = `Severity: ${data.severity}`;
      const sevColors = {
        clean: { bg: "#d1fae5", text: "#065f46" },
        dust: { bg: "#fef3c7", text: "#92400e" },
        crack: { bg: "#ffedd5", text: "#9a3412" },
        hotspot: { bg: "#fee2e2", text: "#991b1b" },
        delamination: { bg: "#f3e8ff", text: "#6b21a8" }
      };
      const scheme = sevColors[data.defect_code] || sevColors.clean;
      sevBadge.style.backgroundColor = scheme.bg;
      sevBadge.style.color = scheme.text;
    }

    // Efficiency badges
    if ($("cvEfficiencyLossBadge")) {
      $("cvEfficiencyLossBadge").textContent = `Efficiency Loss: -${data.efficiency_loss_pct}%`;
    }
    if ($("cvRemainingEffBadge")) {
      $("cvRemainingEffBadge").textContent = `Yield Efficiency: ${data.remaining_efficiency_pct}%`;
    }

    // Action recommendation
    if ($("cvActionText")) $("cvActionText").textContent = data.maintenance_action;
    if ($("cvActionBox")) {
      const borderColors = {
        clean: "#047857",
        dust: "#b45309",
        crack: "#f59e0b",
        hotspot: "#dc2626",
        delamination: "#a855f7"
      };
      $("cvActionBox").style.borderLeftColor = borderColors[data.defect_code] || "#047857";
    }

    // Multi-Class Probability Distribution
    const probList = $("cvProbList");
    if (probList && data.class_probabilities) {
      probList.innerHTML = Object.entries(data.class_probabilities).map(([label, pct]) => {
        return `
          <div class="cv-prob-row">
            <span style="width: 140px; color: var(--ink-muted);">${label.split(" (")[0]}</span>
            <div class="cv-prob-bar-bg">
              <div class="cv-prob-bar-fill" style="width: ${pct}%;"></div>
            </div>
            <strong style="width: 45px; text-align: right; color: var(--ink-main);">${pct}%</strong>
          </div>
        `;
      }).join("");
    }

  } catch (err) {
    alert("Computer Vision Error: " + err.message);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = origText;
    }
  }
};

// Auto-run initial CV inspection on load
setTimeout(() => {
  if (typeof runCvInspection === "function") {
    runCvInspection();
  }
}, 1500);

// Initialize on load
updateWeatherLabels();
checkApi();
drawChart();
drawTrendChart();
