// DOM & Formatting Helpers
const $ = (id) => document.getElementById(id);
const pad = (h) => String(h).padStart(2, '0');

// Preset Scenarios & Weather Conditions
const SCENARIOS = {
  '☀️ Слънчев уикенд': { t: 26, h: 45, w: 8, s: 0, d: '2012-11-10' },
  '🌧 Дъждовен делник': { t: 12, h: 88, w: 20, s: 2, d: '2012-11-13' },
  '❄️ Мразовит уикенд': { t: -4, h: 60, w: 15, s: 1, d: '2012-12-15' },
  '🔥 Горещ ден': { t: 38, h: 35, w: 5, s: 0, d: '2012-07-04' }
};

const WEATHER_TYPES = [
  ['☀️', 'Ясно'],
  ['⛅', 'Облачно'],
  ['🌧', 'Дъжд'],
  ['⛈', 'Буря / сняг']
];

let weatherIndex = 0;
let currentCurve = Array(24).fill(0);
let currentPoints = [];
let animationFrameId;

const getState = () => ({
  t: +$('temp').value,
  hum: +$('hum').value,
  wind: +$('wind').value,
  s: weatherIndex,
  d: $('date').value,
  holiday: $('holiday').checked
});

// Initial UI Setup
$('chips').innerHTML = Object.keys(SCENARIOS)
  .map((label) => `<button class="chip">${label}</button>`)
  .join('');

$('seg').innerHTML = WEATHER_TYPES.map(
  (weather, index) =>
    `<button data-i="${index}" aria-label="${weather[1]}" class="${index ? '' : 'on'}">${weather[0]}</button>`
).join('');

$('rain').innerHTML = [...Array(14)]
  .map(
    (_, i) =>
      `<line x1="${20 + i * 21}" y1="${150 + (i % 4) * 14}" x2="${14 + i * 21}" y2="${
        170 + (i % 4) * 14
      }" style="animation-delay:${(i % 5) * 0.18}s"/>`
  )
  .join('');

$('axis').innerHTML = [0, 3, 6, 9, 12, 15, 18, 21, 23]
  .map((hour) => `<span style="left:${(hour / 23) * 100}%">${pad(hour)}</span>`)
  .join('');

// Chart Geometry & Animation Helpers
function buildPaths(values, maxVal) {
  const width = 720;
  const height = 238;
  const pts = values.map((val, i) => [
    (i * width) / 23,
    height - (val / maxVal) * height * 0.85 - 4
  ]);

  let linePath = `M${pts[0]}`;
  for (let i = 0; i < 23; i++) {
    const p0 = pts[i - 1] || pts[i];
    const p1 = pts[i];
    const p2 = pts[i + 1];
    const p3 = pts[i + 2] || p2;

    const cp1x = p1[0] + (p2[0] - p0[0]) / 6;
    const cp1y = p1[1] + (p2[1] - p0[1]) / 6;
    const cp2x = p2[0] - (p3[0] - p1[0]) / 6;
    const cp2y = p2[1] - (p3[1] - p1[1]) / 6;

    linePath += `C${cp1x},${cp1y} ${cp2x},${cp2y} ${p2}`;
  }

  const areaPath = `${linePath}L${width},${height}L0,${height}Z`;
  return [linePath, areaPath, pts];
}

function drawChart(values, maxVal) {
  const [linePath, areaPath, pts] = buildPaths(values, maxVal);
  $('line').setAttribute('d', linePath);
  $('area').setAttribute('d', areaPath);
  currentPoints = pts;
}

function animateCounter(el, target, formatter = (x) => x) {
  const generation = requestNumber;
  const startVal = +el.dataset.v || 0;
  el.dataset.v = target;
  const startTime = performance.now();

  function step(now) {
    if (generation !== requestNumber) return;
    const progress = Math.min(1, (now - startTime) / 800);
    const eased = 1 - Math.pow(1 - progress, 3);
    el.textContent = formatter(Math.round(startVal + (target - startVal) * eased));
    if (progress < 1) {
      requestAnimationFrame(step);
    }
  }

  step(startTime);
}

// Main Render Loop
function render(result = null) {
  const state = getState();

  // Update slider outputs & progress fills
  $('otemp').textContent = `${state.t} °C`;
  $('ohum').textContent = `${state.hum} %`;
  $('owind').textContent = `${state.wind} км/ч`;

  ['temp', 'hum', 'wind'].forEach((key) => {
    const input = $(key);
    const pct = ((input.value - input.min) / (input.max - input.min)) * 100;
    input.style.setProperty('--p', `${pct}%`);
  });

  // Update sky illustration
  $('sky').className = `sky s${weatherIndex}`;
  $('skyT').textContent = `${state.t}°`;
  $('skyW').textContent = WEATHER_TYPES[weatherIndex][1];
  $('segn').textContent = WEATHER_TYPES[weatherIndex][1];

  if (!result) return;
  const hourly = result.hourly;
  const maxHourly = Math.max(...hourly, 1);
  const totalRides = result.total;

  const startCurve = currentCurve.slice();
  const tweenStart = performance.now();
  cancelAnimationFrame(animationFrameId);

  function tweenChart(now) {
    const progress = Math.min(1, (now - tweenStart) / 700);
    const eased = 1 - Math.pow(1 - progress, 3);
    currentCurve = hourly.map((targetVal, i) => startCurve[i] + (targetVal - startCurve[i]) * eased);
    drawChart(currentCurve, Math.max(maxHourly, 1));
    if (progress < 1) {
      animationFrameId = requestAnimationFrame(tweenChart);
    }
  }

  tweenChart(tweenStart);

  // Find best 4-hour promotional window
  let bestStartHour = 0;
  let bestWindowSum = -1;
  for (let i = 0; i <= 20; i++) {
    const windowSum = hourly[i] + hourly[i + 1] + hourly[i + 2] + hourly[i + 3];
    if (windowSum > bestWindowSum) {
      bestWindowSum = windowSum;
      bestStartHour = i;
    }
  }

  const promoEl = $('promo');
  promoEl.style.left = `${(bestStartHour / 23) * 100}%`;
  promoEl.style.width = `${(3 / 23) * 100}%`;
  promoEl.style.opacity = totalRides ? 1 : 0;

  // Update summary KPIs
  const peakHour = result.peak_hour;
  animateCounter($('sTotal'), totalRides);
  $('sPeak').textContent = totalRides ? `${pad(peakHour)}:00` : '–';
  $('sPeakV').textContent = totalRides ? `≈ ${maxHourly} наемания` : '';

  $('sConf').textContent = result.margin_rentals ? `±${Math.round(result.margin_rentals)}` : '–';
  $('sConfT').textContent = 'Глобален ориентир от validation, не доверителен интервал';
  $('ringV').style.strokeDashoffset = 113;
  $('warn').textContent = (result.warnings || []).join(' ');
  $('warn').classList.toggle('show', Boolean(result.warnings?.length));

  // Update recommendation banner
  $('rWin').textContent = totalRides
    ? `${pad(bestStartHour)}–${pad(bestStartHour + 4)} ч.`
    : 'Без промоция';

  $('rWhy').textContent = totalRides
    ? `Това са четирите поредни часа с най-много очаквани наемания (≈ ${bestWindowSum}). Прогнозата е ориентировъчна.`
    : 'При тези условия прогнозираното търсене е почти нулево.';
}

// Keep stale forecasts off screen while inputs change or a request fails.
let requestNumber = 0;
let debounceTimer;
function clearForecast() {
  cancelAnimationFrame(animationFrameId);
  currentCurve = Array(24).fill(0); currentPoints = [];
  $('line').setAttribute('d', ''); $('area').setAttribute('d', '');
  $('promo').style.opacity = 0;
  $('sTotal').dataset.v = 0; $('sTotal').textContent = '–';
  $('sPeak').textContent = '–'; $('sPeakV').textContent = '';
  $('sConf').textContent = '–'; $('sConfT').textContent = '';
  $('rWin').textContent = '–'; $('rWhy').textContent = '';
  $('warn').classList.remove('show');
}
function schedulePrediction() {
  render(); clearForecast();
  const requestId = ++requestNumber;
  clearTimeout(debounceTimer);
  $('status').textContent = 'Зареждане на прогнозата…';
  debounceTimer = setTimeout(async () => {
    try {
      const healthResponse = await fetch('/api/health');
      if (!healthResponse.ok) throw new Error('Проверката на модела е неуспешна.');
      const health = await healthResponse.json();
      if (!health.model_loaded || !health.preprocessing_loaded) throw new Error('Моделът или подготовката на данните не са заредени.');
      const state = getState();
      const response = await fetch('/api/predict', {method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({date: state.d, temp: state.t, hum: state.hum, windspeed: state.wind,
          weathersit: state.s + 1, holiday: state.holiday})});
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || 'Грешка при прогнозиране.');
      if (result.source !== 'mlp_model') throw new Error('Моделът не е наличен; получена е резервна евристична оценка.');
      if (!Array.isArray(result.hourly) || result.hourly.length !== 24) throw new Error('Невалиден отговор от сървъра.');
      if (requestId !== requestNumber) return;
      $('status').textContent = 'Моделът и подготовката са заредени. Прогноза от MLP.';
      render(result);
    } catch (error) {
      if (requestId !== requestNumber) return;
      clearForecast(); $('status').textContent = `Прогнозата не е налична: ${error.message}`;
    }
  }, 300);
}

// Event Listeners
$('chart').addEventListener('pointermove', (e) => {
  const rect = $('chart').getBoundingClientRect();
  const hourIndex = Math.max(
    0,
    Math.min(23, Math.round(((e.clientX - rect.left) / rect.width) * 23))
  );
  const pt = currentPoints[hourIndex];
  if (!pt) return;

  const xPct = `${(pt[0] / 720) * 100}%`;
  const yPx = ((pt[1] / 240) * rect.width * 240) / 720;

  $('dot').style.left = xPct;
  $('dot').style.top = `${yPx}px`;
  $('tip').style.left = xPct;
  $('tip').style.top = `${yPx}px`;
  $('tip').textContent = `${pad(hourIndex)}:00 · ${Math.round(currentCurve[hourIndex])} ездачи`;
});

document.addEventListener('input', (e) => {
  if (e.target.closest('aside')) {
    document.querySelectorAll('.chip').forEach((chip) => chip.classList.remove('on'));
    schedulePrediction();
  }
});

$('chips').onclick = (e) => {
  const preset = SCENARIOS[e.target.textContent];
  if (!preset) return;

  $('temp').value = preset.t;
  $('hum').value = preset.h;
  $('wind').value = preset.w;
  $('date').value = preset.d;
  $('holiday').checked = preset.d === '2012-07-04';
  weatherIndex = preset.s;

  updateWeatherButtons();
  document.querySelectorAll('.chip').forEach((chip) => {
    chip.classList.toggle('on', chip === e.target);
  });
  schedulePrediction();
};

function updateWeatherButtons() {
  document.querySelectorAll('#seg button').forEach((btn, i) => {
    btn.classList.toggle('on', i === weatherIndex);
  });
}

$('seg').onclick = (e) => {
  const btn = e.target.closest('button');
  if (!btn) return;

  weatherIndex = +btn.dataset.i;
  updateWeatherButtons();
  document.querySelectorAll('.chip').forEach((chip) => chip.classList.remove('on'));
  schedulePrediction();
};

// Model Pipeline Flow ("About" View)
const PIPELINE_STEPS = [
  ['Вход на потребителя', 'дата + време'],
  ['preprocessing.json', '18 признака + стандартизация'],
  ['Dense 128', 'ReLU'],
  ['Dense 64', 'ReLU'],
  ['Dense 1', 'Softplus; прогнозира log1p(casual)'],
  ['expm1', 'casual ≥ 0 наема']
];

$('flow').innerHTML = PIPELINE_STEPS.map(
  (step, i) =>
    `<div class="node ${i >= 2 && i <= 4 ? 'hl' : ''}" style="--i:${i}"><b>${step[0]}</b><small>${
      step[1]
    }</small></div>` + (i < 5 ? '<span class="arrow">›</span>' : '')
).join('');

// Hash Routing
function handleRoute() {
  const activeView = location.hash === '#about' ? 'about' : 'forecast';
  document.querySelectorAll('.view').forEach((section) => {
    section.classList.toggle('on', section.id === activeView);
  });
  document.querySelectorAll('nav a').forEach((link) => {
    link.classList.toggle('on', link.dataset.v === activeView);
  });
}

addEventListener('hashchange', handleRoute);
handleRoute();
schedulePrediction();
