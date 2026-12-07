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

// Model Placeholder: replace with MLP inference using model.json
function predict(hour, state) {
  const isWeekend = [0, 6].includes(new Date(state.d).getDay());
  const diurnalPattern = isWeekend
    ? Math.exp(-((hour - 14) ** 2) / 22)
    : 0.45 * Math.exp(-((hour - 17) ** 2) / 10) + 0.2 * Math.exp(-((hour - 12) ** 2) / 8);

  const baseDemand = isWeekend ? 95 : 55;
  const tempFactor = Math.max(0, 1 - ((state.t - 24) / 20) ** 2);
  const weatherFactor = [1, 0.75, 0.3, 0.1][state.s];
  const humidityFactor = 1 - state.hum / 260;
  const windFactor = 1 - state.wind / 120;

  return Math.round(
    diurnalPattern * baseDemand * tempFactor * weatherFactor * humidityFactor * windFactor
  );
}

const getState = () => ({
  t: +$('temp').value,
  hum: +$('hum').value,
  wind: +$('wind').value,
  s: weatherIndex,
  d: $('date').value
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
  const startVal = +el.dataset.v || 0;
  el.dataset.v = target;
  const startTime = performance.now();

  function step(now) {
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
function render() {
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

  // Predict hourly demand & tween chart
  const hourly = [...Array(24)].map((_, hour) => predict(hour, state));
  const maxHourly = Math.max(...hourly, 1);
  const totalRides = hourly.reduce((sum, val) => sum + val, 0);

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
  const peakHour = hourly.indexOf(maxHourly);
  animateCounter($('sTotal'), totalRides);
  $('sPeak').textContent = totalRides ? `${pad(peakHour)}:00` : '–';
  $('sPeakV').textContent = totalRides ? `≈ ${maxHourly} наемания` : '';

  const confidence = Math.max(
    30,
    Math.round(
      90 -
        Math.abs(state.t - 18) * 0.9 -
        weatherIndex * 6 -
        (state.t < -8 || state.t > 39 ? 25 : 0)
    )
  );

  animateCounter($('sConf'), confidence, (x) => `${x}%`);
  $('sConfT').textContent = confidence < 60 ? 'Ниска' : 'Добра';
  $('ringV').style.strokeDashoffset = 113 * (1 - confidence / 100);
  $('ringV').style.stroke = confidence < 60 ? 'var(--sun)' : 'var(--mint)';

  $('warn').classList.toggle('show', state.t < -5 || state.t > 35);

  // Update recommendation banner
  $('rWin').textContent = totalRides
    ? `${pad(bestStartHour)}–${pad(bestStartHour + 4)} ч.`
    : 'Без промоция';

  $('rWhy').textContent = totalRides
    ? `Това са четирите поредни часа с най-много очаквани случайни ездачи (≈ ${bestWindowSum} наемания). ` +
      (confidence < 60
        ? 'Сигурността е ниска: изчакайте по-точна прогноза преди да изпратите промоутъри.'
        : 'Сигурността е добра: планирайте промоутъри в туристическите зони.')
    : 'При тези условия търсенето е почти нулево и промоцията няма да се отплати.';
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
    render();
  }
});

$('chips').onclick = (e) => {
  const preset = SCENARIOS[e.target.textContent];
  if (!preset) return;

  $('temp').value = preset.t;
  $('hum').value = preset.h;
  $('wind').value = preset.w;
  $('date').value = preset.d;
  weatherIndex = preset.s;

  updateWeatherButtons();
  document.querySelectorAll('.chip').forEach((chip) => {
    chip.classList.toggle('on', chip === e.target);
  });
  render();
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
  render();
};

// Model Pipeline Flow ("About" View)
const PIPELINE_STEPS = [
  ['Вход на потребителя', 'дата + време'],
  ['preprocessing.json', 'sin/cos, мащабиране'],
  ['Dense 128', 'ReLU'],
  ['BatchNorm + Dropout', '0.2'],
  ['Dense 64', 'ReLU'],
  ['Изход', 'casual ≥ 0']
];

$('flow').innerHTML = PIPELINE_STEPS.map(
  (step, i) =>
    `<div class="node ${i === 2 || i === 4 ? 'hl' : ''}" style="--i:${i}"><b>${step[0]}</b><small>${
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
render();