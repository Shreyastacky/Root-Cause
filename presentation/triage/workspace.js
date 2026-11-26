const el = id => document.getElementById(id);
const modes = ['live', 'benchmark', 'upload'];
const phases = {
  idle: 'Ready', starting: 'Starting services', baseline: 'Measuring healthy shop',
  observing: 'Observing the fault', scoring: 'Ranking services', stopping: 'Stopping services',
  cancelled: 'Stopped', done: 'Drill complete', failed: 'Drill incomplete',
};
const activePhases = new Set(['starting', 'baseline', 'observing', 'scoring', 'stopping']);
const metricLabels = {
  cpu: 'CPU', mem: 'Memory', load: 'Load', workload: 'Request count', error: 'Error rate',
  latency: 'Mean latency', 'latency-50': 'p50 latency', 'latency-90': 'p90 latency',
};
const faultLabels = {cpu: 'CPU stress', disk: 'Disk stress', mem: 'Memory stress', delay: 'Network delay', loss: 'Packet loss'};
const windowErrors = {
  invalid_window: 'The recording needs at least two timestamps before the start and readings after it.',
  incomplete_horizon: 'The recording does not cover the first 60 seconds after this start. Check the timestamp or the file’s time range.',
};
const number = value => new Intl.NumberFormat('en', {maximumSignificantDigits: 4}).format(value);
const signed = value => `${value < 0 ? '−' : '+'}${Math.abs(value).toFixed(3)}`;
const displayCase = id => String(id).padStart(3, '0');

let mode = 'live';
let result, selectedService, sourceName, sampleStart, pollTimer, lastDrill;
let revision = 0;
let showAll = false;

function status(message, error = false) {
  el('status').textContent = message;
  el('status').classList.toggle('error', error);
}

async function request(path, options) {
  const response = await fetch(path, options);
  if (response.headers.get('content-type')?.includes('application/json')) {
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'The server could not complete the request.');
    return data;
  }
  throw new Error('The live server could not complete the request.');
}

function clearResult() {
  result = null;
  showAll = false;
  el('result').hidden = true;
  el('reveal-line').hidden = true;
  el('truth').hidden = true;
  el('reveal').hidden = false;
}

function reportResult(data, source) {
  if (data.status !== 'ok') {
    status(windowErrors[data.status] || 'This recording could not be ranked.', true);
    return;
  }
  result = data;
  sourceName = source;
  selectedService = data.ranking[0][0];
  el('ranking-note').textContent = `${data.ranking.length} candidates · ${data.pre_rows} pre-fault and ${data.post_rows} first-minute readings`;
  el('baseline-note').textContent = data.mad.length
    ? 'MAD rank comes from a median-based rule. Forest scores order candidates within this recording.'
    : 'MAD could not score any metric with a varying pre-fault median deviation.';
  el('result').hidden = false;
  el('reveal-line').hidden = !data.root;
  status(`${source} · ${mode === 'upload' ? 'Unlabeled recording ranked' : 'Ranked from measured telemetry'}`);
  renderRanking();
  renderEvidence();
}

function cell(row, content) {
  const column = row.insertCell();
  if (typeof content === 'string') column.textContent = content;
  else column.append(content);
}

function renderRanking() {
  const body = el('ranking');
  body.replaceChildren();
  const mad = new Map(result.mad.map((service, index) => [service, index + 1]));
  const ranking = showAll ? result.ranking : result.ranking.slice(0, 5);
  for (const [index, [service, score]] of ranking.entries()) {
    const row = body.insertRow();
    const selected = service === selectedService;
    row.classList.toggle('selected', selected);
    cell(row, String(index + 1));
    if (Object.hasOwn(result.evidence, service)) {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'service-button';
      button.textContent = service;
      button.setAttribute('aria-pressed', selected);
      button.onclick = () => {
        selectedService = service;
        for (const other of body.querySelectorAll('.service-button')) {
          const active = other === button;
          other.setAttribute('aria-pressed', active);
          other.closest('tr').classList.toggle('selected', active);
        }
        renderEvidence();
      };
      cell(row, button);
    } else {
      cell(row, service);
    }
    cell(row, score.toFixed(3));
    cell(row, String(mad.get(service) ?? '—'));
  }
  el('show-all').hidden = result.ranking.length <= 5;
  el('show-all').textContent = showAll ? 'Show first five' : `Show all ${result.ranking.length} candidates`;
  el('show-all').setAttribute('aria-expanded', showAll);
}

function renderEvidence() {
  const selected = result.evidence[selectedService];
  const index = result.ranking.findIndex(([service]) => service === selectedService);
  el('selected-service').textContent = `${selectedService} · Rank ${index + 1}`;
  const metric = el('metric');
  metric.replaceChildren();
  for (const name of Object.keys(selected.signals)) metric.add(new Option(metricLabels[name], name));
  const hasTrace = metric.options.length > 0;
  metric.disabled = !hasTrace;
  el('trace').hidden = !hasTrace;
  el('missing-signal').hidden = hasTrace;

  const effects = el('effects');
  effects.replaceChildren();
  const contributions = Object.entries(selected.effects).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  const total = contributions.reduce((sum, [, value]) => sum + value, 0);
  el('equation').textContent = `${selected.base.toFixed(3)} ${total < 0 ? '−' : '+'} ${Math.abs(total).toFixed(3)} = ${result.ranking[index][1].toFixed(3)} (rounded)`;
  for (const [name, value] of contributions) {
    const item = document.createElement('li');
    const amount = document.createElement('b');
    item.textContent = metricLabels[name];
    amount.textContent = signed(value);
    if (value < 0) amount.className = 'minus';
    item.append(amount);
    effects.append(item);
  }
  if (hasTrace) drawTrace();
}

function drawTrace() {
  if (!result || el('trace').hidden) return;
  const name = el('metric').value;
  const signal = result.evidence[selectedService].signals[name];
  if (!signal) return;
  el('before-mean').textContent = number(signal.before);
  el('after-mean').textContent = number(signal.after);

  const chart = el('chart');
  const {width, height} = chart.getBoundingClientRect();
  if (width < 1) return;
  chart.setAttribute('aria-label', `${metricLabels[name]} for ${selectedService}. Mean before ${number(signal.before)}. First-minute mean ${number(signal.after)}.`);
  const scale = window.devicePixelRatio || 1;
  chart.width = Math.round(width * scale);
  chart.height = Math.round(height * scale);
  const ctx = chart.getContext('2d');
  ctx.scale(scale, scale);
  const values = signal.points.filter(([, value]) => value !== null).map(([, value]) => value);
  if (!values.length) return;
  const high = values.reduce((previous, value) => Math.max(previous, value), -Infinity);
  const low = values.reduce((previous, value) => Math.min(previous, value), Infinity);
  const x = time => 55 + (time + 60) / 120 * (width - 73);
  const y = value => high === low ? height / 2 : 15 + (high - value) / (high - low) * (height - 48);
  ctx.fillStyle = '#edf2e7';
  ctx.fillRect(x(0), 11, x(60) - x(0), height - 38);
  ctx.font = '10px Consolas, monospace';
  ctx.fillStyle = '#54675b';
  ctx.fillText(number(high), 0, 18);
  if (high !== low) ctx.fillText(number(low), 0, height - 31);
  ctx.textAlign = 'center';
  for (const [tick, label] of [[-60, '−60 s'], [0, 'Incident start'], [60, '+60 s']]) {
    ctx.beginPath();
    ctx.setLineDash(tick === 0 ? [4, 4] : []);
    ctx.strokeStyle = tick === 0 ? '#758c6b' : '#d2ddd0';
    ctx.moveTo(x(tick), 11);
    ctx.lineTo(x(tick), height - 28);
    ctx.stroke();
    ctx.fillText(label, x(tick), height - 8);
  }
  ctx.setLineDash([]);
  ctx.strokeStyle = '#246648';
  ctx.lineWidth = 2;
  ctx.beginPath();
  let connected = false;
  for (const [time, value] of signal.points) {
    if (value === null) {
      connected = false;
    } else {
      if (connected) ctx.lineTo(x(time), y(value));
      else ctx.moveTo(x(time), y(value));
      connected = true;
    }
  }
  ctx.stroke();
}

function renderLab(state) {
  const active = activePhases.has(state.phase);
  lastDrill = state.phase === 'done' ? state : null;
  el('download-telemetry').hidden = !lastDrill;
  el('run-state').textContent = phases[state.phase];
  el('start-drill').disabled = active;
  el('target').disabled = active;
  el('stop-drill').hidden = !active;
  el('stop-drill').disabled = state.phase === 'stopping';
  el('run-progress').hidden = !active;
  const latest = state.points.at(-1);
  for (const service of ['checkout', 'catalog', 'inventory']) {
    el(`${service}-cpu`).textContent = latest ? `${latest[`${service}_cpu`].toFixed(1)}%` : '—';
  }
  const checkout = state.checkout;
  el('checkout-event').textContent = checkout
    ? checkout.error || `Checkout returned ${checkout.name} · ${checkout.available} in stock · ${checkout.latency_ms.toFixed(1)} ms`
    : 'Actual checkout requests and process measurements appear during the drill.';

  if (state.phase === 'baseline' || state.phase === 'observing') {
    const baseline = state.phase === 'baseline';
    const max = baseline ? 12 : 60;
    el('phase-label').textContent = phases[state.phase];
    el('phase-clock').textContent = `${state.elapsed || 0} / ${max} ${baseline ? 'readings' : 'seconds'}`;
    el('progress').max = max;
    el('progress').value = state.elapsed || 0;
  } else if (active) {
    el('phase-label').textContent = phases[state.phase];
    el('phase-clock').textContent = '';
    el('progress').removeAttribute('value');
  }

  if (state.phase === 'done') reportResult(state.result, `Live shop drill · Start ${state.start} (Unix seconds)`);
  else if (state.phase === 'failed') status(state.error, true);
  else if (active) status(state.phase === 'observing' ? 'Fault injected. Collecting one real minute before the model runs.' : phases[state.phase]);
  else status(state.phase === 'cancelled' ? 'Drill stopped. You can start a new run.' : 'Ready to start the shop and collect a healthy baseline.');
}

async function labRequest(path = '/api/lab', options) {
  clearTimeout(pollTimer);
  const loaded = ++revision;
  try {
    const state = await request(path, options);
    if (mode !== 'live' || loaded !== revision) return;
    renderLab(state);
    if (activePhases.has(state.phase)) pollTimer = setTimeout(labRequest, 950);
  } catch (error) {
    if (mode !== 'live' || loaded !== revision) return;
    status(error.message, true);
    // Keep checking if a transient connection failure happens during a drill.
    pollTimer = setTimeout(labRequest, 2200);
  }
}

async function loadRecording() {
  clearResult();
  const loaded = ++revision;
  const id = el('recording').value;
  if (!/^\d+$/.test(id)) {
    status('Train Ticket recordings become available when the benchmark data is installed.');
    return;
  }
  status(`Scoring Train Ticket incident ${displayCase(id)}…`);
  try {
    const data = await request(`/api/recordings/${id}`);
    if (loaded === revision) reportResult(data, `Train Ticket · Incident ${displayCase(id)}`);
  } catch (error) {
    if (loaded === revision) status(error.message, true);
  }
}

function switchMode(next) {
  if (mode === next) return;
  mode = next;
  revision++;
  clearTimeout(pollTimer);
  clearResult();
  for (const panel of modes) {
    el(`${panel}-mode`).setAttribute('aria-pressed', panel === mode);
    el(`${panel}-panel`).hidden = panel !== mode;
  }
  if (mode === 'live') labRequest();
  else if (mode === 'benchmark') loadRecording();
  else status('Supply a recording and the time when the issue began.');
}

for (const panel of modes) el(`${panel}-mode`).onclick = () => switchMode(panel);
el('recording').onchange = loadRecording;
for (const [button, id] of [['success-case', '1'], ['failure-case', '8']]) {
  el(button).onclick = () => {
    el('recording').value = id;
    loadRecording();
  };
}
el('drill').onsubmit = event => {
  event.preventDefault();
  clearResult();
  el('start-drill').disabled = true;
  labRequest('/api/lab/start', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({target: el('target').value})});
};
el('stop-drill').onclick = () => {
  el('stop-drill').disabled = true;
  labRequest('/api/lab/stop', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}'});
};
el('sample-time').onclick = () => {
  el('timestamp').value = sampleStart;
  el('timestamp').focus();
};
el('upload').onsubmit = async event => {
  event.preventDefault();
  clearResult();
  const loaded = ++revision;
  const file = el('file').files[0];
  const format = file?.name.split('.').pop().toLowerCase();
  if (!['csv', 'parquet'].includes(format) || !file.size || file.size > 12 * 1024 * 1024) {
    status('Choose a CSV or Parquet file up to 12 MB.', true);
    return;
  }
  const query = new URLSearchParams({format, start: el('timestamp').value});
  el('run-analysis').disabled = true;
  status('Reading your telemetry and ranking the candidate services…');
  try {
    const data = await request(`/api/analyze?${query}`, {method: 'POST', headers: {'Content-Type': 'application/octet-stream'}, body: file});
    if (loaded === revision) reportResult(data, file.name);
  } catch (error) {
    if (loaded === revision) status(error.message, true);
  } finally {
    el('run-analysis').disabled = false;
  }
};
el('reveal').onclick = () => {
  const index = result.ranking.findIndex(([service]) => service === result.root);
  const observed = index < 0 ? 'absent from the candidates' : `forest rank ${index + 1}`;
  el('truth').textContent = `Injected service ${result.root} · ${faultLabels[result.fault] || result.fault} · ${observed}`;
  el('truth').hidden = false;
  el('reveal').hidden = true;
};
el('metric').onchange = drawTrace;
new ResizeObserver(drawTrace).observe(el('chart'));
el('show-all').onclick = () => {
  showAll = !showAll;
  renderRanking();
};
function downloadCsv(filename, columns, rows) {
  const csvCell = input => {
    const value = input == null ? '' : String(input);
    const safe = typeof input === 'string' && /^[\s]*[=+@-]/.test(value) ? `'${value}` : value;
    return `"${safe.replaceAll('"', '""')}"`;
  };
  const content = [columns.join(','), ...rows.map(row => row.map(csvCell).join(','))].join('\r\n');
  const url = URL.createObjectURL(new Blob([content], {type: 'text/csv;charset=utf-8'}));
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

el('export').onclick = () => {
  const mad = new Map(result.mad.map((service, index) => [service, index + 1]));
  const rows = result.ranking.map(([service, score], index) => [index + 1, service, score, mad.get(service), result.start]);
  const filename = mode === 'live' ? `shop-${result.start}` : sourceName.toLowerCase().replace(/[^a-z0-9]+/g, '-').slice(0, 65);
  downloadCsv(`${filename}-ranking.csv`, ['rank', 'service', 'forest_score', 'mad_rank', 'start_unix_seconds'], rows);
};
el('download-telemetry').onclick = () => {
  const columns = Object.keys(lastDrill.points[0]);
  downloadCsv(`shop-${lastDrill.start}-telemetry.csv`, columns, lastDrill.points.map(row => columns.map(column => row[column])));
};

request('/api/recordings').then(data => {
  sampleStart = data.sample_start;
  const select = el('recording');
  select.replaceChildren();
  for (let id = 1; id <= data.count; id++) select.add(new Option(`Incident ${displayCase(id)}`, id));
  if (!data.count) select.add(new Option('No recordings available', ''));
  for (const id of ['recording', 'success-case', 'failure-case']) el(id).disabled = !data.count;
  el('sample-tools').hidden = sampleStart == null;
  if (mode === 'benchmark') loadRecording();
}).catch(error => { if (mode === 'benchmark') status(error.message, true); });
labRequest();
