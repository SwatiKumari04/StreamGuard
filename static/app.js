/* StreamGuard dashboard — vanilla JS */

const $ = id => document.getElementById(id);
const fmt = n => (n ?? 0).toLocaleString('en-IN');
const money = n => '₹' + (n ?? 0).toLocaleString('en-IN', {maximumFractionDigits: 0});
const riskColour = r => r >= 70 ? 'var(--bad)' : r >= 40 ? 'var(--warn)' : 'var(--ok)';

let ws = null, poller = null, running = false;
const MAX_ROWS = 60;

/*   rendering */
function addRow(d) {
  const tb = $('feed');
  if (tb.querySelector('.empty')) tb.innerHTML = '';
  const tr = document.createElement('tr');
  if (d.verdict !== 'ALLOW') tr.className = 'flash';
  tr.innerHTML = `
    <td class="mono">${d.card_id}</td>
    <td>${d.merchant}<div class="reasons">${(d.reasons || []).slice(0, 2)
        .map(r => `<span class="code">${r.code}</span> ${r.message}`).join('<br>')}</div></td>
    <td class="mono r">${money(d.amount)}</td>
    <td><b class="mono">${d.risk.toFixed(1)}</b>
        <div class="bar"><i style="width:${Math.min(100, d.risk)}%;background:${riskColour(d.risk)}"></i></div></td>
    <td><span class="pill ${d.verdict}">${d.verdict}</span></td>`;
  tb.prepend(tr);
  while (tb.children.length > MAX_ROWS) tb.removeChild(tb.lastChild);
}

function paintStats(s) {
  $('t_proc').textContent = fmt(s.processed);
  $('t_block').textContent = fmt(s.blocked);
  $('t_review').textContent = fmt(s.review);
  $('t_lat').textContent = (s.avg_latency_us ?? 0).toFixed(0) + ' µs';
  $('t_tps').textContent = fmt(s.throughput_per_sec) + '/s';
  $('t_ent').textContent = fmt(s.graph?.entities);
}

const card = (title, complexity, rows) =>
  `<div class="ds"><h3>${title}</h3><div class="cx">${complexity}</div>` +
  rows.map(([k, v]) => `<div class="kv"><span>${k}</span><span>${v}</span></div>`).join('') +
  `</div>`;

function paintStructures(i) {
  $('ds').innerHTML =
    card('LRU cache', 'O(1) get / put / evict', [
      ['profiles held', `${i.lru_cache.size} / ${i.lru_cache.capacity}`],
      ['hit rate', (i.lru_cache.hit_rate * 100).toFixed(1) + '%'],
      ['evictions', fmt(i.lru_cache.evictions)]]) +
    card('Counting Bloom filter', 'O(k) membership', [
      ['bit array', fmt(i.bloom_filter.bits) + ' bits'],
      ['hash functions', i.bloom_filter.hashes],
      ['memory', (i.bloom_filter.bytes / 1024).toFixed(1) + ' KB'],
      ['false-positive rate', (i.bloom_filter.fp_rate * 100).toFixed(2) + '%']]) +
    card('Union-Find', 'O(α(n)) ≈ O(1)', [
      ['entities', fmt(i.union_find.entities)],
      ['components', fmt(i.union_find.components)],
      ['largest cluster', fmt(i.union_find.largest_component)],
      ['avg find path', i.union_find.avg_find_path_length]]) +
    card('Top-K min-heap', 'O(log K) admit', [
      ['K', i.top_k_heap.k],
      ['offered', fmt(i.top_k_heap.seen)],
      ['admitted', fmt(i.top_k_heap.admitted)],
      ['weakest survivor', (i.top_k_heap.weakest_survivor ?? 0).toFixed(1)],
      ['heap invariant', i.top_k_heap.heap_valid ? '✓ valid' : '✗ broken']]) +
    card('Count-Min sketch', 'O(d) frequency', [
      ['dimensions', `${i.count_min_sketch.depth} × ${fmt(i.count_min_sketch.width)}`],
      ['cells', fmt(i.count_min_sketch.cells)],
      ['events counted', fmt(i.count_min_sketch.total)]]) +
    card('Isolation forest', 'O(t · log ψ) score', [
      ['trees', i.isolation_forest.trees],
      ['subsample ψ', i.isolation_forest.sample_size],
      ['calibrated floor', i.isolation_forest.anomaly_floor]]);
}

function paintAlerts(list) {
  $('alerts').innerHTML = list.length ? list.map(a => `
    <tr><td><b class="mono" style="color:${riskColour(a.risk)}">${a.risk.toFixed(1)}</b></td>
        <td class="mono">${a.card_id}<div class="reasons">${money(a.amount)} · ${a.merchant}</div></td>
        <td class="reasons">${(a.reasons || []).map(r => `<span class="code">${r.code}</span>`).join(' ')}</td>
    </tr>`).join('') : '<tr><td colspan="3" class="empty">No alerts yet.</td></tr>';
}

function paintRings(list) {
  $('rings').innerHTML = list.length ? list.map((r, n) => `
    <div class="ring">
      <div class="hdr"><b>RING-${String(n + 1).padStart(3, '0')}</b>
        <span class="sub">${r.n_cards} cards · ${r.size} linked entities</span></div>
      <div>${r.cards.slice(0, 10).map(c => `<span class="tag">${c}</span>`).join('')}</div>
      <div>${r.devices.slice(0, 4).map(d => `<span class="tag">${d}</span>`).join('')}</div>
    </div>`).join('') : '<div class="empty">No clusters detected yet.</div>';
}

async function refreshPanels() {
  try {
    const [ins, al, rg] = await Promise.all([
      fetch('/introspect').then(r => r.json()),
      fetch('/alerts?limit=25').then(r => r.json()),
      fetch('/rings').then(r => r.json())]);
    paintStructures(ins);
    paintAlerts(al.alerts);
    paintRings(rg.rings);
  } catch (e) { /* best-effort refresh */ }
}

/*   live feed: WebSocket + fallback */
const setConn = (live, label) => {
  $('dot').className = live ? 'dot live' : 'dot';
  $('conn').textContent = label;
};

/* Some free hosting tiers do not proxy WebSocket connections, so if the socket
   never opens we fall back to polling /tick, which returns the same payload. */
function startPolling() {
  if (poller) return;
  setConn(true, 'streaming (polling)');
  poller = setInterval(async () => {
    try {
      const r = await fetch('/tick?n=6', {method: 'POST'}).then(r => r.json());
      r.decisions.forEach(addRow);
      paintStats(r.stats);
    } catch (e) { stop(); setConn(false, 'disconnected'); }
  }, 800);
}

function start() {
  let opened = false;
  const proto = location.protocol === 'https:' ? 'wss://' : 'ws://';
  try {
    ws = new WebSocket(proto + location.host + '/ws/stream');
  } catch (e) { return startPolling(); }

  ws.onopen = () => { opened = true; setConn(true, 'streaming'); };
  ws.onmessage = e => {
    const d = JSON.parse(e.data);
    d._type === 'stats' ? paintStats(d) : addRow(d);
  };
  ws.onclose = () => {
    ws = null;
    if (!opened && running) startPolling();      // socket blocked -> poll
    else if (!running) setConn(false, 'disconnected');
  };
  ws.onerror = () => { if (ws) ws.close(); };
}

function stop() {
  if (ws) { ws.close(); ws = null; }
  if (poller) { clearInterval(poller); poller = null; }
}

$('toggle').onclick = () => {
  running = !running;
  $('toggle').textContent = running ? 'Stop live stream' : 'Start live stream';
  if (running) start(); else { stop(); setConn(false, 'disconnected'); }
};

$('sim').onclick = async () => {
  $('sim').disabled = true;
  $('simOut').textContent = 'Scoring 2,000 labelled transactions…';
  try {
    const r = await fetch('/simulate', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({n: 2000, fraud_rate: 0.04})
    }).then(r => r.json());
    const c = r.confusion;
    $('simOut').textContent =
`transactions   ${fmt(r.processed)}          wall clock   ${r.seconds}s
throughput     ${fmt(r.throughput_per_sec)} txn/sec

verdicts       ALLOW ${fmt(r.verdicts.ALLOW)}   REVIEW ${fmt(r.verdicts.REVIEW)}   BLOCK ${fmt(r.verdicts.BLOCK)}
confusion      TP ${c.tp}   FP ${c.fp}   FN ${c.fn}   TN ${fmt(c.tn)}

precision      ${(r.precision * 100).toFixed(1)}%     (of everything flagged, this share was truly fraud)
recall         ${(r.recall * 100).toFixed(1)}%     (of all planted fraud, this share was caught)
F1             ${(r.f1 * 100).toFixed(1)}%`;
  } catch (e) { $('simOut').textContent = 'Benchmark failed: ' + e; }
  $('sim').disabled = false;
  refreshPanels();
};

refreshPanels();
setInterval(refreshPanels, 2500);
fetch('/stats').then(r => r.json()).then(paintStats).catch(() => {});
