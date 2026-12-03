const $ = id => document.getElementById(id), fmt = (n, d = 1) => Number(n).toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
let trial = null, benchmark = null, history = null, pos = 0, timer = null;
const names = { raw: 'Raw dynamics', filter: 'Causal filter', calibrated: 'AI + dynamics', hybrid: 'TIRE-CAL' };
const cols = {
    raw: 'var(--raw)', filter: 'var(--filter)', calibrated: 'var(--ref)', hybrid: 'var(--green)', ref: 'var(--ref)'
};
const titles = {
    ood: ["OOD ROBUSTNESS", "OOD robustness", "미학습 타이어 모델 및 강한 분포 변화 평가"], measured: ["MEASURED DATA", "Measured data", "KIT 계측 데이터 · 시험 회차 및 하중 분리 검증"], edge: ["EDGE DEPLOYMENT", "Edge deployment", "경량 모델 및 Arduino 배포 검증"], lab: ['VIRTUAL TEST', 'Virtual test bench', '물리 시뮬레이션 기반 차량 센서 보정 및 타이어 힘 추정'], validation: ['VALIDATION', 'Model validation', '독립 가상 시험 및 OOD 조건별 성능 비교'], runtime: ['RUNTIME', 'Runtime profile', '4륜 실시간 추론의 연산 비용 및 지연시간'], system: ['SYSTEM', 'System design', '실제 차량 입력을 고려한 물리 기반 가상 센서']
};
function setTab(id) {
    document.querySelectorAll('.page').forEach(e => e.classList.toggle('active', e.id === id));
    document.querySelectorAll('.nav').forEach(e => e.classList.toggle('active', e.dataset.tab === id));
    ['breadcrumb', 'heading', 'subtitle'].forEach((k, i) => $(k).textContent = titles[id][i]);
    if (id !== 'lab')
        stop();
}
document.querySelectorAll('.nav').forEach(b => b.onclick = () => setTab(b.dataset.tab));
$('theme').onclick = () => {
    document.body.classList.toggle('light');
    try {
        localStorage.setItem('theme', document.body.classList.contains('light') ? 'light' : 'dark');
    }
    catch {
    }
};
try {
    if (localStorage.getItem('theme') === 'light')
        document.body.classList.add('light');
}
catch {
}
for (const [id, out, unit] of [['surface', 'muO', ''], ['speed_kmh', 'speedO', ' km/h'], ['mass', 'massO', ' kg']])
    $(id).oninput = () => $(out).textContent = (id === 'surface' ? Number($(id).value).toFixed(2) : $(id).value) + unit;
const rmse = (a, b) => Math.sqrt(a.reduce((s, x, i) => s + (x - b[i]) ** 2, 0) / a.length);
const pct = (a, b) => 100 * (1 - b / Math.max(a, 1e-9));
const wheel = () => ['FL', 'FR', 'RL', 'RR'].indexOf($('wheelSelect').value);
const series = (a, k) => a.map(r => r[k]);
// 그래프는 원본 전체 수치에서 계산하고 화면에는 간격만 줄여서 표시
function chart(id, t, lines, cursor = null, unit = '', height = 220) {
    const W = 640, H = height, L = 62, R = 17, T = 16, B = 34;
    let lo = Infinity, hi = -Infinity;
    for (const l of lines)
        for (const n of l.y) {
            if (n === null)
                continue;
            lo = Math.min(lo, n);
            hi = Math.max(hi, n);
        }
    if (lo === hi) {
        lo -= 1;
        hi += 1;
    }
    const pad = (hi - lo) * .08;
    lo -= pad;
    hi += pad;
    const xx = v => L + (v - t[0]) / Math.max(t[t.length - 1] - t[0], 1e-8) * (W - L - R), yy = v => T + (hi - v) / (hi - lo) * (H - T - B);
    let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${id}">`;
    for (let i = 0; i < 5; i++) {
        let y = lo + (hi - lo) * i / 4;
        let py = yy(y);
        s += `<line x1="${L}" y1="${py}" x2="${W - R}" y2="${py}" stroke="var(--line)"/><text x="${L - 9}" y="${py + 4}" text-anchor="end" font-size="11" fill="var(--muted)">${fmt(y, Math.abs(hi - lo) < 5 ? 2 : 0)}</text>`;
    }
    for (let i = 0; i < 6; i++) {
        let v = t[0] + (t.at(-1) - t[0]) * i / 5;
        let x = xx(v);
        s += `<line x1="${x}" y1="${T}" x2="${x}" y2="${H - B}" stroke="var(--line)" stroke-dasharray="2 4"/><text x="${x}" y="${H - 15}" text-anchor="middle" font-size="11" fill="var(--muted)">${fmt(v, 1)}</text>`;
    }
    if (lo < 0 && hi > 0)
        s += `<line x1="${L}" x2="${W - R}" y1="${yy(0)}" y2="${yy(0)}" stroke="var(--muted)" opacity=".45"/>`;
    for (const l of lines) {
        if (l.points) {
            for (let i = 0; i < t.length; i++)
                if (l.y[i] !== null)
                    s += `<circle cx="${xx(t[i])}" cy="${yy(l.y[i])}" r="3.1" fill="${l.c}"/>`;
            continue;
        }
        let d = '';
        for (let i = 0; i < t.length; i++) {
            d += `${i ? 'L' : 'M'}${xx(t[i]).toFixed(1)} ${yy(l.y[i]).toFixed(1)}`;
        }
        s += `<path d="${d}" fill="none" stroke="${l.c}" stroke-width="${l.w || 1.7}" ${l.d ? 'stroke-dasharray="5 4"' : ''} stroke-linejoin="round" opacity="${l.opacity || 1}"/>`;
    }
    s += `<line class="cursor" x1="${xx(cursor ?? t[0])}" x2="${xx(cursor ?? t[0])}" y1="${T}" y2="${H - B}" stroke="var(--orange)" stroke-width="1.3" stroke-dasharray="4 3" opacity="${cursor === null ? 0 : 1}"/><text x="${W - R}" y="${H - 2}" text-anchor="end" font-size="10" fill="var(--muted)">${unit}</text></svg>`;
    $(id).innerHTML = s;
    $(id).dataset.x0 = L;
    $(id).dataset.x1 = W - R;
}
function draw() {
    if (!trial)
        return;
    let k = wheel(), t = trial.t, p = trial.pred, m = trial.wheel_metrics[k];
    chart('forceChart', t, [
        { y: series(p.raw, k), c: cols.raw, opacity: .65 }, { y: series(p.filter, k), c: cols.filter, opacity: .7 }, { y: series(trial.force, k), c: cols.ref, d: true, w: 2 }, { y: series(p.hybrid, k), c: cols.hybrid, w: 2.3 }
    ], t[pos], 'Time (s)', 245);
    chart('alphaChart', t, [
        { y: series(p.raw_alpha, k), c: cols.raw, opacity: .6 }, { y: series(trial.alpha, k), c: cols.ref, d: true, w: 2 }, { y: series(p.alpha, k), c: cols.hybrid, w: 2 }
    ], t[pos], 'Time (s)', 180);
    let max = Math.max(...Object.values(m).map(x => x.rmse));
    $('ablation').innerHTML = Object.keys(names).map(key => `<div><div class="barline"><span>${names[key]}</span><span>${fmt(m[key].rmse)} N</span></div><div class="bartrack"><div class="barfill" style="width:${100 * m[key].rmse / max}%;background:${cols[key]}"></div></div></div>`).join('');
}
function updatePos(i) {
    if (!trial)
        return;
    pos = Math.min(Math.max(i, 0), trial.t.length - 1);
    $('seek').value = pos;
    $('clock').textContent = fmt(trial.t[pos], 2) + ' s';
    for (let k = 0; k < 4; k++) {
        let w = $('wheel' + k);
        w.querySelector('b').textContent = fmt(trial.pred.hybrid[pos][k], 0);
        w.style.borderColor = trial.mask[pos][k] ? 'var(--line)' : 'var(--orange)';
    }
    $('liveDetail').textContent = `${fmt(trial.speed[pos] * 3.6, 1)} km/h (sim) · ${fmt(trial.imu[pos], 2)} m/s² IMU · ${trial.mask[pos].reduce((a, b) => a + b, 0)}/4 wheel signals valid`;
    for (const id of ['forceChart', 'alphaChart']) {
        let el = $(id), line = el.querySelector('.cursor');
        if (line) {
            let x = +el.dataset.x0 + (+el.dataset.x1 - +el.dataset.x0) * pos / (trial.t.length - 1);
            line.setAttribute('x1', x);
            line.setAttribute('x2', x);
        }
    }
}
function stop() {
    if (timer) {
        clearInterval(timer);
        timer = null;
    }
    $('play').textContent = '▶ Replay';
}
$('play').onclick = () => {
    if (!trial)
        return;
    if (timer) {
        stop();
        return;
    }
    if (pos >= trial.t.length - 1)
        updatePos(0);
    $('play').textContent = 'Ⅱ Pause';
    timer = setInterval(() => {
        updatePos(pos + 5);
        if (pos >= trial.t.length - 1)
            stop();
    }, 50);
};
$('seek').oninput = () => {
    stop();
    updatePos(+$('seek').value);
};
$('wheelSelect').onchange = draw;
async function run() {
    stop();
    $('run').disabled = true;
    $('runstatus').textContent = '시뮬레이션 및 추론 중';
    try {
        const body = {
            engine: $('engine').value, scenario: $('scenario').value, fault: $('fault').value, tire: $('tire').value, variation: $('tire').value === 'brush' ? 1.6 : 1
        };
        for (const k of ['seed', 'seconds', 'surface', 'mass', 'speed_kmh'])
            body[k] = Number($(k).value);
        let res = await fetch('/api/trial', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
        if (!res.ok) {
            const detail = await res.json().catch(() => ({ error: '서버 응답 확인' }));
            throw Error('HTTP ' + res.status + ' · ' + (detail.error || JSON.stringify(detail.detail || detail)));
        }
        trial = await res.json();
        const m = trial.metrics;
        $('kForce').textContent = fmt(m.hybrid.rmse);
        $('kImprove').textContent = fmt(pct(m.raw.rmse, m.hybrid.rmse)) + '%';
        $('kFilter').textContent = fmt(pct(m.filter.rmse, m.hybrid.rmse)) + '%';
        $('kAlpha').textContent = fmt(rmse(trial.pred.alpha.flat(), trial.alpha.flat()));
        $('seek').max = trial.t.length - 1;
        pos = 0;
        draw();
        updatePos(0);
        $('runstatus').textContent = `완료 · ${trial.t.length.toLocaleString()} samples × 4 wheels`;
    }
    catch (e) {
        $('runstatus').textContent = e.message;
    }
    finally {
        $('run').disabled = false;
    }
}
$('run').onclick = run;
function download(name, text, type) {
    const a = document.createElement('a');
    const url = URL.createObjectURL(new Blob([text], { type }));
    a.href = url;
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 500);
}
$('export').onclick = () => {
    if (!trial)
        return;
    let rows = [
        'time_s,wheel,raw_omega_rad_s,calibrated_omega_rad_s,raw_alpha_rad_s2,calibrated_alpha_rad_s2,mask,imu_m_s2,drive_Nm,brake_Nm,reference_force_sim_N,raw_force_N,filter_force_N,calibrated_force_N,hybrid_force_N'
    ];
    for (let i = 0; i < trial.t.length; i++)
        for (let k = 0; k < 4; k++)
            rows.push([
                trial.t[i], ['FL', 'FR', 'RL', 'RR'][k], trial.raw[i][k], trial.pred.omega[i][k], trial.pred.raw_alpha[i][k], trial.pred.alpha[i][k], trial.mask[i][k], trial.imu[i], trial.drive[i][k], trial.brake[i][k], trial.force[i][k], ...Object.keys(names).map(n => trial.pred[n][i][k])
            ].join(','));
    download(`tirecal_${trial.config.seed}.csv`, rows.join('\n'), 'text/csv');
};
function kpi(label, v, desc) {
    return `<div class="card kpi"><small>${label}</small><strong>${v}</strong><span>${desc}</span></div>`;
}
async function initBench() {
    try {
        benchmark = await (await fetch('/api/benchmark')).json();
        history = await (await fetch('/api/training')).json();
        const b = benchmark, o = b.overall, r = b.runtime;
        $('benchKpis').innerHTML = kpi('TEST RUNS', b.test_runs, '독립 seed') + kpi('HYBRID RMSE', fmt(o.hybrid.rmse), 'N · all wheels') + kpi('VS RAW', fmt(pct(o.raw.rmse, o.hybrid.rmse)) + '%', 'RMSE reduction') + kpi('VS FILTER', fmt(pct(o.filter.rmse, o.hybrid.rmse)) + '%', 'RMSE reduction');
        $('benchTable').innerHTML = '<thead><tr><th>Scenario</th>' + Object.values(names).map(n => `<th>${n} · N</th>`).join('') + '<th>vs filter</th></tr></thead><tbody>' + [...b.scenarios, { scenario: 'Overall', metrics: o }].map(s => `<tr><td>${s.scenario}</td>${Object.keys(names).map(n => `<td>${fmt(s.metrics[n].rmse)}</td>`).join('')}<td>${fmt(pct(s.metrics.filter.rmse, s.metrics.hybrid.rmse))}%</td></tr>`).join('') + '</tbody>';
        $('sensorTable').innerHTML = '<table><thead><tr><th>Signal / RMSE</th><th>Raw</th><th>Filter</th><th>AI</th></tr></thead><tbody>' + [['ω · rad/s', b.omega], ['α · rad/s²', b.alpha]].map(([n, m]) => `<tr><td>${n}</td>${['raw', 'filter', 'hybrid'].map(k => `<td>${fmt(m[k].rmse, 3)}</td>`).join('')}</tr>`).join('') + '</tbody></table>';
        let a = history.history.filter(x => x.phase === 'calibration'), c = history.history.filter(x => x.phase === 'residual');
        chart('trainChart', a.map(x => x.epoch), [{ y: a.map(x => x.val), c: cols.raw }, { y: c.map(x => x.val), c: cols.hybrid }], null, 'Epoch', 190);
        $('runtimeKpis').innerHTML = kpi('P99 PIPELINE', fmt(r.pipeline.p99, 3) + ' ms', 'feature + model') + kpi('DEADLINE MISSES', r.pipeline.deadline_misses, '10 ms / 300 iterations') + kpi('PARAMETERS', fmt(r.parameters, 0), 'FP32 MLP') + kpi('CHECKPOINT', fmt(r.model_bytes / 1024) + ' KiB', 'PyTorch');
        $('runtimeTable').innerHTML = '<thead><tr><th>Scope</th><th>Mean · ms</th><th>P99 · ms</th><th>Max · ms</th><th>Deadline misses</th></tr></thead><tbody>' + [['Model only', r.model], ['Feature + model', r.pipeline]].map(([n, m]) => `<tr><td>${n}</td><td>${fmt(m.mean, 3)}</td><td>${fmt(m.p99, 3)}</td><td>${fmt(m.max, 3)}</td><td>${m.deadline_misses}</td></tr>`).join('') + '</tbody>';
    }
    catch (e) {
        $('benchTable').textContent = '평가 파일이 없습니다. python -m tirecal.evaluate 실행 필요';
    }
}
$('downloadBench').onclick = () => {
    if (benchmark)
        download('benchmark.json', JSON.stringify(benchmark, null, 2), 'application/json');
};
run();
initBench();
let b2 = null, measuredData = null;
function bars(id, items) {
    let max = Math.max(...items.map(a => a[1]));
    $(id).innerHTML = items.map(([n, v, c]) => `<div><div class="barline"><span>${n}</span><span>${fmt(v, 1)}</span></div><div class="bartrack"><div class="barfill" style="width:${100 * v / max}%;background:${c}"></div></div></div>`).join('');
}
async function initV2() {
    try {
        b2 = await (await fetch('/api/v2')).json();
        let report = await (await fetch('/api/edge')).json();
        let b = b2, r = b.runtime, o = b.fresh_ood, l = b.legacy_ood;
        $('oodKpis').innerHTML = kpi('FRESH OOD RUNS', b.fresh_ood_runs, 'Brush · severe') + kpi('FRESH RMSE', fmt(o.edge_int8.rmse) + ' N', 'V2 quantized') + kpi('FRESH VS V1', fmt(pct(o.hybrid.rmse, o.edge_int8.rmse)) + '%', 'RMSE reduction') + kpi('LEGACY OOD VS V1', fmt(pct(l.hybrid.rmse, l.edge_int8.rmse)) + '%', 'negative = regression');
        bars('oodBars', [
            ['Legacy · V1', l.hybrid.rmse, cols.filter], ['Legacy · V2', l.edge_int8.rmse, 'var(--orange)'], ['Fresh · V1', o.hybrid.rmse, cols.filter], ['Fresh · V2', o.edge_int8.rmse, 'var(--orange)']
        ]);
        bars('peakBars', [
            ['Raw', o.raw.max, cols.raw], ['Causal filter', o.filter.max, cols.filter], ['V1', o.hybrid.max, cols.ref], ['V2 INT8 weights', o.edge_int8.max, 'var(--orange)']
        ]);
        $('oodTable').innerHTML = '<thead><tr><th>Scenario / RMSE (N)</th><th>Filter</th><th>V1</th><th>V2 FP32</th><th>V2 INT8 W</th><th>V2 vs V1</th></tr></thead><tbody>' + [
            ...b.scenarios, { scenario: 'Legacy overall', metrics: b.overall }, { scenario: 'Legacy OOD', metrics: l }, { scenario: 'Fresh OOD', metrics: o }
        ].map(s => {
            let d = pct(s.metrics.hybrid.rmse, s.metrics.edge_int8.rmse);
            return `<tr><td>${s.scenario}</td>${['filter', 'hybrid', 'edge_fp32', 'edge_int8'].map(k => `<td>${fmt(s.metrics[k].rmse)}</td>`).join('')}<td style="color:${d >= 0 ? 'var(--green)' : 'var(--orange)'}">${fmt(d)}%</td></tr>`;
        }).join('') + '</tbody>';
        $('edgeKpis').innerHTML = kpi('PARAMETERS', fmt(r.parameters, 0), 'shared MLP') + kpi('WEIGHT ARRAYS', fmt(r.weight_bytes / 1024, 2) + ' KiB', 'INT8 weight + FP32 scales/bias') + kpi('MAC / WHEEL', fmt(r.macs_per_wheel, 0), '28,416 / 4 wheels') + kpi('CPU KERNEL P99', fmt(r.cpu_kernel_p99_ms, 3) + ' ms', 'PC · not MCU');
        bars('sizeBars', [
            ['V1 FP32 · KiB', 29539 * 4 / 1024, cols.ref], ['V2 FP32 · KiB', r.fp32_weight_bytes / 1024, cols.filter], ['V2 INT8 weights · KiB', r.weight_bytes / 1024, 'var(--orange)']
        ]);
        let h = report.host;
        $('parityTable').innerHTML = `<table><tbody><tr><td>Native C++ parity</td><td>${h.passed ? 'PASS' : 'FAIL'}</td></tr><tr><td>Compared outputs</td><td>${h.samples}</td></tr><tr><td>Max absolute difference</td><td>${fmt(h.max_abs_N, 5)} N</td></tr></tbody></table>`;
        let a = report.mcu;
        $('mcuStatus').textContent = a ? `Physical board · P99 ${fmt(a.kernel_p99_ms, 3)} ms · misses ${a.kernel_deadline_misses} · parity max ${fmt(a.force_max_abs_N, 4)} N` : 'BOARD NOT CONNECTED · 실제 보드 실행 시간 / RAM / Flash 미측정';
    }
    catch (e) {
        $('oodTable').textContent = 'V2 평가 데이터 로딩 실패: ' + e.message;
    }
}
$('downloadV2').onclick = () => {
    if (b2)
        download('benchmark_v2.json', JSON.stringify(b2, null, 2), 'application/json');
};
initV2();
// KIT 실측 곡선은 차량 센서 추론과 분리
let kit = null;
const kitNames = {
    nominal: 'Nominal physics', scale_fit: 'Scale-only fit', physics: 'Load-aware physics', sim_ai: 'Simulation-only AI', transfer_ai: 'Fine-tuned AI', hybrid: 'Hybrid curve AI'
};
const kitKeys = Object.keys(kitNames);
function drawKit() {
    let fold = kit.folds.find(f => f.id === $('kitFold').value), id = Number($('kitRun').value);
    let p = kit.points.filter(r => r.fold === fold.id && r.run === id).sort((a, b) => a.slip - b.slip);
    chart('measuredChart', p.map(x => x.slip * 100), [
        { y: p.map(x => x.nominal), c: cols.raw, d: true }, { y: p.map(x => x.physics), c: cols.filter, w: 2 }, { y: p.map(x => x.hybrid), c: cols.hybrid, w: 2.5 }, { y: p.map(x => x.force_N), c: cols.ref, points: true }
    ], null, 'Slip ratio (%)', 265);
    bars('kitBars', kitKeys.map(k => [kitNames[k] + ' · N', fold.metrics[k].rmse, k === 'hybrid' ? 'var(--orange)' : cols.filter]));
    $('measuredParams').innerHTML = '<table><thead><tr><th>Fitted parameter</th><th>Value</th></tr></thead><tbody>' + Object.entries(fold.parameters).map(([k, v]) => `<tr><td>${k}</td><td>${fmt(v, 3)}</td></tr>`).join('') + '</tbody></table>';
}
function setKitRun() {
    $('kitRun').innerHTML = kit.folds.find(f => f.id === $('kitFold').value).test_runs.map(n => `<option value="${n}">Run ${n} · ${kit.points.find(p => p.run === n).nominal_load_N} N · ${n % 2 === 0 ? 'traction sweep' : 'braking sweep'}</option>`).join('');
    drawKit();
}
async function initKit() {
    try {
        kit = await (await fetch('/api/kit')).json();
        let sim = await (await fetch('/api/kit/simulation')).json(), a = kit.summary.repeat, b = kit.summary.load_ood;
        $('measuredKpis').innerHTML = kpi('MEASURED POINTS', kit.counts.points, '12 runs · 3 load levels') + kpi('REPEAT RMSE', fmt(a.hybrid.rmse) + ' N', 'Held-out runs · hybrid') + kpi('LOAD OOD RMSE', fmt(b.hybrid.rmse) + ' N', 'Held-out load · hybrid') + kpi('OOD VS NOMINAL', fmt(pct(b.nominal.rmse, b.hybrid.rmse)) + '%', 'Curve RMSE reduction');
        $('kitFold').innerHTML = kit.folds.map(f => `<option value="${f.id}">${f.protocol === 'repeat' ? 'Repeat fold ' + f.id.at(-1) : 'Hold out ' + f.id.split('_')[1] + ' N'}</option>`).join('');
        $('kitFold').onchange = setKitRun;
        $('kitRun').onchange = drawKit;
        setKitRun();
        $('kitTable').innerHTML = '<thead><tr><th>Test split</th><th>Points</th>' + kitKeys.map(k => `<th>${kitNames[k]}</th>`).join('') + '</tr></thead><tbody>' + [
            ...kit.folds, { id: 'Repeat pooled', test_points: kit.counts.points, metrics: a }, { id: 'Load OOD pooled', test_points: kit.counts.points, metrics: b }
        ].map(f => `<tr><td>${f.id}</td><td>${f.test_points}</td>${kitKeys.map(k => `<td class="${f.metrics[k].rmse === Math.min(...kitKeys.map(q => f.metrics[q].rmse)) ? 'best' : ''}">${fmt(f.metrics[k].rmse)}</td>`).join('')}</tr>`).join('') + '</tbody>';
        bars('kitTransfer', [
            ['Sim AI · repeat', a.sim_ai.rmse, cols.raw], ['Fine-tuned · repeat', a.transfer_ai.rmse, 'var(--orange)'], ['Sim AI · load OOD', b.sim_ai.rmse, cols.raw], ['Fine-tuned · load OOD', b.transfer_ai.rmse, 'var(--orange)']
        ]);
        bars('kitSimBars', Object.entries(sim.overall).map(([k, m]) => [k.toUpperCase() + ' · N', m.rmse, k === 'v2' ? 'var(--orange)' : cols.filter]));
        $('downloadMeasured').onclick = () => download('kit_v3.json', JSON.stringify(kit, null, 2), 'application/json');
        $('downloadKitCsv').onclick = () => {
            let keys = Object.keys(kit.points[0]);
            download('kit_predictions.csv', [keys.join(','), ...kit.points.map(p => keys.map(k => p[k]).join(','))].join('\n'), 'text/csv');
        };
    }
    catch (e) {
        $('kitTable').textContent = 'KIT 평가 데이터 오류: ' + e.message;
    }
}
initKit();
