// Eval Policy sub-tab: generate N fresh clips per distance bucket, score >=75% per-clip pass rate,
// inspect per-bucket / confusion / per-clip results, and safely delete generated eval clips afterward.
import { useCallback, useEffect, useRef, useState } from 'react';
import { html } from '../html.js';
import { getJson, postForm } from '../api.js';
import { useStoredState } from '../hooks.js';
import { Card, Collapsible, DataTable, Kpi, NumberField, SelectField, Status, TextBlock, Toggle } from './ui.js';

const BUCKET_COUNTS = { tier1: 3, tier2: 4, both: 7 };

function pctTone(frac) {
  if (frac >= 0.85) return 'good';
  if (frac >= 0.70) return 'warn';
  return 'bad';
}

export function VisionEvalPanel({
  weightsList,
  identifiersList,
  detectedIsaacPy,
  defaultWeights,
  defaultIdentifier,
  onInspectClip,
}) {
  const [sensor, setSensor] = useStoredState('evalSensor', 'tier2');
  const [clipsPerBucket, setClipsPerBucket] = useStoredState('evalClipsPerBucket', '5');
  const [duration, setDuration] = useStoredState('evalDuration', '5');
  const [backend, setBackend] = useStoredState('evalBackend', 'isaac');
  const [policyMode, setPolicyMode] = useStoredState('evalPolicyMode', 'pipeline');
  const [weightsRel, setWeightsRel] = useStoredState('evalWeights', '');
  const [identifierRel, setIdentifierRel] = useStoredState('evalIdentifier', '');
  const [confThresh, setConfThresh] = useStoredState('evalConfThresh', '0.10');
  const [diffThresh, setDiffThresh] = useStoredState('evalDiffThresh', '18');
  const [iouThresh, setIouThresh] = useStoredState('evalIouThresh', '0.25');
  const [passFrac, setPassFrac] = useStoredState('evalPassFrac', '0.75');
  const [seed, setSeed] = useState('');
  const [irFilters, setIrFilters] = useStoredState('evalIrFilters', false);
  const [trackPtz, setTrackPtz] = useStoredState('evalTrackPtz', false);
  const [pythonExe, setPythonExe] = useStoredState('evalPythonExe', '');

  const [runs, setRuns] = useState([]);
  const [selectedId, setSelectedId] = useState('');
  const [activeRun, setActiveRun] = useState(null);
  const [status, setStatus] = useState({ kind: '', message: '' });
  const [cleanupBusy, setCleanupBusy] = useState(false);
  const pollRef = useRef(null);

  const effWeights = weightsRel || defaultWeights || weightsList[0] || '';
  const effIdentifier = identifierRel === 'off' ? 'off' : (identifierRel || defaultIdentifier || '');
  const nBuckets = BUCKET_COUNTS[sensor] || 4;
  const perBucket = Math.max(1, parseInt(clipsPerBucket, 10) || 5);
  const plannedTotal = nBuckets * perBucket;

  const stopPolling = useCallback(() => {
    if (pollRef.current) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
  }, []);

  useEffect(() => () => stopPolling(), [stopPolling]);

  const loadRunDetail = useCallback(async (evalId) => {
    if (!evalId) {
      setActiveRun(null);
      return null;
    }
    const data = await getJson(`/api/vision/eval/runs/${encodeURIComponent(evalId)}`);
    if (data && data.eval_id) {
      setActiveRun(data);
      return data;
    }
    return null;
  }, []);

  const refreshRuns = useCallback(async (pickId = null) => {
    try {
      const data = await getJson('/api/vision/eval/runs');
      const list = data?.runs || [];
      setRuns(list);
      const targetId = pickId || (selectedId && list.some((r) => r.eval_id === selectedId) ? selectedId : list[0]?.eval_id || '');
      setSelectedId(targetId);
      if (targetId) {
        const detail = await loadRunDetail(targetId);
        if (detail?.status === 'running' && !pollRef.current) {
          pollRef.current = setInterval(async () => {
            const cur = await loadRunDetail(targetId);
            if (!cur) return;
            if (cur.status !== 'running') {
              stopPolling();
              refreshRuns(targetId);
              setStatus({
                kind: cur.status === 'done' ? 'ok' : 'error',
                message: cur.status === 'done'
                  ? `Eval ${cur.eval_id} done (${cur.report?.overall?.passed_clips ?? 0}/${cur.report?.overall?.clips ?? cur.total_clips} passed).`
                  : `Eval ${cur.eval_id} ${cur.status}${cur.error ? ': ' + cur.error : ''}.`,
              });
            } else {
              const stageMsg = cur.stage === 'evaluating'
                ? `Evaluating ${cur.eval_done}/${cur.eval_total} clips...`
                : `Generating ${cur.total_clips} clips (${cur.clips_per_bucket}/bucket)...`;
              setStatus({ kind: 'busy', message: `${cur.eval_id}: ${stageMsg} (${cur.elapsed_s}s)` });
            }
          }, 1500);
        }
      } else {
        setActiveRun(null);
      }
    } catch (err) {
      setStatus({ kind: 'error', message: 'Failed to load eval runs: ' + (err.message || err) });
    }
  }, [selectedId, loadRunDetail, stopPolling]);

  useEffect(() => {
    refreshRuns();
  }, []); // initial fetch

  async function startEval(e) {
    e.preventDefault();
    if (!effWeights) {
      setStatus({ kind: 'error', message: 'Select a YOLO .pt checkpoint first.' });
      return;
    }
    stopPolling();
    setStatus({ kind: 'busy', message: `Starting bucket eval (${plannedTotal} fresh clips)...` });
    try {
      const fd = new FormData();
      fd.append('sensor', sensor);
      fd.append('clips_per_bucket', String(perBucket));
      fd.append('duration', String(duration || 5));
      fd.append('backend', backend);
      fd.append('policy_mode', policyMode);
      fd.append('weights', effWeights);
      if (policyMode === 'pipeline' && effIdentifier) fd.append('identifier', effIdentifier);
      fd.append('conf_thresh', String(confThresh || 0.10));
      fd.append('diff_thresh', String(diffThresh || 18));
      fd.append('iou_thresh', String(iouThresh || 0.25));
      fd.append('pass_frac', String(passFrac || 0.75));
      if (seed.trim() !== '') fd.append('seed', seed.trim());
      fd.append('ir_filters', String(Boolean(irFilters)));
      fd.append('track_ptz', String(Boolean(trackPtz)));
      if (pythonExe.trim()) fd.append('python_exe', pythonExe.trim());

      const job = await postForm('/api/vision/eval/start', fd);
      setSelectedId(job.eval_id);
      setActiveRun(job);
      setStatus({ kind: 'busy', message: `${job.eval_id}: generating ${job.total_clips} clips (${job.clips_per_bucket}/bucket)...` });

      pollRef.current = setInterval(async () => {
        try {
          const cur = await loadRunDetail(job.eval_id);
          if (!cur) return;
          if (cur.status === 'running') {
            const stageMsg = cur.stage === 'evaluating'
              ? `evaluating ${cur.eval_done}/${cur.eval_total} clips...`
              : `generating ${cur.total_clips} clips...`;
            setStatus({ kind: 'busy', message: `${cur.eval_id}: ${stageMsg} (${cur.elapsed_s}s)` });
          } else {
            stopPolling();
            refreshRuns(job.eval_id);
            if (cur.status === 'done') {
              const ov = cur.report?.overall;
              setStatus({
                kind: 'ok',
                message: `Eval ${cur.eval_id} done in ${cur.elapsed_s}s — ${ov?.passed_clips ?? 0}/${ov?.clips ?? 0} passed.`,
              });
            } else {
              setStatus({ kind: 'error', message: `Eval ${cur.eval_id} ${cur.status}${cur.error ? ': ' + cur.error : ''}.` });
            }
          }
        } catch (err) {
          stopPolling();
          setStatus({ kind: 'error', message: 'Lost eval job status: ' + (err.message || err) });
        }
      }, 1500);
    } catch (err) {
      setStatus({ kind: 'error', message: 'Failed to start eval: ' + (err.message || err) });
    }
  }

  async function cancelActiveEval() {
    if (!activeRun || activeRun.status !== 'running') return;
    try {
      const cur = await postForm(`/api/vision/eval/runs/${encodeURIComponent(activeRun.eval_id)}/cancel`, new FormData());
      setActiveRun(cur);
    } catch (err) {
      setStatus({ kind: 'error', message: 'Cancel failed: ' + (err.message || err) });
    }
  }

  async function removeEvalClips(deleteRun) {
    if (!activeRun || activeRun.status === 'running') return;
    setCleanupBusy(true);
    try {
      const fd = new FormData();
      fd.append('delete_run', String(Boolean(deleteRun)));
      const res = await postForm(`/api/vision/eval/runs/${encodeURIComponent(activeRun.eval_id)}/delete_clips`, fd);
      setStatus({
        kind: 'ok',
        message: deleteRun
          ? `Deleted run ${res.eval_id} (${res.freed_mb} MB freed).`
          : `Removed generated clips for ${res.eval_id} (${res.freed_mb} MB freed). Scorecard preserved.`,
      });
      await refreshRuns(deleteRun ? null : activeRun.eval_id);
    } catch (err) {
      setStatus({ kind: 'error', message: 'Cleanup failed: ' + (err.message || err) });
    } finally {
      setCleanupBusy(false);
    }
  }

  const report = activeRun?.report;
  const ov = report?.overall;
  const bucketRows = report?.by_bucket ? Object.values(report.by_bucket) : [];
  const clipRows = report?.clips || [];
  const cm = report?.confusion_matrix;

  return html`
    <div className="vv-eval-root">
      <${Card} title="Generate Fresh Bucket Clips & Evaluate Policy">
        <form onSubmit=${startEval}>
          <div className="grid">
            <${SelectField} label="Sensor tier" value=${sensor} onChange=${setSensor} options=${[
              { value: 'tier2', label: 'tier2 (4 buckets: 300-3500m)' },
              { value: 'tier1', label: 'tier1 (3 buckets: 300-2000m)' },
              { value: 'both', label: 'both (tier1 + tier2, 7 buckets)' },
            ]} />
            <${NumberField} label="Clips per bucket" value=${clipsPerBucket} onChange=${setClipsPerBucket} min="1" max="50" step="1" />
            <${NumberField} label="Clip duration (s)" value=${duration} onChange=${setDuration} min="0.5" max="60" step="0.5" />
            <${SelectField} label="Backend" value=${backend} onChange=${setBackend} options=${[
              { value: 'isaac', label: 'isaac (RTX 3D)' },
              { value: 'auto', label: 'auto' },
              { value: 'synthetic', label: 'synthetic (fast CPU)' },
            ]} />
            <${SelectField} label="Policy mode" value=${policyMode} onChange=${setPolicyMode} options=${[
              { value: 'pipeline', label: 'YOLO + Motion + Tracker + Stage 4 ID' },
              { value: 'yolo', label: 'YOLO .pt only' },
            ]} />
            <${SelectField}
              label="YOLO weights (.pt)"
              value=${effWeights}
              onChange=${setWeightsRel}
              options=${weightsList.length ? weightsList.map((w) => ({ value: w, label: w })) : [{ value: '', label: 'No .pt files found' }]}
            />
          </div>

          <div className="grid" style=${{ marginTop: '10px' }}>
            ${policyMode === 'pipeline' && html`
              <${SelectField}
                label="Stage 4 Identifier (.json)"
                value=${effIdentifier}
                onChange=${setIdentifierRel}
                options=${[
                  { value: '', label: 'Auto (sibling identifier.json / physics)' },
                  { value: 'off', label: 'Off (Phase 3 tracker only)' },
                  ...identifiersList.map((p) => ({ value: p, label: p })),
                ]}
              />`}
            <${NumberField} label="YOLO conf" value=${confThresh} onChange=${setConfThresh} min="0.01" max="0.99" step="0.05" />
            ${policyMode === 'pipeline' && html`
              <${NumberField} label="Motion diff thresh" value=${diffThresh} onChange=${setDiffThresh} min="2" max="120" step="1" />`}
            <${NumberField} label="Match IoU" value=${iouThresh} onChange=${setIouThresh} min="0.05" max="0.95" step="0.05" />
            <${NumberField} label="Pass gate (frame acc)" value=${passFrac} onChange=${setPassFrac} min="0.1" max="1.0" step="0.05" />
            <label className="field">Seed (blank = fresh random)
              <input type="number" value=${seed} onChange=${(e) => setSeed(e.target.value)} placeholder="auto" />
            </label>
          </div>

          <div className="grid" style=${{ marginTop: '10px' }}>
            <label className="field">Python executable (optional)
              <input
                type="text"
                value=${pythonExe}
                onChange=${(e) => setPythonExe(e.target.value)}
                placeholder=${detectedIsaacPy || 'default: server python'}
              />
            </label>
            <div style=${{ display: 'flex', gap: '16px', alignItems: 'center', paddingTop: '16px' }}>
              <${Toggle} checked=${irFilters} onChange=${setIrFilters} title="IR filters">NETD + FPN + shimmer</${Toggle}>
              <${Toggle} checked=${trackPtz} onChange=${setTrackPtz} title="Track PTZ">Slew gimbal (off = steady)</${Toggle}>
            </div>
          </div>

          <p className="note" style=${{ marginTop: '10px' }}>
            Will generate <strong>${plannedTotal} fresh clips</strong> (${perBucket} per bucket x ${nBuckets} bucket${nBuckets === 1 ? '' : 's'}) into <code>app/temp/eval_runs/&lt;eval_id&gt;</code>, score each with ${'>='} ${(Number(passFrac || 0.75) * 100).toFixed(0)}% frame accuracy, and keep them until you remove them.
          </p>

          <div className="actions">
            <button type="submit" className="primary" disabled=${activeRun?.status === 'running' || !effWeights}>Generate & Eval by Bucket</button>
            ${activeRun?.status === 'running' && html`
              <button type="button" className="secondary" onClick=${cancelActiveEval}>Cancel eval</button>`}
            <button type="button" className="secondary" onClick=${() => refreshRuns(selectedId)}>Refresh runs</button>
          </div>
        </form>
        <${Status} status=${status} />
      </${Card}>

      ${runs.length > 0 && html`
        <${Card} title=${`Saved Eval Runs (${runs.length})`}>
          <div className="vv-eval-runs">
            ${runs.map((r) => html`
              <button
                key=${r.eval_id}
                type="button"
                className=${'vv-eval-run-row' + (r.eval_id === selectedId ? ' active' : '')}
                onClick=${() => { setSelectedId(r.eval_id); loadRunDetail(r.eval_id); }}
              >
                <span style=${{ fontFamily: 'var(--mono)', fontSize: '12px' }}>
                  <strong>${r.eval_id}</strong> · ${r.sensor} (${r.clips_per_bucket}/bkt) · ${r.policy_mode}
                </span>
                <span className="vv-badges" style=${{ marginTop: 0 }}>
                  ${r.overall && html`<span className=${'vbadge ' + (r.overall.pass_rate >= 0.75 ? 'pass' : 'fail')}>${r.overall.passed_clips}/${r.overall.clips} (${(r.overall.pass_rate * 100).toFixed(0)}%)</span>`}
                  <span className="vbadge dim">${r.clips_exist ? `${r.disk_mb ?? 0} MB clips` : 'clips removed'}</span>
                  <span className="vbadge">${r.status}</span>
                </span>
              </button>`)}
          </div>
        </${Card}>`}

      ${activeRun && html`
        <${Card} title=${`Eval Results — ${activeRun.eval_id}`}>
          <div className="vv-gen-head" style=${{ marginBottom: '12px' }}>
            <div className="vv-badges" style=${{ marginTop: 0 }}>
              <span className="vbadge">${activeRun.sensor}</span>
              <span className="vbadge">${activeRun.policy_mode}</span>
              <span className="vbadge">${activeRun.weights}</span>
              <span className="vbadge dim">${activeRun.clips_exist ? `Clips on disk: ${activeRun.disk_mb ?? 0} MB` : 'Clips removed from disk'}</span>
            </div>
            <div className="actions" style=${{ marginTop: 0 }}>
              <button
                type="button"
                className="danger vv-sm"
                disabled=${cleanupBusy || activeRun.status === 'running' || !activeRun.clips_exist}
                onClick=${() => removeEvalClips(false)}
              >Remove Eval Clips</button>
              <button
                type="button"
                className="secondary vv-sm"
                disabled=${cleanupBusy || activeRun.status === 'running'}
                onClick=${() => removeEvalClips(true)}
              >Delete Run</button>
            </div>
          </div>

          ${ov && html`
            <div className="kpis">
              <${Kpi} label="Clip Pass Gate" count=${ov.passed_clips} total=${ov.clips} tone=${pctTone(ov.pass_rate)} />
              <div className=${'kpi ' + pctTone(ov.mean_frame_acc)}>
                <div className="v">${(ov.mean_frame_acc * 100).toFixed(1)}%</div>
                <div className="l">Mean Frame Acc</div>
              </div>
              <div className="kpi">
                <div className="v">${ov.mean_fp_per_min.toFixed(2)}</div>
                <div className="l">Mean FP / min</div>
              </div>
              <div className="kpi">
                <div className="v">${ov.mean_class_switches.toFixed(2)}</div>
                <div className="l">Mean Class Switches</div>
              </div>
            </div>`}

          ${bucketRows.length > 0 && html`
            <h3 style=${{ margin: '16px 0 8px', fontSize: '13px', color: 'var(--muted)', textTransform: 'uppercase' }}>By Range Bucket</h3>
            <${DataTable}
              columns=${[
                { head: 'Bucket', cell: (r) => html`<strong>${r.group}</strong>` },
                { head: 'Passed', cell: (r) => `${r.passed_clips} / ${r.clips}` },
                { head: 'Pass Rate', cell: (r) => html`<span className=${'vbadge ' + (r.pass_rate >= 0.75 ? 'pass' : 'fail')}>${(r.pass_rate * 100).toFixed(1)}%</span>` },
                { head: 'Mean Frame Acc', cell: (r) => `${(r.mean_frame_acc * 100).toFixed(1)}%` },
                { head: 'FP / min', cell: (r) => r.mean_fp_per_min.toFixed(2) },
                { head: 'Switches', cell: (r) => r.mean_class_switches.toFixed(2) },
              ]}
              rows=${bucketRows}
            />`}

          ${cm && html`
            <h3 style=${{ margin: '16px 0 8px', fontSize: '13px', color: 'var(--muted)', textTransform: 'uppercase' }}>Confusion Matrix (GT rows vs Pred cols)</h3>
            <${DataTable}
              columns=${[
                { head: 'GT Class', cell: (r) => html`<strong>${r.label}</strong>` },
                { head: 'Pred: quad', cell: (r) => r.quad },
                { head: 'Pred: bird', cell: (r) => r.bird },
                { head: 'Missed', cell: (r) => r.missed },
              ]}
              rows=${[
                { label: 'quad', ...(cm.quad || { quad: 0, bird: 0, missed: 0 }) },
                { label: 'bird', ...(cm.bird || { quad: 0, bird: 0, missed: 0 }) },
              ]}
            />`}

          ${clipRows.length > 0 && html`
            <h3 style=${{ margin: '16px 0 8px', fontSize: '13px', color: 'var(--muted)', textTransform: 'uppercase' }}>Per-Clip Breakdown (${clipRows.length})</h3>
            <${DataTable}
              columns=${[
                { head: 'Clip', cell: (r) => html`<span style=${{ fontFamily: 'var(--mono)' }}>${r.clip_name}</span>` },
                { head: 'Tier', cell: (r) => r.sensor_tier },
                { head: 'Bucket', cell: (r) => r.bucket_label },
                { head: 'Terrain', cell: (r) => r.bg_mode || '-' },
                { head: 'GT', cell: (r) => r.gt_class_name },
                { head: 'Frame Acc', cell: (r) => `${(r.frame_acc * 100).toFixed(1)}% (${r.correct_gt_frames}/${r.active_gt_frames})` },
                { head: 'Result', cell: (r) => html`<span className=${'vbadge ' + (r.passed ? 'pass' : 'fail')}>${r.passed ? 'PASS' : 'FAIL'}</span>` },
                { head: 'FP/min', cell: (r) => r.fp_per_min.toFixed(1) },
                {
                  head: 'Action',
                  cell: (r) => activeRun.clips_exist && onInspectClip
                    ? html`<button type="button" className="linkbtn" onClick=${() => onInspectClip(r, activeRun)}>Inspect</button>`
                    : html`<span className="note">removed</span>`,
                },
              ]}
              rows=${clipRows}
            />`}

          ${activeRun.logs?.length > 0 && html`
            <${Collapsible} title=${`Run log (${activeRun.logs.length} lines)`}>
              <${TextBlock} text=${activeRun.logs.slice(-60).join('\n')} />
            </${Collapsible}>`}
        </${Card}>`}
    </div>`;
}
