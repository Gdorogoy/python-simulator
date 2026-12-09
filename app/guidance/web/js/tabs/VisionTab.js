// Vision Video Viewer & Custom Clip Generator tab:
// 1. Browse & filter generated clips (folder, tier, terrain, range bucket, class) + Random-10 audit.
// 2. Watch clips with live Truth vs Policy bounding box overlay + IoU/Recall/Precision metrics.
// 3. Generate custom clips directly via `python -m app.datagen.generate ...` with live log streaming.
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { html } from '../html.js';
import { getJson, postForm } from '../api.js';
import { useStoredState } from '../hooks.js';
import { Card, Chips, NumberField, SelectField, Status, TextBlock, Toggle } from '../components/ui.js';
import { VideoBBoxPlayer } from '../components/VideoBBoxPlayer.js';
import { VisionEvalPanel } from '../components/VisionEvalPanel.js';

function pickBestDefaultWeight(weights) {
  if (!weights || !weights.length) return '';
  return (
    weights.find((w) => w.includes('ir_500') && w.endsWith('best.pt'))
    || weights.find((w) => w.endsWith('best.pt'))
    || weights[0]
  );
}

function pickBestDefaultIdentifier(identifiers) {
  if (!identifiers || !identifiers.length) return '';
  return (
    identifiers.find((p) => p.includes('ir_500') && p.endsWith('identifier.json'))
    || identifiers.find((p) => p.endsWith('identifier.json'))
    || identifiers[0]
  );
}

const ROOT_PRESETS = [
  { key: 'app/temp', label: 'app/temp' },
  { key: 'app/temp/datagen_tier1', label: 'datagen_tier1' },
  { key: 'app/temp/datagen_tier2', label: 'datagen_tier2' },
];

export function VisionTab({ onClipCountChange }) {
  const [subTab, setSubTab] = useStoredState('visSubTab', 'view');

  // --- Clip library & filters ---
  const [rootDir, setRootDir] = useStoredState('visRoot', 'app/temp');
  const [allClips, setAllClips] = useState([]);
  const [sampleClips, setSampleClips] = useState(null);
  const [sampleSeed, setSampleSeed] = useState(0);
  const [weightsList, setWeightsList] = useState([]);
  const [identifiersList, setIdentifiersList] = useState([]);
  const [listStatus, setListStatus] = useState({ kind: '', message: '' });

  const [tierFilter, setTierFilter] = useState('all');
  const [terrainFilter, setTerrainFilter] = useState('all');
  const [bucketFilter, setBucketFilter] = useState('all');
  const [classFilter, setClassFilter] = useState('all');

  const [selectedRel, setSelectedRel] = useState('');
  const [videoName, setVideoName] = useState('regular_full.mp4');

  // --- Policy vs Truth settings ---
  const [policyMode, setPolicyMode] = useStoredState('visPolicyMode', 'none');
  const [weightsRel, setWeightsRel] = useStoredState('visWeights', '');
  const [identifierRel, setIdentifierRel] = useStoredState('visIdentifier', '');
  const [diffThresh, setDiffThresh] = useStoredState('visDiffThresh', '18');
  const [confThresh, setConfThresh] = useStoredState('visConfThresh', '0.10');
  const [iouThresh, setIouThresh] = useStoredState('visIouThresh', '0.25');

  const [overlay, setOverlay] = useState(null);
  const [overlayLoading, setOverlayLoading] = useState(false);
  const [overlayError, setOverlayError] = useState('');

  // --- Custom clip generator form (`app.datagen.generate`) ---
  const [genOpen, setGenOpen] = useState(false);
  const [genSensor, setGenSensor] = useStoredState('genSensor', 'tier2');
  const [genClips, setGenClips] = useStoredState('genClips', '2');
  const [genDuration, setGenDuration] = useStoredState('genDuration', '5');
  const [genBackend, setGenBackend] = useStoredState('genBackend', 'isaac');
  const [genOut, setGenOut] = useStoredState('genOut', 'app/temp');
  const [genSeed, setGenSeed] = useStoredState('genSeed', '0');
  const [genIrFilters, setGenIrFilters] = useStoredState('genIrFilters', false);
  const [genTrackPtz, setGenTrackPtz] = useStoredState('genTrackPtz', false);
  const [genPythonExe, setGenPythonExe] = useStoredState('genPythonExe', '');
  const [detectedIsaacPy, setDetectedIsaacPy] = useState('');

  const [activeJob, setActiveJob] = useState(null);
  const [genStatus, setGenStatus] = useState({ kind: '', message: '' });
  const pollRef = useRef(null);

  const loadClips = useCallback(async (targetRoot) => {
    const dir = (targetRoot ?? rootDir).trim() || 'app/temp';
    setListStatus({ kind: 'busy', message: `Scanning ${dir}...` });
    try {
      const data = await getJson('/api/vision/clips?root=' + encodeURIComponent(dir));
      const clips = data.clips || [];
      setAllClips(clips);
      setSampleClips(null);
      setWeightsList(data.weights || []);
      setIdentifiersList(data.identifiers || []);
      if (data.isaac_python) setDetectedIsaacPy(data.isaac_python);
      if (onClipCountChange) onClipCountChange(clips.length);
      setListStatus({ kind: 'ok', message: `Found ${clips.length} clip${clips.length === 1 ? '' : 's'} under ${dir}.` });
    } catch (err) {
      setAllClips([]);
      setListStatus({ kind: 'error', message: 'Failed to scan clips: ' + (err.message || err) });
    }
  }, [rootDir, onClipCountChange]);

  useEffect(() => {
    loadClips(rootDir);
  }, []); // initial scan on mount

  async function handleRandomSample(k = 10) {
    const nextSeed = sampleSeed + 1;
    setSampleSeed(nextSeed);
    setListStatus({ kind: 'busy', message: `Sampling ${k} stratified clips...` });
    try {
      const url = `/api/vision/sample?root=${encodeURIComponent(rootDir)}&k=${k}&tier=${encodeURIComponent(tierFilter)}&seed=${nextSeed}`;
      const data = await getJson(url);
      const picked = data.clips || [];
      setSampleClips(picked);
      if (picked.length) setSelectedRel(picked[0].rel_path);
      setListStatus({ kind: 'ok', message: `Stratified random sample: ${picked.length} clip(s) (seed ${nextSeed}).` });
    } catch (err) {
      setListStatus({ kind: 'error', message: 'Sample failed: ' + (err.message || err) });
    }
  }

  // Filter options derived from discovered clips.
  const buckets = useMemo(() => {
    const set = new Set(allClips.map((c) => c.bucket_label).filter(Boolean));
    return ['all', ...Array.from(set).sort()];
  }, [allClips]);

  const terrains = useMemo(() => {
    const set = new Set(allClips.map((c) => c.bg_mode).filter(Boolean));
    return ['all', ...Array.from(set).sort()];
  }, [allClips]);

  const classes = useMemo(() => {
    const set = new Set(allClips.map((c) => c.class_name).filter(Boolean));
    return ['all', ...Array.from(set).sort()];
  }, [allClips]);

  const visibleClips = useMemo(() => {
    const base = sampleClips ?? allClips;
    return base.filter((c) => (
      (tierFilter === 'all' || c.sensor_tier === tierFilter) &&
      (terrainFilter === 'all' || c.bg_mode === terrainFilter) &&
      (bucketFilter === 'all' || c.bucket_label === bucketFilter) &&
      (classFilter === 'all' || c.class_name === classFilter)
    ));
  }, [sampleClips, allClips, tierFilter, terrainFilter, bucketFilter, classFilter]);

  // Keep a valid clip selected whenever the visible list changes.
  useEffect(() => {
    if (!visibleClips.length) {
      setSelectedRel('');
      return;
    }
    if (!visibleClips.some((c) => c.rel_path === selectedRel)) {
      setSelectedRel(visibleClips[0].rel_path);
    }
  }, [visibleClips, selectedRel]);

  const selectedIndex = visibleClips.findIndex((c) => c.rel_path === selectedRel);
  const selectedClip = selectedIndex >= 0 ? visibleClips[selectedIndex] : null;

  // Pick an existing video stream for the newly selected clip.
  useEffect(() => {
    if (!selectedClip) return;
    const vids = selectedClip.videos || [];
    if (vids.length && !vids.includes(videoName)) {
      setVideoName(vids[0]);
    }
  }, [selectedClip, videoName]);

  const defaultWeight = useMemo(() => pickBestDefaultWeight(weightsList), [weightsList]);
  const defaultIdentifier = useMemo(() => pickBestDefaultIdentifier(identifiersList), [identifiersList]);
  const effIdentifier = identifierRel === 'off' ? 'off' : (identifierRel || defaultIdentifier);

  // Fetch Truth + Policy overlay JSON whenever clip, video stream, or policy config changes.
  useEffect(() => {
    if (!selectedClip || !videoName || !(selectedClip.videos || []).includes(videoName)) {
      setOverlay(null);
      return undefined;
    }
    let cancelled = false;
    setOverlayLoading(true);
    setOverlayError('');
    const params = new URLSearchParams({
      clip: selectedClip.rel_path,
      video: videoName,
      policy_mode: policyMode,
      diff_thresh: String(diffThresh || 18),
      conf_thresh: String(confThresh || 0.15),
      iou_thresh: String(iouThresh || 0.25),
    });
    if ((policyMode === 'yolo' || policyMode === 'pipeline') && (weightsRel || defaultWeight)) {
      params.set('weights', weightsRel || defaultWeight);
    }
    if (policyMode === 'pipeline' && effIdentifier) {
      params.set('identifier', effIdentifier);
    }

    fetch('/api/vision/overlay?' + params.toString())
      .then(async (res) => {
        const body = await res.json();
        if (!res.ok) throw new Error(body.detail || res.statusText);
        if (!cancelled) setOverlay(body);
      })
      .catch((err) => {
        if (!cancelled) {
          setOverlay(null);
          setOverlayError(err.message || String(err));
        }
      })
      .finally(() => {
        if (!cancelled) setOverlayLoading(false);
      });

    return () => { cancelled = true; };
  }, [selectedClip?.rel_path, videoName, policyMode, weightsRel, defaultWeight, effIdentifier, diffThresh, confThresh, iouThresh]);

  // --- Datagen job polling ---
  const stopPolling = useCallback(() => {
    if (pollRef.current) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
  }, []);

  useEffect(() => () => stopPolling(), [stopPolling]);

  async function startGenerate(e) {
    e.preventDefault();
    stopPolling();
    setGenStatus({ kind: 'busy', message: 'Starting app.datagen.generate...' });
    try {
      const fd = new FormData();
      fd.append('sensor', genSensor);
      fd.append('clips', String(genClips));
      fd.append('duration', String(genDuration));
      fd.append('backend', genBackend);
      fd.append('out', genOut);
      fd.append('seed', String(genSeed || 0));
      fd.append('ir_filters', String(Boolean(genIrFilters)));
      fd.append('track_ptz', String(Boolean(genTrackPtz)));
      if (genPythonExe.trim()) fd.append('python_exe', genPythonExe.trim());

      const job = await postForm('/api/vision/generate', fd);
      setActiveJob(job);
      setGenStatus({ kind: 'busy', message: `Job ${job.job_id} running (${job.sensor}, ${job.clips} clips)...` });

      pollRef.current = setInterval(async () => {
        try {
          const cur = await getJson(`/api/vision/jobs/${job.job_id}`);
          setActiveJob(cur);
          if (cur.status === 'running') {
            setGenStatus({ kind: 'busy', message: `Job ${cur.job_id} running... ${cur.elapsed_s}s` });
          } else {
            stopPolling();
            if (cur.status === 'done') {
              setGenStatus({ kind: 'ok', message: `Generated ${cur.clips} clip(s) into ${cur.out} in ${cur.elapsed_s}s.` });
              setRootDir(cur.out);
              loadClips(cur.out);
            } else if (cur.status === 'cancelled') {
              setGenStatus({ kind: 'error', message: `Job ${cur.job_id} cancelled.` });
            } else {
              setGenStatus({ kind: 'error', message: `Job ${cur.job_id} failed (exit ${cur.returncode}). See log below.` });
            }
          }
        } catch (err) {
          stopPolling();
          setGenStatus({ kind: 'error', message: 'Lost job status: ' + (err.message || err) });
        }
      }, 1500);
    } catch (err) {
      setGenStatus({ kind: 'error', message: 'Error: ' + (err.message || err) });
    }
  }

  async function cancelActiveJob() {
    if (!activeJob || activeJob.status !== 'running') return;
    try {
      const cur = await postForm(`/api/vision/jobs/${activeJob.job_id}/cancel`, new FormData());
      setActiveJob(cur);
    } catch (err) {
      setGenStatus({ kind: 'error', message: 'Cancel failed: ' + (err.message || err) });
    }
  }

  const handleInspectEvalClip = useCallback(async (clipRow, evalRun) => {
    const folder = evalRun.out;
    setRootDir(folder);
    setSubTab('view');
    setPolicyMode(evalRun.policy_mode || 'pipeline');
    if (evalRun.weights) setWeightsRel(evalRun.weights);
    if (evalRun.identifier != null) setIdentifierRel(evalRun.identifier || '');
    if (evalRun.conf_thresh != null) setConfThresh(String(evalRun.conf_thresh));
    if (evalRun.diff_thresh != null) setDiffThresh(String(evalRun.diff_thresh));
    if (evalRun.iou_thresh != null) setIouThresh(String(evalRun.iou_thresh));
    setVideoName('ir.mp4');
    await loadClips(folder);
    if (clipRow.rel_path) setSelectedRel(clipRow.rel_path);
  }, [setRootDir, setSubTab, setPolicyMode, setWeightsRel, setIdentifierRel, setConfThresh, setDiffThresh, setIouThresh, loadClips]);

  const cliPreview = [
    genPythonExe.trim() || (genBackend === 'isaac' && detectedIsaacPy ? detectedIsaacPy : 'python'),
    '-m app.datagen.generate',
    `--sensor ${genSensor}`,
    `--clips ${genClips}`,
    `--duration ${genDuration}`,
    `--backend ${genBackend}`,
    `--out ${genOut}`,
    `--seed ${genSeed || 0}`,
    '--headless',
    genIrFilters ? '--ir-filters' : '',
    genTrackPtz ? '--track-ptz' : '',
  ].filter(Boolean).join(' ');

  return html`
    <div className="vv-root">
      <nav className="tabs vv-subtabs" aria-label="Vision policy mode">
        <button type="button" aria-selected=${subTab === 'view'} onClick=${() => setSubTab('view')}>View Policy</button>
        <button type="button" aria-selected=${subTab === 'eval'} onClick=${() => setSubTab('eval')}>Eval Policy</button>
      </nav>

      ${subTab === 'eval' ? html`
        <${VisionEvalPanel}
          weightsList=${weightsList}
          identifiersList=${identifiersList}
          detectedIsaacPy=${detectedIsaacPy}
          defaultWeights=${defaultWeight}
          defaultIdentifier=${defaultIdentifier}
          onInspectClip=${handleInspectEvalClip}
        />` : html`
      <${Card} title="Custom Clip Generator (app.datagen.generate)">
        <div className="vv-gen-head">
          <p className="note" style=${{ margin: 0 }}>Create fresh synthetic or Isaac Sim clips directly into a workspace folder and watch them immediately.</p>
          <button type="button" className="secondary vv-sm" onClick=${() => setGenOpen((v) => !v)}>
            ${genOpen ? 'Hide generator' : 'Create custom clips'}
          </button>
        </div>

        ${genOpen && html`
          <form onSubmit=${startGenerate} style=${{ marginTop: '12px' }}>
            <div className="grid">
              <${SelectField} label="Sensor tier" value=${genSensor} onChange=${setGenSensor} options=${[
                { value: 'tier1', label: 'tier1 (300-2000m, 60fps)' },
                { value: 'tier2', label: 'tier2 (300-3500m, 30fps)' },
              ]} />
              <${NumberField} label="Clips" value=${genClips} onChange=${setGenClips} min="1" max="5000" step="1" />
              <${NumberField} label="Duration (s)" value=${genDuration} onChange=${setGenDuration} min="0.2" max="60" step="0.5" />
              <${SelectField} label="Backend" value=${genBackend} onChange=${setGenBackend} options=${[
                { value: 'isaac', label: 'isaac (RTX 3D)' },
                { value: 'auto', label: 'auto' },
                { value: 'synthetic', label: 'synthetic (fast CPU)' },
              ]} />
              <label className="field">Output folder
                <input type="text" value=${genOut} onChange=${(e) => setGenOut(e.target.value)} placeholder="app/temp" />
              </label>
              <${NumberField} label="Seed" value=${genSeed} onChange=${setGenSeed} step="1" />
            </div>

            <div className="grid" style=${{ marginTop: '10px' }}>
              <label className="field">Python executable (optional — auto-detects Isaac Lab for --backend isaac)
                <input
                  type="text"
                  value=${genPythonExe}
                  onChange=${(e) => setGenPythonExe(e.target.value)}
                  placeholder=${detectedIsaacPy || 'default: current server python'}
                />
              </label>
              <div style=${{ display: 'flex', gap: '16px', alignItems: 'center', paddingTop: '16px' }}>
                <${Toggle} checked=${genIrFilters} onChange=${setGenIrFilters} title="IR filters">NETD + FPN + shimmer</${Toggle}>
                <${Toggle} checked=${genTrackPtz} onChange=${setGenTrackPtz} title="Track PTZ">Slew gimbal (off = steady)</${Toggle}>
              </div>
            </div>

            <pre className="out" style=${{ marginTop: '10px', maxHeight: '72px' }}>${cliPreview}</pre>

            <div className="actions">
              <button type="submit" className="primary" disabled=${activeJob?.status === 'running'}>Generate clips</button>
              ${activeJob?.status === 'running' && html`
                <button type="button" className="secondary" onClick=${cancelActiveJob}>Cancel job</button>`}
            </div>
          </form>`}

        <${Status} status=${genStatus} />
        ${activeJob?.logs?.length > 0 && html`
          <div style=${{ marginTop: '10px' }}>
            <${TextBlock} text=${activeJob.logs.slice(-40).join('\n')} />
          </div>`}
      </${Card}>

      <${Card} title="Clip Browser & Truth vs Policy Settings">
        <div className="grid">
          <label className="field">Clips folder
            <input
              type="text"
              value=${rootDir}
              onChange=${(e) => setRootDir(e.target.value)}
              onKeyDown=${(e) => { if (e.key === 'Enter') loadClips(rootDir); }}
              placeholder="app/temp"
            />
          </label>
          <${SelectField} label="Tier" value=${tierFilter} onChange=${setTierFilter} options=${[
            { value: 'all', label: 'All tiers' },
            { value: 'tier1', label: 'tier1' },
            { value: 'tier2', label: 'tier2' },
          ]} />
          <${SelectField} label="Terrain" value=${terrainFilter} onChange=${setTerrainFilter} options=${terrains.map((t) => ({ value: t, label: t === 'all' ? 'All terrains' : t }))} />
          <${SelectField} label="Range bucket" value=${bucketFilter} onChange=${setBucketFilter} options=${buckets.map((b) => ({ value: b, label: b === 'all' ? 'All buckets' : b }))} />
          <${SelectField} label="Class" value=${classFilter} onChange=${setClassFilter} options=${classes.map((c) => ({ value: c, label: c === 'all' ? 'All classes' : c }))} />
        </div>

        <${Chips} items=${ROOT_PRESETS} onPick=${(k) => { setRootDir(k); loadClips(k); }} />

        <div className="grid" style=${{ marginTop: '12px' }}>
          <${SelectField} label="Policy overlay (vs Truth)" value=${policyMode} onChange=${setPolicyMode} options=${[
            { value: 'none', label: 'None (Truth only)' },
            { value: 'motion', label: 'Motion Baseline (frame diff)' },
            { value: 'saved', label: 'Saved clip predictions (.json / pred_labels)' },
            { value: 'yolo', label: 'YOLO .pt checkpoint' },
            { value: 'pipeline', label: 'YOLO + Motion + Tracker + Stage 4 ID' },
          ]} />
          ${(policyMode === 'motion' || policyMode === 'pipeline') && html`
            <${NumberField} label="Motion diff threshold" value=${diffThresh} onChange=${setDiffThresh} min="2" max="120" step="1" hint="Lower = more sensitive to tiny specks" />`}
          ${(policyMode === 'yolo' || policyMode === 'pipeline') && html`
            <${SelectField}
              label="YOLO weights (.pt)"
              value=${weightsRel || defaultWeight}
              onChange=${setWeightsRel}
              options=${weightsList.length ? weightsList.map((w) => ({ value: w, label: w })) : [{ value: '', label: 'No .pt files found' }]}
            />
            <${NumberField} label="YOLO conf" value=${confThresh} onChange=${setConfThresh} min="0.01" max="0.99" step="0.05" />`}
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
          <${NumberField} label="Match IoU threshold" value=${iouThresh} onChange=${setIouThresh} min="0.05" max="0.95" step="0.05" />
        </div>

        <div className="actions">
          <button type="button" className="primary" onClick=${() => loadClips(rootDir)}>Refresh clips</button>
          <button type="button" className="secondary" onClick=${() => handleRandomSample(10)}>Random 10 (stratified)</button>
          ${sampleClips && html`
            <button type="button" className="secondary" onClick=${() => setSampleClips(null)}>Show all (${allClips.length})</button>`}
        </div>
        <${Status} status=${listStatus} />
      </${Card}>

      <div className="vv-layout">
        <div className="card vv-list-card">
          <h2>Clips (${visibleClips.length}${sampleClips ? ' sampled' : ''})</h2>
          <div className="vv-list">
            ${visibleClips.length === 0 && html`<p className="note">No clips match the current folder/filters.</p>`}
            ${visibleClips.map((c) => html`
              <button
                key=${c.rel_path}
                type="button"
                className=${'vv-item' + (c.rel_path === selectedRel ? ' active' : '')}
                onClick=${() => setSelectedRel(c.rel_path)}
              >
                <div className="vv-item-name">${c.name}</div>
                <div className="vv-item-meta">
                  <span>${c.sensor_tier}</span>
                  <span>${c.bg_mode}</span>
                  <span>${c.bucket_label}</span>
                  <span>${c.class_name}</span>
                </div>
              </button>`)}
          </div>
        </div>

        <div className="card vv-main-card">
          <${VideoBBoxPlayer}
            clip=${selectedClip}
            videoName=${videoName}
            onSelectVideo=${setVideoName}
            overlay=${overlay}
            overlayLoading=${overlayLoading}
            overlayError=${overlayError}
            policyMode=${policyMode}
            weights=${weightsRel || defaultWeight}
            identifierRel=${effIdentifier}
            diffThresh=${diffThresh}
            confThresh=${confThresh}
            onPrevClip=${selectedIndex > 0 ? () => setSelectedRel(visibleClips[selectedIndex - 1].rel_path) : null}
            onNextClip=${selectedIndex >= 0 && selectedIndex < visibleClips.length - 1 ? () => setSelectedRel(visibleClips[selectedIndex + 1].rel_path) : null}
            clipPositionLabel=${selectedIndex >= 0 ? `${selectedIndex + 1} / ${visibleClips.length}` : ''}
          />
        </div>
      </div>
      `}
    </div>`;
}
