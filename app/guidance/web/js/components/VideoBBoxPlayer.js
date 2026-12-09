// Frame-synced HTML5 <video> + <canvas> Truth-vs-Policy bounding box overlay player.
// Draws green GT boxes and orange Policy boxes directly onto the rendered video rect so toggling
// boxes on/off or watching raw video first is instantaneous (no server re-encode needed).
import { useCallback, useEffect, useRef, useState } from 'react';
import { html } from '../html.js';
import { postForm } from '../api.js';
import { KeyValues, Status } from './ui.js';
import { useRunner } from '../hooks.js';

const COLOR_TRUTH = '#4ee670';
const COLOR_POLICY = '#ffa428';

// Exact rendered box of a `object-fit: contain` video inside its container element.
function containedVideoRect(videoEl) {
  const cw = videoEl.clientWidth;
  const ch = videoEl.clientHeight;
  const vw = videoEl.videoWidth || cw || 1;
  const vh = videoEl.videoHeight || ch || 1;
  const scale = Math.min(cw / vw, ch / vh);
  const rw = vw * scale;
  const rh = vh * scale;
  return { x: (cw - rw) / 2, y: (ch - rh) / 2, w: rw, h: rh, vw, vh };
}

export function VideoBBoxPlayer({
  clip,
  videoName,
  onSelectVideo,
  overlay,
  overlayLoading,
  overlayError,
  policyMode,
  weights,
  identifierRel,
  diffThresh,
  confThresh,
  onPrevClip,
  onNextClip,
  clipPositionLabel,
}) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const overlayRef = useRef(overlay);
  overlayRef.current = overlay;

  const [playing, setPlaying] = useState(false);
  const [frameIdx, setFrameIdx] = useState(0);
  const [speed, setSpeed] = useState(1.0);
  const [showTruth, setShowTruth] = useState(true);
  const [showPolicy, setShowPolicy] = useState(true);
  const [showLabels, setShowLabels] = useState(true);
  const [padSmall, setPadSmall] = useState(true);
  const [exportResult, setExportResult] = useState(null);
  const { status: exportStatus, busy: exportBusy, run: runExport, setStatus: setExportStatus } = useRunner();

  const optsRef = useRef({ showTruth, showPolicy, showLabels, padSmall });
  optsRef.current = { showTruth, showPolicy, showLabels, padSmall };

  const fps = overlay?.fps || clip?.fps || 30;
  const nFrames = overlay?.n_frames || clip?.n_frames || 1;

  // Reset playback state whenever the clip or video stream changes.
  useEffect(() => {
    setFrameIdx(0);
    setPlaying(false);
    setExportResult(null);
    setExportStatus({ kind: '', message: '' });
  }, [clip?.rel_path, videoName, setExportStatus]);

  useEffect(() => {
    const v = videoRef.current;
    if (v) v.playbackRate = speed;
  }, [speed, clip?.rel_path, videoName]);

  const drawFrame = useCallback((idx) => {
    const videoEl = videoRef.current;
    const canvasEl = canvasRef.current;
    if (!videoEl || !canvasEl) return;

    const dpr = window.devicePixelRatio || 1;
    const cw = videoEl.clientWidth;
    const ch = videoEl.clientHeight;
    if (!cw || !ch) return;
    if (canvasEl.width !== Math.round(cw * dpr) || canvasEl.height !== Math.round(ch * dpr)) {
      canvasEl.width = Math.round(cw * dpr);
      canvasEl.height = Math.round(ch * dpr);
    }

    const ctx = canvasEl.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cw, ch);

    const data = overlayRef.current;
    if (!data || !data.frames || !data.frames.length) return;
    const clamped = Math.max(0, Math.min(data.frames.length - 1, idx));
    const entry = data.frames[clamped];
    if (!entry) return;

    const rect = containedVideoRect(videoEl);
    const { showTruth: drawT, showPolicy: drawP, showLabels: drawL, padSmall: pad } = optsRef.current;

    const drawList = (boxes, color, prefix, dashed) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = 2;
      ctx.setLineDash(dashed ? [5, 3] : []);
      ctx.font = '11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';

      for (const b of boxes) {
        const x1 = rect.x + (b.cx - 0.5 * b.w) * rect.w;
        const y1 = rect.y + (b.cy - 0.5 * b.h) * rect.h;
        const bw = Math.max(1, b.w * rect.w);
        const bh = Math.max(1, b.h * rect.h);
        const srcW = Math.max(1, Math.round(b.w * (data.width || rect.vw)));
        const srcH = Math.max(1, Math.round(b.h * (data.height || rect.vh)));
        const p = pad && (bw < 14 || bh < 14) ? 4 : 0;

        ctx.strokeRect(x1 - p, y1 - p, bw + 2 * p, bh + 2 * p);

        if (drawL) {
          const scoreTxt = b.source === 'policy' ? ` ${Number(b.score).toFixed(2)}` : '';
          const tidTxt = b.source === 'policy' && b.track_id != null ? `#${b.track_id}` : '';
          const s4Txt = b.stage4_active ? ' [S4]' : '';
          const txt = `${prefix}${tidTxt}:${b.class_name} ${srcW}x${srcH}px${scoreTxt}${s4Txt}`;
          const tw = ctx.measureText(txt).width + 6;
          const ly = Math.max(14, y1 - p - 4);
          ctx.setLineDash([]);
          ctx.fillStyle = 'rgba(13, 17, 27, 0.78)';
          ctx.fillRect(x1 - p, ly - 11, tw, 14);
          ctx.fillStyle = color;
          ctx.fillText(txt, x1 - p + 3, ly);
          ctx.setLineDash(dashed ? [5, 3] : []);
        }
      }
      ctx.restore();
    };

    if (drawT && entry.truth?.length) drawList(entry.truth, COLOR_TRUTH, 'GT', false);
    if (drawP && entry.policy?.length) drawList(entry.policy, COLOR_POLICY, 'POL', true);
  }, []);

  // Re-draw whenever options or overlay data change while paused.
  useEffect(() => {
    drawFrame(frameIdx);
  }, [frameIdx, overlay, showTruth, showPolicy, showLabels, padSmall, drawFrame]);

  // Keep canvas synced during playback (requestVideoFrameCallback when available, else rAF).
  useEffect(() => {
    const videoEl = videoRef.current;
    if (!videoEl) return undefined;

    let active = true;
    let rafId = null;
    let vfcId = null;

    const syncFromVideo = () => {
      if (!active || !videoEl) return;
      const curFps = overlayRef.current?.fps || clip?.fps || 30;
      const maxF = Math.max(0, (overlayRef.current?.n_frames || clip?.n_frames || 1) - 1);
      const nextIdx = Math.max(0, Math.min(maxF, Math.round(videoEl.currentTime * curFps)));
      setFrameIdx(nextIdx);
      drawFrame(nextIdx);
    };

    const scheduleVfc = () => {
      if (!active || !videoEl || typeof videoEl.requestVideoFrameCallback !== 'function') return;
      vfcId = videoEl.requestVideoFrameCallback(() => {
        syncFromVideo();
        scheduleVfc();
      });
    };

    const scheduleRaf = () => {
      if (!active) return;
      syncFromVideo();
      if (!videoEl.paused) rafId = requestAnimationFrame(scheduleRaf);
    };

    const onPlay = () => {
      setPlaying(true);
      if (typeof videoEl.requestVideoFrameCallback === 'function') scheduleVfc();
      else scheduleRaf();
    };
    const onPause = () => { setPlaying(false); syncFromVideo(); };
    const onSeeked = () => syncFromVideo();
    const onLoaded = () => { videoEl.playbackRate = speed; syncFromVideo(); };
    const onResize = () => syncFromVideo();

    videoEl.addEventListener('play', onPlay);
    videoEl.addEventListener('pause', onPause);
    videoEl.addEventListener('ended', onPause);
    videoEl.addEventListener('seeked', onSeeked);
    videoEl.addEventListener('loadeddata', onLoaded);
    window.addEventListener('resize', onResize);

    return () => {
      active = false;
      if (rafId != null) cancelAnimationFrame(rafId);
      if (vfcId != null && typeof videoEl.cancelVideoFrameCallback === 'function') {
        videoEl.cancelVideoFrameCallback(vfcId);
      }
      videoEl.removeEventListener('play', onPlay);
      videoEl.removeEventListener('pause', onPause);
      videoEl.removeEventListener('ended', onPause);
      videoEl.removeEventListener('seeked', onSeeked);
      videoEl.removeEventListener('loadeddata', onLoaded);
      window.removeEventListener('resize', onResize);
    };
  }, [clip?.rel_path, clip?.fps, clip?.n_frames, videoName, speed, drawFrame]);

  const seekToFrame = useCallback((target) => {
    const v = videoRef.current;
    if (!v) return;
    const clamped = Math.max(0, Math.min(nFrames - 1, target));
    v.pause();
    v.currentTime = clamped / fps;
    setFrameIdx(clamped);
    drawFrame(clamped);
  }, [fps, nFrames, drawFrame]);

  const togglePlay = useCallback(() => {
    const v = videoRef.current;
    if (!v) return;
    if (v.paused) v.play().catch(() => {});
    else v.pause();
  }, []);

  // Keyboard shortcuts while inspecting (Space play/pause, Left/Right step, T truth, P policy).
  useEffect(() => {
    const onKey = (e) => {
      if (['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target?.tagName)) return;
      if (e.code === 'Space') { e.preventDefault(); togglePlay(); }
      else if (e.key === 'ArrowRight') { e.preventDefault(); seekToFrame(frameIdx + 1); }
      else if (e.key === 'ArrowLeft') { e.preventDefault(); seekToFrame(frameIdx - 1); }
      else if (e.key === 't' || e.key === 'T') setShowTruth((v) => !v);
      else if (e.key === 'p' || e.key === 'P') setShowPolicy((v) => !v);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [frameIdx, seekToFrame, togglePlay]);

  async function handleExport(sideBySide) {
    if (!clip) return;
    await runExport(sideBySide ? 'Rendering side-by-side MP4...' : 'Rendering BBox MP4...', async () => {
      const fd = new FormData();
      fd.append('clip', clip.rel_path);
      fd.append('video', videoName);
      fd.append('policy_mode', policyMode);
      if (weights) fd.append('weights', weights);
      if (identifierRel) fd.append('identifier', identifierRel);
      fd.append('diff_thresh', String(diffThresh));
      fd.append('conf_thresh', String(confThresh));
      fd.append('side_by_side', String(sideBySide));
      const res = await postForm('/api/vision/export_bbox', fd);
      setExportResult(res);
      setExportStatus({ kind: 'ok', message: `Saved ${res.filename}` });
    });
  }

  if (!clip) {
    return html`<div className="card"><p className="note">Select a clip from the list on the left to inspect video and bounding boxes.</p></div>`;
  }

  const videoSrc = `/api/vision/video?clip=${encodeURIComponent(clip.rel_path)}&video=${encodeURIComponent(videoName)}`;
  const curEntry = overlay?.frames?.[Math.min(frameIdx, (overlay?.frames?.length || 1) - 1)];
  const summary = overlay?.summary;

  return html`
    <div className="vv-player">
      <div className="vv-topbar">
        <div className="vv-title">
          <strong>${clip.name}</strong>
          <div className="vv-badges">
            <span className="vbadge">${clip.sensor_tier}</span>
            <span className="vbadge">${clip.bg_mode}</span>
            <span className="vbadge">${clip.bucket_label}</span>
            <span className="vbadge">${clip.class_name}</span>
            ${clipPositionLabel && html`<span className="vbadge dim">${clipPositionLabel}</span>`}
          </div>
        </div>
        <div className="vv-navbtns">
          <button type="button" className="secondary vv-sm" disabled=${!onPrevClip} onClick=${onPrevClip}>Prev clip</button>
          <button type="button" className="secondary vv-sm" disabled=${!onNextClip} onClick=${onNextClip}>Next clip</button>
        </div>
      </div>

      <div className="vv-stream-row">
        <div className="seg pv-seg" role="group" aria-label="Video stream">
          ${(clip.videos || []).map((v) => html`
            <button key=${v} type="button" aria-pressed=${videoName === v} onClick=${() => onSelectVideo(v)}>${v}</button>`)}
        </div>
        <div className="vv-toggles">
          <label className="vv-chk"><input type="checkbox" checked=${showTruth} onChange=${(e) => setShowTruth(e.target.checked)} /><span className="dot-gt"></span>Truth (T)</label>
          <label className="vv-chk"><input type="checkbox" checked=${showPolicy} onChange=${(e) => setShowPolicy(e.target.checked)} /><span className="dot-pol"></span>Policy (P)</label>
          <label className="vv-chk"><input type="checkbox" checked=${showLabels} onChange=${(e) => setShowLabels(e.target.checked)} />Labels</label>
          <label className="vv-chk"><input type="checkbox" checked=${padSmall} onChange=${(e) => setPadSmall(e.target.checked)} />Pad tiny boxes</label>
        </div>
      </div>

      <div className="vv-stage-wrap">
        <div className="vv-stage">
          <video ref=${videoRef} key=${videoSrc} src=${videoSrc} className="vv-video" playsInline muted preload="auto" />
          <canvas ref=${canvasRef} className="vv-canvas" />
          <div className="pv-hud">
            frame ${frameIdx + 1}/${nFrames} (${fps.toFixed(0)} fps) · GT=${curEntry?.truth?.length ?? 0} · POL=${curEntry?.policy?.length ?? 0} · IoU=${(curEntry?.metrics?.iou ?? 0).toFixed(2)}${overlayLoading ? ' · loading boxes...' : ''}
          </div>
          <div className="pv-help">Space play/pause · Left/Right step 1 frame · T toggle Truth · P toggle Policy</div>
        </div>

        <aside className="pv-side vv-side">
          <h4>Policy vs Truth</h4>
          ${overlayError && html`<p className="note" style=${{ color: '#ff6b6b' }}>${overlayError}</p>`}
          <table className="pv-tab">
            <tbody>
              <tr><th>Policy mode</th><td>${overlay?.policy_mode || policyMode || '-'}</td></tr>
              <tr><th>Resolution</th><td>${overlay ? `${overlay.width}x${overlay.height}` : '-'}</td></tr>
              <tr><th>Median GT px</th><td>${summary ? `${summary.median_truth_w_px} x ${summary.median_truth_h_px}` : '-'}</td></tr>
              <tr><th>GT / POL boxes</th><td>${summary ? `${summary.truth_boxes} / ${summary.policy_boxes}` : '-'}</td></tr>
              <tr><th>TP / FP / FN</th><td>${summary ? `${summary.tp} / ${summary.fp} / ${summary.fn}` : '-'}</td></tr>
              <tr><th>Recall</th><td>${summary ? `${(summary.recall * 100).toFixed(1)}%` : '-'}</td></tr>
              <tr><th>Precision</th><td>${summary ? `${(summary.precision * 100).toFixed(1)}%` : '-'}</td></tr>
              <tr><th>Mean IoU</th><td>${summary ? summary.mean_iou.toFixed(3) : '-'}</td></tr>
              <tr><th>Frame Cls Acc</th><td>${summary?.frame_class_acc != null ? `${(summary.frame_class_acc * 100).toFixed(1)}%` : '-'}</td></tr>
              <tr><th>Clip Pass (${'>='}75%)</th><td>${summary?.clip_pass_75 != null ? (summary.clip_pass_75 ? 'PASS' : 'FAIL') : '-'}</td></tr>
              <tr><th>Stage 4 ID</th><td>${
                overlay?.stage4?.mode === 'trained'
                  ? `trained${overlay.stage4.val_acc != null ? ` (val ${(overlay.stage4.val_acc * 100).toFixed(1)}%)` : ''}`
                  : (overlay?.stage4?.mode === 'physics' ? 'physics fallback' : (policyMode === 'pipeline' ? 'off' : '-'))
              }</td></tr>
            </tbody>
          </table>

          <h4>Clip Metadata</h4>
          <${KeyValues} data=${{
            tier: clip.sensor_tier,
            bucket: clip.bucket_label,
            terrain: clip.bg_mode,
            class: clip.class_name,
            movement: clip.movement_name || '-',
            in_crop: clip.in_crop_ratio != null ? `${(clip.in_crop_ratio * 100).toFixed(1)}%` : '-',
          }} />

          <h4>Current Frame Boxes</h4>
          <div className="vv-frame-boxes">
            ${curEntry && (curEntry.truth.length || curEntry.policy.length) ? html`
              <table className="pv-tab">
                <thead><tr><th>Src</th><th>Cls</th><th>Px</th><th>Conf</th></tr></thead>
                <tbody>
                  ${curEntry.truth.map((b, i) => html`
                    <tr key=${'t' + i} style=${{ color: COLOR_TRUTH }}>
                      <td>GT</td><td>${b.class_name}</td>
                      <td>${Math.round(b.w * (overlay.width || 1))}x${Math.round(b.h * (overlay.height || 1))}</td>
                      <td>1.00</td>
                    </tr>`)}
                  ${curEntry.policy.map((b, i) => html`
                    <tr key=${'p' + i} style=${{ color: COLOR_POLICY }}>
                      <td>${b.track_id != null ? `POL#${b.track_id}` : 'POL'}${b.stage4_active ? ' [S4]' : ''}</td><td>${b.class_name}</td>
                      <td>${Math.round(b.w * (overlay.width || 1))}x${Math.round(b.h * (overlay.height || 1))}</td>
                      <td>${Number(b.score).toFixed(2)}</td>
                    </tr>`)}
                </tbody>
              </table>` : html`<div className="pv-dim">No boxes on frame ${frameIdx + 1}</div>`}
          </div>
        </aside>
      </div>

      <div className="pv-bar">
        <button type="button" className="pv-play" onClick=${togglePlay}>${playing ? 'Pause' : 'Play'}</button>
        <button type="button" onClick=${() => seekToFrame(frameIdx - 1)} title="Previous frame">${'<'}</button>
        <button type="button" onClick=${() => seekToFrame(frameIdx + 1)} title="Next frame">${'>'}</button>
        <input
          type="range"
          className="pv-scrub"
          min="0"
          max=${Math.max(0, nFrames - 1)}
          value=${frameIdx}
          onChange=${(e) => seekToFrame(Number(e.target.value))}
        />
        <span className="pv-time">${(frameIdx / fps).toFixed(2)}s</span>
        <div className="pv-opts">
          <label>Speed
            <select value=${String(speed)} onChange=${(e) => setSpeed(Number(e.target.value))}>
              <option value="0.25">0.25x</option>
              <option value="0.5">0.5x</option>
              <option value="1">1x</option>
              <option value="2">2x</option>
            </select>
          </label>
        </div>
        <span className="pv-sep"></span>
        <button type="button" className="pv-mini" disabled=${exportBusy} onClick=${() => handleExport(false)}>Export BBox MP4</button>
        <button type="button" className="pv-mini" disabled=${exportBusy} onClick=${() => handleExport(true)}>Export Raw | BBox</button>
        ${exportResult && html`<a className="vv-dl" href=${exportResult.video_url} target="_blank" rel="noopener">Open MP4</a>`}
      </div>
      <${Status} status=${exportStatus} />
    </div>`;
}
