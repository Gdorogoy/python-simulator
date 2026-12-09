// Lattice C2 Command Map tab: SSE live entity sync, 3D RTS map, POV/Chase switching,
// single-context pinned sensor feeds, and operator dispatch/camera controls.
import { useEffect, useMemo, useRef, useState } from 'react';
import { html } from '../html.js';
import { getJson, postJson } from '../api.js';
import { useStoredState } from '../hooks.js';
import { LatticeScene } from '../c2/LatticeScene.js';

const MAX_PINS = 4;

function speedOf(ent) {
  if (!ent || !ent.vel) return 0;
  const [vx, vy, vz] = ent.vel;
  return Math.hypot(vx, vy, vz);
}

function statusTone(ent) {
  if (!ent) return 'dim';
  if (ent.kind === 'threat') return 'bad';
  if (ent.status === 'intercepting' || ent.status === 'tracking') return 'warn';
  if (ent.status === 'ready' || ent.status === 'online' || ent.status === 'patrol' || ent.status === 'scanning') return 'good';
  return 'info';
}

export function LatticeTab() {
  const [world, setWorld] = useState(null);
  const [connState, setConnState] = useState('CONNECTING');
  const [selectedId, setSelectedId] = useState('base-01');
  const [viewMode, setViewMode] = useState('rts');
  const [pinnedIds, setPinnedIds] = useStoredState('c2PinnedV2', ['cam-t1-w', 'cam-t2-w', 'drone-03']);
  const [showConfig, setShowConfig] = useState(false);
  const [rawConfig, setRawConfig] = useState(null);
  const [errorMsg, setErrorMsg] = useState('');

  const canvasRef = useRef(null);
  const mainHudRef = useRef(null);
  const sceneRef = useRef(null);
  const pinSlotRefs = useRef({});

  // Initial fetch + live SSE stream
  useEffect(() => {
    let closed = false;
    getJson('/api/c2/state')
      .then((data) => { if (!closed) setWorld(data); })
      .catch(() => {});

    const es = new EventSource('/api/c2/stream');
    es.onopen = () => { if (!closed) setConnState('LIVE'); };
    es.onmessage = (ev) => {
      if (closed) return;
      try {
        setWorld(JSON.parse(ev.data));
        setConnState('LIVE');
      } catch (e) {
        // ignore malformed frame
      }
    };
    es.onerror = () => {
      if (!closed) setConnState('RECONNECTING');
    };

    return () => {
      closed = true;
      es.close();
    };
  }, []);

  // Mount Three.js LatticeScene once
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return undefined;
    const scene = new LatticeScene(canvas, {
      mainHudCanvas: mainHudRef.current,
      onSelect: (id) => setSelectedId(id),
    });
    sceneRef.current = scene;

    const onKey = (e) => {
      if (e.key === 'Escape') {
        setViewMode('rts');
      }
    };
    window.addEventListener('keydown', onKey);

    return () => {
      window.removeEventListener('keydown', onKey);
      scene.dispose();
      sceneRef.current = null;
    };
  }, []);

  // Push world snapshots into Three.js scene
  useEffect(() => {
    if (sceneRef.current && world) {
      sceneRef.current.updateWorld(world);
    }
  }, [world]);

  // Sync view mode & selected entity
  useEffect(() => {
    if (!sceneRef.current) return;
    sceneRef.current.setSelected(selectedId);
    sceneRef.current.setViewMode(viewMode, selectedId);
  }, [viewMode, selectedId]);

  const entities = world ? world.entities : [];
  const entityById = useMemo(() => new Map(entities.map((e) => [e.id, e])), [entities]);
  const selected = entityById.get(selectedId) || entityById.get('base-01') || null;

  const grouped = useMemo(() => {
    const g = { base: [], camera: [], drone: [], threat: [] };
    for (const e of entities) {
      if (g[e.kind]) g[e.kind].push(e);
    }
    return g;
  }, [entities]);

  const activePinned = useMemo(
    () => pinnedIds.filter((id) => entityById.has(id)).slice(0, MAX_PINS),
    [pinnedIds, entityById],
  );

  // Sync pinned PiP viewport DOM refs with LatticeScene
  useEffect(() => {
    if (!sceneRef.current) return;
    const slots = activePinned
      .map((id) => {
        const ref = pinSlotRefs.current[id];
        return ref ? { entityId: id, viewportEl: ref.viewport, hudCanvasEl: ref.hud } : null;
      })
      .filter(Boolean);
    sceneRef.current.setPinnedSlots(slots);
  }, [activePinned, world]);

  async function runAction(fn) {
    setErrorMsg('');
    try {
      await fn();
    } catch (err) {
      setErrorMsg(err.message || String(err));
    }
  }

  function togglePin(id) {
    const next = pinnedIds.includes(id)
      ? pinnedIds.filter((x) => x !== id)
      : [...pinnedIds, id].slice(-MAX_PINS);
    setPinnedIds(next);
  }

  function enterView(id, mode) {
    setSelectedId(id);
    setViewMode(mode);
  }

  async function openConfigDrawer() {
    if (!showConfig && !rawConfig) {
      try {
        const cfg = await getJson('/api/c2/config');
        setRawConfig(cfg);
      } catch (e) {
        setRawConfig({ path: 'app/c2/site.yaml', yaml: '# Failed to load site.yaml' });
      }
    }
    setShowConfig(!showConfig);
  }

  return html`
    <div className="c2-root">
      <div className="c2-topbar">
        <div className="c2-top-left">
          <span className="c2-live-pill ${connState === 'LIVE' ? 'ok' : 'warn'}">
            <i className="c2-dot"></i> ${connState}
          </span>
          <strong className="c2-site-name">${world ? world.site.name : 'Loading site...'}</strong>
          <span className="c2-meta-chip">T+${world ? world.sim_time.toFixed(1) : '0.0'}s</span>
          <span className="c2-meta-chip ${grouped.threat.length > 0 ? 'bad' : ''}">
            ${grouped.threat.length} THREAT${grouped.threat.length === 1 ? '' : 'S'}
          </span>
          ${errorMsg && html`<span className="c2-err">${errorMsg}</span>`}
        </div>

        <div className="c2-top-actions">
          <button type="button" className="c2-btn" onClick=${() => runAction(() => postJson('/api/c2/control', { paused: !(world && world.paused) }))}>
            ${world && world.paused ? 'Resume' : 'Pause'}
          </button>
          <select
            className="c2-select"
            aria-label="Simulation speed"
            value=${world ? String(world.speed) : '1'}
            onChange=${(e) => runAction(() => postJson('/api/c2/control', { speed: Number(e.target.value) }))}
          >
            <option value="0.5">0.5x</option>
            <option value="1">1x</option>
            <option value="2">2x</option>
            <option value="4">4x</option>
          </select>

          <button
            type="button"
            className="c2-btn ${world && world.auto_intercept ? 'active' : ''}"
            onClick=${() => runAction(() => postJson('/api/c2/control', { auto_intercept: !(world && world.auto_intercept) }))}
          >
            Auto-Intercept: ${world && world.auto_intercept ? 'ON' : 'OFF'}
          </button>

          <button type="button" className="c2-btn danger" onClick=${() => runAction(() => postJson('/api/c2/spawn_threat', {}))}>
            + Threat
          </button>

          <button type="button" className="c2-btn" onClick=${() => runAction(() => postJson('/api/c2/reset', {}))}>
            Reset
          </button>

          <button type="button" className="c2-btn ${showConfig ? 'active' : ''}" onClick=${openConfigDrawer}>
            site.yaml
          </button>

          <div className="c2-seg" role="group" aria-label="Camera mode">
            <button type="button" aria-pressed=${viewMode === 'rts'} onClick=${() => setViewMode('rts')}>RTS Map</button>
            <button type="button" aria-pressed=${viewMode === 'chase'} onClick=${() => setViewMode('chase')}>Chase</button>
            <button type="button" aria-pressed=${viewMode === 'pov'} onClick=${() => setViewMode('pov')}>POV</button>
            <button type="button" onClick=${() => { setViewMode('rts'); sceneRef.current && sceneRef.current.resetHomeCamera(); }} title="Reset to Base (H)">Home</button>
          </div>
        </div>
      </div>

      <div className="c2-stage">
        <canvas ref=${canvasRef} className="c2-canvas"></canvas>
        <canvas ref=${mainHudRef} className="c2-main-hud"></canvas>

        <!-- Left Floating Connected Assets + Event Log -->
        <aside className="c2-left">
          <div className="c2-panel-head">
            <span>CONNECTED ASSETS</span>
            <span className="c2-dim">${entities.length} nodes</span>
          </div>

          <div className="c2-asset-list">
            ${['base', 'camera', 'drone', 'threat'].map((kind) => html`
              <div key=${kind} className="c2-group">
                <div className="c2-group-title">${kind.toUpperCase()} (${grouped[kind].length})</div>
                ${grouped[kind].length === 0 && html`<div className="c2-empty">None active</div>`}
                ${grouped[kind].map((ent) => {
                  const isSel = ent.id === selectedId;
                  const isPinned = pinnedIds.includes(ent.id);
                  return html`
                    <div key=${ent.id} className="c2-asset-row ${isSel ? 'selected' : ''}" onClick=${() => setSelectedId(ent.id)}>
                      <div className="c2-asset-main">
                        <span className="c2-status-dot ${statusTone(ent)}"></span>
                        <span className="c2-asset-name">${ent.label}</span>
                        ${ent.kind === 'camera' && ent.meta && ent.meta.tier && html`
                          <span className="c2-tag">${ent.meta.tier === 'tier2' ? 'T2' : 'T1'}</span>`}
                        <span className="c2-asset-status">${ent.status}</span>
                      </div>
                      <div className="c2-asset-btns" onClick=${(e) => e.stopPropagation()}>
                        <button type="button" className="c2-mini-btn" onClick=${() => enterView(ent.id, 'pov')} title="Switch to POV">POV</button>
                        <button type="button" className="c2-mini-btn ${isPinned ? 'pinned' : ''}" onClick=${() => togglePin(ent.id)} title="Pin feed">
                          ${isPinned ? 'Pinned' : 'Pin'}
                        </button>
                        ${ent.kind === 'threat' && html`
                          <button type="button" className="c2-mini-btn danger" onClick=${() => runAction(() => postJson('/api/c2/dispatch', { threat_id: ent.id }))}>
                            Intercept
                          </button>`}
                      </div>
                    </div>`;
                })}
              </div>`)}
          </div>

          <div className="c2-panel-head c2-log-head">
            <span>EVENT LOG</span>
          </div>
          <div className="c2-events">
            ${(world && world.events ? world.events : []).slice(0, 10).map((ev) => html`
              <div key=${ev.id} className="c2-event ${ev.level}">
                <span className="c2-ev-t">${ev.t.toFixed(1)}s</span>
                <span>${ev.message}</span>
              </div>`)}
          </div>
        </aside>

        <!-- Right Floating Pinned Sensor Feeds (Single-Context Scissored PiP) -->
        ${activePinned.length > 0 && html`
          <aside className="c2-pins" aria-label="Pinned sensor feeds">
            ${activePinned.map((id) => {
              const ent = entityById.get(id);
              if (!ent) return null;
              const tag = ent.kind === 'camera'
                ? `${ent.meta.tier === 'tier2' ? 'T2' : 'T1'} ${ent.meta.sensor_type}`
                : ent.kind === 'drone' ? 'FPV' : ent.kind.toUpperCase();
              return html`
                <div key=${id} className="c2-pin-card ${selectedId === id ? 'selected' : ''}">
                  <div className="c2-pin-head">
                    <span className="c2-pin-title">
                      <span className="c2-tag">${tag}</span>
                      ${ent.label}
                    </span>
                    <div className="c2-pin-actions">
                      <button type="button" className="c2-mini-btn" onClick=${() => enterView(id, 'pov')}>Focus</button>
                      <button type="button" className="c2-mini-btn" onClick=${() => togglePin(id)} title="Unpin">×</button>
                    </div>
                  </div>
                  <div
                    className="c2-pip-viewport"
                    ref=${(el) => {
                      if (!el) { delete pinSlotRefs.current[id]; return; }
                      pinSlotRefs.current[id] = pinSlotRefs.current[id] || {};
                      pinSlotRefs.current[id].viewport = el;
                    }}
                  >
                    <canvas
                      className="c2-pip-hud"
                      ref=${(el) => {
                        if (!el) return;
                        pinSlotRefs.current[id] = pinSlotRefs.current[id] || {};
                        pinSlotRefs.current[id].hud = el;
                      }}
                    ></canvas>
                  </div>
                  <div className="c2-pin-foot">
                    <span>HDG ${Math.round(ent.yaw_deg)}°</span>
                    <span>ALT ${Math.round(ent.pos[2])}m</span>
                    <span>${ent.kind === 'camera' ? `${(ent.meta.detecting_ids || []).length} TGT` : `${Math.round(speedOf(ent))} m/s`}</span>
                  </div>
                </div>`;
            })}
          </aside>`}

        <!-- Bottom-Center Selected Entity Inspector -->
        ${selected && html`
          <div className="c2-inspector">
            <div className="c2-insp-info">
              <div className="c2-insp-title">
                <span className="c2-status-dot ${statusTone(selected)}"></span>
                <strong>${selected.label}</strong>
                <span className="c2-tag">${selected.kind.toUpperCase()}</span>
                ${selected.kind === 'threat' && selected.meta && selected.meta.triangulated && html`
                  <span className="c2-tag">STEREO LOCK</span>`}
                <span className="c2-dim">${selected.status}</span>
              </div>
              <div className="c2-insp-telemetry">
                <span>POS (${Math.round(selected.pos[0])}, ${Math.round(selected.pos[1])}, ${Math.round(selected.pos[2])}m)</span>
                <span>SPD ${speedOf(selected).toFixed(1)} m/s</span>
                <span>YAW ${Math.round(selected.yaw_deg)}°</span>
                ${selected.kind === 'drone' && html`<span>BAT ${Math.round(selected.meta.battery_pct)}%</span>`}
                ${selected.kind === 'drone' && html`<span>MODEL ${selected.meta.model}</span>`}
                ${selected.kind === 'camera' && html`<span>FOV ${selected.meta.fov_deg}° · ${selected.meta.slew_mode}</span>`}
                ${selected.kind === 'threat' && html`<span>BASE DIST ${selected.meta.dist_to_base_m}m</span>`}
              </div>
            </div>

            <div className="c2-insp-actions">
              <button type="button" className="c2-mini-btn" onClick=${() => enterView(selected.id, 'pov')}>POV</button>
              <button type="button" className="c2-mini-btn" onClick=${() => enterView(selected.id, 'chase')}>Chase</button>
              <button type="button" className="c2-mini-btn" onClick=${() => togglePin(selected.id)}>
                ${pinnedIds.includes(selected.id) ? 'Unpin' : 'Pin Feed'}
              </button>
              ${viewMode !== 'rts' && html`
                <button type="button" className="c2-mini-btn" onClick=${() => setViewMode('rts')}>Exit POV</button>`}

              ${selected.kind === 'threat' && html`
                <button type="button" className="c2-mini-btn danger" onClick=${() => runAction(() => postJson('/api/c2/dispatch', { threat_id: selected.id }))}>
                  Dispatch Interceptor
                </button>`}

              ${selected.kind === 'drone' && selected.status !== 'ready' && html`
                <button type="button" className="c2-mini-btn" onClick=${() => runAction(() => postJson('/api/c2/recall', { drone_id: selected.id }))}>
                  Recall RTB
                </button>`}

              ${selected.kind === 'camera' && html`
                <button type="button" className="c2-mini-btn" onClick=${() => runAction(() => postJson('/api/c2/camera', {
                  camera_id: selected.id,
                  slew_mode: selected.meta.slew_mode === 'auto_track' ? 'manual' : 'auto_track',
                }))}>
                  ${selected.meta.slew_mode === 'auto_track' ? 'Lock Manual' : 'Auto-Track'}
                </button>
                <button type="button" className="c2-mini-btn" onClick=${() => runAction(() => postJson('/api/c2/camera', {
                  camera_id: selected.id, slew_mode: 'manual', yaw_deg: selected.yaw_deg + 15,
                }))}>Yaw +15°</button>
                <button type="button" className="c2-mini-btn" onClick=${() => runAction(() => postJson('/api/c2/camera', {
                  camera_id: selected.id, slew_mode: 'manual', yaw_deg: selected.yaw_deg - 15,
                }))}>Yaw -15°</button>`}
            </div>
          </div>`}

        <div className="c2-hint">
          LMB Pan · RMB Orbit · Scroll Zoom · WASD Move · Q/E Rotate · H Home Base · Esc RTS
        </div>

        ${showConfig && html`
          <div className="c2-config-modal">
            <div className="c2-config-head">
              <strong>Deployment Manifest — ${rawConfig ? rawConfig.path : 'app/c2/site.yaml'}</strong>
              <button type="button" className="c2-mini-btn" onClick=${() => setShowConfig(false)}>Close</button>
            </div>
            <pre className="c2-config-pre">${rawConfig ? rawConfig.yaml : 'Loading...'}</pre>
          </div>`}
      </div>
    </div>`;
}
