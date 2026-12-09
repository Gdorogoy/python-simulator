// Top-level application shell:
//   - Home screen launcher (`view === 'home'`)
//   - Drone Policy Viewer (`view === 'policy'` -> existing Angle eval + Acro eval tabs)
//   - Vision Video Viewer (`view === 'vision'` -> clip browser, Truth vs Policy BBox, custom datagen)
// Both workspaces stay mounted once opened so switching views never drops a 3D replay or running job.
import { useEffect, useState } from 'react';
import { html } from './html.js';
import { getJson } from './api.js';
import { useCheckpointList, useStoredState } from './hooks.js';
import { HomeScreen } from './components/HomeScreen.js';
import { AngleTab } from './tabs/AngleTab.js';
import { AcroTab } from './tabs/AcroTab.js';
import { VisionTab } from './tabs/VisionTab.js';
import { LatticeTab } from './tabs/LatticeTab.js';

const POLICY_TABS = [
  { id: 'two', label: 'Angle eval' },
  { id: 'acro', label: 'Acro eval' },
];

export function App() {
  const [view, setView] = useStoredState('view', 'home');
  const [activeTab, setActiveTab] = useStoredState('tab', 'two');
  const [visionMounted, setVisionMounted] = useState(view === 'vision');
  const [clipCount, setClipCount] = useState(0);
  const checkpoints = useCheckpointList();

  useEffect(() => {
    if (view === 'vision') setVisionMounted(true);
  }, [view]);

  useEffect(() => {
    getJson('/api/vision/clips?root=app%2Ftemp')
      .then((d) => setClipCount((d.clips || []).length))
      .catch(() => setClipCount(0));
  }, []);

  return html`
    <div className=${view === 'lattice' ? 'wrap wrap--wide' : 'wrap'}>
      <nav className="app-bar" aria-label="Workspace">
        <button type="button" className="app-brand" onClick=${() => setView('home')}>Drone Suite</button>
        <div className="app-nav">
          <button type="button" aria-current=${view === 'home' ? 'page' : undefined} onClick=${() => setView('home')}>Home</button>
          <button type="button" aria-current=${view === 'lattice' ? 'page' : undefined} onClick=${() => setView('lattice')}>Lattice C2</button>
          <button type="button" aria-current=${view === 'policy' ? 'page' : undefined} onClick=${() => setView('policy')}>Drone Policy Viewer</button>
          <button type="button" aria-current=${view === 'vision' ? 'page' : undefined} onClick=${() => setView('vision')}>Vision Video Viewer</button>
        </div>
      </nav>

      <section className="panel" hidden=${view !== 'home'}>
        <${HomeScreen} onOpen=${setView} checkpointCount=${checkpoints.length} clipCount=${clipCount} />
      </section>

      <section className="panel" hidden=${view !== 'policy'}>
        <header>
          <h1>Drone Policy Viewer</h1>
          <p>Fly checkpoints in the numpy simulator and replay the flight in 3D: orbit, zoom, scrub, pause, follow the drone (local tool, no auth, runs are synchronous).</p>
        </header>

        <nav className="tabs" role="tablist" aria-label="Mode">
          ${POLICY_TABS.map((tab) => html`
            <button key=${tab.id} role="tab" aria-selected=${activeTab === tab.id} onClick=${() => setActiveTab(tab.id)}>${tab.label}</button>`)}
        </nav>

        <section className="panel" role="tabpanel" hidden=${activeTab !== 'two'}>
          <${AngleTab} checkpoints=${checkpoints} />
        </section>
        <section className="panel" role="tabpanel" hidden=${activeTab !== 'acro'}>
          <${AcroTab} checkpoints=${checkpoints} />
        </section>
      </section>

      <section className="panel" hidden=${view !== 'vision'}>
        <header>
          <h1>Vision Video Viewer & Datagen</h1>
          <p>Inspect clips across folders, toggle Truth vs Policy bounding boxes with frame-accurate IoU metrics, run Random-10 audits, and generate custom clips.</p>
        </header>
        ${visionMounted && html`<${VisionTab} onClipCountChange=${setClipCount} />`}
      </section>

      ${view === 'lattice' && html`
        <section className="panel">
          <${LatticeTab} />
        </section>`}
    </div>`;
}
