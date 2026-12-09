// Home screen launcher: choose between the Drone Policy Viewer (3D RL flight eval)
// and the Vision Video Viewer (clip browser, Truth vs Policy bounding boxes, custom datagen).
import { html } from '../html.js';

export function HomeScreen({ onOpen, checkpointCount, clipCount }) {
  return html`
    <section className="home-wrap">
      <div className="home-hero">
        <h1>Drone Interception Suite</h1>
        <p>Local evaluation workbench for guidance policies, synthetic EO/IR clips, and Truth-vs-Policy bounding box audits.</p>
      </div>

      <div className="home-grid">
        <button type="button" className="home-card" onClick=${() => onOpen('lattice')}>
          <span className="home-tag">Tactical C2 Digital Twin</span>
          <h2>Lattice C2 Map</h2>
          <p>3D RTS command map centered on the base: monitor connected EO/IR towers, switch drone & camera POVs, pin live sensor feeds, and dispatch interceptors.</p>
          <div className="home-meta">
            <span>site.yaml Driven</span>
            <span>3D RTS + Multi-POV</span>
          </div>
          <span className="home-cta">Open Lattice C2 -></span>
        </button>

        <button type="button" className="home-card" onClick=${() => onOpen('policy')}>
          <span className="home-tag">Guidance & Control</span>
          <h2>Drone Policy Viewer</h2>
          <p>Fly Angle and Acro RL checkpoints in the numpy simulator, replay trajectories in 3D, and score batch hit rates.</p>
          <div className="home-meta">
            <span>Angle eval + Acro eval</span>
            <span>${checkpointCount} checkpoints found</span>
          </div>
          <span className="home-cta">Open Policy Viewer -></span>
        </button>

        <button type="button" className="home-card" onClick=${() => onOpen('vision')}>
          <span className="home-tag">Computer Vision & Datagen</span>
          <h2>Vision Video Viewer</h2>
          <p>Inspect EO/IR clips frame-by-frame, overlay Truth vs Policy bounding boxes with IoU metrics, run Random-10 bucket audits, and generate custom Isaac/synthetic clips.</p>
          <div className="home-meta">
            <span>Truth vs Policy BBox</span>
            <span>${clipCount} clips in app/temp</span>
          </div>
          <span className="home-cta">Open Video Viewer -></span>
        </button>
      </div>
    </section>`;
}
