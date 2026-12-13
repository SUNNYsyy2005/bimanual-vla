"""Render an offline, English value-model review with synchronized rollout video."""
import argparse
import html
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bimanual_vla.data.recap import RecapEpisode
from tools.recap.value_validation import checkpoint_diagnostics


def intervals(mask):
    changes = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(changes == 1).tolist(), np.flatnonzero(changes == -1).tolist()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--merge-report", type=Path, required=True)
    parser.add_argument("--previous-root", type=Path)
    args = parser.parse_args()
    root = args.root
    summary = json.loads((root / "validation_summary.json").read_text())
    spec = json.loads((root / "spec.json").read_text())
    rows = json.loads((root / "predictions.json").read_text())
    merge = json.loads(args.merge_report.read_text())
    info = json.loads((args.dataset / "meta/info.json").read_text())
    fps = info["fps"]
    report = root / "review"
    (report / "videos").mkdir(parents=True, exist_ok=True)
    chunk_path = root / "chunk_advantages.json"
    all_chunks = json.loads(chunk_path.read_text()) if chunk_path.exists() else []
    advantage_metadata = json.loads((root / "advantage_summary.json").read_text()) if all_chunks else {}
    episodes = []
    for episode in sorted({r["episode"] for r in rows}):
        points = [r for r in rows if r["episode"] == episode]
        meta = next(e for e in merge["episodes"] if e["episode_index"] == episode)
        with np.load(args.dataset / f"meta/recap/episode_{episode:06d}.npz", allow_pickle=False) as a:
            spans = intervals(RecapEpisode.from_payload(a).intervention)
        video = args.dataset / info["video_path"].format(episode_chunk=episode // 1000,
                          video_key="observation.images.cam_high", episode_index=episode)
        dest = report / "videos" / f"episode_{episode:06d}.mp4"
        shutil.copy2(video, dest)
        episodes.append(dict(episode=episode, split=points[0]["split"], outcome=meta["outcome"],
                             source=Path(meta["source_run"]).name, duration=meta["frames"] / fps,
                             human_spans=[[a / fps, b / fps] for a, b in spans], points=points,
                             chunks=[{k: r[k] for k in ("frame", "advantage", "owner", "advantage_positive")}
                                     for r in all_chunks if r["episode"] == episode],
                             video=str(dest.relative_to(report))))
    heldout = [e for e in episodes if e["split"] == "heldout"]
    figure, axes = plt.subplots(len(heldout), 1, figsize=(12, 3 * len(heldout)), constrained_layout=True)
    for ax, ep in zip(np.atleast_1d(axes), heldout):
        points = ep["points"]
        time = [p["frame"] / fps for p in points]
        ax.plot(time, [p["target"] for p in points], color="#d97706", ls="--", label="Observed return target")
        ax.plot(time, [p["prediction"] for p in points], color="#2563eb", label="Predicted value")
        n = summary["normalization"]
        ax.plot(time, np.clip(np.polyval(n["elapsed_frame_coefficients"], [p["frame"] for p in points]), -1, 0),
                color="#9ca3af", ls=":", label="Train-fit elapsed-time baseline")
        for i, (start, end) in enumerate(ep["human_spans"]):
            ax.axvspan(start, end, color="#a855f7", alpha=.12, label="Human control" if i == 0 else None)
        ax.set(title=f"Heldout episode {ep['episode']} / {ep['outcome']} / {ep['source']}",
               ylim=(-1.02, .02), ylabel="Normalized return", xlabel="Recorded time (s)")
        ax.grid(alpha=.2); ax.legend(loc="lower right", fontsize=8)
    figure.savefig(report / "heldout_curves.png", dpi=150); plt.close(figure)
    training = json.loads((root / "training_metrics.json").read_text())
    figure, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for ax, key in zip(axes, ("train/loss", "train/mae")):
        values = sorted(training.get(key, []))
        if values:
            x, y = np.array(values).T
            ax.plot(x, y, alpha=.25, color="#2563eb")
            if len(y) >= 20:
                ax.plot(x[19:], np.convolve(y, np.ones(20) / 20, mode="valid"), color="#2563eb")
        ax.set(xlabel="Optimizer step", ylabel=key, title=key); ax.grid(alpha=.2)
    figure.savefig(report / "training_curves.png", dpi=150); plt.close(figure)
    advantage_path = root / "advantage_summary.json"
    advantage_section = ""
    if advantage_path.exists():
        advantage = json.loads(advantage_path.read_text())
        chunks = json.loads((root / "chunk_advantages.json").read_text())
        figure, axes = plt.subplots(len(heldout), 1, figsize=(12, 2.8 * len(heldout)), constrained_layout=True)
        for ax, ep in zip(np.atleast_1d(axes), heldout):
            selected = [r for r in chunks if r["episode"] == ep["episode"]]
            for owner, color in (("policy", "#2563eb"), ("human", "#9333ea")):
                owned = [r for r in selected if r["owner"] == owner]
                ax.scatter([r["frame"] / fps for r in owned], [r["advantage"] for r in owned],
                           s=6, color=color, label=f"{owner} complete chunks")
            ax.axhline(0, color="#64748b", lw=1)
            ax.axhline(advantage["threshold"], color="#d97706", ls="--", label="Train-only top-30% threshold")
            for start, end in ep["human_spans"]:
                ax.axvspan(start, end, color="#a855f7", alpha=.1)
            ax.set(title=f"Heldout episode {ep['episode']} / {ep['outcome']} / {len(selected)} admitted chunks",
                   xlabel="Recorded time (s)", ylabel="50-step TD residual", xlim=(0, ep["duration"]))
            ax.grid(alpha=.2); ax.legend(fontsize=8)
        figure.savefig(report / "advantage_curves.png", dpi=150); plt.close(figure)
        advantage_section = '''<section><h2>50-step action-chunk advantages</h2>
<p>Computed from exact next-state predictions: cumulative normalized reward + V(t+50) - V(t).
Only complete chunks inside one continuous control segment enter the plot.
No chunks cross a handoff, clutch gap, or invalid command interval.</p>
<p>The orange threshold comes from all training frames, matching the upstream quantile rule.
TD residuals are not independent
human quality labels. Human corrections are not automatically used as ground truth for this audit.</p>
<img src="advantage_curves.png" style="width:100%">
<p><a href="../chunk_advantages.csv">Complete chunk advantages (CSV)</a></p></section>'''
    metrics = summary["groups"]["heldout"]
    table = "".join(f"<tr><td>{html.escape(k)}</td><td>{v['mae']:.4f}</td><td>{v['rmse']:.4f}</td></tr>"
                    for k, v in metrics.items())
    terminals = "".join(f"<tr><td>{e['episode']}</td><td>{e['outcome']}</td>"
                         f"<td>{e['points'][-1]['target']:.4f}</td><td>{e['points'][-1]['prediction']:.4f}</td>"
                         f"<td>{e['points'][-1].get('prediction_mode', float('nan')):.4f}</td>"
                         f"<td>{e['points'][-1].get('prediction_std', float('nan')):.4f}</td></tr>"
                         for e in heldout)
    comparison_section = ""
    assessment_section = ""
    assessment_path = root / "assessment.json"
    if assessment_path.exists():
        assessment = json.loads(assessment_path.read_text())
        findings = "".join(f"<li>{html.escape(item)}</li>" for item in assessment["findings"])
        assessment_section = ("<section><h2>Review assessment</h2><p><b>"
            + html.escape(assessment["status"]) + "</b></p><ul>" + findings + "</ul></section>")
    if args.previous_root:
        before = json.loads((args.previous_root / "predictions.json").read_text())
        previous = checkpoint_diagnostics([r for r in before if r["split"] == "heldout"])
        current = checkpoint_diagnostics([r for r in rows if r["split"] == "heldout"])
        comparison_rows = "".join(f"<tr><td>{name}</td><td>{d['terminal_target_gap']:.4f}</td>"
            f"<td>{d['terminal_gap']:.4f}</td><td>{d['terminal_gap_ratio']:.3f}</td>"
            f"<td>{d['balanced_terminal_mae'] / d['terminal_target_gap']:.3f}</td></tr>"
            for name, d in (("Round 1", previous), ("Round 2", current)))
        comparison_section = '''<section><h2>Terminal calibration compared with round 1</h2>
<p>The reward and normalization changed. Raw normalized MAEs are not directly comparable.
The gap ratio below measures predicted success/failure terminal separation divided by the target
separation (ideal: 1). Terminal error is also divided by the target separation.</p>
<table><tr><th>Run</th><th>Target gap</th><th>Predicted gap</th><th>Gap ratio</th><th>Relative terminal error</th></tr>'''+comparison_rows+'''</table>
<p>Reward, training duration, batch size and optimizer precision changed together. This is not an
ablation identifying which individual change caused an improvement. Only one heldout failure exists.</p></section>'''
    options = "".join(f'<option value="{i}">{e["split"]} | episode {e["episode"]} | {e["outcome"]} | {e["source"]}</option>'
                      for i, e in enumerate(episodes))
    document = '''<!doctype html><html lang="en"><meta charset="utf-8">
<title>RECAP value-model validation</title><style>
body{font:16px system-ui,sans-serif;max-width:1250px;margin:30px auto;padding:0 20px;color:#172033;background:#f8fafc}
section{background:white;padding:20px;border:1px solid #e2e8f0;border-radius:10px;margin:20px 0}
select{max-width:100%;padding:8px}video{width:420px;max-width:100%;background:black}svg{width:100%;touch-action:none}
.viewer{display:grid;grid-template-columns:420px minmax(0,1fr);gap:20px}.blue{color:#2563eb}.orange{color:#d97706}
td,th{padding:8px 20px;border-bottom:1px solid #ddd;text-align:left}.muted{color:#64748b}input{width:100%}
@media(max-width:850px){.viewer{grid-template-columns:1fr}} a{color:#2563eb}
</style><h1>RECAP value-model validation</h1>
<p>19 episodes: 16 success, 3 failure. Train: 15 episodes (13 success / 2 failure).
Validation: 4 complete heldout episodes (3 success / 1 failure). No policy finetuning or robot execution.</p>
<p><b>Selected checkpoint: step STEP.</b> CHECKPOINT_SELECTION.
These same episodes are used for selection and review; they are not an independent final test.</p>
ASSESSMENT_SECTION
<section><h2>How to read the value</h2><p>Higher (closer to 0) means better expected remaining return,
not a probability of success. The target has a cost of -1 per recorded frame, terminal success reward 0,
and terminal failure reward FAILURE_REWARD. Both curves use the training-only return scale SCALE.</p>
<p>The failure penalty equals PENALTY_SECONDS seconds of frame cost at FPS Hz. Return targets
for both outcomes still rise as remaining time decreases. Failure must stay at a low value;
its entire curve does not need to fall monotonically.</p>
<p>The orange line describes the return observed in this particular rollout, including human corrections.
It is not a human frame-quality score. A good value model need not rise monotonically;
recovery detours and uncertain outcomes can lower its predictions.</p>
<p class="muted">Only three failure trajectories are available. Frame samples are correlated, and the value
reflects the mixed policy/human continuation used in collection. Treat this as a diagnostic pilot.</p></section>
<section><h2>Heldout prediction error</h2><table><tr><th>Predictor</th><th>MAE</th><th>RMSE</th></tr>TABLE</table>
<p>Both baselines are fit to training labels only. The elapsed-time baseline uses recorded frame index;
the value model receives the three RGB views and task text, without episode outcome or frame index.</p>
<h3>Terminal frames of heldout episodes</h3><table><tr><th>Episode</th><th>Outcome</th><th>Target</th><th>Mean value</th><th>Mode</th><th>Std</th></tr>TERMINALS</table>
<p>The mean is used for RECAP value inference. Mode and standard deviation describe the categorical
return distribution; neither is a probability of task success. Failure target is FAILURE_REWARD / SCALE; success is 0.</p></section>
COMPARISON_SECTION
<section><h2>Video and value</h2><select id="episode">OPTIONS</select>
<p><span class="blue">Blue: model prediction</span> &nbsp; <span class="orange">Orange dashed: observed return</span>
 &nbsp; Purple shading: human control. <label><input id="uncertainty" type="checkbox" style="width:auto"> Show value standard deviation</label></p><div class="viewer"><div><video id="video" controls preload="metadata"></video>
<p id="readout"></p></div><div><svg id="plot" viewBox="0 0 720 340"></svg><input id="seek" type="range" min="0" max="1" step="0.001">
<svg id="advplot" viewBox="0 0 720 240"></svg>
<p>Click the plot or drag the slider to inspect the matching camera frame.</p><p id="details" class="muted"></p></div></div></section>
ADVANTAGE_SECTION
<section><h2>All heldout curves</h2><img src="heldout_curves.png" style="width:100%"></section>
<section><h2>Training curves</h2><img src="training_curves.png" style="width:100%">
<p>The native RLinf train/mae measures distance to the most likely categorical bin.
The heldout MAE above measures error of the distribution's expected value, which
is the value used during inference. These two MAE definitions are different.</p></section>
<p><a href="../validation_summary.json">Validation metrics and limitations</a> ·
<a href="../predictions.csv">Per-frame predictions (CSV)</a> · <a href="../spec.json">Experiment specification</a></p>
<script>
const episodes=EPISODES, fps=FPS, advantageThreshold=ADVANTAGE_THRESHOLD;
const select=document.getElementById('episode'),video=document.getElementById('video'),plot=document.getElementById('plot'),seek=document.getElementById('seek');
const advplot=document.getElementById('advplot'), uncertainty=document.getElementById('uncertainty');
let current,points;
function x(t){return 55+645*t/current.duration}function y(v){return 290-260*(v+1)}
function line(key){return points.map((p,i)=>(i?'L':'M')+x(p.frame/fps)+','+y(p[key])).join(' ')}
function render(){
const t=video.currentTime||0;let p=points.reduce((a,b)=>Math.abs(a.frame/fps-t)<Math.abs(b.frame/fps-t)?a:b);
let svg='<rect x="55" y="30" width="645" height="260" fill="white" stroke="#cbd5e1"/>';
for(const [a,b] of current.human_spans)svg+=`<rect x="${x(a)}" y="30" width="${x(b)-x(a)}" height="260" fill="#a855f7" opacity=".13"/>`;
for(let v=-1;v<=.001;v+=.25)svg+=`<path d="M55,${y(v)}H700" stroke="#e2e8f0"/><text x="8" y="${y(v)+5}" font-size="14">${v.toFixed(2)}</text>`;
if(uncertainty.checked){let upper=points.map((q,i)=>(i?'L':'M')+x(q.frame/fps)+','+y(Math.min(0,q.prediction+(q.prediction_std||0)))).join(' ');
let lower=points.slice().reverse().map(q=>'L'+x(q.frame/fps)+','+y(Math.max(-1,q.prediction-(q.prediction_std||0)))).join(' ');
svg+=`<path d="${upper} ${lower} Z" fill="#2563eb" opacity=".12"/>`;}
svg+=`<path d="${line('target')}" fill="none" stroke="#d97706" stroke-width="2.5" stroke-dasharray="6 4"/><path d="${line('prediction')}" fill="none" stroke="#2563eb" stroke-width="2.5"/>`;
svg+=`<path d="M${x(t)},30V290" stroke="#172033"/><text x="55" y="323">0 s</text><text x="630" y="323">${current.duration.toFixed(1)} s</text>`;
plot.innerHTML=svg;seek.value=t/current.duration;
document.getElementById('readout').textContent=`Recorded time ${t.toFixed(2)} s | nearest sampled frame ${p.frame}: prediction ${p.prediction.toFixed(3)}, target ${p.target.toFixed(3)}, error ${(p.prediction-p.target).toFixed(3)}`;
advplot.style.display=current.chunks.length?'block':'none';
if(current.chunks.length){const limit=Math.max(.02,Math.abs(advantageThreshold||0),...current.chunks.map(q=>Math.abs(q.advantage)))*1.1, ay=v=>115-85*v/limit;
let a=`<text x="55" y="18" font-size="14">50-step TD residual: complete continuous chunks</text><rect x="55" y="30" width="645" height="170" fill="white" stroke="#cbd5e1"/><path d="M55,115H700" stroke="#94a3b8"/>`;
a+=`<path d="M55,${ay(advantageThreshold)}H700" stroke="#d97706" stroke-dasharray="5 4"/>`;
for(const q of current.chunks)a+=`<circle cx="${x(q.frame/fps)}" cy="${ay(q.advantage)}" r="2" fill="${q.owner==='human'?'#9333ea':'#2563eb'}"/>`;
a+=`<path d="M${x(t)},30V200" stroke="#172033"/><text x="3" y="40" font-size="12">${limit.toFixed(3)}</text><text x="0" y="200" font-size="12">${(-limit).toFixed(3)}</text>`;advplot.innerHTML=a;
const q=current.chunks.reduce((a,b)=>Math.abs(a.frame/fps-t)<Math.abs(b.frame/fps-t)?a:b);
document.getElementById('readout').textContent+=` | nearest admitted chunk at ${(q.frame/fps).toFixed(2)} s: TD ${q.advantage.toFixed(4)} (${q.owner})`;}
}
function choose(){current=episodes[Number(select.value)];points=current.points;video.src=current.video;
document.getElementById('details').textContent=`${current.split} episode ${current.episode}; ${current.outcome}; ${current.human_spans.length} human-control segments. Source: ${current.source}`;render()}
select.onchange=choose;video.ontimeupdate=render;seek.oninput=()=>{video.currentTime=Number(seek.value)*current.duration;render()};
uncertainty.onchange=render;
plot.onclick=(event)=>{const r=plot.getBoundingClientRect();video.currentTime=Math.max(0,Math.min(1,((event.clientX-r.left)/r.width*720-55)/645))*current.duration;render()};
advplot.onclick=(event)=>{const r=advplot.getBoundingClientRect();video.currentTime=Math.max(0,Math.min(1,((event.clientX-r.left)/r.width*720-55)/645))*current.duration;render()};
select.value=episodes.findIndex(e=>e.split==='heldout');choose();
</script></html>'''
    document = document.replace('STEP', str(summary["selected_checkpoint"]["step"]))
    document = document.replace('ASSESSMENT_SECTION', assessment_section)
    document = document.replace('CHECKPOINT_SELECTION', html.escape(summary["selection"]))
    document = document.replace('FAILURE_REWARD', str(spec["failure_reward"]))
    document = document.replace('PENALTY_SECONDS', f"{abs(spec['failure_reward']) / fps:g}")
    document = document.replace('ADVANTAGE_SECTION', advantage_section).replace('COMPARISON_SECTION', comparison_section)
    document = document.replace('ADVANTAGE_THRESHOLD', json.dumps(advantage_metadata.get("threshold", 0.)))
    document = document.replace('SCALE', str(summary["normalization"]["scale"]))
    document = document.replace('TABLE', table).replace('OPTIONS', options)
    document = document.replace('TERMINALS', terminals)
    document = document.replace('EPISODES', json.dumps(episodes).replace('</', '<\\/')).replace('FPS', str(fps))
    (report / "index.html").write_text(document)
    print(report / "index.html")


if __name__ == "__main__":
    main()
