"""Zero-dependency real-time web dashboard for PostTrain-Compass training runs.

Serves an interactive Chinese UI at http://127.0.0.1:6006 that polls `outputs/live_train_state.json`
every 1.5s to render live Loss / Pass@1 / Format% / Length SVG curves and side-by-side generation diffs.

Usage:
    python eval/live_dashboard.py --port 6006 --state-file outputs/live_train_state.json
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>PostTrain-Compass 实时训练监控台</title>
<style>
  :root {
    --bg: #0f172a; --card: #1e293b; --border: #334155;
    --text: #f1f5f9; --muted: #94a3b8;
    --blue: #38bdf8; --green: #34d399; --amber: #fbbf24; --rose: #fb7185; --purple: #a78bfa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 20px 24px 48px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }
  .header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 12px; margin-bottom: 16px;
  }
  .header h1 { margin: 0; font-size: 20px; font-weight: 700; letter-spacing: 0.2px; }
  .badge {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 12px; border-radius: 999px; font-size: 13px; font-weight: 600;
    background: rgba(56, 189, 248, 0.15); color: var(--blue); border: 1px solid rgba(56, 189, 248, 0.35);
  }
  .badge.done { background: rgba(52, 211, 153, 0.15); color: var(--green); border-color: rgba(52, 211, 153, 0.4); }
  .kpi-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 12px; margin-bottom: 16px;
  }
  .kpi {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px;
  }
  .kpi .label { font-size: 12px; color: var(--muted); }
  .kpi .val { font-size: 20px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .progress-wrap {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 14px; margin-bottom: 18px;
  }
  .progress-bar-bg {
    height: 10px; background: #0b1220; border-radius: 999px; overflow: hidden; margin-top: 6px;
  }
  .progress-bar-fill {
    height: 100%; width: 0%; background: linear-gradient(90deg, var(--blue), var(--green));
    transition: width 0.4s ease;
  }
  .charts-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr));
    gap: 14px; margin-bottom: 22px;
  }
  .chart-card {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px;
  }
  .chart-head { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 8px; }
  .chart-title { font-size: 14px; font-weight: 600; }
  .chart-latest { font-size: 15px; font-weight: 700; font-variant-numeric: tabular-nums; }
  svg.plot { width: 100%; height: 185px; display: block; background: #131c2e; border-radius: 8px; }
  .diff-section {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px;
  }
  .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 10px 0 14px; }
  button.tab {
    background: #0f172a; color: var(--muted); border: 1px solid var(--border);
    border-radius: 7px; padding: 6px 12px; font-size: 13px; cursor: pointer; font-weight: 600;
  }
  button.tab.active { background: var(--blue); color: #082f49; border-color: var(--blue); }
  .question-box {
    background: #131c2e; border-left: 3px solid var(--amber); padding: 10px 14px;
    border-radius: 6px; font-size: 13.5px; margin-bottom: 14px; color: #fde68a;
  }
  .diff-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 14px; }
  .gen-card {
    background: #111827; border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px;
    display: flex; flex-direction: column;
  }
  .gen-header {
    display: flex; flex-wrap: wrap; justify-content: space-between; gap: 6px;
    padding-bottom: 8px; border-bottom: 1px solid #1f2937; margin-bottom: 8px; font-size: 13px;
  }
  .pill { padding: 2px 8px; border-radius: 5px; font-size: 12px; font-weight: 600; }
  .pill.ok { background: rgba(52, 211, 153, 0.18); color: var(--green); }
  .pill.bad { background: rgba(251, 113, 133, 0.18); color: var(--rose); }
  pre.gen-body {
    margin: 0; white-space: pre-wrap; word-break: break-word;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px;
    max-height: 360px; overflow-y: auto; color: #e2e8f0;
  }
  .tag-think { color: var(--blue); font-weight: 700; }
  .tag-ans { color: var(--green); font-weight: 700; }
  .tag-box { background: rgba(251, 191, 36, 0.22); color: var(--amber); padding: 0 3px; border-radius: 3px; font-weight: 700; }
  .empty-hint {
    text-align: center; padding: 48px 20px; color: var(--muted); font-size: 15px;
    background: var(--card); border: 1px dashed var(--border); border-radius: 12px;
  }
</style>
</head>
<body>
  <div class="header">
    <h1>PostTrain-Compass 实时训练可视化监控台</h1>
    <div id="statusBadge" class="badge">等待训练启动...</div>
  </div>

  <div id="emptyHint" class="empty-hint">
    监控面板已就绪（每 1.5 秒自动刷新）。<br/>
    请在终端执行数据准备与训练启动命令，曲线和模型做题进化现场会自动出现在这里！
  </div>

  <div id="mainContent" style="display:none;">
    <div class="kpi-grid">
      <div class="kpi"><div class="label">当前训练基座</div><div class="val" id="kModel" style="font-size:15px;">-</div></div>
      <div class="kpi"><div class="label">训练步数 (Step)</div><div class="val" id="kStep">0 / 0</div></div>
      <div class="kpi"><div class="label">最新训练 Loss</div><div class="val" id="kLoss">-</div></div>
      <div class="kpi"><div class="label">一次做对率 Pass@1</div><div class="val" id="kPass1" style="color:var(--green);">-</div></div>
      <div class="kpi"><div class="label">严格格式率 Format%</div><div class="val" id="kFmt" style="color:var(--blue);">-</div></div>
      <div class="kpi"><div class="label">显存占用 / 耗时</div><div class="val" id="kSys" style="font-size:15px;">-</div></div>
    </div>

    <div class="progress-wrap">
      <div style="display:flex;justify-content:space-between;font-size:12.5px;color:var(--muted);">
        <span id="progText">训练进度</span>
        <span id="etaText">预计剩余时间: 计算中...</span>
      </div>
      <div class="progress-bar-bg"><div id="progFill" class="progress-bar-fill"></div></div>
    </div>

    <div class="charts-grid">
      <div class="chart-card">
        <div class="chart-head">
          <span class="chart-title">1. 训练误差 SFT Loss（越低越顺滑）</span>
          <span class="chart-latest" id="latLoss" style="color:var(--amber);">-</span>
        </div>
        <svg id="svgLoss" class="plot" viewBox="0 0 420 185"></svg>
      </div>
      <div class="chart-card">
        <div class="chart-head">
          <span class="chart-title">2. 随堂考做对率：Pass@1 (绿) & Pass@4 (紫)</span>
          <span class="chart-latest" id="latPass" style="color:var(--green);">-</span>
        </div>
        <svg id="svgPass" class="plot" viewBox="0 0 420 185"></svg>
      </div>
      <div class="chart-card">
        <div class="chart-head">
          <span class="chart-title">3. 严格答题卡格式率 Format %（&lt;think&gt; + \boxed{}）</span>
          <span class="chart-latest" id="latFmt" style="color:var(--blue);">-</span>
        </div>
        <svg id="svgFmt" class="plot" viewBox="0 0 420 185"></svg>
      </div>
      <div class="chart-card">
        <div class="chart-head">
          <span class="chart-title">4. 平均答题词数 Avg Tokens（看是否改掉不刹车毛病）</span>
          <span class="chart-latest" id="latLen" style="color:var(--rose);">-</span>
        </div>
        <svg id="svgLen" class="plot" viewBox="0 0 420 185"></svg>
      </div>
    </div>

    <div class="diff-section">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
        <h2 style="margin:0;font-size:16px;">同一道题的现场进化对比（左边：训练前原貌 vs 右边：训练中实测）</h2>
        <div id="probTabs" class="controls" style="margin:0;"></div>
      </div>
      <div class="controls">
        <span style="font-size:12.5px;color:var(--muted);">选择右侧对比的考试节点：</span>
        <div id="stepTabs" style="display:flex;gap:6px;flex-wrap:wrap;"></div>
      </div>
      <div id="qText" class="question-box"></div>
      <div class="diff-grid">
        <div class="gen-card" id="leftCard"></div>
        <div class="gen-card" id="rightCard"></div>
      </div>
    </div>
  </div>

<script>
let selectedProbIdx = 0;
let selectedEvalStep = null; // null means follow latest

function escHtml(s) {
  return (s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}
function highlightTags(raw) {
  let h = escHtml(raw);
  h = h.replace(/(&lt;\/?think&gt;)/g, '<span class="tag-think">$1</span>');
  h = h.replace(/(&lt;\/?answer&gt;)/g, '<span class="tag-ans">$1</span>');
  h = h.replace(/(\\boxed\{[^{}]*\})/g, '<span class="tag-box">$1</span>');
  return h;
}

function drawChart(svgId, seriesList, yMinFixed, yMaxFixed, unit="") {
  const svg = document.getElementById(svgId);
  const W = 420, H = 185, padL = 44, padR = 14, padT = 14, padB = 26;
  const allPts = seriesList.flatMap(s => s.points);
  if (!allPts.length) {
    svg.innerHTML = `<text x="210" y="96" fill="#64748b" font-size="12" text-anchor="middle">等待数据点...</text>`;
    return;
  }
  const xs = allPts.map(p => p[0]);
  const ys = allPts.map(p => p[1]);
  const xMin = Math.min(0, ...xs), xMax = Math.max(1, ...xs);
  let yMin = yMinFixed !== null ? yMinFixed : Math.min(...ys);
  let yMax = yMaxFixed !== null ? yMaxFixed : Math.max(...ys);
  if (yMax - yMin < 1e-4) { yMax += 1; yMin = Math.max(0, yMin - 1); }

  const sx = x => padL + ((x - xMin) / (xMax - xMin)) * (W - padL - padR);
  const sy = y => H - padB - ((y - yMin) / (yMax - yMin)) * (H - padT - padB);

  let out = "";
  for (let i = 0; i <= 4; i++) {
    const yv = yMin + (i / 4) * (yMax - yMin);
    const py = sy(yv);
    out += `<line x1="${padL}" y1="${py}" x2="${W-padR}" y2="${py}" stroke="#1e293b" stroke-width="1"/>`;
    out += `<text x="${padL-6}" y="${py+4}" fill="#64748b" font-size="10.5" text-anchor="end">${yv.toFixed(yMax > 20 ? 0 : 2)}${unit}</text>`;
  }
  for (const s of seriesList) {
    if (!s.points.length) continue;
    const d = s.points.map((p, i) => `${i===0?'M':'L'}${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(" ");
    out += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.3" stroke-linejoin="round"/>`;
    for (const p of s.points) {
      if (s.dots || s.points.length <= 20) {
        out += `<circle cx="${sx(p[0]).toFixed(1)}" cy="${sy(p[1]).toFixed(1)}" r="3.2" fill="${s.color}"/>`;
      }
    }
  }
  out += `<text x="${padL}" y="${H-7}" fill="#64748b" font-size="10.5">Step ${xMin}</text>`;
  out += `<text x="${W-padR}" y="${H-7}" fill="#64748b" font-size="10.5" text-anchor="end">Step ${xMax}</text>`;
  svg.innerHTML = out;
}

function renderCard(el, title, sample) {
  if (!sample) {
    el.innerHTML = `<div class="gen-header"><strong>${title}</strong></div><pre class="gen-body">暂无记录</pre>`;
    return;
  }
  const mOk = sample.math_ok ? `<span class="pill ok">数学得数 ✓ 对</span>` : `<span class="pill bad">数学得数 ✗ 错</span>`;
  const fOk = sample.format_ok ? `<span class="pill ok">R1格式 ✓ 合规</span>` : `<span class="pill bad">R1格式 ✗ 漏标</span>`;
  const stopStr = sample.stopped_cleanly ? "正常刹车结束" : "超长截断";
  el.innerHTML = `
    <div class="gen-header">
      <strong>${title}</strong>
      <div style="display:flex;gap:6px;align-items:center;">
        ${mOk} ${fOk}
        <span style="color:var(--muted);font-size:12px;">${sample.tokens} 词 · ${stopStr}</span>
      </div>
    </div>
    <pre class="gen-body">${highlightTags(sample.text)}</pre>
  `;
}

async function refresh() {
  try {
    const r = await fetch("/api/state?t=" + Date.now());
    const st = await r.json();
    if (!st || !st.model) return;

    document.getElementById("emptyHint").style.display = "none";
    document.getElementById("mainContent").style.display = "block";

    const badge = document.getElementById("statusBadge");
    badge.textContent = st.status_text || st.status;
    badge.className = "badge" + (st.status === "completed" ? " done" : "");

    document.getElementById("kModel").textContent = st.model_short || st.model;
    document.getElementById("kStep").textContent = `${st.step} / ${st.total_steps}`;
    const pct = st.total_steps > 0 ? Math.min(100, (st.step / st.total_steps) * 100) : 0;
    document.getElementById("progFill").style.width = pct.toFixed(1) + "%";
    document.getElementById("progText").textContent = `训练总进度: ${pct.toFixed(1)}% (LR=${(st.lr||0).toExponential(2)})`;
    document.getElementById("etaText").textContent = st.eta_text || "";
    document.getElementById("kSys").textContent = `${(st.vram_gb||0).toFixed(1)} GB · ${Math.round(st.elapsed_s||0)}s`;

    const trainHist = st.train_history || [];
    const evalHist = st.eval_history || [];
    if (trainHist.length) {
      const lastL = trainHist[trainHist.length - 1].loss;
      document.getElementById("kLoss").textContent = lastL.toFixed(4);
      document.getElementById("latLoss").textContent = lastL.toFixed(4);
    }
    if (evalHist.length) {
      const lastE = evalHist[evalHist.length - 1];
      document.getElementById("kPass1").textContent = lastE.pass1.toFixed(1) + "%";
      document.getElementById("kFmt").textContent = lastE.format_ok.toFixed(1) + "%";
      document.getElementById("latPass").textContent = `P@1: ${lastE.pass1.toFixed(1)}% | P@4: ${lastE.pass4.toFixed(1)}%`;
      document.getElementById("latFmt").textContent = lastE.format_ok.toFixed(1) + "%";
      document.getElementById("latLen").textContent = Math.round(lastE.avg_tokens) + " 词";
    }

    drawChart("svgLoss", [{ color: "#fbbf24", points: trainHist.map(x => [x.step, x.loss]) }], null, null);
    drawChart("svgPass", [
      { color: "#34d399", points: evalHist.map(x => [x.step, x.pass1]), dots: true },
      { color: "#a78bfa", points: evalHist.map(x => [x.step, x.pass4]), dots: true },
    ], 0, 100, "%");
    drawChart("svgFmt", [{ color: "#38bdf8", points: evalHist.map(x => [x.step, x.format_ok]), dots: true }], 0, 100, "%");
    drawChart("svgLen", [{ color: "#fb7185", points: evalHist.map(x => [x.step, x.avg_tokens]), dots: true }], 0, null);

    if (evalHist.length && evalHist[0].samples && evalHist[0].samples.length) {
      const probs = evalHist[0].samples;
      const probTabs = document.getElementById("probTabs");
      probTabs.innerHTML = probs.map((p, idx) =>
        `<button class="tab ${idx===selectedProbIdx?'active':''}" onclick="selectedProbIdx=${idx};refresh();">${escHtml(p.title)}</button>`
      ).join("");

      const stepTabs = document.getElementById("stepTabs");
      const activeStep = selectedEvalStep === null ? evalHist[evalHist.length - 1].step : selectedEvalStep;
      stepTabs.innerHTML = evalHist.map((eh, idx) => {
        const isLatest = idx === evalHist.length - 1 && selectedEvalStep === null;
        const isAct = isLatest || eh.step === selectedEvalStep;
        const label = idx === evalHist.length - 1 ? `Step ${eh.step} (最新)` : `Step ${eh.step}`;
        const clickVal = idx === evalHist.length - 1 ? "null" : eh.step;
        return `<button class="tab ${isAct?'active':''}" onclick="selectedEvalStep=${clickVal};refresh();">${label}</button>`;
      }).join("");

      const baseEval = evalHist[0];
      const curEval = evalHist.find(e => e.step === activeStep) || evalHist[evalHist.length - 1];
      const baseSample = baseEval.samples[selectedProbIdx];
      const curSample = curEval.samples[selectedProbIdx];
      document.getElementById("qText").textContent = `测试原题：${baseSample.question} （标准答案：\\boxed{${baseSample.gt}}）`;
      renderCard(document.getElementById("leftCard"), `Step 0（训练前纯基座）`, baseSample);
      renderCard(document.getElementById("rightCard"), `Step ${curEval.step}（SFT 训练后）`, curSample);
    }
  } catch (e) {}
}
setInterval(refresh, 1500);
refresh();
</script>
</body>
</html>
"""


def make_handler(state_path: Path):
    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return  # Keep terminal clean during training

        def do_GET(self) -> None:  # noqa: N802
            if self.path.startswith("/api/state"):
                payload = b"{}"
                if state_path.exists():
                    try:
                        payload = state_path.read_bytes()
                    except OSError:
                        payload = b"{}"
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(payload)
                return

            body = _HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)

    return DashboardHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="PostTrain-Compass Live Web Dashboard")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6006)
    parser.add_argument("--state-file", type=Path, default=Path("outputs/live_train_state.json"))
    args = parser.parse_args()

    args.state_file.parent.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.state_file))
    print(f"[Dashboard] Serving live UI at http://{args.host}:{args.port} (reading {args.state_file})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
