"""
Provenance Browser -- FastAPI web server for Renzero Brain.

Start with:
    python -m renzero_brain serve
    # or
    python -m renzero_brain serve --port 8080

Then open: http://localhost:7788

Endpoints:
    GET  /                          Single-page UI
    GET  /api/status                Engine stats + registry stats
    GET  /api/judgments             All judgments (above threshold 0.0)
    GET  /api/judgment/{id}         Full provenance: evidence + causal chain
    GET  /api/cascades              Active cross-layer cascades
    GET  /api/health                Agent health from failure_log
    GET  /api/pending               Pending annotations + verifications
    GET  /api/consensus/{jid}       ConsensusSnapshot for a judgment
    GET  /api/gradient              Latest evolution gradient report
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

_log = logging.getLogger(__name__)

# ====================================================================
# Embedded single-page UI
# ====================================================================

_HTML = r"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>Renzero Brain — Provenance Browser</title>
<style>
  :root {
    --bg: #060B14; --bg1: #0A0F1E; --bg2: #0D1520;
    --border: #1E2D40; --accent: #38BDF8; --gold: #F59E0B;
    --green: #10B981; --red: #EF4444; --violet: #8B5CF6;
    --text: #E2E8F0; --muted: #475569; --dim: #334155;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: 'SF Mono', Consolas, monospace; font-size: 13px; height: 100vh; overflow: hidden; display: flex; flex-direction: column; }
  .hdr { display: flex; align-items: center; justify-content: space-between; padding: 12px 20px; border-bottom: 1px solid var(--border); flex-shrink: 0; }
  .hdr-title { color: var(--accent); font-weight: 700; font-size: 15px; letter-spacing: -.3px; }
  .hdr-sub { color: var(--muted); font-size: 10px; letter-spacing: 2px; margin-top: 2px; }
  .hdr-stats { display: flex; gap: 20px; font-size: 11px; }
  .stat { text-align: center; }
  .stat-n { font-size: 18px; font-weight: 700; }
  .tabs { display: flex; border-bottom: 1px solid var(--border); padding: 0 16px; flex-shrink: 0; }
  .tab { padding: 8px 14px; cursor: pointer; font-size: 11px; letter-spacing: 1px; border-bottom: 2px solid transparent; color: var(--muted); background: none; border-top: none; border-left: none; border-right: none; }
  .tab.active { color: var(--accent); border-bottom-color: var(--accent); }
  .main { display: flex; flex: 1; overflow: hidden; }
  .list { width: 280px; border-right: 1px solid var(--border); overflow-y: auto; flex-shrink: 0; }
  .detail { flex: 1; overflow-y: auto; padding: 16px 20px; }
  .card { padding: 12px 14px; border-bottom: 1px solid var(--border); cursor: pointer; }
  .card:hover, .card.sel { background: var(--bg2); }
  .card.sel { border-left: 2px solid var(--accent); }
  .card-title { font-size: 12px; font-weight: 600; color: var(--text); margin-bottom: 4px; }
  .card-sub { font-size: 10px; color: var(--muted); }
  .badge { display: inline-block; padding: 1px 6px; border-radius: 3px; font-size: 9px; font-weight: 700; margin-right: 4px; }
  .badge-HIGH { background: #10B98130; color: #10B981; border: 1px solid #10B98140; }
  .badge-MEDIUM { background: #F59E0B30; color: #F59E0B; border: 1px solid #F59E0B40; }
  .badge-AMBIGUOUS { background: #47556940; color: #94A3B8; border: 1px solid #47556940; }
  .section { margin-bottom: 20px; }
  .section-title { font-size: 9px; letter-spacing: 2px; color: var(--dim); margin-bottom: 10px; padding-bottom: 6px; border-bottom: 1px solid var(--border); }
  .alpha { display: flex; align-items: center; gap: 10px; margin: 8px 0; }
  .alpha-bar-wrap { flex: 1; height: 6px; background: var(--bg2); border-radius: 3px; position: relative; }
  .alpha-bar { height: 6px; background: linear-gradient(90deg, #38BDF840, #38BDF8); border-radius: 3px; }
  .alpha-dot { position: absolute; top: -3px; width: 12px; height: 12px; background: var(--accent); border-radius: 50%; transform: translateX(-50%); }
  .evidence-item { padding: 8px 10px; margin: 4px 0; background: var(--bg2); border-radius: 4px; border-left: 2px solid var(--border); }
  .evidence-item.source { border-left-color: var(--accent); }
  .evidence-id { font-size: 10px; color: var(--accent); margin-bottom: 3px; }
  .evidence-text { font-size: 11px; color: var(--muted); font-family: system-ui; line-height: 1.4; }
  .chain-node { display: flex; align-items: center; gap: 8px; padding: 6px 0; }
  .chain-node-label { background: var(--violet)20; border: 1px solid var(--violet)40; color: var(--violet); padding: 3px 8px; border-radius: 3px; font-size: 11px; }
  .chain-arrow { color: var(--dim); font-size: 11px; }
  .chain-conf { font-size: 10px; color: var(--dim); }
  .consensus-box { background: #F59E0B10; border: 1px solid #F59E0B30; border-radius: 6px; padding: 12px; }
  .consensus-label { font-size: 9px; color: var(--gold); letter-spacing: 2px; margin-bottom: 6px; }
  .cascade-item { padding: 10px; margin: 4px 0; background: #EF444410; border: 1px solid #EF444430; border-radius: 4px; }
  .health-item { padding: 8px 10px; margin: 4px 0; background: var(--bg2); border-radius: 4px; display: flex; justify-content: space-between; align-items: center; }
  .pending-item { padding: 10px; margin: 4px 0; background: var(--bg2); border-radius: 4px; border-left: 2px solid var(--gold); }
  .pending-type { font-size: 9px; color: var(--gold); letter-spacing: 1px; margin-bottom: 4px; }
  .btn { padding: 4px 10px; border-radius: 3px; font-size: 10px; cursor: pointer; border: 1px solid var(--border); background: var(--bg2); color: var(--muted); font-family: monospace; }
  .btn:hover { border-color: var(--accent); color: var(--accent); }
  .empty { color: var(--muted); font-size: 11px; padding: 20px; text-align: center; }
  .loading { color: var(--dim); font-size: 10px; padding: 10px; }
  .metric-row { display: flex; justify-content: space-between; padding: 5px 0; border-bottom: 1px solid var(--border); font-size: 11px; }
  .metric-val { color: var(--accent); font-weight: 600; }
  .gradient-shortcut { padding: 10px; margin: 6px 0; background: var(--bg2); border-radius: 4px; border-left: 2px solid var(--violet); }
  .gs-title { font-size: 12px; font-weight: 600; margin-bottom: 4px; }
  .gs-roi { font-size: 10px; color: var(--gold); }
  .gs-action { font-size: 11px; color: var(--muted); font-family: system-ui; line-height: 1.4; margin-top: 4px; }
  ::-webkit-scrollbar { width: 4px; } ::-webkit-scrollbar-track { background: transparent; } ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 2px; }
</style>
</head>
<body>

<div class="hdr">
  <div>
    <div class="hdr-title">RENZERO BRAIN — PROVENANCE BROWSER</div>
    <div class="hdr-sub">认知 Alpha 引擎 · 可追溯情报系统</div>
  </div>
  <div class="hdr-stats" id="stats">
    <div class="stat"><div class="stat-n" style="color:var(--green)" id="s-ind">—</div><div style="color:var(--muted)">实体</div></div>
    <div class="stat"><div class="stat-n" style="color:var(--accent)" id="s-tri">—</div><div style="color:var(--muted)">三元组</div></div>
    <div class="stat"><div class="stat-n" style="color:var(--gold)" id="s-alias">—</div><div style="color:var(--muted)">别名</div></div>
  </div>
</div>

<div class="tabs">
  <button class="tab active" onclick="switchTab('judgments')">⬡ 判断包</button>
  <button class="tab" onclick="switchTab('cascades')">◈ 级联预警</button>
  <button class="tab" onclick="switchTab('health')">◎ 系统健康</button>
  <button class="tab" onclick="switchTab('pending')">▽ 待处理</button>
  <button class="tab" onclick="switchTab('gradient')">⬢ 演化梯度</button>
</div>

<div class="main">
  <div class="list" id="list-panel"></div>
  <div class="detail" id="detail-panel"><div class="empty">← 选择左侧条目查看详情</div></div>
</div>

<script>
let currentTab = 'judgments';
let selected = null;

async function api(path) {
  const r = await fetch('/api' + path);
  return r.json();
}

async function init() {
  const s = await api('/status');
  document.getElementById('s-ind').textContent = s.individuals;
  document.getElementById('s-tri').textContent = (s.triples?.abox || 0) + (s.triples?.inferred || 0);
  document.getElementById('s-alias').textContent = s.registry_aliases;
  switchTab('judgments');
}

function switchTab(tab) {
  currentTab = tab;
  document.querySelectorAll('.tab').forEach((t, i) => {
    t.classList.toggle('active', ['judgments','cascades','health','pending','gradient'][i] === tab);
  });
  selected = null;
  document.getElementById('detail-panel').innerHTML = '<div class="empty">← 选择左侧条目查看详情</div>';
  if (tab === 'judgments') loadJudgments();
  else if (tab === 'cascades') loadCascades();
  else if (tab === 'health') loadHealth();
  else if (tab === 'pending') loadPending();
  else if (tab === 'gradient') loadGradient();
}

async function loadJudgments() {
  const lp = document.getElementById('list-panel');
  lp.innerHTML = '<div class="loading">加载中...</div>';
  const data = await api('/judgments');
  if (!data.length) { lp.innerHTML = '<div class="empty">暂无判断记录</div>'; return; }
  lp.innerHTML = data.map((j, i) => `
    <div class="card ${selected === i ? 'sel' : ''}" onclick="selectJudgment(${i}, this)" data-id="${j.iri}">
      <div class="card-title"><span class="badge badge-${j.clarity || 'AMBIGUOUS'}">${j.clarity || '?'}</span>${(j.statement || '').substring(0,60)}...</div>
      <div class="card-sub" style="margin-top:4px">
        α [${(j.alpha_low||0).toFixed(2)}, ${(j.alpha_mid||0).toFixed(2)}, ${(j.alpha_high||0).toFixed(2)}]
        · dis=${(j.disagreement||0).toFixed(2)} · ent=${(j.entailment||0).toFixed(2)}
      </div>
    </div>
  `).join('');
  window._judgments = data;
}

async function selectJudgment(idx, el) {
  document.querySelectorAll('.card').forEach(c => c.classList.remove('sel'));
  el.classList.add('sel');
  selected = idx;
  const j = window._judgments[idx];
  const dp = document.getElementById('detail-panel');
  dp.innerHTML = '<div class="loading">加载 Provenance...</div>';
  const [detail, cs] = await Promise.all([
    api('/judgment/' + encodeURIComponent(j.iri)),
    api('/consensus/' + encodeURIComponent(j.iri)).catch(() => null)
  ]);
  const low = j.alpha_low || 0, mid = j.alpha_mid || 0, high = j.alpha_high || 0;
  const midPct = ((mid - low) / Math.max(high - low, 0.01) * 100).toFixed(0);
  dp.innerHTML = `
    <div class="section">
      <div class="section-title">JUDGMENT</div>
      <div style="font-size:14px;font-weight:600;color:#F1F5F9;line-height:1.5;font-family:system-ui;margin-bottom:12px">${detail.statement || j.iri}</div>
      <div class="alpha">
        <span style="font-size:10px;color:var(--muted)">${low.toFixed(2)}</span>
        <div class="alpha-bar-wrap">
          <div class="alpha-bar" style="width:100%"></div>
          <div class="alpha-dot" style="left:${midPct}%"></div>
        </div>
        <span style="font-size:10px;color:var(--muted)">${high.toFixed(2)}</span>
        <span style="font-size:11px;color:var(--accent);margin-left:4px">MID ${mid.toFixed(2)}</span>
      </div>
      <div style="display:flex;gap:16px;font-size:11px;margin-top:8px">
        <span>Disagreement: <b style="color:${(j.disagreement||0)>0.25?'var(--gold)':'var(--green)'}">${(j.disagreement||0).toFixed(2)}</b></span>
        <span>Entailment: <b style="color:${(j.entailment||0)>=0.70?'var(--green)':'var(--gold)'}">${(j.entailment||0).toFixed(2)}</b></span>
        <span>Clarity: <b class="badge badge-${j.clarity || 'AMBIGUOUS'}">${j.clarity || '?'}</b></span>
      </div>
    </div>

    ${cs ? `
    <div class="section">
      <div class="section-title">CONSENSUS SNAPSHOT · 发布时市场共识</div>
      <div class="consensus-box">
        <div class="consensus-label">CONSENSUS BELIEVED</div>
        <div style="font-family:system-ui;line-height:1.5;margin-bottom:8px">${cs.consensus_statement}</div>
        <div style="display:flex;gap:16px;font-size:11px">
          <span>来源: <b style="color:var(--gold)">${(cs.consensus_sources||[]).join(', ')}</b></span>
          <span>置信: <b style="color:var(--accent)">${(cs.consensus_confidence||0).toFixed(2)}</b></span>
          <span>差距: <b style="color:${cs.our_delta>0?'var(--green)':'var(--red)'}">${cs.our_delta>0?'+':''}${(cs.our_delta||0).toFixed(2)} (${cs.our_direction})</b></span>
        </div>
        <div style="margin-top:8px;font-size:11px;color:var(--muted)">
          可证伪日期: ${cs.falsification_date} · ${cs.falsification_metric}
        </div>
      </div>
    </div>` : ''}

    <div class="section">
      <div class="section-title">EVIDENCE CHAIN · 证据来源 (${(detail.evidence||[]).length})</div>
      ${(detail.evidence||[]).length === 0 ? '<div class="empty">无关联信号</div>' :
        (detail.evidence||[]).map(e => `
        <div class="evidence-item source">
          <div class="evidence-id">${e.id || e}</div>
          ${e.content ? `<div class="evidence-text">${e.content.substring(0,200)}</div>` : ''}
          ${e.reliability !== undefined ? `<div style="font-size:10px;color:var(--muted);margin-top:3px">reliability=${e.reliability.toFixed(2)}</div>` : ''}
        </div>`).join('')}
    </div>

    <div class="section">
      <div class="section-title">INFERENCE PROVENANCE · 推理溯源</div>
      ${(detail.derivations||[]).length === 0 ? '<div style="font-size:11px;color:var(--muted)">无推理溯源（直接断言）</div>' :
        (detail.derivations||[]).map(d => `
        <div class="evidence-item">
          <div class="evidence-id">Rule: ${d.rule}</div>
          <div class="evidence-text">Derived at: ${d.derived_at || '—'}</div>
        </div>`).join('')}
    </div>
  `;
}

async function loadCascades() {
  const lp = document.getElementById('list-panel');
  const dp = document.getElementById('detail-panel');
  lp.innerHTML = '<div class="loading">加载中...</div>';
  const data = await api('/cascades');
  if (!data.length) {
    lp.innerHTML = '<div class="empty">无活跃级联</div>';
    dp.innerHTML = '<div class="empty">当前无跨层级联传导</div>';
    return;
  }
  lp.innerHTML = data.map((c, i) => `
    <div class="card cascade-item" onclick="showCascade(${i}, this)" style="cursor:pointer">
      <div style="color:var(--red);font-size:11px;font-weight:600">${c.source_layer_label}</div>
      <div style="font-size:10px;color:var(--muted);margin-top:3px">→ ${c.downstream.join(', ')}</div>
    </div>
  `).join('');
  window._cascades = data;
  dp.innerHTML = '<div class="empty">← 选择级联查看详情</div>';
}

function showCascade(idx, el) {
  document.querySelectorAll('.card').forEach(c => c.classList.remove('sel'));
  el.classList.add('sel');
  const c = window._cascades[idx];
  document.getElementById('detail-panel').innerHTML = `
    <div class="section">
      <div class="section-title">CASCADE ALERT</div>
      <div style="background:var(--red)10;border:1px solid var(--red)30;border-radius:6px;padding:12px">
        <div style="color:var(--red);font-size:13px;font-weight:600;margin-bottom:8px">⚠ 跨层传导检测</div>
        <div style="font-size:12px;margin-bottom:6px">源层：<b style="color:var(--text)">${c.source_layer_label}</b></div>
        <div style="font-size:12px">下游层：<b style="color:var(--gold)">${c.downstream.join(' → ')}</b></div>
        <div style="font-size:10px;color:var(--muted);margin-top:8px">此级联由推理规则 CrossLayerCascadeRule 触发，源层处于不稳定状态</div>
      </div>
    </div>
  `;
}

async function loadHealth() {
  const lp = document.getElementById('list-panel');
  const dp = document.getElementById('detail-panel');
  const data = await api('/health');
  const agents = data.agent_health || [];
  lp.innerHTML = agents.length === 0 ? '<div class="empty">无遥测数据</div>' :
    agents.map((a, i) => {
      const fr = a.total > 0 ? (a.failure||0) / a.total : 0;
      return `<div class="card" onclick="showHealth(${i}, this)">
        <div style="display:flex;justify-content:space-between">
          <span style="font-size:12px;font-weight:600">${a.agent}</span>
          <span style="font-size:10px;color:${fr>0.2?'var(--red)':fr>0.1?'var(--gold)':'var(--green)'}">${(fr*100).toFixed(0)}% fail</span>
        </div>
        <div style="font-size:10px;color:var(--muted)">${a.stage} · ${a.total} calls</div>
      </div>`;
    }).join('');
  window._health = agents;
  dp.innerHTML = `
    <div class="section">
      <div class="section-title">REGISTRY STATS</div>
      <div class="metric-row"><span>注册实体 IRIs</span><span class="metric-val">${data.registry_stats?.registered_iris || 0}</span></div>
      <div class="metric-row"><span>注册别名</span><span class="metric-val">${data.registry_stats?.registered_aliases || 0}</span></div>
      <div class="metric-row"><span>候选队列（未识别）</span><span class="metric-val" style="color:var(--gold)">${(data.candidate_queue||[]).length}</span></div>
    </div>
    ${(data.candidate_queue||[]).length ? `
    <div class="section">
      <div class="section-title">CANDIDATE QUEUE · 未识别实体</div>
      ${(data.candidate_queue||[]).slice(0,10).map(c => `
        <div class="health-item">
          <span>${c.original_name}</span>
          <span style="color:var(--gold)">${c.count}次引用</span>
        </div>`).join('')}
    </div>` : ''}
  `;
}

function showHealth(idx, el) {
  document.querySelectorAll('.card').forEach(c => c.classList.remove('sel'));
  el.classList.add('sel');
  const a = window._health[idx];
  const fr = a.total > 0 ? (a.failure||0)/a.total : 0;
  document.getElementById('detail-panel').innerHTML = `
    <div class="section">
      <div class="section-title">AGENT: ${a.agent}</div>
      <div class="metric-row"><span>Stage</span><span class="metric-val">${a.stage}</span></div>
      <div class="metric-row"><span>总调用次数</span><span class="metric-val">${a.total}</span></div>
      <div class="metric-row"><span>成功</span><span class="metric-val" style="color:var(--green)">${a.success||0}</span></div>
      <div class="metric-row"><span>失败</span><span class="metric-val" style="color:var(--red)">${a.failure||0}</span></div>
      <div class="metric-row"><span>失败率</span><span class="metric-val" style="color:${fr>0.2?'var(--red)':fr>0.1?'var(--gold)':'var(--green)'}">${(fr*100).toFixed(1)}%</span></div>
    </div>
  `;
}

async function loadPending() {
  const lp = document.getElementById('list-panel');
  const data = await api('/pending');
  const items = [...(data.pending_annotations||[]), ...(data.pending_verifications||[])];
  if (!items.length) {
    lp.innerHTML = '<div class="empty">无待处理项目</div>';
    document.getElementById('detail-panel').innerHTML = '<div class="empty">✓ 所有标注和验证均已完成</div>';
    return;
  }
  lp.innerHTML = items.map((p, i) => `
    <div class="card pending-item" style="cursor:pointer" onclick="showPending(${i}, this)">
      <div class="pending-type">${p.type || 'PENDING'}</div>
      <div style="font-size:11px">${p.prediction_id || p.id || '—'}</div>
      <div style="font-size:10px;color:var(--muted)">${p.failure_type || p.outcome || ''}</div>
    </div>
  `).join('');
  window._pending = items;
}

function showPending(idx, el) {
  document.querySelectorAll('.card').forEach(c => c.classList.remove('sel'));
  el.classList.add('sel');
  const p = window._pending[idx];
  document.getElementById('detail-panel').innerHTML = `
    <div class="section">
      <div class="section-title">PENDING ITEM</div>
      ${Object.entries(p).map(([k,v]) => `
        <div class="metric-row"><span>${k}</span><span class="metric-val" style="color:var(--text)">${JSON.stringify(v)}</span></div>
      `).join('')}
    </div>
    <div style="margin-top:16px;font-size:11px;color:var(--muted);font-family:system-ui">
      使用 CLI 处理：<br>
      <code style="background:var(--bg2);padding:4px 8px;border-radius:3px;display:block;margin-top:6px;color:var(--accent)">
        python -m renzero_brain annotate<br>
        python -m renzero_brain verify
      </code>
    </div>
  `;
}

async function loadGradient() {
  const lp = document.getElementById('list-panel');
  const dp = document.getElementById('detail-panel');
  const data = await api('/gradient');
  const props = data.evolution_priority || [];
  lp.innerHTML = props.length === 0 ? '<div class="empty">暂无演化提案</div>' :
    props.map((p, i) => `
      <div class="card" onclick="showGradient(${i}, this)">
        <div style="font-size:11px;font-weight:600;margin-bottom:4px">${i+1}. ${(p.title||'').substring(0,55)}...</div>
        <div style="font-size:10px;color:var(--gold)">ROI ${(p.roi||0).toFixed(2)} · ${p.risk||'R0'}</div>
      </div>`).join('');
  window._gradient = data;
  window._gradientProps = props;

  dp.innerHTML = `
    <div class="section">
      <div class="section-title">FAILURE GRADIENT · 失败分布</div>
      ${Object.entries(data.failure_distribution||{}).map(([t,n]) => `
        <div class="metric-row">
          <span style="color:var(--violet)">${t}</span>
          <span class="metric-val">${n} 次 (${((n/Math.max(data.total_failures,1))*100).toFixed(0)}%)</span>
        </div>`).join('') || '<div class="empty">暂无失败记录</div>'}
    </div>
    ${data.pipeline_bottleneck ? `
    <div class="section">
      <div class="section-title">PIPELINE BOTTLENECK</div>
      <div class="metric-row"><span>瓶颈 Agent</span><span class="metric-val" style="color:var(--red)">${data.pipeline_bottleneck.agent_name}</span></div>
      <div class="metric-row"><span>贡献度</span><span class="metric-val">${(data.pipeline_bottleneck.contribution_score||0).toFixed(3)}</span></div>
      <div class="metric-row"><span>失败率</span><span class="metric-val">${(data.pipeline_bottleneck.failure_rate*100||0).toFixed(1)}%</span></div>
    </div>` : ''}
    <div style="font-size:11px;color:var(--muted);font-family:system-ui">点击左侧提案查看详情</div>
  `;
}

function showGradient(idx, el) {
  document.querySelectorAll('.card').forEach(c => c.classList.remove('sel'));
  el.classList.add('sel');
  const p = window._gradientProps[idx];
  document.getElementById('detail-panel').innerHTML = `
    <div class="gradient-shortcut">
      <div class="gs-title">${idx+1}. ${p.title}</div>
      <div class="gs-roi">ROI ${(p.roi||0).toFixed(2)} · ${p.risk||'R0'} · 来源: ${p.source}</div>
      <div class="gs-action">${p.action}</div>
      ${(p.parameters||[]).length ? `
        <div style="margin-top:8px;font-size:10px;color:var(--dim);letter-spacing:1px">PARAMETERS TO ADJUST</div>
        ${p.parameters.map(([agent, param, dir, val]) => `
          <div style="font-size:11px;margin-top:4px;color:var(--muted)">
            <span style="color:var(--accent)">${agent}.${param}</span>: ${dir} → ${val}
          </div>`).join('')}
      ` : ''}
    </div>
  `;
}

init();
</script>
</body>
</html>"""


# ====================================================================
# FastAPI app factory
# ====================================================================

def create_app(container) -> FastAPI:
    """
    Create the FastAPI app with the given AppContainer.
    The container holds the live engine, registry, adapter, etc.
    """
    app = FastAPI(title="Renzero Brain", docs_url=None, redoc_url=None)

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return _HTML

    @app.get("/api/status")
    async def status():
        s = container.engine.stats()
        return {
            "individuals":     s["individuals"],
            "triples":         s["triples"],
            "registry_aliases": container.registry.stats()["registered_aliases"],
        }

    @app.get("/api/judgments")
    async def judgments():
        from renzero_brain.core.namespace import concept_iri, property_iri
        from rdflib import URIRef, Literal
        from rdflib.namespace import RDF

        judgment_concept = concept_iri("Judgment")
        clarity_prop     = property_iri("hasSignalClarity")
        stmt_prop        = property_iri("hasStatement")
        low_prop         = property_iri("hasAlphaBandLow")
        mid_prop         = property_iri("hasAlphaBandMid")
        high_prop        = property_iri("hasAlphaBandHigh")
        dis_prop         = property_iri("hasDisagreement")
        ent_prop         = property_iri("hasAggregateEntailment")

        results = container.engine.query.judgments_above_threshold(0.0)
        out = []
        for r in results:
            out.append({
                "iri":         str(r["iri"]),
                "alpha_low":   r.get("alpha_low"),
                "alpha_mid":   r.get("alpha_mid"),
                "alpha_high":  r.get("alpha_high", r.get("alpha_low")),
                "disagreement": r.get("disagreement"),
                "entailment":  r.get("confidence"),
                "statement":   _first_literal(container.engine, r["iri"], stmt_prop),
                "clarity":     _first_literal(container.engine, r["iri"], clarity_prop),
            })
        return out

    @app.get("/api/judgment/{iri:path}")
    async def judgment_detail(iri: str):
        from rdflib import URIRef
        from renzero_brain.core.namespace import property_iri, relation_iri

        ind = URIRef(iri)
        stmt_prop = property_iri("hasStatement")
        statement = _first_literal(container.engine, ind, stmt_prop)

        evidence_iris = container.engine.query.evidence_for(ind)
        evidence_out  = []
        content_prop  = property_iri("hasContent")
        rel_prop      = property_iri("hasReliability")
        for sig_iri in evidence_iris:
            content = _first_literal(container.engine, sig_iri, content_prop)
            rel     = _first_float(container.engine, sig_iri, rel_prop)
            evidence_out.append({
                "id":          str(sig_iri).split("/")[-1],
                "content":     content,
                "reliability": rel,
            })

        return {
            "iri":       iri,
            "statement": statement,
            "evidence":  evidence_out,
            "derivations": [],   # placeholder; full derivation needs more traversal
        }

    @app.get("/api/consensus/{judgment_id:path}")
    async def consensus(judgment_id: str):
        from renzero_brain.persistence.consensus_snapshot import ConsensusSnapshotStore
        store = ConsensusSnapshotStore(container.cfg.pipeline.db_path)
        snap  = store.load_for_judgment(judgment_id)
        store.close()
        if snap is None:
            return JSONResponse({"error": "no snapshot"}, status_code=404)
        return {
            "consensus_statement":  snap.consensus_statement,
            "consensus_sources":    snap.consensus_sources,
            "consensus_confidence": snap.consensus_confidence,
            "our_delta":            snap.our_delta,
            "our_direction":        snap.our_direction,
            "falsification_date":   str(snap.falsification_date),
            "falsification_metric": snap.falsification_metric,
        }

    @app.get("/api/cascades")
    async def cascades():
        container.engine.run_inference()
        raw = container.engine.query.active_cascades()
        out = []
        for c in raw:
            src = str(c["source_layer"]).split("/")[-1]
            dws = [str(d).split("/")[-1] for d in c["downstream_layers"]]
            out.append({"source_layer_label": src, "downstream": dws})
        return out

    @app.get("/api/health")
    async def health():
        h = container.adapter.health()
        return h

    @app.get("/api/pending")
    async def pending():
        from renzero_brain.persistence.irreversible_value import FailureTaxonomy
        ft  = FailureTaxonomy(container.cfg.pipeline.db_path)
        ann = ft.pending_annotation()
        ft.close()
        return {
            "pending_annotations":  [{"type": "ANNOTATION", **a} for a in ann],
            "pending_verifications": [],
        }

    @app.get("/api/gradient")
    async def gradient():
        from renzero_brain.run.evolution_gradient import EvolutionGradient
        from renzero_brain.core.namespace import individual_iri
        eg = EvolutionGradient(container.engine, container.cfg.pipeline.db_path)
        chains = [
            (individual_iri("hardware","cowos"),  individual_iri("hardware","nvidia-h200")),
            (individual_iri("hardware","hbm3e"), individual_iri("hardware","nvidia-h200")),
        ]
        report = eg.compute(lookback_days=90, critical_chains=chains)
        fail   = report.failure_gradient
        bot    = report.pipeline_bottleneck
        return {
            "failure_distribution": fail.failure_distribution,
            "total_failures":       fail.total_failures,
            "dominant":             fail.dominant_failure_type,
            "pipeline_bottleneck":  {
                "agent_name":         bot.agent_name,
                "contribution_score": bot.contribution_score,
                "failure_rate":       bot.failure_rate,
            } if bot else None,
            "evolution_priority": report.evolution_priority[:5],
        }

    return app


# ====================================================================
# Helpers
# ====================================================================

def _first_literal(engine, subject, predicate):
    from rdflib import Literal
    for g in (engine.store.abox, engine.store.inferred):
        for o in g.objects(subject, predicate):
            if isinstance(o, Literal):
                return str(o)
    return None


def _first_float(engine, subject, predicate):
    from rdflib import Literal
    for g in (engine.store.abox, engine.store.inferred):
        for o in g.objects(subject, predicate):
            if isinstance(o, Literal):
                try:
                    return float(o)
                except Exception:
                    pass
    return None


async def serve_async(container, host: str = "0.0.0.0", port: int = 7788):
    import uvicorn
    app = create_app(container)
    _log.info("Provenance Browser: http://localhost:%d", port)
    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    await server.serve()


def run_server(container, host: str = "0.0.0.0", port: int = 7788):
    import asyncio
    asyncio.run(serve_async(container, host=host, port=port))
