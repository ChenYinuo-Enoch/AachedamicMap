import argparse
import json
import os
import secrets
import shutil
import uuid
from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify, request
from werkzeug.utils import secure_filename

from src.incremental_jobs import (
    ReleaseManager,
    atomic_write_json,
    load_json,
    log_tail,
    validate_upload_directory,
)


def load_bundle(bundle_path: str):
    path = Path(bundle_path)
    if not path.exists():
        raise FileNotFoundError(f"Result bundle not found: {bundle_path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Bundle must be a JSON object: {bundle_path}")
    return payload


def create_app(
    bundle_path: str,
    *,
    project_root: str | Path | None = None,
    runtime_root: str | Path | None = None,
    admin_token: str | None = None,
) -> Flask:
    app = Flask(__name__)
    project = Path(project_root or Path(__file__).resolve().parents[2]).resolve()
    runtime = Path(runtime_root or project / "runtime").resolve()
    manager = ReleaseManager(project, runtime, Path(bundle_path))
    manager.bootstrap()
    manager.recover_publish()
    store = manager.store
    configured_admin_token = admin_token if admin_token is not None else os.environ.get("ACADEMICMAP_ADMIN_TOKEN", "")
    max_upload_mb = max(1, int(os.environ.get("ACADEMICMAP_MAX_UPLOAD_MB", "100")))
    max_upload_files = max(1, int(os.environ.get("ACADEMICMAP_MAX_UPLOAD_FILES", "20")))
    app.config["MAX_CONTENT_LENGTH"] = max_upload_mb * 1024 * 1024

    def require_admin():
        if not configured_admin_token:
            return jsonify({"error": "Incremental administration is not configured"}), 503
        provided = request.headers.get("X-Admin-Token", "")
        if not secrets.compare_digest(provided, configured_admin_token):
            return jsonify({"error": "Invalid administrator token"}), 401
        return None

    def public_job(job: dict, include_log: bool = False) -> dict:
        item = {
            key: value
            for key, value in job.items()
            if key not in {"pid", "requested_action"}
        }
        if include_log:
            item["log_tail"] = log_tail(manager.job_log_path(job["id"]))
        performance = load_json(manager.job_metrics_path(job["id"]), {}) or {}
        if isinstance(performance, dict) and performance:
            item["performance"] = performance
        if job.get("status") == "queued":
            queued = [entry for entry in store.list_jobs(limit=10000) if entry.get("status") == "queued"]
            item["queue_position"] = next(
                (index for index, entry in enumerate(reversed(queued), start=1) if entry["id"] == job["id"]),
                None,
            )
        return item

    def save_upload_files(job_id: str) -> tuple[list[dict], Path]:
        uploaded = request.files.getlist("files")
        if not uploaded or all(not file.filename for file in uploaded):
            raise ValueError("Select at least one TXT or JSON file")
        if len(uploaded) > max_upload_files:
            raise ValueError(f"At most {max_upload_files} files are allowed per job")
        upload_dir = manager.job_upload_path(job_id)
        upload_dir.mkdir(parents=True, exist_ok=False)
        metadata: list[dict] = []
        used_names: set[str] = set()
        for index, file in enumerate(uploaded, start=1):
            original = Path(file.filename or "").name
            safe_name = secure_filename(original)
            if not safe_name:
                raise ValueError(f"Invalid filename: {original!r}")
            suffix = Path(safe_name).suffix.lower()
            if suffix not in {".txt", ".json"}:
                raise ValueError(f"Unsupported file type: {original}")
            candidate = safe_name
            if candidate.casefold() in used_names:
                candidate = f"{Path(safe_name).stem}-{index}{suffix}"
            used_names.add(candidate.casefold())
            destination = upload_dir / candidate
            file.save(destination)
            destination.read_text(encoding="utf-8")
            metadata.append({
                "name": candidate,
                "original_name": original,
                "size": destination.stat().st_size,
            })
        return metadata, upload_dir

    @app.get("/")
    def index():
        return """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>AcademicMap Viewer</title>
  <script src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
  <script src="https://unpkg.com/lucide@0.468.0/dist/umd/lucide.min.js"></script>
  <style>
    :root {
      --bg: #f3efe7;
      --panel: rgba(255,255,255,0.88);
      --ink: #1d2433;
      --muted: #5c677d;
      --line: rgba(29,36,51,0.12);
      --brand: #0b6e4f;
      --brand-soft: #dfeee8;
      --accent: #c06c2b;
      --shadow: 0 18px 50px rgba(40, 39, 34, 0.10);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "SF Mono", "IBM Plex Sans", "PingFang SC", sans-serif;
      color: var(--ink);
      background:
        radial-gradient(circle at top left, rgba(11,110,79,0.12), transparent 28%),
        radial-gradient(circle at top right, rgba(192,108,43,0.11), transparent 24%),
        linear-gradient(180deg, #f8f4ec 0%, var(--bg) 100%);
    }
    .topbar {
      position: sticky;
      top: 0;
      z-index: 20;
      backdrop-filter: blur(14px);
      background: rgba(248,244,236,0.86);
      border-bottom: 1px solid var(--line);
    }
    .topbar-inner {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      padding: 14px 24px;
    }
    .brand {
      min-width: 240px;
    }
    .brand h1 {
      margin: 0;
      font-size: 22px;
      letter-spacing: 0.02em;
    }
    .brand p {
      margin: 4px 0 0;
      color: var(--muted);
      font-size: 13px;
    }
    .menu {
      display: flex;
      align-items: center;
      justify-content: flex-end;
      gap: 14px;
      flex-wrap: wrap;
    }
    .tabs {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
    }
    .tab-btn, .graph-mode-btn {
      border: 1px solid var(--line);
      background: rgba(255,255,255,0.7);
      color: var(--ink);
      border-radius: 999px;
      padding: 9px 14px;
      font-size: 13px;
      cursor: pointer;
      transition: 160ms ease;
    }
    .tab-btn.active, .graph-mode-btn.active {
      background: var(--brand);
      color: #fff;
      border-color: var(--brand);
      box-shadow: 0 10px 24px rgba(11,110,79,0.20);
    }
    .graph-menu {
      display: flex;
      gap: 8px;
      padding-left: 12px;
      border-left: 1px solid var(--line);
    }
    .stats-menu {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      padding-left: 12px;
      border-left: 1px solid var(--line);
    }
    .stat-pill {
      display: inline-flex;
      gap: 6px;
      align-items: center;
      border: 1px solid rgba(29,36,51,0.10);
      background: rgba(255,255,255,0.64);
      border-radius: 999px;
      padding: 7px 11px;
      font-size: 12px;
      color: var(--muted);
      white-space: nowrap;
    }
    .stat-pill strong {
      color: var(--ink);
      font-size: 13px;
    }
    .shell {
      padding: 18px 24px 24px;
      display: grid;
      gap: 18px;
    }
    .card {
      background: var(--panel);
      border: 1px solid rgba(255,255,255,0.7);
      box-shadow: var(--shadow);
      border-radius: 22px;
    }
    .view {
      display: none;
      min-height: 60vh;
    }
    .view.active {
      display: grid;
      animation: fadeIn 220ms ease;
    }
    @keyframes fadeIn {
      from { opacity: 0; transform: translateY(6px); }
      to { opacity: 1; transform: translateY(0); }
    }
    .graph-layout {
      grid-template-columns: 1.4fr 0.8fr;
      gap: 18px;
    }
    .tree-layout {
      grid-template-columns: 1fr;
      gap: 18px;
    }
    #graphCard, #treeCard {
      overflow: hidden;
      min-height: 68vh;
    }
    .scope-panel {
      display: none;
      padding: 12px 14px;
      border-bottom: 1px solid var(--line);
      background: rgba(255,255,255,0.58);
    }
    .scope-panel.active {
      display: block;
    }
    .scope-row {
      display: flex;
      align-items: flex-start;
      gap: 10px;
      margin: 7px 0;
      flex-wrap: wrap;
    }
    .scope-label {
      min-width: 92px;
      color: var(--muted);
      font-size: 12px;
      padding-top: 5px;
    }
    .scope-option {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      font-size: 12px;
      padding: 5px 8px;
      border: 1px solid rgba(29,36,51,0.08);
      border-radius: 999px;
      background: rgba(255,255,255,0.72);
      white-space: nowrap;
    }
    .scope-actions {
      border: 1px solid var(--line);
      background: var(--brand-soft);
      color: var(--brand);
      border-radius: 999px;
      padding: 6px 10px;
      cursor: pointer;
      font-size: 12px;
    }
    .scope-note {
      color: var(--muted);
      font-size: 12px;
      line-height: 1.6;
    }
    #graph {
      height: 68vh;
      width: 100%;
      background:
        linear-gradient(180deg, rgba(255,255,255,0.68), rgba(255,255,255,0.84)),
        radial-gradient(circle at top, rgba(11,110,79,0.08), transparent 34%);
    }
    .panel {
      padding: 20px 22px;
      overflow: auto;
      max-height: 68vh;
    }
    .panel h3, .tree-header h3 {
      margin: 0 0 12px;
      font-size: 18px;
    }
    .muted { color: var(--muted); }
    .kv {
      margin: 0 0 10px;
      line-height: 1.6;
      word-break: break-word;
    }
    .kv strong { color: var(--ink); }
    .tree-header {
      padding: 20px 22px 0;
    }
    .tree-wrap {
      padding: 8px 22px 22px;
      overflow: auto;
      max-height: 70vh;
    }
    details {
      border-left: 1px solid rgba(29,36,51,0.10);
      margin-left: 10px;
      padding-left: 14px;
    }
    details > summary {
      list-style: none;
      cursor: pointer;
      padding: 9px 12px;
      margin: 8px 0;
      border-radius: 12px;
      background: rgba(255,255,255,0.58);
      border: 1px solid rgba(29,36,51,0.08);
      font-weight: 600;
    }
    details > summary::-webkit-details-marker { display: none; }
    .node-tag {
      display: inline-block;
      margin-left: 8px;
      padding: 2px 8px;
      border-radius: 999px;
      background: rgba(11,110,79,0.10);
      color: var(--brand);
      font-size: 11px;
      font-weight: 700;
    }
    .paper-link {
      display: block;
      width: 100%;
      text-align: left;
      border: 0;
      background: rgba(255,255,255,0.72);
      border: 1px solid rgba(29,36,51,0.08);
      border-radius: 12px;
      padding: 10px 12px;
      margin: 8px 0;
      cursor: pointer;
      color: var(--ink);
      font-size: 13px;
      line-height: 1.5;
    }
    .paper-link:hover { border-color: rgba(11,110,79,0.28); transform: translateX(2px); }
    .modal {
      position: fixed;
      inset: 0;
      display: none;
      align-items: center;
      justify-content: center;
      padding: 20px;
      background: rgba(17,24,39,0.42);
      z-index: 40;
    }
    .modal.open { display: flex; }
    .modal-card {
      width: min(860px, 100%);
      max-height: 88vh;
      overflow: auto;
      background: #fffdf9;
      border-radius: 22px;
      box-shadow: 0 24px 80px rgba(16, 24, 40, 0.24);
      padding: 22px 24px;
    }
    .modal-close {
      float: right;
      border: 0;
      border-radius: 999px;
      padding: 8px 12px;
      cursor: pointer;
      background: rgba(29,36,51,0.08);
    }
    .icon-btn {
      width: 38px;
      height: 38px;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fff;
      color: var(--ink);
      cursor: pointer;
    }
    .icon-btn:hover { color: var(--brand); border-color: rgba(11,110,79,0.35); }
    .icon-btn svg { width: 18px; height: 18px; }
    .preview-banner {
      display: none;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 10px 24px;
      background: #fff4dc;
      border-bottom: 1px solid #e6bf75;
      color: #694414;
      font-size: 13px;
    }
    .preview-banner.active { display: flex; }
    .drawer-overlay {
      display: none;
      position: fixed;
      inset: 0;
      z-index: 49;
      background: rgba(17,24,39,0.28);
    }
    .drawer-overlay.open { display: block; }
    .job-drawer {
      position: fixed;
      top: 0;
      right: 0;
      bottom: 0;
      z-index: 50;
      width: min(560px, 100%);
      background: #fff;
      border-left: 1px solid var(--line);
      box-shadow: -16px 0 50px rgba(16,24,40,0.18);
      transform: translateX(100%);
      transition: transform 180ms ease;
      overflow: auto;
      overscroll-behavior: contain;
    }
    .job-drawer.open { transform: translateX(0); }
    .drawer-header {
      position: sticky;
      top: 0;
      z-index: 2;
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 16px 18px;
      background: rgba(255,255,255,0.96);
      border-bottom: 1px solid var(--line);
    }
    .drawer-header h2 { margin: 0; font-size: 17px; }
    .drawer-section { padding: 16px 18px; border-bottom: 1px solid var(--line); }
    .drawer-section h3 { margin: 0 0 12px; font-size: 14px; }
    .form-grid { display: grid; grid-template-columns: 1fr 120px; gap: 10px; }
    .field { display: grid; gap: 6px; margin-bottom: 10px; }
    .field label { color: var(--muted); font-size: 12px; }
    .field input {
      width: 100%;
      min-height: 38px;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 8px 10px;
      background: #fff;
      color: var(--ink);
    }
    .command-btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 7px;
      min-height: 38px;
      border: 1px solid transparent;
      border-radius: 6px;
      padding: 8px 12px;
      background: var(--brand);
      color: #fff;
      cursor: pointer;
      font-size: 13px;
    }
    .command-btn.secondary { background: #fff; color: var(--ink); border-color: var(--line); }
    .command-btn.danger { background: #a53d3d; }
    .command-btn:disabled { opacity: 0.48; cursor: not-allowed; }
    .command-btn svg { width: 16px; height: 16px; }
    .job-list { display: grid; gap: 6px; }
    .job-row {
      width: 100%;
      display: grid;
      grid-template-columns: 104px 1fr auto;
      gap: 10px;
      align-items: center;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 9px 10px;
      background: #fff;
      color: var(--ink);
      cursor: pointer;
      text-align: left;
    }
    .job-row.active { border-color: var(--brand); background: #f2faf7; }
    .job-id { font-family: ui-monospace, monospace; font-size: 11px; }
    .status-badge {
      display: inline-flex;
      padding: 3px 7px;
      border-radius: 999px;
      background: #edf1f5;
      color: #42526a;
      font-size: 11px;
      white-space: nowrap;
    }
    .status-badge.running, .status-badge.staging, .status-badge.validating_result { background: #e5f0ff; color: #245a91; }
    .status-badge.awaiting_approval { background: #fff1d6; color: #7a4d00; }
    .status-badge.published { background: #ddf3e9; color: #0b6e4f; }
    .status-badge.failed, .status-badge.cancelled, .status-badge.rejected { background: #fde5e5; color: #8b2f2f; }
    .job-summary { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin: 10px 0; }
    .metric { border: 1px solid var(--line); border-radius: 6px; padding: 9px; }
    .metric span { display: block; color: var(--muted); font-size: 11px; }
    .metric strong { display: block; margin-top: 4px; font-size: 16px; }
    .performance-stages { display: grid; gap: 5px; margin: 10px 0; }
    .performance-stage {
      display: grid;
      grid-template-columns: minmax(150px, 1fr) auto auto;
      gap: 8px;
      padding: 7px 0;
      border-bottom: 1px solid var(--line);
      font-size: 11px;
    }
    .performance-stage span:first-child { min-width: 0; overflow-wrap: anywhere; }
    .performance-stage span:not(:first-child) { color: var(--muted); text-align: right; }
    .timing-note { display: block; margin-top: 3px; color: var(--muted); font-size: 10px; }
    .timing-details { padding: 7px 0; border-bottom: 1px solid var(--line); font-size: 11px; }
    .timing-details summary { cursor: pointer; color: var(--text); font-weight: 600; }
    .timing-list { display: grid; gap: 5px; margin-top: 7px; color: var(--muted); }
    .timing-list div { display: flex; justify-content: space-between; gap: 10px; }
    .timing-list span:first-child { min-width: 0; overflow-wrap: anywhere; }
    .timing-list span:last-child { flex: none; text-align: right; }
    .job-actions { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 12px; }
    .job-log {
      max-height: 220px;
      overflow: auto;
      padding: 10px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #151b26;
      color: #d7e0ea;
      font: 11px/1.55 ui-monospace, monospace;
      white-space: pre-wrap;
      word-break: break-word;
    }
    .inline-error { color: #9a3030; font-size: 12px; margin-top: 8px; }
    .inline-success { color: var(--brand); font-size: 12px; margin-top: 8px; }
    a { color: var(--brand); text-decoration: none; }
    a:hover { text-decoration: underline; }
    @media (max-width: 980px) {
      .topbar-inner, .menu { align-items: flex-start; flex-direction: column; }
      .graph-menu, .stats-menu { padding-left: 0; border-left: 0; }
      .graph-layout { grid-template-columns: 1fr; }
      #graph, .panel { max-height: none; height: 54vh; }
      .form-grid { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <div class="topbar">
    <div class="topbar-inner">
      <div class="brand">
        <h1>AcademicMap</h1>
        <p>论文分类、知识图谱与方法关联分析</p>
      </div>
      <div class="menu">
        <div class="tabs">
          <button class="tab-btn active" data-view="graphView">图谱分析</button>
          <button class="tab-btn" data-view="treeView">分类树</button>
        </div>
        <div class="graph-menu">
          <button class="graph-mode-btn active" data-graph="taxonomy">分类图谱</button>
          <button class="graph-mode-btn" data-graph="method">方法关联图</button>
          <button class="graph-mode-btn" data-graph="entity">实体关系图谱</button>
        </div>
        <div class="stats-menu">
          <span class="stat-pill">论文 <strong id="paperCount">-</strong></span>
          <span class="stat-pill">主题 <strong id="themeCount">-</strong></span>
          <span class="stat-pill">节点/边 <strong id="graphSize">-</strong></span>
        </div>
        <button class="icon-btn" id="incrementalOpen" title="增量更新" aria-label="增量更新"><i data-lucide="upload-cloud"></i></button>
      </div>
    </div>
  </div>

  <div class="preview-banner" id="previewBanner">
    <span id="previewLabel">正在预览候选图谱</span>
    <button class="command-btn secondary" id="exitPreview"><i data-lucide="undo-2"></i>返回正式图谱</button>
  </div>

  <div class="shell">
    <section id="graphView" class="view graph-layout active">
      <div id="graphCard" class="card">
        <div id="scopePanel" class="scope-panel"></div>
        <div id="graph"></div>
      </div>
      <aside class="card panel" id="graphPanel">
        <h3>节点详情</h3>
        <p class="muted">点击图谱节点查看分类信息、论文内容和横向关系。</p>
      </aside>
    </section>

    <section id="treeView" class="view tree-layout">
      <div id="treeCard" class="card">
        <div class="tree-header">
          <h3>论文分类结果树状图</h3>
          <p class="muted">层级为：研究主题 -> 研究领域 -> 方法簇 -> 具体设计 -> 论文。点击论文标题可查看摘要和链接。</p>
        </div>
        <div class="tree-wrap" id="treeContainer"></div>
      </div>
    </section>
  </div>

  <div class="modal" id="paperModal">
    <div class="modal-card">
      <button class="modal-close" id="modalClose">关闭</button>
      <div id="modalBody"></div>
    </div>
  </div>

  <div class="drawer-overlay" id="drawerOverlay"></div>
  <aside class="job-drawer" id="jobDrawer" aria-label="增量更新任务">
    <div class="drawer-header">
      <div><h2>增量更新</h2><div class="muted" style="font-size:12px;margin-top:3px">上传、计算、预览并确认发布</div></div>
      <button class="icon-btn" id="incrementalClose" title="关闭" aria-label="关闭"><i data-lucide="x"></i></button>
    </div>
    <section class="drawer-section">
      <h3>管理员身份</h3>
      <div class="field">
        <label for="adminToken">管理口令（仅保存在当前浏览器会话）</label>
        <input id="adminToken" type="password" autocomplete="off" placeholder="ACADEMICMAP_ADMIN_TOKEN" />
      </div>
    </section>
    <section class="drawer-section">
      <h3>创建增量任务</h3>
      <form id="uploadForm">
        <div class="form-grid">
          <div class="field">
            <label for="paperFiles">论文文件（TXT / JSON，可多选）</label>
            <input id="paperFiles" name="files" type="file" accept=".txt,.json" multiple required />
          </div>
          <div class="field">
            <label for="defaultYear">默认年份</label>
            <input id="defaultYear" name="default_year" type="number" min="1900" max="2100" />
          </div>
        </div>
        <button class="command-btn" type="submit" id="uploadSubmit"><i data-lucide="play"></i>校验并排队</button>
        <div id="uploadMessage"></div>
      </form>
    </section>
    <section class="drawer-section">
      <h3>最近任务</h3>
      <div class="job-list" id="jobList"><div class="muted">输入管理口令后加载任务。</div></div>
    </section>
    <section class="drawer-section" id="jobDetail">
      <h3>任务详情</h3>
      <div class="muted">选择一个任务查看进度、质量报告和操作。</div>
    </section>
  </aside>

  <script>
    const tabs = Array.from(document.querySelectorAll('.tab-btn'));
    const views = Array.from(document.querySelectorAll('.view'));
    const graphPanel = document.getElementById('graphPanel');
    const scopePanel = document.getElementById('scopePanel');
    const treeContainer = document.getElementById('treeContainer');
    const modal = document.getElementById('paperModal');
    const modalBody = document.getElementById('modalBody');
    const modalClose = document.getElementById('modalClose');
    const incrementalOpen = document.getElementById('incrementalOpen');
    const incrementalClose = document.getElementById('incrementalClose');
    const drawerOverlay = document.getElementById('drawerOverlay');
    const jobDrawer = document.getElementById('jobDrawer');
    const adminTokenInput = document.getElementById('adminToken');
    const uploadForm = document.getElementById('uploadForm');
    const uploadSubmit = document.getElementById('uploadSubmit');
    const uploadMessage = document.getElementById('uploadMessage');
    const jobList = document.getElementById('jobList');
    const jobDetail = document.getElementById('jobDetail');
    const previewBanner = document.getElementById('previewBanner');
    const previewLabel = document.getElementById('previewLabel');
    const exitPreview = document.getElementById('exitPreview');
    const defaultYearInput = document.getElementById('defaultYear');
    let network = null;
    let graphNodeMeta = {};
    let graphEdgeMeta = {};
    let graphPayloads = {};
    let rawGraphPayloads = {};
    let bundleIndexes = {};
    let selectedScopes = { top_themes: new Set(), method_families: new Set() };
    let showIsolatedEntityNodes = false;
    let activeGraphKey = 'taxonomy';
    let selectedJobId = '';
    let jobPollTimer = null;
    let previewJobId = '';
    let selectedJobStatus = '';
    adminTokenInput.value = sessionStorage.getItem('academicMapAdminToken') || '';
    defaultYearInput.value = new Date().getFullYear();

    function esc(s) {
      return String(s ?? '')
        .replaceAll('&', '&amp;')
        .replaceAll('<', '&lt;')
        .replaceAll('>', '&gt;')
        .replaceAll('"', '&quot;')
        .replaceAll("'", '&#39;');
    }

    function setActiveView(viewId) {
      views.forEach(view => view.classList.toggle('active', view.id === viewId));
      tabs.forEach(btn => btn.classList.toggle('active', btn.dataset.view === viewId));
      if (network && viewId === 'graphView') {
        setTimeout(() => network.fit({ animation: { duration: 300 } }), 60);
      }
    }

    tabs.forEach(btn => btn.addEventListener('click', () => setActiveView(btn.dataset.view)));
    Array.from(document.querySelectorAll('.graph-mode-btn')).forEach(btn => {
      btn.addEventListener('click', () => setActiveGraph(btn.dataset.graph));
    });
    modalClose.addEventListener('click', () => modal.classList.remove('open'));
    modal.addEventListener('click', (event) => {
      if (event.target === modal) modal.classList.remove('open');
    });

    function setDrawerOpen(open) {
      jobDrawer.classList.toggle('open', open);
      drawerOverlay.classList.toggle('open', open);
      if (open) {
        refreshJobs();
        startJobPolling();
      } else if (!['awaiting_approval', 'publishing'].includes(selectedJobStatus)) {
        stopJobPolling();
      }
    }

    incrementalOpen.addEventListener('click', () => setDrawerOpen(true));
    incrementalClose.addEventListener('click', () => setDrawerOpen(false));
    drawerOverlay.addEventListener('click', () => setDrawerOpen(false));
    adminTokenInput.addEventListener('change', () => {
      sessionStorage.setItem('academicMapAdminToken', adminTokenInput.value);
      refreshJobs();
    });

    async function adminFetch(url, options = {}) {
      const token = adminTokenInput.value || sessionStorage.getItem('academicMapAdminToken') || '';
      const headers = new Headers(options.headers || {});
      headers.set('X-Admin-Token', token);
      const response = await fetch(url, { ...options, headers });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(payload.error || `请求失败 (${response.status})`);
      return payload;
    }

    const statusLabels = {
      queued: '排队中', validating: '校验中', staging: '准备版本', running: '计算中',
      validating_result: '结果质检', awaiting_approval: '等待确认', publishing: '发布中',
      published: '已发布', failed: '失败', cancelling: '取消中', cancelled: '已取消', rejected: '已拒绝'
    };

    function formatTime(value) {
      if (!value) return '';
      const date = new Date(value);
      return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
    }

    function formatDuration(value) {
      const seconds = Math.max(0, Number(value || 0));
      if (seconds < 60) return `${seconds.toFixed(1)} 秒`;
      const minutes = Math.floor(seconds / 60);
      const remaining = Math.round(seconds % 60);
      return `${minutes} 分 ${remaining} 秒`;
    }

    function renderJobs(jobs) {
      if (!jobs.length) {
        jobList.innerHTML = '<div class="muted">暂无增量任务。</div>';
        return;
      }
      jobList.innerHTML = jobs.map(job => `
        <button class="job-row ${selectedJobId === job.id ? 'active' : ''}" data-job-id="${esc(job.id)}">
          <span class="job-id">${esc(job.id.slice(0, 10))}</span>
          <span><strong>${esc((job.validation?.new_paper_count ?? 0) + ' 篇新论文')}</strong><br><span class="muted" style="font-size:11px">${esc(formatTime(job.created_at))}</span></span>
          <span class="status-badge ${esc(job.status)}">${esc(statusLabels[job.status] || job.status)}</span>
        </button>`).join('');
      Array.from(jobList.querySelectorAll('[data-job-id]')).forEach(button => {
        button.addEventListener('click', () => selectJob(button.dataset.jobId));
      });
    }

    async function refreshJobs() {
      if (!adminTokenInput.value) {
        jobList.innerHTML = '<div class="muted">请输入管理口令。</div>';
        return;
      }
      try {
        const payload = await adminFetch('/api/incremental/jobs');
        renderJobs(payload.jobs || []);
        if (selectedJobId) await loadJobDetail(selectedJobId, false);
      } catch (error) {
        jobList.innerHTML = `<div class="inline-error">${esc(error.message)}</div>`;
      }
    }

    function metric(label, value, delta = null) {
      const deltaText = delta === null ? '' : ` <span>${delta >= 0 ? '+' : ''}${esc(delta)}</span>`;
      return `<div class="metric"><span>${esc(label)}</span><strong>${esc(value)}${deltaText}</strong></div>`;
    }

    function renderJobDetail(job) {
      const validation = job.validation || {};
      const report = job.report || {};
      const candidate = report.candidate || {};
      const delta = report.delta || {};
      const active = ['queued','validating','staging','running','validating_result','cancelling'].includes(job.status);
      const canPreview = ['awaiting_approval','publishing','published'].includes(job.status);
      const canRetry = ['failed','cancelled','rejected'].includes(job.status);
      const quality = report.quality_gates || {};
      const performance = job.performance || report.performance || {};
      const performanceTotals = performance.totals || {};
      const performanceStages = performance.stages || [];
      const timing = performance.timing || {};
      const timingSummary = timing.stage_summary || {};
      const timingStages = Object.values(timingSummary).sort(
        (left, right) => Number(right.total_seconds || 0) - Number(left.total_seconds || 0)
      );
      const timingDetails = Object.values(timing.detail_summary || {}).sort(
        (left, right) => Number(right.total_seconds || 0) - Number(left.total_seconds || 0)
      );
      const slowestPapers = timing.slowest_papers || [];
      const slowestThemes = timing.slowest_themes || [];
      const kvTiming = timing.kv_cache_detail || {};
      const constraints = report.constraints || {};
      const constraintCandidate = constraints.candidate || {};
      const constraintDelta = constraints.delta || {};
      const constraintValidation = constraints.validation || {};
      const edc = constraints.edc || {};
      const community = constraints.community || {};
      const finalCommunities = community.final?.communities || [];
      const schemaObservations = constraints.schema_observations || {};
      const structureAudit = constraints.structure_audit || {};
      const reviewQueue = constraints.review_queue || {};
      const relationNormalization = constraints.relation_normalization || {};
      const candidateDiscovery = constraints.candidate_discovery || {};
      const constraintIncremental = constraints.incremental || {};
      const communityRouting = constraints.community_routing || {};
      const quarantinedRelations = constraints.quarantine || [];
      const hasConstrainedPreview = Boolean(constraints.executed && constraints.candidate_unified_bundle);
      jobDetail.innerHTML = `
        <h3>任务 ${esc(job.id.slice(0, 12))}</h3>
        <div class="kv"><strong>状态：</strong><span class="status-badge ${esc(job.status)}">${esc(statusLabels[job.status] || job.status)}</span></div>
        <div class="kv"><strong>阶段：</strong>${esc(job.phase || '-')}</div>
        ${job.queue_position ? `<div class="kv"><strong>队列位置：</strong>${esc(job.queue_position)}</div>` : ''}
        <div class="kv"><strong>上传校验：</strong>${esc(validation.new_paper_count || 0)} 篇新增，${esc(validation.skipped_paper_count || 0)} 篇跳过</div>
        ${Object.keys(candidate).length ? `<div class="job-summary">
          ${metric('论文', candidate.papers || 0, delta.papers)}
          ${metric('主题', candidate.themes || 0, delta.themes)}
          ${metric('实体', candidate.entities || 0, delta.entities)}
          ${metric('关系', candidate.relationships || 0, delta.relationships)}
          ${metric('孤立实体', candidate.orphan_entities || 0, delta.orphan_entities)}
          ${metric('拒绝关系', candidate.rejected_relationships || 0, delta.rejected_relationships)}
        </div>` : ''}
        ${Object.keys(quality).length ? `<div class="kv"><strong>质量门禁：</strong>${Object.entries(quality).map(([key,value]) => `${esc(key)}=${esc(value)}`).join(' · ')}</div>` : ''}
        ${constraints.executed ? `<h3 style="margin-top:16px">约束候选图</h3>
        <div class="kv"><strong>模式：</strong>${esc(constraints.mode || '-')} · Profile ${esc(constraints.pipeline_profile || performance.config?.pipeline_profile || '-')} · Schema ${esc(String(constraints.schema_version || '').slice(0, 12))}</div>
        <div class="job-summary">
          ${metric('实体', constraintCandidate.entities || 0, constraintDelta.entities)}
          ${metric('关系', constraintCandidate.relationships || 0, constraintDelta.relationships)}
          ${metric('隔离关系', constraintValidation.quarantined_relation_count || 0)}
          ${metric('同义分歧', constraints.synonym_differences?.difference_count || 0)}
          ${metric('模糊实体簇', edc.ambiguous_clusters?.length || 0)}
          ${metric('待人工审核', reviewQueue.count || 0)}
          ${metric('规则直接解决', edc.rule_resolved_count || 0)}
          ${metric('LLM 复核', edc.llm_request_count || 0)}
          ${metric('LLM 避免率', `${Math.round((edc.llm_avoidance_rate || 0) * 100)}%`)}
          ${metric('关系别名映射', relationNormalization.alias_mapped || 0)}
          ${metric('结构软告警', structureAudit.warning_count || community.anomaly_count || 0)}
          ${metric('Schema 观察', schemaObservations.qualified_count || 0)}
          ${metric('档案候选对', candidateDiscovery.profile_candidate_pair_count || 0)}
          ${metric('名称候选对', candidateDiscovery.name_candidate_pair_count || 0)}
          ${metric('双通道重合', candidateDiscovery.overlap_pair_count || 0)}
          ${metric('去重后候选', candidateDiscovery.candidate_pair_count || candidateDiscovery.unique_candidate_pair_count || 0)}
          ${metric('社区路由', communityRouting.community_routed_count || 0)}
          ${metric('全局兜底', candidateDiscovery.global_fallback_count || 0)}
          ${metric('Registry 直接命中', candidateDiscovery.exact_registry_identity_count || communityRouting.exact_registry_identity_count || 0)}
        </div>
        <div class="kv"><strong>候选策略：</strong>${esc(candidateDiscovery.strategy || '-')} · Leiden 仅审计，不参与合并裁决</div>
        ${constraintIncremental.requested ? `<div class="kv"><strong>增量解析：</strong>${constraintIncremental.executed ? '社区优先，必要时全局兜底' : '完整重建'}${constraintIncremental.fallback_reasons?.length ? ` · ${esc(constraintIncremental.fallback_reasons.join(', '))}` : ''}</div>` : ''}
        ${communityRouting.routes?.length ? `<details><summary>新实体社区路由</summary><div class="performance-stages">${communityRouting.routes.slice(0, 20).map(item => `<div class="performance-stage"><span>${esc(item.name || item.profile_key || '')}</span><span>${esc((item.selected_communities || []).join(', ') || 'global')}</span><span>${esc((item.community_scores || []).map(score => `${score.community_id}:${score.votes}`).join(' · ') || item.resolution || '')}</span></div>`).join('')}</div></details>` : ''}
        ${finalCommunities.length ? `<details><summary>更新后的 Leiden 社区</summary><div class="performance-stages">${finalCommunities.slice(0, 20).map(item => `<div class="performance-stage"><span>${esc(item.community_id || '')} · ${esc(item.size || 0)} 个实体</span><span>${esc(Object.entries(item.top_theme_distribution || {}).map(([theme,count]) => `${theme}:${count}`).join(' · ') || '-')}</span><span>${esc((item.representative_entities || []).map(entity => entity.name).join(', ') || '-')}</span></div>`).join('')}</div></details>` : ''}
        ${quarantinedRelations.length ? `<details><summary>关系隔离与证据位置</summary><div class="performance-stages">${quarantinedRelations.slice(0, 10).map(item => {
          const original = item.original || item;
          const locations = original.evidence_locations || item.evidence_locations || [];
          const reasons = item.failed_rules || [item.reason || 'unknown'];
          return `<div class="performance-stage"><span>${esc(original.source || item.source || '')} · ${esc(original.relation || item.relation || '')} · ${esc(original.target || item.target || '')}</span><span>${esc(reasons.join(', '))}</span><span>${esc(locations.map(location => `${location.field}#${location.sentence_index}:${location.start_char}-${location.end_char}`).join(' · ') || '无可回指位置')}</span></div>`;
        }).join('')}</div></details>` : ''}
        ${reviewQueue.items?.length ? `<details><summary>待审核实体对</summary><div class="performance-stages">${reviewQueue.items.slice(0, 10).map(item => `<div class="performance-stage"><span>${esc(item.left || item.canonical || '')} · ${esc(item.right || item.member || '')}</span><span>${esc(item.decision || item.reason || 'AMBIGUOUS')}</span><span>${esc((item.candidate_sources || []).join(', '))}</span></div>`).join('')}</div></details>` : ''}
        <div class="kv"><strong>约束门禁：</strong>${Object.entries(constraints.quality_gates || {}).map(([key,value]) => `${esc(key)}=${esc(value)}`).join(' · ')}</div>` : ''}
        ${Object.keys(performance).length ? `<h3 style="margin-top:16px">运行性能</h3>
        <div class="job-summary">
          ${metric('任务统计总耗时', formatDuration(performance.elapsed_seconds || 0))}
          ${Object.keys(timing).length ? metric('主流程真实耗时', formatDuration(timing.pipeline_elapsed_seconds || 0)) : ''}
          ${Object.keys(timing).length ? metric('未单独归类', formatDuration(timing.untracked_seconds || 0)) : ''}
          ${metric('实际请求', performanceTotals.http_attempts || 0)}
          ${metric('缓存命中', performanceTotals.cache_hits || 0)}
          ${metric('重试', performanceTotals.retries || 0)}
          ${metric('总 Token', performanceTotals.total_tokens || 0)}
          ${metric('请求失败', performanceTotals.failures || 0)}
        </div>
        ${timingStages.length ? `<h3 style="margin-top:16px">主阶段计时</h3>
        <div class="performance-stages">${timingStages.map(stage => `
          <div class="performance-stage">
            <span>${esc(stage.display_name || '')}
              ${Object.prototype.hasOwnProperty.call(stage, 'paper_work_seconds') ? `<small class="timing-note">论文工作量合计 ${esc(formatDuration(stage.paper_work_seconds || 0))} · 有效并行度 ${esc(Number(stage.effective_parallelism || 0).toFixed(2))}</small>` : ''}
            </span>
            <span>${esc(formatDuration(stage.total_seconds || 0))}</span>
            <span>${esc(Number(stage.percentage_of_pipeline || 0).toFixed(2))}% · ${esc(stage.count || 0)} 次</span>
          </div>`).join('')}</div>` : ''}
        ${timingDetails.length ? `<details class="timing-details"><summary>约束流程子阶段</summary><div class="timing-list">${timingDetails.map(stage => `
          <div><span>${esc(stage.display_name || '')}</span><span>${esc(formatDuration(stage.total_seconds || 0))} · ${esc(stage.count || 0)} 次</span></div>`).join('')}</div></details>` : ''}
        ${Number(kvTiming.calls || 0) ? `<details class="timing-details">
          <summary>KV Cache 清理明细 · ${esc(kvTiming.calls || 0)} 次 · ${esc(formatDuration(kvTiming.total_seconds || 0))}</summary>
          <div class="timing-list">${Object.entries(kvTiming.by_context || {}).map(([context, detail]) => `
            <div><span>${esc(context)}</span><span>${esc(detail.calls || 0)} 次 · ${esc(formatDuration(detail.total_seconds || 0))} · 占父阶段 ${esc(Number(detail.percentage_of_parent_time || 0).toFixed(2))}%</span></div>`).join('')}</div>
        </details>` : ''}
        ${slowestPapers.length ? `<details class="timing-details"><summary>耗时最长的论文</summary><div class="timing-list">${slowestPapers.map((record, index) => `
          <div><span>${esc(index + 1)}. ${esc(record.metadata?.title || record.metadata?.paper_id || '-')} · ${esc(record.metadata?.theme || '-')}</span><span>${esc(formatDuration(record.elapsed_seconds || 0))}</span></div>`).join('')}</div></details>` : ''}
        ${slowestThemes.length ? `<details class="timing-details"><summary>耗时最长的主题同义词阶段</summary><div class="timing-list">${slowestThemes.map((record, index) => `
          <div><span>${esc(index + 1)}. ${esc(record.metadata?.theme || '-')}</span><span>${esc(formatDuration(record.elapsed_seconds || 0))}</span></div>`).join('')}</div></details>` : ''}
        <h3 style="margin-top:16px">请求与 Token 阶段</h3>
        <div class="performance-stages">${performanceStages.map(stage => `
          <div class="performance-stage">
            <span>${esc(stage.name)}${stage.scope ? ` · ${esc(stage.scope)}` : ''}</span>
            <span>${esc(Number(stage.elapsed_seconds || 0).toFixed(1))} 秒</span>
            <span>${esc(stage.counters?.total_tokens || 0)} tokens</span>
          </div>`).join('')}</div>` : ''}
        ${job.error ? `<div class="inline-error">${esc(job.error)}</div>` : ''}
        <div class="job-actions">
          ${active ? '<button class="command-btn danger" data-job-action="cancel"><i data-lucide="square"></i>取消</button>' : ''}
          ${canPreview ? '<button class="command-btn secondary" data-job-action="preview-baseline"><i data-lucide="eye"></i>预览原流程</button>' : ''}
          ${canPreview && hasConstrainedPreview ? '<button class="command-btn secondary" data-job-action="preview-constrained"><i data-lucide="scan-search"></i>预览约束候选</button>' : ''}
          ${job.status === 'awaiting_approval' ? '<button class="command-btn secondary" data-job-action="publish-baseline"><i data-lucide="check"></i>发布原流程图</button>' : ''}
          ${job.status === 'awaiting_approval' && hasConstrainedPreview ? '<button class="command-btn" data-job-action="publish-constrained"><i data-lucide="badge-check"></i>发布约束候选图</button>' : ''}
          ${job.status === 'awaiting_approval' ? '<button class="command-btn danger" data-job-action="reject"><i data-lucide="x"></i>拒绝</button>' : ''}
          ${canRetry ? '<button class="command-btn secondary" data-job-action="retry"><i data-lucide="refresh-cw"></i>重试</button>' : ''}
        </div>
        <h3 style="margin-top:16px">运行日志</h3>
        <div class="job-log">${esc(job.log_tail || '尚无日志。')}</div>`;
      Array.from(jobDetail.querySelectorAll('[data-job-action]')).forEach(button => {
        button.addEventListener('click', () => handleJobAction(job.id, button.dataset.jobAction));
      });
      window.lucide?.createIcons();
    }

    async function selectJob(jobId) {
      selectedJobId = jobId;
      await refreshJobs();
    }

    async function loadJobDetail(jobId, showErrors = true) {
      try {
        const job = await adminFetch(`/api/incremental/jobs/${encodeURIComponent(jobId)}`);
        const previousStatus = selectedJobStatus;
        selectedJobStatus = job.status;
        renderJobDetail(job);
        if (job.status === 'published' && previousStatus && previousStatus !== 'published') {
          previewJobId = '';
          previewBanner.classList.remove('active');
          await loadResults();
        }
        if (['published','failed','cancelled','rejected'].includes(job.status)
            && !jobDrawer.classList.contains('open')) {
          stopJobPolling();
        }
      } catch (error) {
        if (showErrors) jobDetail.innerHTML = `<h3>任务详情</h3><div class="inline-error">${esc(error.message)}</div>`;
      }
    }

    async function handleJobAction(jobId, action) {
      try {
        if (action === 'preview-baseline' || action === 'preview-constrained') {
          const view = action === 'preview-constrained' ? 'constrained' : 'baseline';
          const payload = await adminFetch(`/api/incremental/jobs/${encodeURIComponent(jobId)}/preview?view=${view}`);
          applyPayload(payload);
          previewJobId = jobId;
          previewLabel.textContent = view === 'constrained'
            ? `正在预览约束候选图 ${jobId.slice(0, 12)}，正式图谱尚未改变`
            : `正在预览原流程候选图 ${jobId.slice(0, 12)}，正式图谱尚未改变`;
          previewBanner.classList.add('active');
          setDrawerOpen(false);
          return;
        }
        if (action === 'publish-baseline' || action === 'publish-constrained') {
          const view = action === 'publish-constrained' ? 'constrained' : 'baseline';
          await adminFetch(`/api/incremental/jobs/${encodeURIComponent(jobId)}/publish`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ view }),
          });
        } else if (['reject','cancel'].includes(action)) {
          await adminFetch(`/api/incremental/jobs/${encodeURIComponent(jobId)}/${action}`, { method: 'POST' });
        } else if (action === 'retry') {
          const created = await adminFetch(`/api/incremental/jobs/${encodeURIComponent(jobId)}/retry`, { method: 'POST' });
          selectedJobId = created.id;
        }
        await refreshJobs();
      } catch (error) {
        jobDetail.insertAdjacentHTML('afterbegin', `<div class="inline-error">${esc(error.message)}</div>`);
      }
    }

    uploadForm.addEventListener('submit', async event => {
      event.preventDefault();
      sessionStorage.setItem('academicMapAdminToken', adminTokenInput.value);
      uploadSubmit.disabled = true;
      uploadMessage.innerHTML = '<div class="muted" style="font-size:12px;margin-top:8px">正在上传并校验...</div>';
      try {
        const form = new FormData(uploadForm);
        const created = await adminFetch('/api/incremental/jobs', { method: 'POST', body: form });
        selectedJobId = created.id;
        uploadMessage.innerHTML = `<div class="inline-success">任务已进入队列：${esc(created.id.slice(0, 12))}</div>`;
        document.getElementById('paperFiles').value = '';
        await refreshJobs();
      } catch (error) {
        uploadMessage.innerHTML = `<div class="inline-error">${esc(error.message)}</div>`;
      } finally {
        uploadSubmit.disabled = false;
      }
    });

    exitPreview.addEventListener('click', async () => {
      previewJobId = '';
      previewBanner.classList.remove('active');
      await loadResults();
    });

    function startJobPolling() {
      stopJobPolling();
      jobPollTimer = setInterval(refreshJobs, 3000);
    }

    function stopJobPolling() {
      if (jobPollTimer) clearInterval(jobPollTimer);
      jobPollTimer = null;
    }

    function activeGraph() {
      return graphPayloads[activeGraphKey] || { nodes: [], edges: [] };
    }

    function setIntersection(left, right) {
      return new Set([...left].filter(item => right.has(item)));
    }

    function selectedPaperSet() {
      const scopes = [];
      if (selectedScopes.top_themes.size) {
        const papers = new Set();
        selectedScopes.top_themes.forEach(theme => {
          (bundleIndexes.papers_by_top_theme?.[theme] || []).forEach(id => papers.add(id));
        });
        scopes.push(papers);
      }
      if (selectedScopes.method_families.size) {
        const papers = new Set();
        selectedScopes.method_families.forEach(family => {
          (bundleIndexes.papers_by_method_family?.[family] || []).forEach(id => papers.add(id));
        });
        scopes.push(papers);
      }
      if (!scopes.length) return null;
      return scopes.reduce((acc, item) => setIntersection(acc, item));
    }

    function edgeMatchesScope(edge, paperSet) {
      if (!paperSet) return true;
      const ids = edge.meta?.paper_ids || [];
      return ids.some(id => paperSet.has(id));
    }

    function nodeMatchesScope(node, paperSet, keptEdges) {
      if (!paperSet) return true;
      const ids = node.meta?.paper_ids || [];
      if (ids.some(id => paperSet.has(id))) return true;
      return keptEdges.some(edge => edge.from === node.id || edge.to === node.id);
    }

    function currentRawEntityGraph() {
      return showIsolatedEntityNodes
        ? (rawGraphPayloads.entityFull || rawGraphPayloads.entityConnected || { nodes: [], edges: [] })
        : (rawGraphPayloads.entityConnected || rawGraphPayloads.entity || { nodes: [], edges: [] });
    }

    function filteredEntityGraph() {
      const raw = currentRawEntityGraph();
      const paperSet = selectedPaperSet();
      const edges = (raw.edges || []).filter(edge => edgeMatchesScope(edge, paperSet));
      const nodes = (raw.nodes || []).filter(node => nodeMatchesScope(node, paperSet, edges));
      return { nodes, edges };
    }

    function refreshEntityGraph() {
      graphPayloads.entity = filteredEntityGraph();
      if (activeGraphKey === 'entity') {
        renderGraph(graphPayloads.entity);
        renderGraphIntro();
        document.getElementById('graphSize').textContent = `${graphPayloads.entity.nodes.length} / ${graphPayloads.entity.edges.length}`;
      }
    }

    function toggleScope(kind, value, checked) {
      if (checked) {
        selectedScopes[kind].add(value);
      } else {
        selectedScopes[kind].delete(value);
      }
      refreshEntityGraph();
    }

    function addScopeValue(kind, value) {
      if (!value) return;
      selectedScopes[kind].add(value);
      setActiveGraph('entity');
    }

    function toggleIsolatedEntityNodes(checked) {
      showIsolatedEntityNodes = checked;
      refreshEntityGraph();
      renderScopeControls();
    }

    function appendScopeAction(kind, value, label) {
      if (!value || !bundleIndexes || activeGraphKey === 'entity') return;
      const wrapper = document.createElement('div');
      wrapper.className = 'kv';
      const button = document.createElement('button');
      button.className = 'scope-actions';
      button.textContent = label;
      button.addEventListener('click', () => addScopeValue(kind, value));
      wrapper.appendChild(button);
      graphPanel.appendChild(wrapper);
    }

    function renderScopeControls() {
      if (activeGraphKey !== 'entity') {
        scopePanel.classList.remove('active');
        scopePanel.innerHTML = '';
        return;
      }
      const topThemes = Object.keys(bundleIndexes.papers_by_top_theme || {}).sort();
      const methodFamilies = Object.keys(bundleIndexes.papers_by_method_family || {}).sort();
      const option = (kind, value) => `
        <label class="scope-option">
          <input type="checkbox" data-scope-kind="${kind}" data-scope-value="${esc(value)}" ${selectedScopes[kind].has(value) ? 'checked' : ''}/>
          ${esc(value)}
        </label>`;
      const fullCount = (rawGraphPayloads.entityFull?.nodes || []).length;
      const connectedCount = (rawGraphPayloads.entityConnected?.nodes || rawGraphPayloads.entity?.nodes || []).length;
      const isolatedCount = Math.max(fullCount - connectedCount, 0);
      scopePanel.innerHTML = `
        <div class="scope-row">
          <div class="scope-label">Entity view</div>
          <label class="scope-option">
            <input type="checkbox" id="toggleIsolatedEntities" ${showIsolatedEntityNodes ? 'checked' : ''}/>
            显示孤立节点
          </label>
          <span class="scope-note">${isolatedCount} 个孤立节点可显示</span>
        </div>
        <div class="scope-row">
          <div class="scope-label">Top theme</div>
          ${topThemes.map(value => option('top_themes', value)).join('') || '<span class="muted">暂无</span>'}
        </div>
        <div class="scope-row">
          <div class="scope-label">Method family</div>
          ${methodFamilies.map(value => option('method_families', value)).join('') || '<span class="muted">暂无</span>'}
        </div>
        <div class="scope-row">
          <button class="scope-actions" id="clearScopes">清空筛选</button>
        </div>`;
      scopePanel.classList.add('active');
      Array.from(scopePanel.querySelectorAll('input[type="checkbox"]')).forEach(input => {
        if (input.id === 'toggleIsolatedEntities') return;
        input.addEventListener('change', () => toggleScope(input.dataset.scopeKind, input.dataset.scopeValue, input.checked));
      });
      document.getElementById('toggleIsolatedEntities')?.addEventListener('change', event => {
        toggleIsolatedEntityNodes(event.target.checked);
      });
      document.getElementById('clearScopes').addEventListener('click', () => {
        selectedScopes = { top_themes: new Set(), method_families: new Set() };
        renderScopeControls();
        refreshEntityGraph();
      });
    }

    function setActiveGraph(graphKey) {
      activeGraphKey = graphKey;
      Array.from(document.querySelectorAll('.graph-mode-btn')).forEach(btn => {
        btn.classList.toggle('active', btn.dataset.graph === graphKey);
      });
      renderScopeControls();
      if (graphKey === 'entity') refreshEntityGraph();
      renderGraph(activeGraph());
      renderGraphIntro();
      document.getElementById('graphSize').textContent = `${(activeGraph().nodes || []).length} / ${(activeGraph().edges || []).length}`;
    }

    function renderSummary(payload, graph) {
      const meta = payload.meta || {};
      const paperCount = meta.paper_count ?? meta.academic_meta?.paper_count
        ?? (payload.records || payload.papers || []).length;
      const themeCount = meta.theme_count ?? meta.academic_meta?.theme_count
        ?? (payload.taxonomy_tree?.children || []).length;
      document.getElementById('paperCount').textContent = paperCount;
      document.getElementById('themeCount').textContent = themeCount;
      document.getElementById('graphSize').textContent = `${(graph.nodes || []).length} / ${(graph.edges || []).length}`;
    }

    function renderGraphIntro() {
      if (activeGraphKey === 'entity') {
        graphPanel.innerHTML = `
          <h3>实体关系图谱</h3>
          <p class="muted">展示实体、模型、方法、任务等节点，以及 uses、extends、incorporates 等关系。点击实体或关系查看来源论文和关系语句。</p>`;
        return;
      }
      if (activeGraphKey === 'method') {
        graphPanel.innerHTML = `
          <h3>方法关联图</h3>
          <p class="muted">从方法簇出发查看覆盖的研究领域，并通过共享领域、共享场景、共同顶层主题观察方法之间的联系。点击方法节点、领域节点或方法间连边查看细节。</p>`;
        return;
      }
      graphPanel.innerHTML = `
        <h3>分类图谱</h3>
        <p class="muted">按主题/领域/共享方法簇/具体设计组织；论文信息挂在方法簇和具体设计节点中。</p>`;
    }

    function renderGraph(graph) {
      graphNodeMeta = Object.fromEntries((graph.nodes || []).map(node => [node.id, node.meta || {}]));
      graphEdgeMeta = {};
      const edgesWithIds = (graph.edges || []).map((edge, index) => {
        const edgeId = `edge-${index}`;
        graphEdgeMeta[edgeId] = edge.meta || {};
        return { ...edge, id: edgeId };
      });

      if (typeof vis === 'undefined') {
        renderFallbackGraph(graph, edgesWithIds);
        return;
      }

      const nodes = new vis.DataSet((graph.nodes || []).map(node => ({
        id: node.id,
        label: node.label,
        title: node.title,
        group: node.group,
        color: node.color,
        value: node.value,
        font: { face: 'IBM Plex Sans, PingFang SC, sans-serif' }
      })));

      const edges = new vis.DataSet(edgesWithIds);
      if (network) network.destroy();
      network = new vis.Network(
        document.getElementById('graph'),
        { nodes, edges },
        {
          interaction: { hover: true, navigationButtons: true, multiselect: false },
          physics: {
            solver: 'forceAtlas2Based',
            stabilization: { iterations: 220 },
            forceAtlas2Based: { gravitationalConstant: -38, centralGravity: 0.01, springLength: 145, springConstant: 0.06 }
          },
          nodes: { shape: 'dot', borderWidth: 2, borderWidthSelected: 3 },
          edges: { smooth: true, selectionWidth: 2.6 }
        }
      );

      network.on('click', function(params) {
        if (params.nodes && params.nodes.length) {
          renderNode(params.nodes[0]);
          return;
        }
        if (params.edges && params.edges.length) {
          renderEdge(params.edges[0]);
        }
      });
    }

    function renderFallbackGraph(graph, edgesWithIds) {
      if (network && network.destroy) network.destroy();
      network = null;
      const el = document.getElementById('graph');
      const nodes = graph.nodes || [];
      const width = Math.max(el.clientWidth || 900, 600);
      const height = Math.max(el.clientHeight || 560, 420);
      const cx = width / 2;
      const cy = height / 2;
      const radius = Math.max(140, Math.min(width, height) * 0.36);
      const pos = {};
      nodes.forEach((node, index) => {
        const angle = (Math.PI * 2 * index) / Math.max(nodes.length, 1);
        pos[node.id] = {
          x: cx + Math.cos(angle) * radius,
          y: cy + Math.sin(angle) * radius,
        };
      });
      const edgeSvg = edgesWithIds.map(edge => {
        const a = pos[edge.from];
        const b = pos[edge.to];
        if (!a || !b) return '';
        const labelX = (a.x + b.x) / 2;
        const labelY = (a.y + b.y) / 2;
        return `
          <line x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}" stroke="#94a3b8" stroke-width="${edge.width || 1.5}" />
          <text x="${labelX}" y="${labelY}" font-size="10" fill="#5c677d">${esc(edge.label || '')}</text>`;
      }).join('');
      const nodeSvg = nodes.map(node => {
        const p = pos[node.id];
        const value = Math.max(8, Math.min(Number(node.value || 14), 28));
        const label = esc(String(node.label || node.id));
        return `
          <g class="fallback-node" data-node-id="${esc(String(node.id))}" style="cursor:pointer">
            <circle cx="${p.x}" cy="${p.y}" r="${value}" fill="${node.color || '#64748b'}" stroke="#263244" stroke-width="1.5" />
            <text x="${p.x}" y="${p.y + value + 14}" font-size="12" text-anchor="middle" fill="#1d2433">${label}</text>
          </g>`;
      }).join('');
      el.innerHTML = `
        <svg viewBox="0 0 ${width} ${height}" width="100%" height="100%" role="img">
          ${edgeSvg}
          ${nodeSvg}
        </svg>`;
      el.querySelectorAll('.fallback-node').forEach(item => {
        item.addEventListener('click', () => renderNode(item.dataset.nodeId));
      });
    }

    function renderNode(nodeId) {
      const meta = graphNodeMeta[nodeId] || {};
      const kind = meta.kind || 'unknown';
      if (activeGraphKey === 'entity') {
        renderEntityNode(nodeId, meta);
        return;
      }
      const datasets = Array.isArray(meta.datasets) ? meta.datasets.join(', ') : '';
      const topThemes = Array.isArray(meta.top_themes) ? meta.top_themes.join(', ') : (meta.top_theme || '-');
      const researchFields = Array.isArray(meta.research_fields) ? meta.research_fields.join(', ') : (meta.research_field || '-');
      if (kind === 'paper') {
        const link = meta.url ? `<a href="${esc(meta.url)}" target="_blank" rel="noopener">打开论文链接</a>` : 'N/A';
        graphPanel.innerHTML = `
          <h3>论文节点</h3>
          <div class="kv"><strong>标题：</strong>${esc(meta.title || '')}</div>
          <div class="kv"><strong>Paper ID：</strong>${esc(meta.paper_id || '')}</div>
          <div class="kv"><strong>年份：</strong>${esc(meta.year || '')}</div>
          <div class="kv"><strong>主题路径：</strong>${esc(meta.top_theme || '')} -> ${esc(meta.research_field || '')} -> ${esc(meta.method_family || '')} -> ${esc(meta.method_design || '')}</div>
          <div class="kv"><strong>任务：</strong>${esc(meta.task || '')}</div>
          <div class="kv"><strong>场景：</strong>${esc(meta.application_scenario || '')}</div>
          <div class="kv"><strong>方法类型：</strong>${esc(meta.method_type || '')}</div>
          <div class="kv"><strong>核心技术：</strong>${esc(meta.core_technique || '')}</div>
          <div class="kv"><strong>数据集：</strong>${esc(datasets || 'N/A')}</div>
          <div class="kv"><strong>链接：</strong>${link}</div>
          <div class="kv"><strong>摘要：</strong><br/>${esc(meta.abstract || '')}</div>`;
        return;
      }

      if (kind === 'method_family' || kind === 'method_design') {
        const papers = Array.isArray(meta.papers) ? meta.papers : [];
        const paperItems = papers.map(paper => {
          const paperDatasets = Array.isArray(paper.datasets) ? paper.datasets.join(', ') : '';
          const link = paper.url ? `<a href="${esc(paper.url)}" target="_blank" rel="noopener">链接</a>` : 'N/A';
          const abstractBlock = kind === 'method_design'
            ? `<div class="kv"><strong>摘要：</strong><br/>${esc(paper.abstract || '')}</div>`
            : '';
          return `
            <div class="paper-link" style="cursor: default;">
              <strong>${esc(paper.title || paper.paper_id || '')}</strong>
              <div class="muted">${esc(paper.paper_id || '')} · ${esc(paper.year || '')} · ${esc(paper.research_field || '')}</div>
              <div class="kv"><strong>任务：</strong>${esc(paper.task || '')}</div>
              <div class="kv"><strong>核心技术：</strong>${esc(paper.core_technique || '')}</div>
              <div class="kv"><strong>数据集：</strong>${esc(paperDatasets || 'N/A')}</div>
              <div class="kv"><strong>链接：</strong>${link}</div>
              ${abstractBlock}
            </div>`;
        }).join('');
        graphPanel.innerHTML = `
          <h3>${kind === 'method_family' ? '方法簇' : '具体设计'}</h3>
          <div class="kv"><strong>名称：</strong>${esc(meta.label || nodeId)}</div>
          <div class="kv"><strong>方法簇：</strong>${esc(kind === 'method_family' ? (meta.label || '-') : (meta.method_family || '-'))}</div>
          <div class="kv"><strong>涉及主题：</strong>${esc(topThemes)}</div>
          <div class="kv"><strong>涉及领域：</strong>${esc(researchFields)}</div>
          <div class="kv"><strong>对应论文数：</strong>${esc(meta.paper_count || papers.length || 0)}</div>
          <h3 style="margin-top:18px;">对应论文</h3>
          ${paperItems || '<p class="muted">暂无论文信息。</p>'}`;
        if (kind === 'method_family') {
          appendScopeAction('method_families', meta.label || nodeId, '加入实体关系筛选');
        }
        return;
      }

      if (activeGraphKey === 'method' && kind === 'field') {
        const methods = Array.isArray(meta.methods) ? meta.methods.join(', ') : '-';
        const papers = Array.isArray(meta.papers) ? meta.papers : [];
        const paperItems = papers.map(paper => {
          const link = paper.url ? `<a href="${esc(paper.url)}" target="_blank" rel="noopener">链接</a>` : 'N/A';
          return `
            <div class="paper-link" style="cursor: default;">
              <strong>${esc(paper.title || paper.paper_id || '')}</strong>
              <div class="muted">${esc(paper.paper_id || '')} · ${esc(paper.year || '')} · ${esc(paper.method_family || '')}</div>
              <div class="kv"><strong>链接：</strong>${link}</div>
            </div>`;
        }).join('');
        graphPanel.innerHTML = `
          <h3>研究领域</h3>
          <div class="kv"><strong>名称：</strong>${esc(meta.label || nodeId)}</div>
          <div class="kv"><strong>关联方法：</strong>${esc(methods)}</div>
          <div class="kv"><strong>涉及主题：</strong>${esc(topThemes)}</div>
          <div class="kv"><strong>对应论文数：</strong>${esc(meta.paper_count || papers.length || 0)}</div>
          <h3 style="margin-top:18px;">该领域论文</h3>
          ${paperItems || '<p class="muted">暂无论文信息。</p>'}`;
        return;
      }

      graphPanel.innerHTML = `
        <h3>${esc(kind)}</h3>
        <div class="kv"><strong>名称：</strong>${esc(meta.label || nodeId)}</div>
        <div class="kv"><strong>关联论文数：</strong>${esc(meta.paper_count || 0)}</div>
        <div class="kv"><strong>顶层主题：</strong>${esc(topThemes)}</div>
        <div class="kv"><strong>研究领域：</strong>${esc(researchFields)}</div>
        <div class="kv"><strong>方法簇：</strong>${esc(meta.method_family || '-')}</div>
        <p class="muted">图谱节点按主题/领域/共享方法簇/具体设计组织；论文不再作为图谱节点，而是挂在具体设计节点中。</p>`;
      if (kind === 'theme') {
        appendScopeAction('top_themes', meta.label || nodeId, '加入实体关系筛选');
      }
    }

    function renderEdge(edgeId) {
      const meta = graphEdgeMeta[edgeId] || {};
      if (activeGraphKey === 'entity') {
        const statements = Array.isArray(meta.statements) ? meta.statements.join('<br/>') : '';
        const paperIds = Array.isArray(meta.paper_ids) ? meta.paper_ids.join(', ') : '-';
        const topThemes = Array.isArray(meta.top_themes) ? meta.top_themes.join(', ') : '-';
        graphPanel.innerHTML = `
          <h3>实体关系</h3>
          <div class="kv"><strong>Source：</strong>${esc(meta.source || '')}</div>
          <div class="kv"><strong>Relation：</strong>${esc(meta.relation_label || meta.relation || '')}</div>
          <div class="kv"><strong>Target：</strong>${esc(meta.target || '')}</div>
          <div class="kv"><strong>来源论文：</strong>${esc(paperIds)}</div>
          <div class="kv"><strong>Top theme：</strong>${esc(topThemes)}</div>
          <div class="kv"><strong>出现次数：</strong>${esc(meta.count || 0)}</div>
          <div class="kv"><strong>原始关系语句：</strong><br/>${statements || '-'}</div>`;
        return;
      }
      const relations = Array.isArray(meta.relations) ? meta.relations.join(', ') : '';
      const sharedFields = Array.isArray(meta.shared_fields) ? meta.shared_fields.join(', ') : '';
      const sharedScenarios = Array.isArray(meta.shared_scenarios) ? meta.shared_scenarios.join(', ') : '';
      const sharedThemes = Array.isArray(meta.shared_themes) ? meta.shared_themes.join(', ') : '';
      graphPanel.innerHTML = `
        <h3>关系边</h3>
        <div class="kv"><strong>类型：</strong>${esc(meta.edge_kind || '')}</div>
        <div class="kv"><strong>关系：</strong>${esc(meta.relation || '')}</div>
        <div class="kv"><strong>细分关系：</strong>${esc(relations || '-')}</div>
        <div class="kv"><strong>共享领域：</strong>${esc(sharedFields || '-')}</div>
        <div class="kv"><strong>共享场景：</strong>${esc(sharedScenarios || '-')}</div>
        <div class="kv"><strong>共享主题：</strong>${esc(sharedThemes || '-')}</div>
        <div class="kv"><strong>权重：</strong>${esc(meta.weight || 0)}</div>`;
    }

    function renderEntityNode(nodeId, meta) {
      const aliases = Array.isArray(meta.aliases) ? meta.aliases.join(', ') : '';
      const paperIds = Array.isArray(meta.paper_ids) ? meta.paper_ids.join(', ') : '-';
      graphPanel.innerHTML = `
        <h3>实体节点</h3>
        <div class="kv"><strong>名称：</strong>${esc(meta.name || meta.label || nodeId)}</div>
        <div class="kv"><strong>类型：</strong>${esc(meta.type || meta.group || 'Entity')}</div>
        <div class="kv"><strong>别名：</strong>${esc(aliases || '-')}</div>
        <div class="kv"><strong>来源论文：</strong>${esc(paperIds)}</div>
        <div class="kv"><strong>关系数量：</strong>${esc(meta.relation_count || 0)}</div>`;
    }

    function openPaperModal(paper) {
      const datasets = Array.isArray(paper.datasets) ? paper.datasets.join(', ') : '';
      const link = paper.url ? `<a href="${esc(paper.url)}" target="_blank" rel="noopener">打开论文链接</a>` : 'N/A';
      modalBody.innerHTML = `
        <h2 style="margin-top:0;">${esc(paper.title || '')}</h2>
        <p class="muted">${esc(paper.paper_id || '')} · ${esc(paper.year || '')}</p>
        <div class="kv"><strong>分类路径：</strong>${esc(paper.top_theme || '')} -> ${esc(paper.research_field || '')} -> ${esc(paper.method_family || '')} -> ${esc(paper.method_design || '')}</div>
        <div class="kv"><strong>任务：</strong>${esc(paper.task || '')}</div>
        <div class="kv"><strong>应用场景：</strong>${esc(paper.application_scenario || '')}</div>
        <div class="kv"><strong>核心技术：</strong>${esc(paper.core_technique || '')}</div>
        <div class="kv"><strong>数据集：</strong>${esc(datasets || 'N/A')}</div>
        <div class="kv"><strong>链接：</strong>${link}</div>
        <div class="kv"><strong>摘要：</strong><br/>${esc(paper.abstract || '')}</div>`;
      modal.classList.add('open');
    }

    function renderTreeNode(node) {
      if (node.kind === 'paper') {
        const encoded = encodeURIComponent(JSON.stringify(node));
        return `<button class="paper-link" data-paper="${encoded}">${esc(node.title || node.label || '')}</button>`;
      }
      const children = (node.children || []).map(renderTreeNode).join('');
      return `
        <details open>
          <summary>${esc(node.label || '')}<span class="node-tag">${esc(node.paper_count || 0)} 篇</span></summary>
          ${children}
        </details>`;
    }

    function bindPaperButtons() {
      Array.from(document.querySelectorAll('.paper-link')).forEach(button => {
        button.addEventListener('click', () => {
          const paper = JSON.parse(decodeURIComponent(button.dataset.paper || ''));
          openPaperModal(paper);
        });
      });
    }

    function renderTree(tree) {
      treeContainer.innerHTML = (tree.children || []).map(renderTreeNode).join('');
      bindPaperButtons();
    }

    function entityColor(type) {
      const colors = {
        Model: '#0b6e4f',
        Method: '#d17b0f',
        Task: '#355070',
        Object: '#6d597a',
        Performance_Quantitative: '#b56576',
        Performance_Qualitative: '#e56b6f',
        Entity: '#64748b'
      };
      return colors[type] || colors.Entity;
    }

    function entityNodeFromEntity(entity) {
      const name = String(entity.name || entity.label || entity.id || '').trim();
      if (!name) return null;
      const relationCount = Number(entity.relation_count || 0);
      const type = entity.type || entity.group || 'Entity';
      return {
        id: name,
        label: name,
        group: type,
        color: entityColor(type),
        value: 12 + Math.min(relationCount, 18),
        meta: entity
      };
    }

    function buildFullEntityGraph(payload) {
      const base = payload.entity_graph || { nodes: [], edges: [] };
      const nodesById = new Map();
      (base.nodes || []).forEach(node => {
        nodesById.set(node.id, node);
      });
      (payload.entities || []).forEach(entity => {
        const node = entityNodeFromEntity(entity);
        if (!node) return;
        if (nodesById.has(node.id)) {
          const existing = nodesById.get(node.id);
          nodesById.set(node.id, {
            ...node,
            ...existing,
            meta: { ...(node.meta || {}), ...(existing.meta || {}) }
          });
        } else {
          nodesById.set(node.id, node);
        }
      });
      return {
        nodes: Array.from(nodesById.values()),
        edges: base.edges || []
      };
    }

    function applyPayload(payload) {
      graphPayloads = {
        taxonomy: payload.classification_graph || payload.graph || { nodes: [], edges: [] },
        method: payload.method_graph || { nodes: [], edges: [] },
        entity: payload.entity_graph || { nodes: [], edges: [] }
      };
      rawGraphPayloads = {
        taxonomy: graphPayloads.taxonomy,
        method: graphPayloads.method,
        entity: graphPayloads.entity,
        entityConnected: graphPayloads.entity,
        entityFull: buildFullEntityGraph(payload)
      };
      bundleIndexes = payload.indexes || {};
      graphPayloads.entity = filteredEntityGraph();
      renderSummary(payload, activeGraph());
      setActiveGraph(activeGraphKey);
      renderTree(payload.taxonomy_tree || { children: [] });
    }

    async function loadResults() {
      const resp = await fetch(`/api/results?_=${Date.now()}`);
      const payload = await resp.json();
      if (!resp.ok) {
        throw new Error(payload.error || 'Failed to load result bundle');
      }
      applyPayload(payload);
    }

    window.lucide?.createIcons();
    loadResults().catch(err => {
      graphPanel.innerHTML = `<h3>加载失败</h3><p class="muted">${esc(err.message || err)}</p>`;
    });
  </script>
</body>
</html>"""

    @app.errorhandler(413)
    def upload_too_large(_error):
        return jsonify({"error": f"Upload exceeds the {max_upload_mb} MB limit"}), 413

    @app.get("/api/results")
    def get_results():
        try:
            return jsonify(load_bundle(str(manager.active_bundle_path())))
        except Exception as exc:  # noqa: BLE001
            return jsonify({"error": str(exc)}), 500

    @app.post("/api/incremental/jobs")
    def create_incremental_job():
        auth_error = require_admin()
        if auth_error:
            return auth_error
        job_id = uuid.uuid4().hex
        try:
            default_year = int(request.form.get("default_year") or datetime.now().year)
            if default_year < 1900 or default_year > 2100:
                raise ValueError("default_year must be between 1900 and 2100")
            files, upload_dir = save_upload_files(job_id)
            active_structured = (
                manager.current_release_path()
                / "AcademicMap"
                / "data"
                / "processed"
                / "structured_output.json"
            )
            validation, accepted = validate_upload_directory(upload_dir, default_year, active_structured)
            input_dir = manager.job_input_path(job_id)
            input_dir.mkdir(parents=True, exist_ok=False)
            normalized = [
                {
                    "id": paper.get("paper_id", ""),
                    "year": paper.get("year", default_year),
                    "title": paper.get("title", ""),
                    "abstract": paper.get("abstract", ""),
                    "url": paper.get("url", ""),
                }
                for paper in accepted
            ]
            atomic_write_json(input_dir / "accepted_papers.json", normalized)
            job = store.create_job(
                job_id=job_id,
                default_year=default_year,
                base_release_id=manager.current_release_id(),
                files=files,
                validation=validation,
            )
            return jsonify(public_job(job)), 201
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            shutil.rmtree(manager.job_path(job_id), ignore_errors=True)
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:  # noqa: BLE001
            shutil.rmtree(manager.job_path(job_id), ignore_errors=True)
            return jsonify({"error": str(exc)}), 500

    @app.get("/api/incremental/jobs")
    def list_incremental_jobs():
        auth_error = require_admin()
        if auth_error:
            return auth_error
        return jsonify({"jobs": [public_job(job) for job in store.list_jobs(limit=10)]})

    @app.get("/api/incremental/jobs/<job_id>")
    def get_incremental_job(job_id: str):
        auth_error = require_admin()
        if auth_error:
            return auth_error
        job = store.get_job(job_id)
        if not job:
            return jsonify({"error": "Job not found"}), 404
        return jsonify(public_job(job, include_log=True))

    @app.get("/api/incremental/jobs/<job_id>/preview")
    def preview_incremental_job(job_id: str):
        auth_error = require_admin()
        if auth_error:
            return auth_error
        job = store.get_job(job_id)
        if not job:
            return jsonify({"error": "Job not found"}), 404
        if job["status"] not in {"awaiting_approval", "publishing", "published"}:
            return jsonify({"error": "Preview is not available for this job"}), 409
        view = str(request.args.get("view") or "baseline").strip().lower()
        if view not in {"baseline", "constrained"}:
            return jsonify({"error": "view must be baseline or constrained"}), 400
        try:
            path = manager.preview_bundle_path(job_id, view=view)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        if not path.is_file():
            return jsonify({"error": f"{view} preview bundle is missing"}), 404
        return jsonify(load_bundle(str(path)))

    def request_job_action(
        job_id: str,
        action: str,
        *,
        publish_view: str = "baseline",
    ):
        auth_error = require_admin()
        if auth_error:
            return auth_error
        try:
            job = store.request_action(
                job_id,
                action,
                publish_view=publish_view,
            )
            return jsonify(public_job(job))
        except KeyError:
            return jsonify({"error": "Job not found"}), 404
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 409

    @app.post("/api/incremental/jobs/<job_id>/publish")
    def publish_incremental_job(job_id: str):
        payload = request.get_json(silent=True) or {}
        publish_view = str(
            payload.get("view") or request.args.get("view") or "baseline"
        ).strip().lower()
        if publish_view not in {"baseline", "constrained"}:
            return jsonify({"error": "view must be baseline or constrained"}), 400
        return request_job_action(
            job_id,
            "publish",
            publish_view=publish_view,
        )

    @app.post("/api/incremental/jobs/<job_id>/reject")
    def reject_incremental_job(job_id: str):
        return request_job_action(job_id, "reject")

    @app.post("/api/incremental/jobs/<job_id>/cancel")
    def cancel_incremental_job(job_id: str):
        return request_job_action(job_id, "cancel")

    @app.post("/api/incremental/jobs/<job_id>/retry")
    def retry_incremental_job(job_id: str):
        auth_error = require_admin()
        if auth_error:
            return auth_error
        source_job = store.get_job(job_id)
        if not source_job:
            return jsonify({"error": "Job not found"}), 404
        if source_job["status"] not in {"failed", "cancelled", "rejected"}:
            return jsonify({"error": "Only failed, cancelled, or rejected jobs can be retried"}), 409
        new_job_id = uuid.uuid4().hex
        try:
            source_upload = manager.job_upload_path(job_id)
            upload_dir = manager.job_upload_path(new_job_id)
            shutil.copytree(source_upload, upload_dir)
            default_year = int(source_job["default_year"])
            active_structured = (
                manager.current_release_path()
                / "AcademicMap"
                / "data"
                / "processed"
                / "structured_output.json"
            )
            validation, accepted = validate_upload_directory(upload_dir, default_year, active_structured)
            input_dir = manager.job_input_path(new_job_id)
            input_dir.mkdir(parents=True, exist_ok=False)
            atomic_write_json(
                input_dir / "accepted_papers.json",
                [
                    {
                        "id": paper.get("paper_id", ""),
                        "year": paper.get("year", default_year),
                        "title": paper.get("title", ""),
                        "abstract": paper.get("abstract", ""),
                        "url": paper.get("url", ""),
                    }
                    for paper in accepted
                ],
            )
            files = [
                {"name": path.name, "original_name": path.name, "size": path.stat().st_size}
                for path in sorted(upload_dir.iterdir())
                if path.is_file()
            ]
            job = store.create_job(
                job_id=new_job_id,
                default_year=default_year,
                base_release_id=manager.current_release_id(),
                files=files,
                validation=validation,
                retry_of=job_id,
            )
            return jsonify(public_job(job)), 201
        except ValueError as exc:
            shutil.rmtree(manager.job_path(new_job_id), ignore_errors=True)
            return jsonify({"error": str(exc)}), 409
        except Exception as exc:  # noqa: BLE001
            shutil.rmtree(manager.job_path(new_job_id), ignore_errors=True)
            return jsonify({"error": str(exc)}), 500

    return app


def parse_args():
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="AcademicMap result viewer")
    parser.add_argument(
        "--bundle-path",
        default=str(project_root / "AcademicMap" / "outputs" / "unified_academic_map_bundle.json"),
        help="Viewer bundle JSON path",
    )
    parser.add_argument("--project-root", default=str(project_root), help="DeepSeek 10 project root")
    parser.add_argument("--runtime-root", default=str(project_root / "runtime"), help="Incremental jobs and releases root")
    parser.add_argument("--host", default="127.0.0.1", help="Host")
    parser.add_argument("--port", type=int, default=7860, help="Port")
    return parser.parse_args()


def main():
    args = parse_args()
    app = create_app(
        bundle_path=args.bundle_path,
        project_root=args.project_root,
        runtime_root=args.runtime_root,
    )
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
