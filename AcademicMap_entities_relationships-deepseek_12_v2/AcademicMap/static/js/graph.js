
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
    const selectedEntityStates = new Set(window.AcademicMapTaxonomy.entityStates);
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
      const headers = window.AcademicMapJobs.adminHeaders(token, options.headers);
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
      const nodes = (raw.nodes || []).filter(node => {
        const state = String((node.meta || {}).entity_state || 'connected');
        return selectedEntityStates.has(state) && nodeMatchesScope(node, paperSet, edges);
      });
      const nodeIds = new Set(nodes.map(node => node.id));
      return { nodes, edges: edges.filter(edge => nodeIds.has(edge.from) && nodeIds.has(edge.to)) };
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
          <div class="kv"><strong>Evidence：</strong>${window.AcademicMapPapers.renderEvidence(meta.evidence_records || [], esc)}</div>
          <div class="kv"><strong>原始关系语句：</strong><br/>${esc(statements || '-')}</div>`;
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
        <div class="kv"><strong>实体状态：</strong>${esc(meta.entity_state || 'connected')}</div>
        <div class="kv"><strong>决策来源：</strong>${esc((meta.resolution_decision_sources || []).join(', ') || meta.decision_source || '-')}</div>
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

    async function loadQualityStatus() {
      try {
        const response = await fetch('/api/status');
        const status = await response.json();
        if (!response.ok) throw new Error(status.error || 'status unavailable');
        document.getElementById('qualityView').textContent = String(status.view || 'baseline').toUpperCase();
        document.getElementById('qualityGate').textContent = status.candidate_quality_passed === null ? 'N/A' : (status.candidate_quality_passed ? 'PASS' : 'BLOCKED');
        document.getElementById('qualityReview').textContent = status.review_queue_count || 0;
        document.getElementById('qualityQuarantine').textContent = status.quarantined_relationship_count || 0;
        document.getElementById('qualityBlockers').textContent = (status.blocked_reasons || []).join('; ');
      } catch (error) {
        document.getElementById('qualityBlockers').textContent = error.message;
      }
    }

    document.querySelectorAll('#entityStateFilter input').forEach(input => {
      input.addEventListener('change', () => {
        input.checked ? selectedEntityStates.add(input.value) : selectedEntityStates.delete(input.value);
        refreshEntityGraph();
      });
    });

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
  