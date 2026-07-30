# 网页增量更新部署说明

以下网页和 Worker 命令均在 `AcademicMap_entities_relationships-deepseek_8/AcademicMap` 目录执行。

## 1. 设置管理员口令

```bash
export ACADEMICMAP_ADMIN_TOKEN='请替换为足够长的随机口令'
```

可选上传限制：

```bash
export ACADEMICMAP_MAX_UPLOAD_MB=100
export ACADEMICMAP_MAX_UPLOAD_FILES=20
```

可选性能配置（下面也是默认值）：

```bash
export ACADEMICMAP_PAPER_WORKERS=4
export ACADEMICMAP_PAIR_CONCURRENCY_MIN=4
export ACADEMICMAP_PAIR_CONCURRENCY_MAX=8
export ACADEMICMAP_SYNONYM_CACHE_MODE=use
export ACADEMICMAP_CONSTRAINT_MODE=shadow
export ACADEMICMAP_SCHEMA_DISCOVERY_MODE=local
```

`ACADEMICMAP_PAPER_WORKERS=1` 可恢复论文关系串行抽取。缓存模式可设为 `use`、`refresh` 或 `off`：`use` 读取并更新旧缓存，`refresh` 忽略旧判断但用本轮结果覆盖缓存，`off` 关闭持久缓存但仍保留单次运行内去重。

`ACADEMICMAP_CONSTRAINT_MODE` 可设为 `off`、`shadow` 或 `enforce`。默认 `shadow` 会生成约束候选图和审计报告，但发布时仍使用 DeepSeek 6 基线图；只有经过审核后才应切换为 `enforce`。`ACADEMICMAP_SCHEMA_DISCOVERY_MODE=local` 只做本地候选发现，不会自动改 ontology。

DeepSeek 8 的性能指标与 DeepSeek 6 对齐：保留总耗时、普通阶段耗时、请求数、Token、重试和缓存命中；不包含 DeepSeek 7 的单篇双口径、最慢论文/主题或 KV Cache 详细计时。

管理员口令只用于网页请求头，不会写入任务数据库、接口响应或流水线日志。

## 2. 启动网页

```bash
nohup python3 -m src.web_app \
  --project-root .. \
  --runtime-root ../runtime \
  --host 0.0.0.0 \
  --port 7860 \
  > ../web.log 2>&1 &
echo $! > ../web.pid
```

## 3. 启动独立 Worker

```bash
nohup python3 -m src.incremental_worker \
  --project-root .. \
  --runtime-root ../runtime \
  > ../worker.log 2>&1 &
echo $! > ../worker.pid
```

Worker 一次只处理一个任务。任务进入“等待确认”后，后续任务会继续排队，直到管理员发布或拒绝当前预览。

Worker 的跨任务共享实体对缓存位于 `../runtime/synonym_decisions.sqlite3`。每个任务的实时指标位于 `../runtime/jobs/<任务ID>/pipeline_metrics.json`，完成后也会写入任务的 `report.json.performance` 并显示在网页侧栏。

## 4. 查看运行状态

```bash
ps -fp "$(cat ../web.pid)" "$(cat ../worker.pid)"
tail -f ../web.log
tail -f ../worker.log
```

本机通过 SSH 隧道访问服务器：

```bash
ssh -L 7860:127.0.0.1:7860 用户名@服务器地址
```

然后打开 `http://127.0.0.1:7860`。图谱查看保持公开；点击右上角上传图标后，输入管理员口令即可创建、预览和发布增量任务。

## 5. 重启与恢复

Web 和 Worker 可以分别重启。任务状态、上传文件和 release 保存在 `../runtime/`，Worker 重启后会恢复运行中任务；发布中断时，服务会根据 `current_release.json` 和发布日志完成同步或回滚。

```bash
kill "$(cat ../web.pid)" "$(cat ../worker.pid)"
```

确认进程退出后，重新执行第 2、3 节命令。不要在任务运行或发布期间手工删除 `../runtime/`。

## 6. 命令行全量运行

回到项目根目录后运行：

```bash
cd ..
nohup python3 unified_pipeline.py \
  --paper-workers 4 \
  --pair-concurrency-min 4 \
  --pair-concurrency-max 8 \
  --synonym-cache runtime/synonym_decisions.sqlite3 \
  --synonym-cache-mode use \
  --constraint-mode shadow \
  --schema-discovery-mode local \
  > run.log 2>&1 &
echo $! > run.pid
```

默认指标文件是 `runs/by_top_theme/_metrics/pipeline_metrics.json`。如需放到其他位置，增加 `--metrics-path /目标路径/pipeline_metrics.json`。
