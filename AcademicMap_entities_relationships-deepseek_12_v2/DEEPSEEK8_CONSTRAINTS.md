# DeepSeek 8 知识图谱约束增强（继承的历史设计记录）

> DeepSeek 9 的当前实现请阅读 `DEEPSEEK9_CONSTRAINTS.md`；本文件仅保留用于对照 DeepSeek 8。

DeepSeek 8 以 `AcademicMap_entities_relationships-deepseek_6` 为唯一底稿。原有模型、Prompt、ontology、并发、缓存、增量发布和运行入口保持不变；新功能集中在 `methods_relationship_code_2/kg_constraints/` 中。

## 三种模式

- `off`：完全绕过新约束，用于与 DeepSeek 6 严格回归。
- `shadow`（默认）：生成约束候选图和审计报告，正式图仍使用 DeepSeek 6 的原结果。
- `enforce`：正式图使用通过硬校验、EDC 规范化、关系去重和质量门禁的结果。

`schema-discovery-mode` 可选 `off|local|llm`，默认为 `local`。无论使用哪种模式，AutoSchema 都只生成候选，不会自动改 ontology。只有人工写入 `approved_schema_extensions.yaml` 的扩展才能进入受控 Schema。

## 运行命令

安装依赖：

```bash
pip install -r AcademicMap/requirements.txt
```

原流程严格回归：

```bash
python unified_pipeline.py --constraint-mode off --schema-discovery-mode off
```

默认影子运行：

```bash
python unified_pipeline.py --constraint-mode shadow --schema-discovery-mode local
```

审核影子报告后才使用正式约束图：

```bash
python unified_pipeline.py --constraint-mode enforce --schema-discovery-mode local
```

Web Worker 通过环境变量选择模式：

```bash
export ACADEMICMAP_CONSTRAINT_MODE=shadow
export ACADEMICMAP_SCHEMA_DISCOVERY_MODE=local
cd AcademicMap
python -m src.incremental_worker --project-root .. --runtime-root ../runtime
```

## 约束流程

```text
AcademicMap 分类
→ 4 进程逐篇抽取
→ 合并原始 progress
→ 候选关系证据、端点、Domain/Range 硬校验
→ 从未被旧同义词结果覆盖的 progress 构造实体档案
→ 名称 Embedding 召回缩写、拼写和单复数变体
→ 档案 Embedding + DBSCAN 召回上下文相似实体
→ 两条候选通道按实体对去重
→ EDC 六分类判断（只有 SAME 合并）
→ Canonical Registry 稳定 ID
→ 关系规范化和去重
→ 合并前/后 Leiden 社区检查
→ AutoSchema 候选发现
→ 候选 Bundle 和质量门禁
```

Embedding 相似、DBSCAN 同簇或 Leiden 同社区都不能单独证明同义。超过 20 个成员的簇、社区与论文分类同时冲突的判断，会进入 `AMBIGUOUS`/人工审核，不会自动合并。

## 双通道同义实体候选

- 名称通道只向 Embedding 模型发送原始实体名称，使用 `0.60/0.85` 两个阈值区分普通候选和高度相似候选。
- 档案通道继续使用名称、类型、论文分类、上下文和关系邻居，通过 DBSCAN 生成候选簇。
- 高度相似只表示“优先复核”，不能直接判定 `SAME`；新增名称候选仍由 EDC 和社区约束裁决。
- `off` 模式完全不运行双通道约束；`name_embedding_enabled=false` 可在同一份上游结果上关闭名称候选通道进行消融。
- 名称向量使用独立的 `name-candidates-v1` 缓存命名空间，避免与档案向量混淆。

## 输出

```text
AcademicMap/outputs/constraints/
├── canonical_registry.sqlite3
├── constraint_report.json
├── schema_candidates.json
├── candidate_cross_bundle.json
├── baseline_unified_bundle.json
├── candidate_unified_bundle.json
└── progress.constrained.json
```

每个主题的 `methods_run/progress.constrained.json` 保存对应约束结果；原始 `progress.json` 永不覆盖。Web 任务详情可在正式 baseline 与 constrained 候选图之间切换预览。

## 发布边界

- `shadow` 发布 baseline，候选图只用于审核。
- `enforce` 发布 constrained，且缺少 Leiden 依赖或约束质量门禁失败时直接停止。
- Registry、候选图和报告都位于 staging release；只有原子发布成功后才成为活动版本。
- 新约束缓存不保存 API Key、论文摘要或模型推理文本。
