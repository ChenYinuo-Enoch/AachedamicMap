# Multiview Synonym Resolution

这个包是 DeepSeek 6 同义词阶段的可替换实现。`profiles.py` 构造实体档案，`embeddings.py` 管理名称与上下文双通道向量，`candidates.py` 在同类型内执行精确 top-k 召回，`entity_rules.py` 和 `canonicalization.py` 完成本地规则、缓存及 EDC 六分类，`registry.py` 保存稳定 ID，`output_store.py` 生成兼容旧前端的结果与合并后检查报告。

Embedding 只召回候选，不能直接合并实体；只有直接判定为 `SAME` 的成员才能写入同一规范组。这里不使用 DBSCAN，也不允许普通并查集产生链式传播。
