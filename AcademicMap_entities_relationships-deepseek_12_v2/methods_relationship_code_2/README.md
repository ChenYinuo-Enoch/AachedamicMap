# 逐篇论文实体关系流程

这个目录负责从每篇论文中抽取实体和关系、修复无类型实体与关系端点、合并同义词，
最后生成主题级前端 bundle。

## 推荐阅读顺序

```text
extraction/runner.py           单篇抽取流程编排和旧运行状态
extraction/paper_parser.py     Paper N 格式解析
extraction/resources.py        提示词与 ontology 加载
extraction/response_parser.py  模型输出分段解析
extraction/normalization.py    实体名和关系标准化
extraction/orphan_repair.py    孤儿修复结果解析
extraction/output_store.py     固定输出文件和 progress 管理

synonyms/pipeline.py           主题内/跨主题同义词流程
synonyms/embeddings.py         Embedding 阶段入口
synonyms/candidates.py         相似度候选生成与分流
synonyms/decisions.py          LLM 判断、并发、去重与缓存协调
synonyms/merge.py              canonical 名称和映射生成
synonyms/cache.py              SQLite 持久化判断缓存

bundle/parsers.py              读取并规范化抽取产物
bundle/frontend.py             生成 frontend_bundle.json
integrations/                  Neo4j 与社区分析等可选功能
resources/                     提示词、ontology 和规则文件
shared/                        LLM 请求与 Token 指标
```

## 数据流

```text
papers.txt
  -> extraction/runner.py
  -> 每篇 methods_run/<序号>/progress.json
  -> 合并主题 progress.json
  -> synonyms/pipeline.py
  -> synonym_map.json + relationships.txt + keywords_global.txt
  -> bundle/frontend.py
  -> frontend_bundle.json
```

## 兼容入口

根目录的 `single.py`、`entities_synonym.py`、`synonym_detector.py`、
`frontend_bundle.py` 等文件很短，是为了保持旧导入和旧命令可用。它们会转到上面
对应的正式模块，且使用同一个模块状态，因此旧代码中的以下写法仍然有效：

```python
import single

single.MODEL_NAME = "deepseek-v4-pro"
single.run_extraction(...)
```

历史批处理实现位于 `../archive/methods_relationship_legacy/`，原脚本路径保留了兼容
加载器。当前统一主流程不再依赖这些历史实现。

