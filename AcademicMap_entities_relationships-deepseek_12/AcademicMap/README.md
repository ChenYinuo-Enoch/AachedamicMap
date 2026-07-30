# AcademicMap

面向学术论文的离线分类与知识图谱构建项目。当前主流程包括两部分：

- 对 `data/raw/` 中的论文进行结构化抽取与分类。
- 基于分类结果构造知识图谱，并通过本地 Flask 网页展示。

## 目录结构

```text
AcademicMap/
├── data/
│   ├── raw/                         # 原始论文 TXT/JSON
│   └── processed/
│       └── structured_output.json   # LLM 抽取后的结构化结果
├── outputs/
│   ├── academic_map_bundle.json     # 网页展示使用的完整数据包
│   ├── knowledge_graph.json         # 图谱数据
│   ├── paper_taxonomy_tree.json     # 分类树
│   ├── research_database.csv        # 结构化论文表
│   └── trend_plot.png               # 统计图
├── src/
│   ├── analyzer.py                  # CSV 与统计图输出
│   ├── extractor.py                 # LLM 结构化抽取
│   ├── io_utils.py                  # 原始论文解析
│   ├── main.py                      # 离线构建入口
│   ├── taxonomy_builder.py          # 分类树与知识图谱构建
│   └── web_app.py                   # 本地网页展示
├── llm_config.json
├── requirements.txt
└── README.md
```

## 安装依赖

```bash
python3 -m pip install -r requirements.txt
```

## LLM 配置

编辑 `llm_config.json`：

```json
{
  "provider": "openai",
  "model": "gpt-4o-mini",
  "api_key_file": "openai_api_key.txt",
  "base_url": "",
  "timeout": 240
}
```

再编辑 `openai_api_key.txt`：

```text
OPENAI_API_KEY=
OPENAI_BASE_URL=
```

`provider` 支持 `openai` 和 `ollama`。

## 原始数据格式

TXT：

```text
Paper 1
Title: ...
Abstract: ...
PDF: https://...
================================================================================
```

JSON：

```json
[
  {
    "id": "paper_001",
    "year": 2025,
    "title": "...",
    "abstract": "...",
    "url": "https://..."
  }
]
```

## 离线构建

完整构建：

```bash
python3 -m src.main --llm-config llm_config.json
```

只处理前 10 篇，便于调试：

```bash
python3 -m src.main --llm-config llm_config.json --max-papers 10
```

复用已有抽取结果：

```bash
python3 -m src.main --llm-config llm_config.json --resume
```

构建完成后会生成或更新：

```text
data/processed/structured_output.json   # LLM 抽取并归一化后的论文记录
outputs/paper_taxonomy_tree.json        # 分类树
outputs/knowledge_graph.json            # 分类知识图谱
outputs/academic_map_bundle.json        # 网页读取的完整数据包
outputs/research_database.csv           # 结构化论文表
outputs/trend_plot.png                  # 统计图
```

## 大模型如何生成分类与图谱关系

入口文件是 `src/main.py`。运行 `python3 -m src.main --llm-config llm_config.json` 后，流程如下：

1. `src/io_utils.py` 读取 `data/raw/` 下的 TXT/JSON 论文数据。
2. `src/extractor.py` 调用大模型，从标题和摘要中抽取结构化字段：
   - `task`
   - `method_type`
   - `core_technique`
   - `techniques`
   - `dataset`
   - `domain`
   - `research_topic`
   - `research_field`
   - `method_family`
   - `method_design`
   - `application_scenario`
3. `src/taxonomy_builder.py` 再调用大模型做分类归一化：
   - `derive_top_theme_mapping(...)`：把论文的 `research_topic` 合并成顶层主题。
   - `derive_taxonomy_label_mapping(...)`：归一化 `research_field`、`method_family`、`method_design`。
4. `src/taxonomy_builder.py` 根据归一化结果生成：
   - 分类树：`build_taxonomy_tree(...)`
   - 分类知识图谱：`build_knowledge_graph(...)`
   - 方法关联图：`build_method_relation_graph(...)`
5. `src/main.py` 把分类树、分类图谱、方法关联图和论文记录打包到 `outputs/academic_map_bundle.json`，供网页读取。

分类层级是：

```text
顶层主题 -> 研究领域 -> 方法簇 -> 具体设计 -> 论文
```

图谱关系主要包括：

- 分类层级关系：顶层主题、研究领域、方法簇、具体设计之间的上下级关系。
- 论文归属关系：论文挂在对应的方法簇和具体设计下面。
- 方法关联关系：不同方法簇之间基于共享研究领域、共享应用场景、共享顶层主题建立关联。

如果只想重新生成图谱并复用已有 LLM 抽取结果，可以使用：

```bash
python3 -m src.main --llm-config llm_config.json --resume
```

## 打开网页

```bash
python3 -m src.web_app --port 7860
```

浏览器打开：

```text
http://127.0.0.1:7860
```

网页默认读取 `outputs/academic_map_bundle.json`。如果要指定其他结果包：

```bash
python3 -m src.web_app --bundle-path outputs/academic_map_bundle.json --port 7860
```

如果提示 `Address already in use`，说明端口被占用，可以换一个端口：

```bash
python3 -m src.web_app --port 7861
```

然后打开：

```text
http://127.0.0.1:7861
```

网页使用 Flask 提供页面和接口：

- 页面地址：`/`
- 数据接口：`/api/results`
- 默认数据源：`outputs/academic_map_bundle.json`

注意：网页图谱渲染依赖 `https://unpkg.com/vis-network/standalone/umd/vis-network.min.js`，首次打开需要能访问外网 CDN。

## 在哪里修改网页内容

网页代码集中在 `src/web_app.py`，当前没有单独的 HTML/CSS/JS 文件。

常见修改位置：

- 页面标题、顶部导航、按钮文案：修改 `src/web_app.py` 里 `index()` 返回的 HTML。
- 页面样式、颜色、布局：修改同一个 HTML 字符串中的 `<style>` 部分。
- 图谱渲染逻辑：修改 `<script>` 里的 `renderGraph(...)`、`renderNode(...)`、`renderEdge(...)`。
- 分类树展示逻辑：修改 `<script>` 里的 `renderTree(...)`、`renderTreeNode(...)`。
- 论文详情弹窗：修改 `<script>` 里的 `openPaperModal(...)`。
- 后端读取哪个结果包：修改 `parse_args()` 里的 `--bundle-path` 默认值，或启动时传入 `--bundle-path`。

修改网页后，重新启动服务即可生效：

```bash
python3 -m src.web_app --port 7860
```
