

import os
import shutil
import subprocess
import sys
from pathlib import Path

RUNS        = 10
SCRIPT      = "extract_relationships.py"
PROGRESS    = "progress.json"
KEYWORDS    = "keywords.txt"
RELATIONS   = "relationships.txt"
RESULTS_DIR = Path("consistency_results")

PYTHON = sys.executable


def read_file(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return "<文件不存在>"


def run_once(run_id: int) -> dict:
    """清除断点文件后运行一次主脚本，返回本次输出内容"""
    # 删除上次的断点，强制重新处理
    for f in (PROGRESS, KEYWORDS, RELATIONS, "synonym_map.json"):
        if os.path.exists(f):
            os.remove(f)

    print(f"\n{'='*60}")
    print(f"第 {run_id:02d}/{RUNS} 次运行...")
    print(f"{'='*60}")

    result = subprocess.run(
        [PYTHON, SCRIPT],
        capture_output=False,   # 让子进程输出直接打印到终端
        text=True,
    )

    keywords_content  = read_file(KEYWORDS)
    relations_content = read_file(RELATIONS)

    # 保存本次输出到单独文件，方便事后 diff
    run_dir = RESULTS_DIR / f"run_{run_id:02d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / KEYWORDS).write_text(keywords_content,  encoding="utf-8")
    (run_dir / RELATIONS).write_text(relations_content, encoding="utf-8")

    return {
        "run_id":    run_id,
        "exit_code": result.returncode,
        "keywords":  keywords_content,
        "relations": relations_content,
        "kw_lines":  [l for l in keywords_content.splitlines() if l.strip()],
        "rel_lines": [l for l in relations_content.splitlines() if l.strip()],
    }


def compare_results(results: list[dict]):
    """逐字段对比 10 次输出，打印差异报告"""
    print(f"\n{'='*60}")
    print("一致性分析报告")
    print(f"{'='*60}\n")

    ref = results[0]

    # ── 数量统计表 ──
    print(f"{'次数':>4}  {'exit':>4}  {'关键词行数':>10}  {'关系语句条数':>12}")
    print("-" * 42)
    for r in results:
        flag = "" if (r["keywords"] == ref["keywords"] and
                      r["relations"] == ref["relations"]) else "  ← 不同"
        print(f"{r['run_id']:>4}  {r['exit_code']:>4}  "
              f"{len(r['kw_lines']):>10}  {len(r['rel_lines']):>12}{flag}")

    # ── 逐次对比第 1 次 ──
    all_same = True
    print()
    for r in results[1:]:
        if r["keywords"] == ref["keywords"] and r["relations"] == ref["relations"]:
            print(f"第 {r['run_id']:02d} 次：与第 01 次完全一致 ✓")
        else:
            all_same = False
            print(f"\n第 {r['run_id']:02d} 次：与第 01 次存在差异 ✗")

            # keywords 差异
            ref_kw  = set(ref["kw_lines"])
            cur_kw  = set(r["kw_lines"])
            added   = sorted(cur_kw - ref_kw)
            removed = sorted(ref_kw - cur_kw)
            if added or removed:
                print(f"  [keywords] 新增 {len(added)} 行，缺少 {len(removed)} 行")
                for line in added:
                    print(f"    + {line}")
                for line in removed:
                    print(f"    - {line}")

            # relationships 差异
            ref_rel = set(ref["rel_lines"])
            cur_rel = set(r["rel_lines"])
            added   = sorted(cur_rel - ref_rel)
            removed = sorted(ref_rel - cur_rel)
            if added or removed:
                print(f"  [relationships] 新增 {len(added)} 条，缺少 {len(removed)} 条")
                for line in added:
                    print(f"    + {line}")
                for line in removed:
                    print(f"    - {line}")

    print()
    if all_same:
        print("✅ 全部 10 次输出完全一致，脚本在当前参数下具有良好的确定性。")
    else:
        print("⚠️  存在不一致的输出，脚本在当前参数下输出具有随机性。")
        print(f"   各次原始输出已保存至 {RESULTS_DIR}/ 目录，可手动 diff 查看。")


def main():
    base_dir = Path(__file__).parent
    os.chdir(base_dir)

    if not Path(SCRIPT).exists():
        print(f"错误：找不到 {SCRIPT}")
        sys.exit(1)

    # 清空上次测试结果目录
    if RESULTS_DIR.exists():
        shutil.rmtree(RESULTS_DIR)
    RESULTS_DIR.mkdir()

    results = []
    for i in range(1, RUNS + 1):
        results.append(run_once(i))

    compare_results(results)


if __name__ == "__main__":
    main()
