#!/usr/bin/env python3
"""
参数核对脚本: 检查参数表(docs/parameter_reference.html)是否覆盖代码解析的全部参数

用法:
  python3 scripts/check_params.py                # 默认检查
  python3 scripts/check_params.py --verbose      # 输出全部参数明细

说明:
  - 从代码中提取参数:
    * vins_estimator:  fsSettings["xxx"]  (YAML 配置, 全局变量声明)
    * loop_fusion:     fsSettings["xxx"]  (YAML 配置)
    * vision_odom_bridge: pnh_.param("xxx")  (ROS 参数服务器, launch 配置)
  - 从 docs/parameter_reference.html 提取 <code>xxx</code> 参数名
    (支持 "a / b" 合并写法, 拆开比对)
  - 报告: 参数表中缺失的代码参数 / 参数表中多余(已删除但未清理)的参数
"""
import re
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def extract_yaml_params(filepath):
    """提取 fsSettings["xxx"] 参数"""
    params = set()
    if not os.path.exists(filepath):
        return params
    with open(filepath, encoding='utf-8') as f:
        text = f.read()
    for m in re.finditer(r'fsSettings\["([a-z0-9_]+)"\]', text):
        params.add(m.group(1))
    return params

def extract_ros_params(filepath):
    """提取 pnh_.param("xxx") 参数 (飞控桥等独立节点)"""
    params = set()
    if not os.path.exists(filepath):
        return params
    with open(filepath, encoding='utf-8') as f:
        text = f.read()
    for m in re.finditer(r'pnh_\.param<[^>]+>\("([a-z0-9_]+)"', text):
        params.add(m.group(1))
    return params

def extract_table_params(html_path):
    """提取参数表 HTML 中的参数名.

    只取每个表格行(<tr>)第一个 <td> 里的 <code>, 即参数名列,
    避免正文/说明文字(如 "ceres_num_threads: 1")被误判。
    支持 "a / b" 合并写法(如 "origin_x/y/z" 拆成 origin_x,y,z)。
    """
    params = set()
    with open(html_path, encoding='utf-8') as f:
        html = f.read()
    # 处理每个表格, 跳过 class="fc-side" 的表(飞控侧参数, 非本项目配置)
    for table in re.findall(r'<table(?P<attr>[^>]*)>(?P<body>.*?)</table>', html, re.DOTALL):
        if 'fc-side' in table[0]:
            continue
        for tr in re.findall(r'<tr>(.*?)</tr>', table[1], re.DOTALL):
            tds = re.findall(r'<td>(.*?)</td>', tr, re.DOTALL)
            if not tds:
                continue
            first_td = tds[0]
            for m in re.finditer(r'<code>([^<]+)</code>', first_td):
                for part in re.split(r'\s*/\s*', m.group(1)):
                    part = part.strip()
                    if part:
                        params.add(part)
    return params

def main():
    verbose = '--verbose' in sys.argv

    # 1. 收集代码参数
    code_params = set()
    sources = {
        'vins_estimator': [
            'vins_estimator/src/estimator/parameters.cpp',
        ],
        'loop_fusion': [
            'loop_fusion/src/pose_graph_node.cpp',
        ],
        'vision_odom_bridge': [
            'vision_odom_bridge/src/vision_odom_bridge_node.cpp',
        ],
    }
    for src, files in sources.items():
        for f in files:
            path = os.path.join(REPO, f)
            if f.endswith('parameters.cpp') or 'pose_graph_node' in f:
                code_params |= extract_yaml_params(path)
            else:
                code_params |= extract_ros_params(path)

    # 2. 收集参数表参数
    table_path = os.path.join(REPO, 'docs', 'parameter_reference.html')
    table_params = extract_table_params(table_path)

    # 3. 对比
    missing = sorted(code_params - table_params)     # 代码有, 参数表没有
    extra = sorted(table_params - code_params)       # 参数表有, 代码没有(可能已删除)

    print("=" * 50)
    print("参数核对结果")
    print("=" * 50)
    print(f"代码解析参数总数: {len(code_params)}")
    print(f"参数表覆盖:       {len(code_params & table_params)}")
    print()

    if missing:
        print("[✗] 参数表缺失的参数 (代码有但表里没有):")
        for p in missing:
            print(f"    {p}")
    else:
        print("[✓] 代码全部参数都在参数表中")

    if extra:
        print()
        print("[!] 参数表多余参数 (表里有但代码没解析, 可能是已删除的残留):")
        for p in extra:
            print(f"    {p}")

    if verbose:
        print()
        print("-" * 50)
        print("代码全部参数明细:")
        for p in sorted(code_params):
            print(f"    {p}")

    return 1 if missing else 0

if __name__ == '__main__':
    sys.exit(main())
