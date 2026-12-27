"""括号平衡扫描（诊断 tests/test_llm_providers.py 的语法错误位置）。"""
import sys

src = open('tests/test_llm_providers.py', encoding='utf-8').read()
depth = 0
in_str = None
escape = False
for lineno, line in enumerate(src.splitlines(), 1):
    i = 0
    while i < len(line):
        ch = line[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            if line[i:i + 3] in ('"""', "'''"):
                in_str = line[i:i + 3]
                i += 3
                continue
            in_str = ch
            i += 1
            continue
        if ch in '{[(':
            depth += 1
        elif ch in '}])':
            depth -= 1
            if depth < 0:
                print(f"负深度 行{lineno} 列{i}: {line[:70]!r}")
                depth = 0
        i += 1
print("final depth:", depth, "| 总行数:", len(src.splitlines()))
