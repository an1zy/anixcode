import ast
import os
import string
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _tr_keys() -> set[str]:
    keys = set()
    for path in (ROOT / "anixcode").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            is_tr = isinstance(node, ast.Call) and getattr(node.func, "id", "") == "tr" and node.args
            if is_tr and isinstance(node.args[0], ast.Constant):
                keys.add(node.args[0].value)
    return keys


def _fields(s: str) -> list:
    return sorted((f, spec) for _, f, spec, _ in string.Formatter().parse(s) if f is not None)


def test_every_string_has_an_english_translation():
    from anixcode.i18n_en import EN

    keys = _tr_keys()
    missing = sorted(k for k in keys if k not in EN)
    assert not missing, f"add to i18n_en.py: {missing[:5]}"
    dead = sorted(k for k in EN if k not in keys)
    assert not dead, f"remove unused keys from i18n_en.py: {dead[:5]}"
    broken = [k for k, v in EN.items() if _fields(k) != _fields(v)]
    assert not broken, f"placeholders differ: {broken[:3]}"


def test_monochrome_ui_symbols():
    import re

    keep = set("✓✗⚠→←↑↓•·◆○◐↶↷↺⑂▎–…✎☐★")
    emoji_re = re.compile(r"[\U0001F300-\U0001FAFF\u23E9-\u23FA\u2600-\u27BF\u2139]")
    hits = []
    for path in (ROOT / "anixcode").rglob("*.py"):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            bad = [c for c in emoji_re.findall(line) if c not in keep]
            if bad:
                hits.append(f"{path.name}:{lineno} {''.join(bad)}")
    assert not hits, f"non-monochrome symbols found: {hits[:5]}"


def test_english_mode_works():
    code = ("from anixcode import commands, providers; from anixcode.i18n import tr, LANG; "
            "print(LANG, commands.find('review', commands.all_commands()).description, "
            "providers.get('ollama').name, tr('Сохранено: {0} · {1}', 'a', 'b'))")
    env = {**os.environ, "ANIXCODE_LANG": "en", "PYTHONIOENCODING": "utf-8"}
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True,
                         encoding="utf-8").stdout.strip()
    assert out == "en review uncommitted changes: bugs, risks Ollama (local) Saved: a · b", out
