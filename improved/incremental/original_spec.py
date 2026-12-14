"""
The original pipeline's settings, read straight from ai.py and test.py so there is one
source of truth. Nothing in those files is run except the Formatting class definition.

  - test.py's last line runs Formatting(), which lists the output/ folder; that line is skipped.
  - Formatting.__init__ also lists output/; here it is given an empty list instead, because only
    its constants (column indices, TO_FIX, one-hot groups) and methods (format_item) are used.
"""
import ast
import os
import types

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _read(name):
    path = os.path.join(REPO, name)
    with open(path, encoding="utf-8") as f:
        return path, f.read()


def load_formatting():
    """A Formatting instance from test.py, built without touching the output/ folder."""
    path, src = _read("test.py")
    tree = ast.parse(src)
    # drop module-level statements that run code (bob = Formatting(), bob.main(), ...)
    tree.body = [n for n in tree.body
                 if not (isinstance(n, (ast.Assign, ast.Expr)) and isinstance(n.value, ast.Call))]
    ns = {"__name__": "original_test"}
    exec(compile(tree, path, "exec"), ns)
    ns["os"] = types.SimpleNamespace(listdir=lambda d: [], path=os.path)
    try:
        fmt = ns["Formatting"]()
    finally:
        ns["os"] = os
    return fmt


def selected_league_files():
    """The league CSV names Formatting() keeps: clanker_ordered_leagues[:num_leagues]."""
    _, src = _read("test.py")
    tree = ast.parse(src)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Formatting")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    num_leagues = ast.literal_eval(init.args.defaults[0])
    for node in ast.walk(init):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "clanker_ordered_leagues":
            return ast.literal_eval(node.value)[:num_leagues]
    raise RuntimeError("clanker_ordered_leagues not found in test.py")


def ai_columns():
    """(in_ignore, mid_outputs) exactly as ai.py uses them: inputs are every column not in
    in_ignore; the gold chain targets are the columns of `o` (the last `o = [...]` in ai.py)."""
    _, src = _read("ai.py")
    tree = ast.parse(src)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AI")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    consts = {}
    for node in init.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Attribute):
            try:
                consts[node.targets[0].attr] = ast.literal_eval(node.value)
            except ValueError:
                pass
    mid = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "o":
            mid = ast.literal_eval(node.value)
    tc = consts["TIME_CATEGORIES"]
    in_ignore = set(tc[1] + tc[2] + consts["DRAFT_LABELS"])
    return in_ignore, list(mid)
