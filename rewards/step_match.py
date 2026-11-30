"""GSM8K reference-equation matching for partial credit."""

import ast
import re
from fractions import Fraction

BONUS = 0.3
NUM = r"(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
SYM = str.maketrans({"×": "*", "÷": "/", "−": "-", "–": "-", "∗": "*"})
FRAC = re.compile(r"\\(?:dfrac|tfrac|frac)\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
MATH = rf"(?:(?>{NUM})|[()+*/×÷−–∗\-{{}} \t]|\\?\$|\\(?:dfrac|tfrac|frac|times|cdot|div|left|right)\b|(?<![A-Za-z])[xX](?![A-Za-z]))"
EQUATION = re.compile(
    rf"(?<!\\)(?P<lhs>{MATH}+?)\s*=[ \t]*(?:\\?\$[ \t]*|\*{{1,2}})?(?P<rhs>[-−]?{NUM})(?!\d|[.,]\d)"
)
NEXT_OP = re.compile(rf"^[ \t]*(?:[+*/×÷−–∗\-]|\\(?:times|cdot|div)\b)[ \t]*(?:{NUM}|\()")
TAGS = re.compile(r"<<([^<>]+)>>")


def numeric(text):
    return Fraction(text.translate(SYM).replace(",", "").strip())


def arithmetic(text):
    text = text.translate(SYM).replace(",", "").replace(r"\$", "").replace("$", "")
    text = re.sub(r"(?<=[\d)])\s*[xX]\s*(?=[\d(])", "*", text)
    for macro, value in ((r"\times", "*"), (r"\cdot", "*"), (r"\div", "/"), (r"\left", ""), (r"\right", "")):
        text = text.replace(macro, value)
    while FRAC.search(text):
        text = FRAC.sub(r"((\1)/(\2))", text)
    text = text.replace("{", "(").replace("}", ")").strip()
    if len(text) > 160 or not re.fullmatch(r"[0-9.()+*/\- \t]+", text):
        raise ValueError("Not a simple arithmetic expression")
    expr = ast.parse(text, mode="eval").body

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = numeric(ast.get_source_segment(text, node))
            return ("n", value), value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            key, value = visit(node.operand)
            if isinstance(node.op, ast.USub):
                return (("n", -value) if key[0] == "n" else ("neg", key)), -value
            return key, value
        if isinstance(node, ast.BinOp):
            a, x = visit(node.left)
            b, y = visit(node.right)
            if isinstance(node.op, ast.Add):
                return ("+", *sorted((a, b), key=repr)), x + y
            if isinstance(node.op, ast.Mult):
                return ("*", *sorted((a, b), key=repr)), x * y
            if isinstance(node.op, ast.Sub):
                return ("-", a, b), x - y
            if isinstance(node.op, ast.Div):
                return ("/", a, b), x / y
        raise ValueError("Unsupported operator")

    return visit(expr)


def validated(lhs, rhs):
    try:
        key, value = arithmetic(lhs)
        if key[0] not in {"n", "neg"} and value == numeric(rhs):
            return key
    except (SyntaxError, ValueError, TypeError, ZeroDivisionError, RecursionError):
        pass
    return None


def reference_points(answer, final):
    tags = TAGS.findall(answer.partition("####")[0])
    try:
        if tags and numeric(tags[-1].split("=", 1)[1]) == numeric(str(final)):
            tags = tags[:-1]  # no bonus for the final calculation itself
    except (IndexError, ValueError, ZeroDivisionError):
        pass
    return {
        key
        for eq in tags
        if "=" in eq
        if (key := validated(*eq.split("=", 1))) is not None
    }


def matched_events(text, answer, final):
    points = reference_points(answer, final)
    if not points:
        return []
    each = BONUS / len(points)
    seen = set()
    events = []
    for match in EQUATION.finditer(text):
        end = match.end("rhs")
        if NEXT_OP.match(text[end:]):
            continue
        lhs = match["lhs"].lstrip()
        key = validated(lhs, match["rhs"])
        if key in points and key not in seen:
            seen.add(key)
            events.append((end, each, lhs + "=" + match["rhs"]))
    return events


def token_events(tokenizer, ids, mask, answer, final):
    def decode(n):
        return tokenizer.decode(ids[:n], skip_special_tokens=True, clean_up_tokenization_spaces=False)

    full = decode(len(ids))
    result = []
    for end, credit, eq in matched_events(full, answer, final):
        def prefix_len(n):
            prefix = decode(n)
            if not full.startswith(prefix):
                prefix = prefix.rstrip("\ufffd")
            if not full.startswith(prefix):
                return -1
            return len(prefix)

        lo, hi = 1, len(ids)
        while lo < hi:
            mid = (lo + hi) // 2
            if prefix_len(mid) >= end:
                hi = mid
            else:
                lo = mid + 1
        i = lo - 1
        if 0 <= prefix_len(i) < end <= prefix_len(i + 1) and mask[i]:
            result.append((i, credit, eq))
    return result
