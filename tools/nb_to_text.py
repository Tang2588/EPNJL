#!/usr/bin/env python3
"""Convert a Mathematica notebook (.nb) into readable pseudo-Wolfram text.

Usage::

    python -I nb_to_text.py NOTEBOOK.nb [--styles Input,Text,Output] [--width 400]

Every cell is printed as one block, in notebook order, together with the .nb
line range of its ``Cell[...]`` expression.  Front-end box syntax (``RowBox``,
``FractionBox``, ``SuperscriptBox``, ``\[Sigma]`` escapes, embedded boxes inside
text cells) is flattened to linear pseudo-Wolfram such as ``(x)^(2)``.

The notebook is untrusted input: it is only tokenised and re-printed here, it is
never evaluated, imported or executed.  Standard library only.
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from typing import Iterable, Iterator

# --------------------------------------------------------------------------- lexing

_SPECIAL = set('[]{}(),"')
_NAMED_RE = re.compile(r"\\\[([A-Za-z]+)\]")
_CODE_RE = re.compile(r"\\(?:(?:[.:|][0-9A-Fa-f]+)|[0-7]{3})")

_GREEK_NAMES = (
    "Alpha Beta Gamma Delta Epsilon Zeta Eta Theta Iota Kappa Lambda Mu Nu Xi "
    "Omicron Pi Rho Sigma Tau Upsilon Phi Chi Psi Omega"
).split()
_GREEK = dict(zip(_GREEK_NAMES, "αβγδεζηθικλμνξοπρστυφχψω"))

_NAMED = {
    "Rule": "->", "RuleDelayed": ":>", "Equal": "==", "LongEqual": "==",
    "NotEqual": "!=", "LessEqual": "<=", "GreaterEqual": ">=", "Less": "<",
    "Greater": ">", "Times": "*", "Divide": "/", "PlusMinus": "±", "Minus": "-",
    "CenterDot": ".", "Bullet": "•", "And": "&&", "Or": "||", "Not": "!",
    "ExponentialE": "E", "ImaginaryI": "I", "Infinity": "Infinity",
    "Degree": "Degree", "IndentingNewLine": "\n", "Hyphen": "-", "Dash": "–",
    "LongDash": "—", "InvisibleTimes": " ", "InvisibleComma": "",
    "InvisibleSpace": "", "NoBreak": "", "NonBreakingSpace": " ",
    "ThinSpace": " ", "MediumSpace": " ", "ThickSpace": " ",
    "VeryThinSpace": "", "NegativeThinSpace": "", "Continuation": "",
    "AliasDelimiter": "",
}


def _named(name: str) -> str:
    """Translate a ``\\[Name]`` escape; unknown names are kept verbatim."""
    if name in _GREEK:
        return _GREEK[name]
    if name.startswith("Capital") and name[len("Capital"):] in _GREEK:
        return _GREEK[name[len("Capital"):]].upper()
    return _NAMED.get(name, "\\[" + name + "]")


@dataclass
class Token:
    kind: str  # "[", "]", "{", "}", "(", ")", ",", "str" or "atom"
    text: str
    line: int


def _skip_string(src: str, i: int) -> int:
    """Return the position just past the string literal opening at ``src[i]``."""
    i += 1
    n = len(src)
    while i < n:
        c = src[i]
        if c == "\\":
            i += 2
        elif c == '"':
            return i + 1
        else:
            i += 1
    return i


def _matching_paren(src: str, i: int) -> int:
    """Return the index of the ``)`` closing the ``(`` at ``src[i]``."""
    depth = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c == '"':
            i = _skip_string(src, i)
            continue
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError("unterminated embedded box")


def _read_string(src: str, i: int, line: int) -> tuple[str, int, int]:
    """Read the Mathematica string literal opening at ``src[i]``."""
    out: list[str] = []
    i += 1
    n = len(src)
    while i < n:
        c = src[i]
        if c == '"':
            return "".join(out), i + 1, line
        if c != "\\":
            out.append(c)
            line += c == "\n"
            i += 1
            continue
        nxt = src[i + 1] if i + 1 < n else ""
        if src.startswith("\\!(", i) or src.startswith("\\(", i):
            end = _matching_paren(src, i + (3 if nxt == "!" else 2) - 1)
            body = src[i + (3 if nxt == "!" else 2):end]
            out.append(render_linear(body))
            line += body.count("\n")
            i = end + 1
        elif nxt in ('"', "\\"):
            out.append(nxt)
            i += 2
        elif nxt == "n":
            out.append("\n")
            i += 2
        elif nxt == "t":
            out.append("\t")
            i += 2
        elif nxt in "<>!%@)":
            i += 2
        elif nxt == "\n":  # backslash-newline continuation
            line += 1
            i += 2
            while i < n and src[i] in " \t":
                i += 1
        elif nxt == "[":
            m = _NAMED_RE.match(src, i + 1)
            if m:
                out.append(_named(m.group(1)))
                i = m.end()
            else:
                out.append("\\[")
                i += 2
        else:
            m = _CODE_RE.match(src, i)
            if m:
                digits = m.group(0)[1:]
                code = int(digits[1:], 16) if digits[0] in ".:|" else int(digits, 8)
                out.append(chr(code))
                i = m.end()
            else:
                out.append(nxt)
                i += 2
    return "".join(out), i, line


def tokenize(src: str) -> list[Token]:
    """Split notebook source into tokens, skipping (* comments *)."""
    src = src.replace("\r\n", "\n").replace("\r", "\n")
    tokens: list[Token] = []
    i, n, line = 0, len(src), 1
    while i < n:
        c = src[i]
        if c == "\n":
            line += 1
            i += 1
        elif c.isspace():
            i += 1
        elif src.startswith("(*", i):
            depth = 1
            i += 2
            while i < n and depth:
                if src.startswith("(*", i):
                    depth += 1
                    i += 2
                elif src.startswith("*)", i):
                    depth -= 1
                    i += 2
                else:
                    line += src[i] == "\n"
                    i += 1
        elif c == '"':
            start_line = line
            text, i, line = _read_string(src, i, line)
            tokens.append(Token("str", text, start_line))
        elif src.startswith("->", i) or src.startswith(":>", i):
            tokens.append(Token("rule", src[i:i + 2], line))
            i += 2
        elif c in _SPECIAL:
            tokens.append(Token(c, c, line))
            i += 1
        else:
            j = i
            while (j < n and src[j] not in _SPECIAL and not src[j].isspace()
                   and not src.startswith("->", j) and not src.startswith(":>", j)
                   and not src.startswith("(*", j)):
                j += 1
            tokens.append(Token("atom", src[i:j], line))
            i = j
    return tokens


# -------------------------------------------------------------------------- parsing

@dataclass
class Sym:
    text: str


@dataclass
class Str:
    text: str


@dataclass
class Paren:
    items: list["Node"]


@dataclass
class Brace:
    items: list["Node"]


@dataclass
class Call:
    head: "Node"
    args: list["Node"] = field(default_factory=list)
    line: int = 0
    end_line: int = 0


Node = Sym | Str | Paren | Brace | Call


def _parse_atom_or_call(tokens: list[Token], pos: int) -> tuple[Node, int]:
    tok = tokens[pos]
    node, pos = _parse_one(tokens, pos)
    n = len(tokens)
    while pos < n and tokens[pos].kind == "[":
        args, pos, end_line = _parse_seq(tokens, pos + 1, "]")
        node = Call(node, args, tok.line, end_line)
    return node, pos


def _parse_seq(tokens: list[Token], pos: int, close: str | None) -> tuple[list[Node], int, int]:
    """Parse comma separated expressions up to ``close`` (or to the end)."""
    items: list[Node] = []
    n = len(tokens)
    last_line = tokens[pos - 1].line if pos > 0 and pos - 1 < n else 1
    while pos < n:
        tok = tokens[pos]
        if tok.kind == close:
            return items, pos + 1, tok.line
        if tok.kind == ",":
            pos += 1
            continue
        node, pos = _parse_atom_or_call(tokens, pos)
        if pos < n and tokens[pos].kind == "rule":
            rule_tok = tokens[pos]
            rhs, pos = _parse_atom_or_call(tokens, pos + 1)
            head = "Rule" if rule_tok.text == "->" else "RuleDelayed"
            node = Call(Sym(head), [node, rhs], rule_tok.line, rule_tok.line)
        last_line = tok.line
        items.append(node)
    return items, pos, last_line


def _parse_one(tokens: list[Token], pos: int) -> tuple[Node, int]:
    tok = tokens[pos]
    if tok.kind == "(":
        items, pos, _ = _parse_seq(tokens, pos + 1, ")")
        return Paren(items), pos
    if tok.kind == "{":
        items, pos, _ = _parse_seq(tokens, pos + 1, "}")
        return Brace(items), pos
    if tok.kind == "str":
        return Str(tok.text), pos + 1
    return Sym(tok.text), pos + 1


def parse(src: str) -> list[Node]:
    """Parse notebook source into the list of top-level expressions."""
    return _parse_seq(tokenize(src), 0, None)[0]


def head_name(node: Node) -> str:
    """Name of the head symbol of an expression ("" for strings and lists)."""
    if isinstance(node, Sym):
        return node.text
    if isinstance(node, Paren) and len(node.items) == 1:
        return head_name(node.items[0])
    if isinstance(node, Call):
        return head_name(node.head)
    return ""


# ------------------------------------------------------------------------ rendering

_WRAPPER_HEADS = {
    "FormBox", "StyleBox", "TagBox", "PaneBox", "FrameBox", "AdjustmentBox",
    "ButtonBox", "TogglerBox", "OpenerBox", "DynamicBox", "ErrorBox",
    "RotationBox", "InterpretationBox", "TemplateBox",
}
_GRAPHICS_OPTIONS = {"PlotRange", "AxesLabel", "PlotLabel", "ImageSize", "AspectRatio"}


def _join(parts: Iterable[str]) -> str:
    """Join box parts the way they read as linear Wolfram code."""
    s = " ".join(p for p in parts if p != "")
    s = re.sub(r"[ \t]+([,\];\)\}])", r"\1", s)
    s = re.sub(r"([\(\[\{])[ \t]+", r"\1", s)
    s = re.sub(r"(\w)[ \t]+_", r"\1_", s)
    s = re.sub(r"([:/=!<>+\-.])[ \t]+(?=[=.])", r"\1", s)
    return s


def _cut(text: str, width: int) -> str:
    if len(text) <= width:
        return text
    return text[:width].rstrip() + f" ...[+{len(text) - width} chars]"


def render(node: Node, width: int = 400) -> str:
    """Render a parsed expression (in particular box syntax) as linear text."""
    if isinstance(node, (Sym, Str)):
        return node.text
    if isinstance(node, Paren):
        return "(" + _join(render(a, width) for a in node.items) + ")"
    if isinstance(node, Brace):
        return "{" + ", ".join(render(a, width) for a in node.items) + "}"
    name = head_name(node.head)
    a = node.args
    if name == "RowBox" and a and isinstance(a[0], Brace):
        return _join(render(p, width) for p in a[0].items)
    if name == "FractionBox" and len(a) == 2:
        return f"(({render(a[0], width)})/({render(a[1], width)}))"
    if name == "SqrtBox" and len(a) == 1:
        return f"Sqrt[{render(a[0], width)}]"
    if name == "SuperscriptBox" and len(a) == 2:
        return f"({render(a[0], width)})^({render(a[1], width)})"
    if name == "SubscriptBox" and len(a) == 2:
        return f"({render(a[0], width)})_({render(a[1], width)})"
    if name == "SubsuperscriptBox" and len(a) == 3:
        return f"({render(a[0], width)})_({render(a[1], width)})^({render(a[2], width)})"
    if name == "RadicalBox" and len(a) == 2:
        return f"(({render(a[0], width)})^(1/({render(a[1], width)})))"
    if name in _WRAPPER_HEADS and a:
        return render(a[0], width)
    if name == "DynamicModuleBox" and len(a) > 1:
        return render(a[1], width)
    if name == "TooltipBox" and len(a) == 2:
        return f"{render(a[0], width)} /*{render(a[1], width)}*/"
    if name == "GridBox" and a and isinstance(a[0], Brace):
        rows = [r.items if isinstance(r, Brace) else [r] for r in a[0].items]
        return "\n".join(" | ".join(render(c, width) for c in row) for row in rows)
    if name == "GraphicsBox":
        return _graphics(node, width)
    return name + "[" + ", ".join(_cut(render(x, width), width) for x in a) + "]"


def _graphics(node: Call, width: int) -> str:
    """Summarise a GraphicsBox by its first argument and the informative options."""
    first = node.args[0] if node.args else None
    kind = "{" if isinstance(first, Brace) else head_name(first) if first is not None else ""
    opts = []
    for opt in node.args[1:]:
        if isinstance(opt, Call) and head_name(opt) == "Rule" and head_name(opt.args[0]) in _GRAPHICS_OPTIONS:
            opts.append(f"{head_name(opt.args[0])} -> {_cut(render(opt.args[1], width), width)}")
    return "GraphicsBox[" + kind + (", " + ", ".join(opts) if opts else "") + "]"


def render_linear(body: str) -> str:
    """Render the body of an embedded ``\\!\\( ... \\)`` box found inside a string."""
    body = body.strip()
    if body.startswith("*"):
        body = body[1:]
    try:
        items = parse(body)
    except (IndexError, ValueError):
        return "\\(" + body + "\\)"
    return _join(render(it) for it in items)


def _box_data(node: Node, width: int) -> str:
    inner = node.args[0] if node.args else Str("")
    items = inner.items if isinstance(inner, Brace) else [inner]
    return "\n".join(
        render(it, width) for it in items
        if not (isinstance(it, Str) and it.text.isspace())
    )


def cell_parts(cell: Call, width: int) -> tuple[str, str, str]:
    """Return ``(style, label, text)`` of a ``Cell[...]`` expression."""
    args = cell.args
    style = args[1].text if len(args) > 1 and isinstance(args[1], Str) else ""
    label = ""
    for opt in args[2:]:
        if (isinstance(opt, Call) and head_name(opt) == "Rule"
                and opt.args and head_name(opt.args[0]) == "CellLabel" and len(opt.args) > 1
                and isinstance(opt.args[1], Str)):
            label = opt.args[1].text
    content = args[0] if args else Str("")
    if isinstance(content, Str):
        text = content.text
    elif isinstance(content, Call) and head_name(content) == "BoxData":
        text = _box_data(content, width)
    else:
        text = render(content, width)
    return style, label, text


def iter_cells(node: Node) -> Iterator[Call]:
    """Yield every ``Cell[...]`` below ``node`` in notebook order."""
    if isinstance(node, Call) and head_name(node) == "Cell":
        if node.args and isinstance(node.args[0], Call) and head_name(node.args[0]) == "CellGroupData":
            yield from iter_cells(node.args[0])
        else:
            yield node
    elif isinstance(node, Call) and head_name(node) in ("Notebook", "CellGroupData"):
        for arg in node.args:
            yield from iter_cells(arg)
    elif isinstance(node, Brace):
        for item in node.items:
            yield from iter_cells(item)


def convert(src: str, styles: set[str] | None = None, width: int = 400) -> str:
    """Return the text of all cells of a notebook source, one block per cell."""
    blocks: list[str] = []
    number = 0
    for item in parse(src):
        if not (isinstance(item, Call) and head_name(item) == "Notebook"):
            continue
        for cell in iter_cells(item):
            style, label, text = cell_parts(cell, width)
            if styles is not None and style not in styles:
                continue
            number += 1
            header = f"=== Cell {number}  lines {cell.line}-{cell.end_line}  style={style or '-'}"
            blocks.append(header + (f"  label={label}" if label else "") + " ===\n" + text)
    return "\n\n".join(blocks) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("notebook", help="path of the .nb file (read only, never executed)")
    parser.add_argument("--styles", default="", help="comma separated cell styles to keep")
    parser.add_argument("--width", type=int, default=400, help="truncate long box arguments to")
    args = parser.parse_args(argv)
    with open(args.notebook, encoding="utf-8", errors="replace") as handle:
        src = handle.read()
    styles = {s.strip() for s in args.styles.split(",") if s.strip()} or None
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stdout.write(convert(src, styles, args.width))
    return 0


if __name__ == "__main__":
    sys.exit(main())
