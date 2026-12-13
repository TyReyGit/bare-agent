"""ReAct agent tools: sandboxed file reads, shell execution, and arithmetic.

Each function is a self-contained "tool" meant to be exposed to an LLM in a
ReAct-style loop. They never raise on expected failure modes; instead they
return a string that explains what went wrong and how to correct the next
call, since that string is what the calling model will see and act on.

One function here is deliberately NOT a tool. run_bash_approved() is the
executor for the ask-first permission tier and must never appear in the
registry the model selects from. See its docstring.
"""

from __future__ import annotations

import ast
import math
import operator
import shlex
import subprocess
from pathlib import Path
from typing import Callable

from bare_agent import memory

# Anchored to the repo root via this file's location, not the process
# working directory — a relative path would make "inside the workspace"
# mean something different depending on where the agent was launched from.
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
WORKSPACE_DIR = _REPO_ROOT / "workspace"

# Allowlist, not denylist: an unknown command is refused rather than permitted.
# A denylist fails open — shell syntax offers too many ways around it — while
# this fails closed. These are read-only inspection commands, which is all the
# agent needs inside a sandboxed workspace.
#
# Public (no leading underscore): permissions.classify() imports this directly
# so the permission gate and this executor can never disagree about which
# programs are read-only. Same reasoning as prepare_command being public.
ALLOWED_COMMANDS = frozenset(
    {"ls", "cat", "grep", "wc", "find", "head", "tail", "sort", "uniq", "echo"}
)

# Workspace-confined, additive mutations. Not new agent capability — these
# stay refused with no human present. They exist so a human can approve
# them interactively; that's what makes the ask-first tier real rather
# than ceremonial. 'rm' is deliberately absent — deletion gets its own
# decision later, not a quiet arrival inside this batch.
#
# Public for the same reason as ALLOWED_COMMANDS above.
ASK_FIRST_COMMANDS = frozenset({"mkdir", "touch", "cp", "mv"})

# The set reachable only through run_bash_approved(), i.e. only after a human
# has said yes. run_bash() itself is still limited to ALLOWED_COMMANDS, so
# widening this set cannot widen what the model can reach unattended.
_APPROVED_COMMANDS = ALLOWED_COMMANDS | ASK_FIRST_COMMANDS

# Some allowlisted commands take options that turn them into execution or write
# primitives, which would defeat the allowlist without any shell involved:
# find's -exec family runs arbitrary programs, its -delete and -fprint* family
# write files, and sort's --compress-program runs a program while -o overwrites
# one. Scoped per command because the same spelling is harmless elsewhere —
# 'grep -o' and find's '-o' (logical OR) are both read-only.
_BANNED_OPTIONS: dict[str, frozenset[str]] = {
    "find": frozenset(
        {
            "-exec",
            "-execdir",
            "-ok",
            "-okdir",
            "-delete",
            "-fprintf",
            "-fprint",
            "-fls",
        }
    ),
    "sort": frozenset({"--compress-program", "-o", "--output"}),
}

_BASH_TIMEOUT_SECONDS = 10

# The most characters of tool output the model sees in one result. Counted in
# characters, not tokens: no tokenizer dependency, and it is the same number
# for every provider. Applied once, at dispatch (agent._execute_tool), after
# the permission gate. The truncation marker appended after the kept head is
# not counted in it.
MAX_TOOL_OUTPUT_CHARS = 8000


class PagedOutput(str):
    """A tool result that is already bounded and carries its own marker.

    read_file pages long files itself, so it can say which lines were shown
    and what start_line to ask for next. Its page is up to
    MAX_TOOL_OUTPUT_CHARS of content plus that marker, which is longer than
    the cap, so cap_output() would cut the marker off. cap_output() returns a
    PagedOutput unchanged instead.

    This is a type rather than a check for marker text on purpose: a file or
    command whose output ends in a fake "[truncated: ...]" line must not be
    able to get past the cap. Only code can make a PagedOutput. Tool output
    cannot.
    """


def cap_output(text: str) -> str:
    """Bound one tool result to MAX_TOOL_OUTPUT_CHARS of content.

    Keeps the head and appends a marker saying how much was shown out of how
    much, and what to do next. No middle elision: the head is what the
    command produced first, and a narrower command is how to get the rest.
    Text already within the cap, and PagedOutput, come back unchanged.
    """
    if isinstance(text, PagedOutput) or len(text) <= MAX_TOOL_OUTPUT_CHARS:
        return text
    return (
        text[:MAX_TOOL_OUTPUT_CHARS]
        + f"\n[truncated: showed the first {MAX_TOOL_OUTPUT_CHARS:,} of "
        f"{len(text):,} characters. Narrow the command's output to see the rest.]"
    )


# calculate() limits. Each keeps one call fast and its result printable, so
# the tool always returns a string instead of hanging or raising.
#
# Checked before ast.parse: parsing time, memory and recursion all grow with
# the length of the source, so a length cap is the only check that bounds them.
MAX_EXPRESSION_CHARS = 1000

# Checked on the parsed tree, without recursion, before evaluation:
# _eval_node recurses once per level, so this bounds its stack depth.
MAX_NESTING_DEPTH = 100

# The largest int, in bits, that may appear as a literal or as any
# intermediate result (about 3,000 digits). Multiplying two numbers this size
# is fast; pow is checked before it runs, since it is the one operator that
# can build a huge number from small operands. Must stay below the int-to-str
# limit (4300 digits, about 14,284 bits) so str(result) cannot raise.
MAX_INT_BITS = 10_000

_SIMPLIFY_ADVICE = "Simplify the expression or split it into smaller steps."
_TOO_DEEP = f"it is nested too deeply to evaluate. {_SIMPLIFY_ADVICE}"
_NOT_FINITE = (
    "the result is too large for calculate to represent as a finite number. "
    "Check the expression for a mistake."
)
_NOT_REAL = (
    "the result is not a real number (e.g. a fractional power of a negative "
    "number). calculate only returns real numbers; check the expression for "
    "a mistake."
)

_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def read_file(path: str, start_line: int = 1) -> str:
    """Read a text file from the sandboxed workspace/ directory, a page at a time.

    A file that fits in MAX_TOOL_OUTPUT_CHARS, read from line 1, comes back
    exactly as stored. Otherwise this returns whole lines from start_line
    onward, as many as fit in MAX_TOOL_OUTPUT_CHARS, followed by a marker
    naming the lines shown, the total, and the start_line that continues.
    Lines are split on '\\n' only, so numbering matches grep -n and sed -n.

    Args:
        path: Path to the file, relative to workspace/. Absolute paths and
            paths containing '..' are rejected.
        start_line: 1-based line to start from. Default 1. A whole-number
            float (41.0) is accepted, since some providers send integer
            arguments that way; bool, str and fractional values are not.

    Returns:
        The file's contents, or one page of them with a continuation marker,
        on success. On failure, a message describing the problem and the
        call that would work instead.

    Tool schema notes:
        name: read_file
        description: Read a text file from the workspace directory. Long
            files come back one page at a time, ending in a note that gives
            the start_line for the next page.
        parameters:
            path (string, required): Relative path to the file within
                workspace/, e.g. "notes.txt" or "data/input.csv".
            start_line (integer, optional): 1-based line to start reading
                from. Default 1.
    """
    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)

    if not path or not path.strip():
        return "No path given. Provide a non-empty relative path within workspace/."

    candidate = Path(path)
    if candidate.is_absolute() or ".." in candidate.parts:
        return (
            f"Invalid path '{path}': only relative paths inside workspace/ are "
            "allowed, and '..' segments are not permitted. Provide a path like "
            "'file.txt' or 'subdir/file.txt'."
        )

    resolved_workspace = WORKSPACE_DIR.resolve()
    resolved_target = (WORKSPACE_DIR / candidate).resolve()
    if resolved_workspace not in resolved_target.parents and resolved_target != resolved_workspace:
        return (
            f"Invalid path '{path}': resolves outside of workspace/. Provide a "
            "path contained within the workspace directory."
        )

    if not resolved_target.exists():
        available = sorted(
            str(p.relative_to(resolved_workspace))
            for p in resolved_workspace.rglob("*")
            if p.is_file()
        )
        listing = ", ".join(available) if available else "(none)"
        return f"File '{path}' not found in workspace/. Files present: [{listing}]"

    if resolved_target.is_dir():
        entries = sorted(p.name for p in resolved_target.iterdir())
        listing = ", ".join(entries) if entries else "(empty)"
        return f"'{path}' is a directory, not a file. Contents: [{listing}]"

    try:
        text = resolved_target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return (
            f"File '{path}' could not be decoded as UTF-8 text. It may be a "
            "binary file; this tool only supports reading text files."
        )
    except OSError as exc:
        return f"Could not read '{path}': {exc}"

    return _page(path, text, start_line)


def _as_line_number(value: object) -> int | None:
    """start_line as an int, or None if it is not a whole number.

    bool is excluded even though it subclasses int: True would otherwise read
    as line 1 and hide a malformed call.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _split_lines(text: str) -> list[str]:
    """Split on '\\n' only, keeping each line's ending.

    Joining the result gives back `text` exactly. str.splitlines() is not
    used because it also breaks on \\r, \\x0c, \\u2028 and others, which would
    make line numbers disagree with grep -n.
    """
    parts = text.split("\n")
    lines = [part + "\n" for part in parts[:-1]]
    if parts[-1]:
        lines.append(parts[-1])
    return lines


def _page(path: str, text: str, start_line: object) -> str:
    """One page of `text` from start_line, per read_file's contract."""
    start = _as_line_number(start_line)
    if start is None:
        return (
            f"start_line must be a whole number like 1 or 41, got {start_line!r} "
            f"({type(start_line).__name__}). Call read_file with an integer "
            "start_line, or leave it out to read from line 1."
        )
    if start < 1:
        return (
            f"start_line must be 1 or more (lines are numbered from 1); got {start}. "
            "Call read_file with start_line=1 to read from the top."
        )

    if start == 1 and len(text) <= MAX_TOOL_OUTPUT_CHARS:
        return text

    lines = _split_lines(text)
    total = len(lines)
    if start > total:
        return (
            f"start_line={start} is past the end of '{path}', which has {total} "
            f"line{'' if total == 1 else 's'}. Call read_file with a start_line "
            f"from 1 to {total}."
            if total
            else f"start_line={start} is past the end of '{path}', which has 0 "
            "lines: the file is empty. There is nothing more to read."
        )

    first = lines[start - 1]
    if len(first) > MAX_TOOL_OUTPUT_CHARS:
        if start < total:
            next_step = f"Call read_file with start_line={start + 1} to continue after it."
        else:
            next_step = "It is the last line of the file."
        return PagedOutput(
            first[:MAX_TOOL_OUTPUT_CHARS]
            + f"\n[truncated: line {start} of {total} is {len(first):,} characters "
            f"long; showed its first {MAX_TOOL_OUTPUT_CHARS:,}. read_file cannot "
            f"show the rest of this line. {next_step}]"
        )

    shown: list[str] = []
    size = 0
    for line in lines[start - 1 :]:
        if size + len(line) > MAX_TOOL_OUTPUT_CHARS:
            break
        shown.append(line)
        size += len(line)

    end = start + len(shown) - 1
    content = "".join(shown)
    if end == total:
        return PagedOutput(content)
    return PagedOutput(
        content
        + f"[truncated: showed lines {start}–{end} of {total}. Call read_file "
        f"with start_line={end + 1} to continue.]"
    )


def extract_program(command: str) -> str | None:
    """Return the first token of a shell command, or None if unparseable.

    Used by permissions.classify() to determine a run_bash call's tier from
    the program name alone, before prepare_command() performs full
    validation. Kept separate from prepare_command so a banned-option or
    glob failure — a validation concern, not a permission concern — can
    never silently prevent tier classification: classify() needs an answer
    for every command string, including ones that will go on to be refused.
    """
    if not command or not command.strip():
        return None
    try:
        parts = shlex.split(command)
    except ValueError:
        return None
    return parts[0] if parts else None


def prepare_command(
    command: str, allowed: frozenset[str]
) -> tuple[list[str] | None, str | None]:
    """Parse and validate a command string against an allowlist.

    Exactly one of the two returned values is None. On success, returns the
    argv token list and None. On refusal, returns None and the explanatory
    string the caller should surface.

    Public rather than private because permissions.classify() imports it: the
    permission gate and the executor must agree about what a command is, and
    the only way to guarantee that is for them to run the same parser rather
    than two implementations that can drift apart.

    Args:
        command: The raw command string.
        allowed: The set of program names permitted for this call site.
    """
    if not command or not command.strip():
        return None, "No command given. Provide a non-empty shell command to run."

    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)

    try:
        parts = shlex.split(command)
    except ValueError as exc:
        return None, (
            f"Could not parse command '{command}': {exc}. Check for unmatched "
            "quotes."
        )

    if not parts:
        return None, "No command given. Provide a non-empty shell command to run."

    program = parts[0]
    if program not in allowed:
        allowed_list = ", ".join(sorted(allowed))
        return None, (
            f"Command '{program}' is not permitted. This sandbox allows only "
            f"read-only inspection commands: {allowed_list}. Pipes, redirection "
            "and command chaining are also unavailable — run one command at a "
            "time and combine the results yourself."
        )

    banned_option = _banned_option_in(program, parts[1:])
    if banned_option is not None:
        return None, (
            f"Option '{banned_option}' is not permitted: it lets '{program}' run "
            f"another program or write files, and this sandbox is inspection-only. "
            f"Re-run '{program}' without it."
        )

    globbed = [arg for arg in parts[1:] if "*" in arg or "?" in arg]
    if globbed:
        return None, (
            f"Argument '{globbed[0]}' looks like a glob pattern, but this "
            "sandbox runs commands directly rather than through a shell, so "
            "'*' and '?' are passed through literally and will not match any "
            "files. Name files explicitly, or use 'find' or 'grep -r' to "
            "search recursively instead."
        )

    return parts, None


def _execute(parts: list[str], command: str) -> str:
    """Run a validated argv list inside the workspace and format the result.

    Assumes `parts` has already been through prepare_command(). Kept separate
    so both executors share one subprocess call site and one error contract.
    """
    # argv form, never shell=True: the allowlist is checked against these exact
    # tokens, so these must be what actually executes. Handing the raw string to
    # a shell would let it re-parse operators the allowlist never inspected.
    try:
        result = subprocess.run(
            parts,
            capture_output=True,
            text=True,
            timeout=_BASH_TIMEOUT_SECONDS,
            cwd=WORKSPACE_DIR,
        )
    except subprocess.TimeoutExpired:
        return (
            f"Command timed out after {_BASH_TIMEOUT_SECONDS} seconds: '{command}'. "
            "Try a faster command, or one that doesn't block waiting for input."
        )
    except OSError as exc:
        # With no shell in the loop, a missing or unrunnable binary raises here
        # instead of exiting non-zero. This function's contract is to return an
        # explanatory string rather than raise, so it has to be caught.
        return (
            f"Could not run '{parts[0]}': {exc}. It may not be installed or not "
            "on PATH."
        )

    if result.returncode == 0:
        return result.stdout

    stderr = result.stderr.strip()
    hint = ""
    lowered = stderr.lower()
    if "not found" in lowered or "not recognized" in lowered:
        hint = (
            "\nHint: the program may not be installed or not on PATH. Check "
            "the spelling, or try an alternative command."
        )
    elif "permission denied" in lowered:
        hint = "\nHint: the command lacks permission to run or access a resource."
    elif "no such file or directory" in lowered:
        hint = "\nHint: check that the file or directory path is correct."

    message = stderr if stderr else f"Command exited with status {result.returncode}."
    return f"{message}{hint}"


def run_bash(command: str) -> str:
    """Execute a read-only inspection command and return its output.

    This is the model-facing executor. Its allowlist is ALLOWED_COMMANDS and
    nothing else; the mutating commands in ASK_FIRST_COMMANDS are refused here
    no matter what the permission gate decided, so a bypassed or unwired gate
    cannot make this function more permissive than it is today.

    Args:
        command: The shell command to run.

    Returns:
        Standard output on success. On failure (non-zero exit, timeout, or
        the command not being found), a message including stderr and a hint
        about likely causes so the caller can adjust the command.

    Tool schema notes:
        name: run_bash
        description: Run a read-only inspection command and return its
                stdout. Allowed: ls, cat, grep, wc, find, head, tail, sort,
                uniq, echo. No pipes, redirection or chaining. Times out
                after 10 seconds.
        parameters:
            command (string, required): The command to execute, e.g.
                "ls -la" or "grep overdue notes.txt".
    """
    parts, error = prepare_command(command, ALLOWED_COMMANDS)
    if error is not None:
        return error
    assert parts is not None
    return _execute(parts, command)


def run_bash_approved(command: str) -> str:
    """Execute a command a human has explicitly approved. NOT A TOOL.

    This function must never be registered in the tool dispatch table. The
    model selects tools by emitting a name; if this name is not in the table,
    no string the model can produce reaches this code path. That is what makes
    the ask-first tier a constraint rather than a preference — the same
    argument as memory's VERIFIED tier being reachable only from __main__.

    The only legitimate caller is the human-approval branch of the agent loop,
    after a person has answered yes at an interactive prompt.

    Beyond the wider allowlist, this adds a check run_bash does not need: the
    mutating commands can write anywhere the process can reach, and cwd only
    governs where *relative* paths resolve. Absolute paths and '..' segments
    are therefore rejected outright, matching read_file. Relative paths without
    '..' always resolve inside the workspace, so nothing legitimate is refused.

    Args:
        command: The approved command string, as shown to the human.

    Returns:
        Standard output on success, or an explanatory failure string.
    """
    parts, error = prepare_command(command, _APPROVED_COMMANDS)
    if error is not None:
        return error
    assert parts is not None

    escaping = _path_escaping_workspace(parts[1:])
    if escaping is not None:
        return (
            f"Argument '{escaping}' points outside the workspace directory. "
            "Approved commands are still confined to workspace/: use a relative "
            "path with no '..' segments, e.g. 'notes.txt' or 'subdir/notes.txt'."
        )

    return _execute(parts, command)


def _banned_option_in(program: str, args: list[str]) -> str | None:
    """Return the first option in `args` that `program` must not be given.

    Returns None when every argument is acceptable. Long options are compared
    on their name only, so '--compress-program=gzip' and '--compress-program
    gzip' are both caught.
    """
    banned = _BANNED_OPTIONS.get(program)
    if banned is None:
        return None

    for arg in args:
        name = arg.split("=", 1)[0]
        if name in banned:
            return name

    return None


def _path_escaping_workspace(args: list[str]) -> str | None:
    """Return the first argument that could name a location outside workspace/.

    Arguments beginning with '-' are treated as options and skipped. Everything
    else is treated as a possible path and must be relative with no '..'
    segments. Non-path arguments (a grep pattern, an echo string) are relative
    and '..'-free by construction, so they pass without special-casing.
    """
    for arg in args:
        if arg.startswith("-"):
            continue
        candidate = Path(arg)
        if candidate.is_absolute() or ".." in candidate.parts:
            return arg

    return None


def calculate(expression: str) -> str:
    """Safely evaluate a basic arithmetic expression.

    Supports +, -, *, /, //, %, ** and parentheses over int/float literals.
    Does not use eval(); the expression is parsed into an AST and only a
    whitelist of numeric operator nodes is evaluated.

    Bounded for any input: expressions over MAX_EXPRESSION_CHARS or nested
    deeper than MAX_NESTING_DEPTH, ints over MAX_INT_BITS, non-finite floats
    and complex results are all refused with an explanatory string.

    Args:
        expression: The arithmetic expression to evaluate, e.g. "2 + 3 * 4".

    Returns:
        The numeric result as a string on success. On failure, a message
        explaining what was invalid about the expression.

    Tool schema notes:
        name: calculate
        description: Evaluate a basic arithmetic expression (+, -, *, /, //,
            %, **, parentheses) and return the numeric result.
        parameters:
            expression (string, required): The arithmetic expression to
                evaluate, e.g. "(2 + 3) * 4".
    """
    if not expression or not expression.strip():
        return "No expression given. Provide an arithmetic expression, e.g. '2 + 2'."

    # The expression is not echoed here: it may be arbitrarily long.
    if len(expression) > MAX_EXPRESSION_CHARS:
        return (
            f"Invalid expression: it is {len(expression):,} characters long; the "
            f"limit is {MAX_EXPRESSION_CHARS:,}. Split the calculation into "
            "smaller steps and call calculate once per step."
        )

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        return f"Invalid expression '{expression}': {exc.msg}."
    except RecursionError:
        # Backstop: the length cap should keep the parser well clear of this.
        return f"Invalid expression '{expression}': {_TOO_DEEP}"

    depth = _nesting_depth(tree.body)
    if depth > MAX_NESTING_DEPTH:
        return (
            f"Invalid expression '{expression}': its operations are nested "
            f"{depth} deep; the limit is {MAX_NESTING_DEPTH}. {_SIMPLIFY_ADVICE}"
        )

    try:
        result = _eval_node(tree.body)
    except _CalculationError as exc:
        return f"Invalid expression '{expression}': {exc}"
    except ZeroDivisionError:
        return f"Invalid expression '{expression}': division by zero."
    except OverflowError:
        # An int too large to convert to float, or a float operation that
        # raises rather than returning inf (e.g. 2.0**10000).
        return f"Invalid expression '{expression}': {_NOT_FINITE}"
    except RecursionError:
        # Backstop: the depth check should make this unreachable.
        return f"Invalid expression '{expression}': {_TOO_DEEP}"

    return str(result)


class _CalculationError(Exception):
    """Raised for expression content that calculate() cannot evaluate."""


def _eval_node(node: ast.AST) -> float:
    """Evaluate one node. Every literal and every result goes through
    _check_result, so no out-of-range value reaches the next operation."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise _CalculationError(
                f"only numeric literals are allowed, got {node.value!r}."
            )
        return _check_result(node.value)

    if isinstance(node, ast.BinOp):
        # Looked up on every call, not cached, so tests can substitute pow.
        op_func = _BIN_OPS.get(type(node.op))
        if op_func is None:
            raise _CalculationError(
                f"operator '{type(node.op).__name__}' is not supported. "
                "Allowed operators: + - * / // % **."
            )
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow):
            _check_pow_size(left, right)
        return _check_result(op_func(left, right))

    if isinstance(node, ast.UnaryOp):
        unary_op_func = _UNARY_OPS.get(type(node.op))
        if unary_op_func is None:
            raise _CalculationError(
                f"unary operator '{type(node.op).__name__}' is not supported."
            )
        return _check_result(unary_op_func(_eval_node(node.operand)))

    raise _CalculationError(
        f"unsupported syntax: '{type(node).__name__}'. Only numbers and "
        "+ - * / // % ** with parentheses are allowed."
    )


def _nesting_depth(root: ast.AST) -> int:
    """The number of nested operations in the tree: 0 for "1", 1 for "2 + 3".

    Walks with an explicit stack rather than recursion, so a tree too deep
    for _eval_node cannot make this check fail the same way.
    """
    deepest = 0
    stack: list[tuple[ast.AST, int]] = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        deepest = max(deepest, depth)
        stack.extend((child, depth + 1) for child in ast.iter_child_nodes(node))
    return deepest


def _int_too_large() -> _CalculationError:
    # Built at raise time so the message always matches MAX_INT_BITS.
    digits = int(MAX_INT_BITS * math.log10(2))
    return _CalculationError(
        f"the result is too large for calculate (integers are limited to "
        f"{MAX_INT_BITS:,} bits, about {digits:,} digits). Check the "
        "expression for a mistake."
    )


def _check_result(value: object) -> float:
    """Return value if calculate may use it; raise _CalculationError if not.

    Typed as object because pow is untyped at runtime: (-8)**0.5 is complex.
    """
    if isinstance(value, complex):
        raise _CalculationError(_NOT_REAL)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise _CalculationError(_NOT_FINITE)
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        if value.bit_length() > MAX_INT_BITS:
            raise _int_too_large()
        return value
    raise _CalculationError(
        f"the result has unexpected type '{type(value).__name__}'. Only real "
        "numbers are supported."
    )


def _check_pow_size(base: float, exponent: float) -> None:
    """Refuse an int power whose result would be over MAX_INT_BITS, before
    computing it.

    For |base| > 1 and exponent > 0, base**exponent has at least
    (abs(base).bit_length() - 1) * exponent + 1 bits, so a lower bound over
    the limit means the result would be refused anyway. When the bound is
    within the limit the true size is at most twice it, which is cheap to
    compute and is then checked exactly by _check_result. Float powers are
    O(1) and need no pre-check: they overflow or return a float.
    """
    if (
        isinstance(base, int)
        and isinstance(exponent, int)
        and abs(base) > 1
        and exponent > 0
        and (abs(base).bit_length() - 1) * exponent > MAX_INT_BITS
    ):
        raise _int_too_large()


def save_memory(content: str, basis: str) -> str:
    """Persist a fact for future runs of this agent.

    Entries saved through this tool are always stored as unverified and
    expire automatically - this tool has no argument that produces a
    verified, permanent entry. That tier only exists for facts a human has
    separately confirmed outside this loop. Treat this as a note for a
    future run to sanity-check, not a way to make something permanently
    true by asserting it.

    Args:
        content: The fact to remember.
        basis: What you're grounding this in, so a future reader can judge
            it - e.g. "output of run_bash: wc -l tests/" or "the user
            stated this directly in the conversation".

    Returns:
        A confirmation string including the expiry, or an explanation of
        what was missing if the call was malformed.

    Tool schema notes:
        name: save_memory
        description: Save a fact for future runs of this agent to see.
            Always stored as unverified with an automatic expiry - this
            tool cannot create a permanent or verified entry.
        parameters:
            content (string, required): The fact to remember, e.g. "tests
                run via pytest tests/ -v".
            basis (string, required): What this is grounded in, e.g.
                "output of run_bash: wc -l tests/".
    """
    return memory.write_derived_memory(content, basis)
