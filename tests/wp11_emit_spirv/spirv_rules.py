"""Blueprint section 2.4 restated over emitted words, sharing nothing with the emitter.

`check_module(data, layout, name)` raises AssertionError on the first rule a module breaks and returns
facts for the per-case expectations. It is not `spirv-val`: it knows only the instructions the emitter
uses, but it runs where no SPIR-V tool is installed, and it checks what `spirv-val` cannot know, such
as the exact interface, the exact capability set and the member offsets of the chosen layout."""

from __future__ import annotations

from dataclasses import dataclass, field
import struct

VOID, BOOL, INT, FLOAT, VECTOR, MATRIX, IMAGE, SAMPLER, SAMPLED, ARRAY, RT_ARRAY, STRUCT = 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30
POINTER, FN_TYPE, CONSTANT, FUNCTION, PARAM, FN_END, CALL, VARIABLE, LABEL = 32, 33, 43, 54, 55, 56, 57, 59, 248
LOOP_MERGE, SEL_MERGE, BRANCH, COND, SWITCH = 246, 247, 249, 250, 251
TERMINATORS = {BRANCH, COND, SWITCH, 253, 254, 255}
FORBIDDEN = {1: "OpUndef", 10: "OpExtension", 48: "OpSpecConstantTrue", 49: "OpSpecConstantFalse", 50: "OpSpecConstant",
             51: "OpSpecConstantComposite", 52: "OpSpecConstantOp", 245: "OpPhi", 252: "OpKill"}
BLOCK, COL_MAJOR, ARRAY_STRIDE, MATRIX_STRIDE, BUILTIN, NON_WRITABLE, NON_READABLE, BINDING, SET, OFFSET = 2, 5, 6, 7, 11, 24, 25, 33, 34, 35
UNIFORM_CONSTANT, INPUT, UNIFORM, OUTPUT, WORKGROUP, FUNCTION_SC, PUSH, STORAGE = 0, 1, 2, 3, 4, 7, 9, 12
NO_RESULT = {14, 15, 16, 17, 62, 71, 72, 99, 224, 228, 331, 5380, FN_END, LOOP_MERGE, SEL_MERGE, *TERMINATORS}
ONLY_RESULT = {11, LABEL, *range(19, 34)}          # result id but no type id


@dataclass
class Facts:
    functions: int = 0
    demotes: int = 0
    capabilities: set = field(default_factory=set)
    interfaces: dict = field(default_factory=dict)  # entry name -> interface ids
    storage: dict = field(default_factory=dict)     # variable id -> storage class
    execution_models: dict = field(default_factory=dict)


def instructions(words):
    pc = 5
    while pc < len(words):
        wc, op = words[pc] >> 16, words[pc] & 0xFFFF
        assert wc >= 1 and pc + wc <= len(words), f"bad word count at {pc}"
        yield op, words[pc + 1:pc + wc]
        pc += wc


def text(ws):
    raw = struct.pack(f"<{len(ws)}I", *ws)
    end = raw.index(0)
    used = end // 4 + 1
    assert not any(raw[end:used * 4]), "name padding"
    return raw[:end].decode(), ws[used:]


def align_up(x, a):
    return (x + a - 1) // a * a


class Layout:
    """Alignment and size of a type under `scalar`, `std430` or `std140` (blueprint section 3)."""

    def __init__(self, types, consts, rule):
        self.t, self.c, self.rule = types, consts, rule

    def of(self, tid):
        op, a = self.t[tid]
        if op in (INT, FLOAT):
            return 4, 4
        if op == VECTOR:
            n = a[1]
            return (4 if self.rule == "scalar" else {2: 8, 3: 16, 4: 16}[n]), 4 * n
        if op == MATRIX:
            al, stride = self.matrix(tid)
            return al, stride * a[1]
        if op in (ARRAY, RT_ARRAY):
            al, stride = self.array(tid)
            return al, stride * (self.c[a[1]] if op == ARRAY else 0)
        assert op == STRUCT, f"type {op} in a block"
        offsets, al, end = self.members(tid)
        return al, align_up(end, al)

    def matrix(self, tid):
        al, size = self.of(self.t[tid][1][0])
        if self.rule == "std140":
            al = max(al, 16)
        return al, align_up(size, al)

    def array(self, tid):
        al, size = self.of(self.t[tid][1][0])
        if self.rule == "std140":
            al = align_up(al, 16)
        return al, align_up(size, al)

    def members(self, tid):
        offsets, end, al = [], 0, 4
        for m in self.t[tid][1]:
            ma, ms = self.of(m)
            end = align_up(end, ma)
            offsets.append(end)
            end += ms
            al = max(al, ma)
        return offsets, (align_up(al, 16) if self.rule == "std140" else al), end


def check_module(data: bytes, layout: str, name: str) -> Facts:
    assert len(data) % 4 == 0
    words = struct.unpack(f"<{len(data) // 4}I", data)
    assert words[:3] == (0x07230203, 0x00010600, 0) and words[4] == 0, f"{name}: header"
    facts = Facts()
    types, consts, variables, defined = {}, {}, {}, set()
    decorations, members, declared, entries, modes = {}, {}, set(), [], {}
    ops, fns, fn, block = set(), {}, None, None

    for op, a in instructions(words):
        assert op not in FORBIDDEN, f"{name}: {FORBIDDEN[op]}"
        ops.add(op)
        if op not in NO_RESULT:
            rid = a[0] if op in ONLY_RESULT else a[1]
            assert rid not in defined, f"{name}: id {rid} defined twice"
            defined.add(rid)
        if op in (11, 14):
            assert fn is None and not types, f"{name}: preamble out of order"
        elif op == 17:
            facts.capabilities.add(a[0])
        elif op == 15:
            entry, interface = text(a[2:])
            entries.append((a[0], a[1], entry, interface))
        elif op in (16, 331):
            modes.setdefault(a[0], []).append((a[1], a[2:]))
        elif op == 71:
            decorations.setdefault(a[0], {})[a[1]] = a[2:]
        elif op == 72:
            members.setdefault(a[0], {}).setdefault(a[1], {})[a[2]] = a[3:]
        elif VOID <= op <= FN_TYPE:
            if op not in (ARRAY, RT_ARRAY, STRUCT):
                assert (op, a[1:]) not in declared, f"{name}: type {op} {a[1:]} declared twice"
                declared.add((op, a[1:]))
            types[a[0]] = (op, a[1:])
        elif 41 <= op <= 46:
            assert (op, a[0], a[2:]) not in declared, f"{name}: constant declared twice"
            declared.add((op, a[0], a[2:]))
            if op == CONSTANT:
                consts[a[1]] = a[2]
        elif op == VARIABLE and fn is None:
            assert a[2] != FUNCTION_SC, f"{name}: Function variable at module scope"
            assert len(a) == (4 if a[2] == WORKGROUP else 3), f"{name}: only Workgroup variables are initialized"
            variables[a[1]] = (a[2], types[a[0]][1][1])
        elif op == FUNCTION:
            fn = fns[a[1]] = {"calls": set(), "uses": set(), "blocks": [], "merges": []}
            facts.functions += 1
        elif op == PARAM:
            assert types[a[0]][0] not in (IMAGE, SAMPLER, SAMPLED, POINTER), f"{name}: resource or pointer passed to a function"
        elif op == FN_END:
            check_blocks(fn, name)
            fn = None
        elif op == LABEL:
            block = {"id": a[0], "to": [], "body": 0, "loop": None}
            fn["blocks"].append(block)
        else:
            assert fn is not None and block is not None, f"{name}: op {op} outside a block"
            if op == VARIABLE:
                assert a[2] == FUNCTION_SC and len(fn["blocks"]) == 1 and block["body"] == 0, f"{name}: variable not at the start of the first block"
                continue
            block["body"] += 1
            operands = a if op in NO_RESULT else a[2:]
            if op == CALL:
                fn["calls"].add(a[2])
            elif op == SEL_MERGE:
                fn["merges"].append((block["id"], a[0]))
            elif op == LOOP_MERGE:
                fn["merges"] += [(block["id"], a[1]), (block["id"], a[0])]
                block["loop"] = a[1]
            elif op == BRANCH:
                block["to"] = [a[0]]
            elif op == COND:
                assert a[1] != a[2], f"{name}: both targets equal"
                block["to"] = [a[1], a[2]]
            elif op == SWITCH:
                block["to"] = [a[1], *a[3::2]]
            if op == 5380:
                facts.demotes += 1
            # A module-scope variable is only ever named by a pointer operand.
            pointers = {62: operands[:1], 228: operands[:1]}.get(op, operands[:1] if op in (61, 65, 68) or 227 <= op <= 242 else ())
            fn["uses"] |= {p for p in pointers if p in variables}

    assert defined == set(range(1, words[3])), f"{name}: ids are not dense below the bound"
    expected_caps = {1} | ({50} if ops & {103, 104, 106} else set()) | ({51} if ops & set(range(210, 216)) else set()) | ({5379} if 5380 in ops else set())
    assert facts.capabilities == expected_caps, f"{name}: capabilities {facts.capabilities}, expected {expected_caps}"

    check_variables(name, layout, types, consts, variables, decorations, members)
    facts.storage = {vid: sc for vid, (sc, _) in variables.items()}
    for model, fid, entry, interface in entries:
        reach, todo = set(), [fid]
        while todo:
            f = todo.pop()
            if f not in reach:
                reach.add(f)
                todo += fns[f]["calls"]
        used = set().union(*(fns[f]["uses"] for f in reach))
        listed = set(interface)
        assert len(listed) == len(interface), f"{name}/{entry}: interface lists a variable twice"
        io = {v for v in listed if variables[v][0] in (INPUT, OUTPUT)}
        assert listed - io == used - io, f"{name}/{entry}: interface {sorted(listed)}, call tree uses {sorted(used)}"
        assert used <= listed, f"{name}/{entry}: uses a variable its interface does not list"
        got = {m for m, _ in modes.get(fid, [])}
        depth = any(decorations.get(v, {}).get(BUILTIN) == (22,) for v in listed)
        want = {0: set(), 4: {7} | ({12} if depth else set()), 5: {38}}[model]
        assert got == want, f"{name}/{entry}: execution modes {got}, expected {want}"
        if model == 5:
            assert all(c in consts for c in modes[fid][0][1]), f"{name}/{entry}: workgroup size is not constant"
        facts.interfaces[entry] = interface
        facts.execution_models[entry] = model
    reachable, todo = set(), [e[1] for e in entries]
    while todo:
        f = todo.pop()
        if f not in reachable:
            reachable.add(f)
            todo += fns[f]["calls"]
    assert reachable == set(fns), f"{name}: a function no entry point reaches"
    return facts


def check_blocks(fn, name):
    """Branch targets exist, merge and continue blocks come after their header, only back edges go back."""
    order = {b["id"]: i for i, b in enumerate(fn["blocks"])}
    assert len(order) == len(fn["blocks"])
    for i, b in enumerate(fn["blocks"]):
        for t in b["to"]:
            assert t in order, f"{name}: branch to a missing block"
            assert order[t] != 0, f"{name}: branch to the first block"
            if order[t] <= i:
                header = fn["blocks"][order[t]]
                assert header["loop"] == b["id"], f"{name}: backward branch that is not a loop's back edge"
    merges = [m for _, m in fn["merges"]]
    assert len(set(merges)) == len(merges), f"{name}: a block closes two constructs"
    for header, m in fn["merges"]:
        assert m in order and order[m] > order[header], f"{name}: merge or continue block before its header"


def check_variables(name, layout, types, consts, variables, decorations, members):
    laid_out = {}
    for vid, (sc, pointee) in variables.items():
        dec = decorations.get(vid, {})
        if sc in (UNIFORM, STORAGE, UNIFORM_CONSTANT):
            assert SET in dec and BINDING in dec, f"{name}: resource without set and binding"
        if sc in (UNIFORM, STORAGE, PUSH):
            assert types[pointee][0] == STRUCT and BLOCK in decorations.get(pointee, {}), f"{name}: block variable is not a Block struct"
            rule = "scalar" if layout == "scalar" else ("std140" if sc == UNIFORM else "std430")
            check_block_type(name, Layout(types, consts, rule), pointee, True, decorations, members, laid_out)
        else:
            check_plain_type(name, pointee, types, decorations, members)
        if types[pointee][0] == IMAGE and types[pointee][1][5] == 2:
            assert NON_READABLE in dec, f"{name}: storage texture is write-only"


def check_block_type(name, lay, tid, root, decorations, members, seen):
    op, a = lay.t[tid]
    if op in (ARRAY, RT_ARRAY, STRUCT):
        assert seen.setdefault(tid, lay.rule) == lay.rule, f"{name}: one declaration used under two layouts"
    assert op != BOOL and not (op == VECTOR and lay.t[a[0]][0] == BOOL), f"{name}: bool inside a block"
    dec = decorations.get(tid, {})
    if op in (ARRAY, RT_ARRAY):
        assert dec.get(ARRAY_STRIDE) == (lay.array(tid)[1],), f"{name}: ArrayStride {dec} expected {lay.array(tid)[1]}"
        check_block_type(name, lay, a[0], False, decorations, members, seen)
    if op == STRUCT:
        assert (BLOCK in dec) == root, f"{name}: Block on the wrong struct"
        offsets, _, _ = lay.members(tid)
        for i, m in enumerate(a):
            md = members.get(tid, {}).get(i, {})
            assert md.get(OFFSET) == (offsets[i],), f"{name}: member {i} offset {md.get(OFFSET)}, expected {offsets[i]} ({lay.rule})"
            inner = m
            while lay.t[inner][0] in (ARRAY, RT_ARRAY):
                inner = lay.t[inner][1][0]
            if lay.t[inner][0] == MATRIX:
                assert COL_MAJOR in md and md.get(MATRIX_STRIDE) == (lay.matrix(inner)[1],), f"{name}: matrix member {i} {md}"
            check_block_type(name, lay, m, False, decorations, members, seen)


def check_plain_type(name, tid, types, decorations, members):
    op, a = types[tid]
    assert not set(decorations.get(tid, {})) & {BLOCK, ARRAY_STRIDE} and tid not in members, f"{name}: layout decoration outside a block"
    if op in (ARRAY, STRUCT):
        for m in (a if op == STRUCT else a[:1]):
            check_plain_type(name, m, types, decorations, members)
