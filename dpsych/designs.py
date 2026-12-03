"""Classic category-learning designs and their realization in MPI3D-real physical factors.

Abstract structures are copied from Teachable-AI-Lab/cobweb-psych (which follows the original papers).
A realization maps each abstract dimension to one physical factor and each abstract value to one factor value
(or a range of values, for position). Realizations are counterbalanced per simulated participant: the
dimension-to-factor assignment is permuted within a design's factor set and value polarity is randomized.
Everything not assigned to an abstract dimension is nuisance and varies freely across photographs.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Well-separated value sets (indices into data.COLOR_NAMES / SHAPE_NAMES); olive/brown are avoided as they
# are close to green/red in these photographs.
COLORS4 = (0, 1, 2, 3)  # white, green, red, blue
SHAPES4 = (0, 1, 2, 5)  # cone, cube, cylinder, sphere
# Position values leave gaps between abstract values, so adjacent arm steps never carry different values.
H_HALVES = (tuple(range(0, 15)), tuple(range(25, 40)))
H_QUARTERS = (tuple(range(0, 7)), tuple(range(11, 18)), tuple(range(22, 29)), tuple(range(33, 40)))
V_HALVES = H_HALVES


@dataclass
class Item:
    name: str
    code: tuple  # abstract values, ints from 0
    label: str  # true category ("A", "B", "1", "2", "Either", "Neither")
    freq: int = 1  # presentations per training run/block (0 = test only)
    kind: str = ""  # item type used in plots (e.g. "Prototype", "1 Transform")


@dataclass
class Design:
    name: str
    n_dims: int
    n_values: int
    train: list
    test: list
    labels: tuple  # response alternatives
    factors: tuple  # physical factors available for the abstract dimensions
    n_subjects: int
    extra: dict = field(default_factory=dict)


def _bin_values(factor: str, rng, flip: bool = False) -> list:
    """Two physical values (each an int or tuple of ints) for a binary abstract dimension."""
    if factor == "color":
        v = list(rng.choice(COLORS4, 2, replace=False))
    elif factor == "shape":
        v = list(rng.choice(SHAPES4, 2, replace=False))
    elif factor == "size":
        v = [0, 1]
    elif factor == "horizontal":
        v = list(H_HALVES)
    elif factor == "vertical":
        v = list(V_HALVES)
    elif factor in ("camera", "background"):
        v = list(rng.choice(3, 2, replace=False))
    else:
        raise ValueError(factor)
    if flip:
        v = v[::-1]
    return [x if isinstance(x, tuple) else int(x) for x in v]


def _quad_values(factor: str, rng, flip: bool = False) -> list:
    """Four physical values for a 4-valued abstract dimension (Hayes-Roth)."""
    if factor == "color":
        v = list(rng.permutation(COLORS4))
    elif factor == "shape":
        v = list(rng.permutation(SHAPES4))
    elif factor == "horizontal":
        v = [H_QUARTERS[i] for i in rng.permutation(4)]
    else:
        raise ValueError(factor)
    return [x if isinstance(x, tuple) else int(x) for x in v]


@dataclass
class Realization:
    """One participant's mapping from abstract codes to MPI3D factor constraints."""

    dim_factor: list  # factor name per abstract dim
    values: list  # per dim: list of physical values indexed by abstract value
    fixed: dict  # extra constraints shared by all items (e.g. none)

    def spec(self, code, extra: dict | None = None) -> dict:
        s = dict(self.fixed)
        for d, v in enumerate(code):
            s[self.dim_factor[d]] = self.values[d][v]
        if extra:
            s.update(extra)
        return s


def realize(design: Design, subject: int, seed_offset: int = 1000) -> Realization:
    """Balanced counterbalancing: dimension-to-factor assignment is a cyclic Latin square over participants
    (each factor carries each abstract dimension equally often); value polarity of dimension d follows bit d of
    subject // n_factors; which value pair (colors, shapes) is drawn is random per participant."""
    rng = np.random.default_rng(seed_offset + subject)
    facs = list(design.factors)
    shift = subject % len(facs)
    dim_factor = [facs[(d + shift) % len(facs)] for d in range(design.n_dims)]
    pol = subject // len(facs)
    pick = _bin_values if design.n_values == 2 else _quad_values
    values = [pick(f, rng, flip=bool((pol >> d) & 1)) for d, f in enumerate(dim_factor)]
    return Realization(dim_factor, values, {})


def _bits(s: str) -> tuple:
    return tuple(int(c) for c in s)


# ---------------------------------------------------------------- Medin & Schaffer (1978)
MS_FACTORS = ("shape", "size", "color", "horizontal")  # Form, Size, Color, Position


def medin_schaffer_exp1() -> Design:
    A_tr = {"6": "1111", "7": "1010", "9": "0101"}
    B_tr = {"10": "0000", "15": "1011", "16": "0100"}
    A_new = {"5": "0111", "13": "1101", "4": "1110"}
    B_new = {"3": "1000", "8": "0010", "14": "0001"}
    train = [Item(k, _bits(v), "A", 1, "A-Old") for k, v in A_tr.items()] + \
            [Item(k, _bits(v), "B", 1, "B-Old") for k, v in B_tr.items()]
    test = train + [Item(k, _bits(v), "A", 0, "A-New") for k, v in A_new.items()] + \
        [Item(k, _bits(v), "B", 0, "B-New") for k, v in B_new.items()]
    # human order by Category A confidence (CogSci-26 Fig. 3 x-axis, low -> high)
    human_order = ["10", "16", "15", "8", "3", "4", "14", "5", "13", "7", "9", "6"]
    return Design("ms78_exp1", 4, 2, train, test, ("A", "B"), MS_FACTORS, 32,
                  {"max_runs": 20, "criterion_runs": 2, "human_order": human_order})


def medin_schaffer_exp2() -> Design:
    A_tr = {"4": "1110", "7": "1010", "15": "1011", "13": "1101", "5": "0111"}
    B_tr = {"12": "1100", "2": "0110", "14": "0001", "10": "0000"}
    A_new = {"1": "1001", "6": "1111", "9": "0101", "11": "0011"}
    B_new = {"3": "1000", "8": "0010", "16": "0100"}
    train = [Item(k, _bits(v), "A", 1, "A-Old") for k, v in A_tr.items()] + \
            [Item(k, _bits(v), "B", 1, "B-Old") for k, v in B_tr.items()]
    test = train + [Item(k, _bits(v), "A", 0, "A-New") for k, v in A_new.items()] + \
        [Item(k, _bits(v), "B", 0, "B-New") for k, v in B_new.items()]
    human_order = ["10", "14", "2", "12", "16", "3", "8", "9", "1", "11", "4", "15", "13", "5", "6", "7"]
    return Design("ms78_exp2", 4, 2, train, test, ("A", "B"), MS_FACTORS, 32,
                  {"max_runs": 16, "criterion_runs": 1, "human_order": human_order})


# ---------------------------------------------------------------- Hayes-Roth & Hayes-Roth (1977)
HR_FACTORS = ("color", "shape", "horizontal")  # age, education, marital status; hobby -> background


def hayes_roth() -> Design:
    rows = [
        ("112", "1", 10), ("121", "1", 10), ("211", "1", 10),
        ("113", "1", 1), ("131", "1", 1), ("311", "1", 1), ("133", "1", 1), ("313", "1", 1), ("331", "1", 1),
        ("221", "2", 10), ("212", "2", 10), ("122", "2", 10),
        ("223", "2", 1), ("232", "2", 1), ("322", "2", 1), ("233", "2", 1), ("323", "2", 1), ("332", "2", 1),
        ("132", "Either", 10), ("321", "Either", 10), ("213", "Either", 10),
        ("231", "Either", 0), ("123", "Either", 0), ("312", "Either", 0),
        ("111", "1", 0), ("222", "2", 0), ("333", "Either", 0), ("444", "Neither", 0),
    ]
    neither1 = ["411", "422", "141", "242", "114", "224", "441", "442", "144", "244", "414", "424", "134", "234",
                "413", "423", "341", "342", "124", "214", "412", "421", "241", "142", "143", "243", "314", "324",
                "431", "432"]

    def kind(code, lab, f):
        if lab == "Neither":
            return "Neither"
        if lab == "Either":
            return f"Either (Freq={f})"
        proto = "111" if lab == "1" else "222"
        d = sum(a != b for a, b in zip(code, proto))
        return "Prototype" if d == 0 else f"{d} Transform{'s' if d > 1 else ''} (Freq={f})"

    items = [Item(c, tuple(int(x) - 1 for x in c), lab, f, kind(c, lab, f)) for c, lab, f in rows]
    items += [Item(c, tuple(int(x) - 1 for x in c), "Neither", 1, "Neither") for c in neither1]
    train = [it for it in items if it.freq > 0]
    test = [it for it in items if it.label in ("1", "2", "Either") or it.name == "444"]
    return Design("hr77", 3, 4, train, test, ("1", "2", "Neither"), HR_FACTORS, 54,
                  {"hobby_factor": "background", "canon_free": ["background"], "canon_free_within_band": True})


# ---------------------------------------------------------------- Smith & Minda (1998) Exp 2, NLS
# Five object factors + camera height; background (the most salient, whole-image factor) stays nuisance.
# Provisional until the salience pilot (rule1d_*) says whether camera is admissible.
SM_FACTORS = ("color", "shape", "size", "horizontal", "vertical", "camera")


def smith_minda() -> Design:
    A = ["000000", "100000", "010000", "001000", "000010", "000001", "111101"]
    B = ["111111", "011111", "101111", "110111", "111011", "111110", "000100"]
    tr = [Item(f"A{i + 1}", _bits(c), "A", 1, "A-exception" if i == 6 else ("A-prototype" if i == 0 else "A-standard"))
          for i, c in enumerate(A)]
    tr += [Item(f"B{i + 1}", _bits(c), "B", 1, "B-exception" if i == 6 else ("B-prototype" if i == 0 else "B-standard"))
           for i, c in enumerate(B)]
    return Design("sm98", 6, 2, tr, tr, ("A", "B"), SM_FACTORS, 16, {"blocks": 40, "blocks_per_segment": 4})


# ---------------------------------------------------------------- Shepard, Hovland & Jenkins (1961)
SHJ_FACTORS = ("shape", "color", "size")
SHJ_A = {  # category A members of the 8 corners (binary codes), standard SHJ types
    1: ["000", "001", "010", "011"],
    2: ["000", "001", "110", "111"],
    3: ["000", "001", "010", "101"],
    4: ["000", "001", "010", "100"],
    5: ["000", "001", "010", "111"],
    6: ["000", "011", "101", "110"],
}


def shj(type_: int) -> Design:
    corners = [f"{i:03b}" for i in range(8)]
    tr = [Item(c, _bits(c), "A" if c in SHJ_A[type_] else "B", 1, f"type{type_}") for c in corners]
    return Design(f"shj_type{type_}", 3, 2, tr, tr, ("A", "B"), SHJ_FACTORS, 32, {"blocks": 24, "block_reps": 2})


# ---------------------------------------------------------------- Medin, Altom, Edelson & Freko (1982): correlated features
# Source: cobweb-psych experiments/correlated-feature-effect/exp_correlated_feature_discrete.py. Abstract symptoms
# S1..S4 (S5 in Exp 3) are binary dims; all object factors are eligible (background stays nuisance).
# The script's Exp 2 calls the same function as Exp 1 (lines 437-447), so it is NOT a separate design here.
OBJ5 = ("color", "shape", "size", "horizontal", "vertical")


def _pair_design(name, n_dims, pairs, cond, n_subjects, extra):
    """Unlabeled study of 9 cases of one category, then forced choice between two cases.
    pairs: list of (type, code_a, code_b); a = the response predicted by the relation/typicality account."""
    codes = {}
    for typ, a, b in pairs:
        codes.setdefault(a, "pair_a")
        codes.setdefault(b, "pair_b")
    test = [Item("".join(map(str, c)), c, "Burlosis", 0, k) for c, k in codes.items()]
    # candidate training codes (the 9 cases are drawn per participant by procedures._cf_cases)
    allc = [tuple(int(ch) for ch in f"{i:0{n_dims}b}") for i in range(2 ** n_dims)]
    cand = allc if cond == "uncorrelated" else [c for c in allc if c[n_dims - 2] == c[n_dims - 1]]
    train = [Item("".join(map(str, c)), c, "Burlosis", 0, "candidate") for c in cand]
    return Design(name, n_dims, 2, train, test, ("Burlosis",), OBJ5, n_subjects,
                  {"pairs": pairs, "cond": cond, "n_cases": 9, "epochs": 5, **extra})


def correlated_feature_exp1(cond: str) -> Design:
    # script lines 55-80 (pairs), 131-145 (30 seeds per condition, 5 shuffled epochs of the 9 cases).
    # Test pairs listed as (type, consistent, inconsistent) with codes (S1,S2,S3,S4).
    pairs = [("pair", (1, 0, 1, 1), (1, 1, 1, 0)), ("pair", (0, 1, 1, 1), (1, 1, 0, 1)),
             ("pair", (1, 1, 0, 0), (0, 1, 1, 0)), ("pair", (1, 0, 0, 0), (0, 0, 0, 1))]
    return _pair_design(f"cf82_exp1_{cond}", 4, pairs, cond, 30, {"exp": 1})


def correlated_feature_exp3() -> Design:
    # script lines 207-253 (control + conflict pairs; codes S1..S5), 284-287 (30 seeds), 169-197 (training).
    pairs = [("control", (1, 1, 1, 1, 0), (0, 0, 0, 1, 0)), ("control", (1, 1, 1, 0, 1), (1, 0, 0, 0, 1)),
             ("control", (1, 1, 0, 1, 0), (0, 0, 1, 1, 0)), ("control", (1, 0, 1, 0, 1), (0, 1, 0, 0, 1)),
             ("conflict", (0, 0, 0, 1, 1), (1, 1, 1, 1, 0)), ("conflict", (0, 0, 1, 0, 0), (1, 1, 0, 0, 1)),
             ("conflict", (0, 0, 0, 1, 1), (1, 1, 0, 1, 0)), ("conflict", (0, 1, 0, 0, 0), (1, 0, 1, 0, 1)),
             ("conflict", (0, 0, 0, 0, 0), (1, 0, 0, 1, 0))]
    return _pair_design("cf82_exp3", 5, pairs, "correlated", 30, {"exp": 3})


def correlated_feature_exp4() -> Design:
    # script lines 345-370 (Terrigitis / Midosis patterns, all 16 test patterns), 407-411 (10 shuffled epochs),
    # 385-390 (30 seeds).
    T = [(1, 1, 1, 1), (1, 1, 0, 0), (0, 1, 1, 1), (1, 0, 0, 0)]
    M = [(0, 0, 1, 0), (0, 0, 0, 1), (1, 0, 1, 0), (0, 1, 0, 1)]

    def nm(c):
        return "".join(map(str, c))

    train = [Item(nm(c), c, "Terrigitis", 10, "Terrigitis") for c in T] + \
            [Item(nm(c), c, "Midosis", 10, "Midosis") for c in M]
    lab = {it.code: it for it in train}
    test = [Item(nm(c), c, lab[c].label if c in lab else "", 0, "Old" if c in lab else "New")
            for c in [tuple(int(ch) for ch in f"{i:04b}") for i in range(16)]]
    return Design("cf82_exp4", 4, 2, train, test, ("Terrigitis", "Midosis"), OBJ5, 30, {"epochs": 10})


# ---------------------------------------------------------------- Gluck & Bower (1988): probability matching
# Source: cobweb-psych experiments/probability-matching-effect/exp_probability_matching.py.
GB_P_RARE = 0.25  # line 13
GB_SYM_RARE = (0.6, 0.4, 0.3, 0.2)  # line 18, P(S_i = 1 | Rare); Common is the mirror image (line 20)
GB_SYM_COMMON = (0.2, 0.3, 0.4, 0.6)


def gluck_bower() -> Design:
    # 250 trials (line 111), 20 seeds (line 110), null patients are resampled (lines 44-46); test = one symptom
    # present alone (lines 138-143). A photograph always shows a value on every dim, so "absent" = value 0.
    codes = [tuple(int(ch) for ch in f"{i:04b}") for i in range(1, 16)]
    train = [Item("".join(map(str, c)), c, "", 0, "candidate") for c in codes]
    # Humans judged "a patient with symptom S_i" with the other symptoms UNKNOWN. A photograph cannot show "unknown",
    # so the test presents all 15 studied patterns and the analysis marginalises: model P(Rare | S_i) =
    # sum over patterns with S_i present of P(pattern | S_i) * p_model(Rare | pattern) (procedure review, item 2).
    test = [Item("".join(map(str, c)), c, "", 0, "pattern") for c in codes]

    def p_pat(c, sym):  # P(pattern | disease), null pattern resampled (renormalised over the 15 non-null patterns)
        p = np.prod([s if b else 1 - s for b, s in zip(c, sym)])
        z = 1 - np.prod([1 - s for s in sym])
        return float(p / z)

    pat = {"".join(map(str, c)): {"rare": p_pat(c, GB_SYM_RARE), "common": p_pat(c, GB_SYM_COMMON)} for c in codes}
    post = []
    for i in range(4):  # analytic P(Rare | S_i present), lines 85-106 (the human judgement's normative target)
        r, c = GB_SYM_RARE[i] * GB_P_RARE, GB_SYM_COMMON[i] * (1 - GB_P_RARE)
        post.append(r / (r + c))
    return Design("gb88", 4, 2, train, test, ("Rare", "Common"), OBJ5, 20,
                  {"n_trials": 250, "true_p_rare": post, "trials_per_block": 25, "pattern_prob": pat,
                   "p_rare": GB_P_RARE})


# ---------------------------------------------------------------- calibration / salience pilot (not reported as
# an effect): a one-dimensional rule on one physical factor, everything else nuisance. Used to (a) measure each
# factor's salience for the learner (trials to criterion) and (b) choose the learner's free parameters once.
RULE_FACTORS = ("color", "shape", "size", "horizontal", "vertical", "camera", "background")


def rule1d(factor: str) -> Design:
    tr = [Item("v0", (0,), "A", 1, factor), Item("v1", (1,), "B", 1, factor)]
    return Design(f"rule1d_{factor}", 1, 2, tr, tr, ("A", "B"), (factor,), 8, {"blocks": 15, "block_reps": 4})


DESIGNS = {"ms78_exp1": medin_schaffer_exp1, "ms78_exp2": medin_schaffer_exp2, "hr77": hayes_roth,
           "sm98": smith_minda, **{f"shj_type{t}": (lambda t=t: shj(t)) for t in range(1, 7)},
           "cf82_exp1_correlated": lambda: correlated_feature_exp1("correlated"),
           "cf82_exp1_uncorrelated": lambda: correlated_feature_exp1("uncorrelated"),
           "cf82_exp3": correlated_feature_exp3, "cf82_exp4": correlated_feature_exp4, "gb88": gluck_bower,
           **{f"rule1d_{f}": (lambda f=f: rule1d(f)) for f in RULE_FACTORS}}
