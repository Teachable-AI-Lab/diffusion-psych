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

from . import data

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
    elif factor == "hhalf":  # R17: horizontal half (band start 0 or 20)
        v = [0, 20]
    elif factor == "hoff":  # R17: offset within the half (band start +0 or +10)
        v = [0, 10]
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
        if "hhalf" in s or "hoff" in s:  # R17: two binary features on one physical axis -> one horizontal band
            h = int(s.pop("hhalf", 0)) + int(s.pop("hoff", 0))
            s["horizontal"] = tuple(range(h, h + 10))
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
# Registry R17 (2026-12-04, user chose "Split position"): six equally salient binary features. The five object factors
# share 2.9-3.4 of 10 noise levels for a one-feature change; camera shares 1.0 (inadmissible, now a fixed nuisance).
# Horizontal position carries two features, hhalf (0 / 20) and hoff (0 / 10), combined into a width-10 band starting at
# hhalf + hoff (canonical photos at 5, 15, 25, 35); position changes of 10 and 20 share 2.50 and 2.54 levels
# (scripts/calib_hpos.py, fixed before any SM98 run with these stimuli).
SM_FACTORS = ("color", "shape", "size", "hhalf", "hoff", "vertical")


def smith_minda() -> Design:
    A = ["000000", "100000", "010000", "001000", "000010", "000001", "111101"]
    B = ["111111", "011111", "101111", "110111", "111011", "111110", "000100"]
    tr = [Item(f"A{i + 1}", _bits(c), "A", 1, "A-exception" if i == 6 else ("A-prototype" if i == 0 else "A-standard"))
          for i, c in enumerate(A)]
    tr += [Item(f"B{i + 1}", _bits(c), "B", 1, "B-exception" if i == 6 else ("B-prototype" if i == 0 else "B-standard"))
           for i, c in enumerate(B)]
    return Design("sm98", 6, 2, tr, tr, ("A", "B"), SM_FACTORS, 16, {"blocks": 40, "blocks_per_segment": 4})


def smith_minda_shuffled() -> Design:
    """Control C4 (docs/PLAN_SM98.md): sm98's 14 items and schedule with the category labels permuted across items (7 / 7,
    fixed permutation, seed 1998), so labels carry no family-resemblance structure. Kinds keep the sm98 role of each item
    (prototype / standard / exception) for comparison."""
    base = smith_minda()
    labs = [it.label for it in base.train]
    perm = np.random.default_rng(1998).permutation(len(labs))
    tr = [Item(it.name, it.code, labs[perm[i]], it.freq, it.kind) for i, it in enumerate(base.train)]
    return Design("sm98_shuf", 6, 2, tr, tr, ("A", "B"), SM_FACTORS, 16, {"blocks": 40, "blocks_per_segment": 4})


def smith_minda_ls() -> Design:
    """Smith & Minda (1998) Exp 2, linearly separable structure (Appendix A; control C3 of docs/PLAN_SM98.md): same six
    features, blocks and segments as sm98, no exceptions. Kinds: prototype (000000 / 111111) and standard."""
    A = ["000000", "010000", "100000", "000101", "100001", "001010", "011000"]
    B = ["111111", "111101", "110111", "101110", "011110", "101011", "010111"]
    tr = [Item(f"A{i + 1}", _bits(c), "A", 1, "A-prototype" if i == 0 else "A-standard") for i, c in enumerate(A)]
    tr += [Item(f"B{i + 1}", _bits(c), "B", 1, "B-prototype" if i == 0 else "B-standard") for i, c in enumerate(B)]
    return Design("sm98_ls", 6, 2, tr, tr, ("A", "B"), SM_FACTORS, 16, {"blocks": 40, "blocks_per_segment": 4})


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


# ---------------------------------------------------------------- distortion designs: hv76, hc84, me88
# Prototype = a full object-factor setting {color, shape, size, horizontal, vertical}; camera and background are
# NEVER abstract (they are the nuisance the canonical/varied conditions fix or free). Distortion is physical
# (lit review sec. E): arm-angle offsets (the dot-displacement analogue) plus discrete factor swaps (the Solso &
# McCarthy (1981) feature-change analogue). Every stimulus is a real MPI3D photograph indexed by factor values.
LEVELS = ("Prototype", "Low", "Medium", "High")
RAYLEIGH = 1.2533  # mean of a 2-D isotropic Gaussian displacement = sigma * sqrt(pi/2) (hc84 script line 23)
# Per-axis Gaussian sigma of the arm offset, in arm steps (each axis has 40 steps):
#   hv76: sigma ratio 1.0:1.6:2.2 (hv76 script lines 35-46) times 3 steps.
#   hc84: mean Euclidean displacement 1.10:2.90:4.80 (hc84 script lines 30-35) times 1.5 steps, sigma = mean/1.2533
#         (line 38). Largest mean offset 7.2 steps, well under 40.
ARM_SIGMA = {
    "hv76": {lv: 3.0 * r for lv, r in zip(LEVELS[1:], (1.0, 1.6, 2.2))},
    "hc84": {lv: 1.5 * m / RAYLEIGH for lv, m in zip(LEVELS[1:], (1.10, 2.90, 4.80))},
}
SWAPS = {"Prototype": 0, "Low": 0, "Medium": 1, "High": 2}  # discrete factor swaps per level (my choice; Solso & McCarthy)
SWAP_VALUES = {"color": COLORS4, "shape": SHAPES4, "size": (0, 1)}  # swaps stay in well-separated value sets
SWAP_COST = 5.0  # arm steps one swap counts for in factor_distance (post-hoc check only, not used to build stimuli)
POSE_RANGE = (8, 32)  # prototype arm angles are drawn from [8, 32), so offsets of a few sigma stay on the 40-step grid
MIN_POSE_GAP = 8  # prototypes differ by >= 8 arm steps on at least one axis
OBJ_SPEC_KEYS = ("color", "shape", "size", "horizontal", "vertical")


def distort(prototype_spec: dict, level: str, rng, source: str = "hv76") -> dict:
    """Full factor spec of one distortion of a prototype. level in LEVELS; "Prototype" returns a copy.
    Arm angles (horizontal, vertical) get independent rounded Gaussian offsets with the source's per-level sigma
    (clipped to the 0-39 grid); SWAPS[level] distinct factors among color/shape/size change to another value of their
    well-separated set. camera/background are untouched (never category-relevant)."""
    spec = dict(prototype_spec)
    if level == "Prototype":
        return spec
    sig = ARM_SIGMA[source][level]
    for f in ("horizontal", "vertical"):
        spec[f] = int(np.clip(spec[f] + int(np.rint(rng.normal(0.0, sig))), 0, 39))
    for f in rng.choice(list(SWAP_VALUES), SWAPS[level], replace=False):
        f = str(f)
        spec[f] = int(rng.choice([v for v in SWAP_VALUES[f] if v != spec[f]]))
    return spec


def factor_distance(spec: dict, proto: dict) -> float:
    """Distance in physical factor space: Euclidean arm-step offset + SWAP_COST per swapped factor."""
    arm = float(np.hypot(spec["horizontal"] - proto["horizontal"], spec["vertical"] - proto["vertical"]))
    return arm + SWAP_COST * sum(spec[f] != proto[f] for f in SWAP_VALUES)


def check_grid(spec: dict) -> int:
    """Circularity check (lit review sec. E): the spec must name no camera/background and have photographs on the
    grid (an object-factor spec has exactly camera x background = 9). Returns the number of photographs."""
    assert "background" not in spec and "camera" not in spec, spec
    n = len(data.factor_index(**spec))
    assert n == 9, (spec, n)
    return n


def make_prototypes(rng, n_cat: int = 3, n_unrelated: int = 0):
    """n_cat category prototypes (distinct color, distinct shape, random size, arm angles >= MIN_POSE_GAP apart) and
    n_unrelated prototypes whose (color, shape) pair differs from every category's. Returns (protos, unrelated)."""
    cols = [int(c) for c in rng.permutation(COLORS4)]
    shs = [int(c) for c in rng.permutation(SHAPES4)]
    n = n_cat + n_unrelated
    while True:  # joint rejection sampling (sequential placement can jam)
        poses = rng.integers(POSE_RANGE[0], POSE_RANGE[1], (n, 2))
        if all(np.abs(poses[i] - poses[j]).max() >= MIN_POSE_GAP for i in range(n) for j in range(i)):
            break
    out = [{"color": cols[i], "shape": shs[i], "size": int(rng.integers(2)),
            "horizontal": int(poses[i, 0]), "vertical": int(poses[i, 1])} for i in range(n_cat)]
    used = {(p["color"], p["shape"]) for p in out}
    unrel = []
    for k in range(n_unrelated):
        while True:
            c, sh = int(rng.choice(COLORS4)), int(rng.choice(SHAPES4))
            if (c, sh) not in used:
                break
        used.add((c, sh))
        unrel.append({"color": c, "shape": sh, "size": int(rng.integers(2)),
                      "horizontal": int(poses[n_cat + k, 0]), "vertical": int(poses[n_cat + k, 1])})
    return out, unrel


@dataclass
class Stim:
    """One participant-specific stimulus: an object-factor spec (no camera/background) and its true category."""
    name: str
    spec: dict
    label: str  # "" = unrelated (no true category)
    kind: str
    level: str = ""
    freq: int = 1


def _fresh(proto, level, rng, source, used):
    """A distortion whose spec has not been used yet (new items must differ from old items and from each other)."""
    for _ in range(200):
        sp = distort(proto, level, rng, source)
        key = tuple(sorted(sp.items()))
        if key not in used or level == "Prototype":
            used.add(key)
            return sp
    raise RuntimeError("no fresh distortion")


CAT_LABELS = ("A", "B", "C")


def _levels_for(cond: str, size: int) -> list:
    """Training levels of one category: all one level, or Mixed = size/3 each of L, M, H (hv76 script lines 104-105,
    hc84 script lines 135-136)."""
    if cond == "mixed":
        k = size // 3
        return ["Low"] * k + ["Medium"] * k + ["High"] * k
    return [cond.capitalize()] * size


def _plan_categories(design: Design, s: int):
    ex = design.extra
    hc = ex["kind"] == "hc84"
    rng = np.random.default_rng((8000 if hc else 7000) + s)
    protos, unrel = make_prototypes(rng, 3, 2 if hc else 0)
    # Category sizes 3/6/9 rotated over categories by participant (Latin square; hv76 script lines 68, 83-85, hc84
    # lines 108-117). Prototypes are i.i.d. draws, so rotating prototypes (hc84) and rotating sizes are equivalent.
    base = [3, 6, 9]
    sizes = base[s % 3:] + base[:s % 3]
    cond = ex["distortion"]
    src = ex["source"]
    used: set = set()
    train, olds = [], {c: [] for c in range(3)}
    for c in range(3):
        for j, lv in enumerate(_levels_for(cond, sizes[c])):
            st = Stim(f"old-{CAT_LABELS[c]}{j}", _fresh(protos[c], lv, rng, src, used), CAT_LABELS[c], "Old", lv)
            train.append(st)
            olds[c].append(st)
    test = []
    for c in range(3):
        lab = CAT_LABELS[c]
        if cond == "mixed":  # one old item per level (hv76 line 172; hc84 lines 229-233)
            sel = [next(o for o in olds[c] if o.level == lv) for lv in ("Low", "Medium", "High")]
        else:  # three random old items (hv76 lines 175-176; hc84 lines 239-240)
            sel = [olds[c][i] for i in rng.permutation(len(olds[c]))[:3]]
        test += [Stim(f"t-old-{lab}{i}", o.spec, lab, "Old", o.level, 0) for i, o in enumerate(sel)]
        n_proto = 2 if hc else 1  # hv76: 1 prototype per category (line 184); hc84: 2 copies (lines 246-249)
        test += [Stim(f"t-proto-{lab}{i}", dict(protos[c]), lab, "Prototype", "Prototype", 0) for i in range(n_proto)]
        n_new = 5 if hc else 3  # hc84 lines 252-256 (5 each); hv76 lines 189-194 (3 each)
        for lv in ("Low", "Medium", "High"):
            kind = ("New_" if hc else "") + lv  # kind strings match the cobweb-psych CSV stim_type / stim_label
            test += [Stim(f"t-new-{lab}-{lv}{i}", _fresh(protos[c], lv, rng, src, used), lab, kind, lv, 0)
                     for i in range(n_new)]
    if hc:  # 20 unrelated: per unrelated prototype 3 Low, 3 Medium, 4 High (lines 262-266)
        for u, p in enumerate(unrel):
            for lv, n in (("Low", 3), ("Medium", 3), ("High", 4)):
                test += [Stim(f"t-unrel-{u}-{lv}{i}", _fresh(p, lv, rng, src, used), "", "Unrelated", lv, 0)
                         for i in range(n)]
    info = {"sizes": sizes, "protos": protos, "unrelated": unrel}
    return train, test, info


ME_POSE_RANGE = (10, 30)


def _plan_me88(design: Design, s: int):
    """Medin & Edelson (1988): codes (I, PC, PR) = presence of the shared cue, the common-disease cue, the rare-disease
    cue. Each cue is one object factor (realize(): color/shape/size, counterbalanced); present = value 1, absent =
    value 0, because a photograph always shows some value on every factor. The shared arm pose is fixed per
    participant and category-irrelevant."""
    real = realize(design, s)
    rng = np.random.default_rng(10000 + s)
    pose = {"horizontal": int(rng.integers(*ME_POSE_RANGE)), "vertical": int(rng.integers(*ME_POSE_RANGE))}

    def mk(it, freq):
        return Stim(it.name, {**real.spec(it.code), **pose}, it.label, it.kind, "", freq)

    train = [mk(it, it.freq) for it in design.train]
    test = [mk(it, 0) for it in design.test]
    return train, test, {"dim_factor": real.dim_factor, "pose": pose}


def build_plan(design: Design, s: int):
    """(train stimuli, test stimuli, info) of participant s for the distortion designs."""
    train, test, info = (_plan_me88 if design.extra["kind"] == "me88" else _plan_categories)(design, s)
    for st in train + test:
        check_grid(st.spec)
    return train, test, info


def homa_vosburgh(cond: str) -> Design:
    # Homa & Vosburgh (1976) Exp 1 as cobweb-psych runs it (base-rate-effect/exp_base_rate_continuous.py): categories
    # of 3/6/9 (line 19), Uniform-Low vs Mixed (lines 65, 99-105), 36 participants per condition (line 71), training
    # to 2 consecutive errorless epochs, max 30 (lines 123-150), test of 9 old + 3 prototypes + 27 new (L/M/H x 3 per
    # category; lines 153-194), no feedback at test. Immediate test only (the delayed test needs forgetting; R9).
    return Design(f"hv76_{cond}", 0, 2, [], [], CAT_LABELS, (), 36,
                  {"distort": True, "kind": "hv76", "source": "hv76", "distortion": "mixed" if cond == "mixed" else "low",
                   "max_epochs": 30, "criterion_runs": 2})


def homa_cultice(feedback: bool, dist: str) -> Design:
    # Homa & Cultice (1984) as cobweb-psych runs it (category-label-feedback-effect/
    # exp_category_label_feedback_continuous.py): feedback x Low/Medium/High/Mixed (lines 93-94), categories of 3/6/9
    # (line 96), 8 epochs (line 98), 24 participants per cell (line 90), transfer set of 80 (lines 217-266).
    # No feedback = learner.study(photo, None): the learner self-labels.
    fb = "feedback" if feedback else "nofeedback"
    return Design(f"hc84_{fb}_{dist}", 0, 2, [], [], CAT_LABELS, (), 24,
                  {"distort": True, "kind": "hc84", "source": "hc84", "distortion": dist, "feedback": feedback,
                   "epochs": 8})


ME_FACTORS = ("color", "shape", "size")


def medin_edelson() -> Design:
    # Medin & Edelson (1988) inverse base-rate effect. No cobweb-psych source; from docs/LIT_BASERATE_FEEDBACK.md
    # sec. A, E(3): I+PC -> common (C), I+PR -> rare (R), 3:1 base rate; test the conflicting PC+PR item.
    # Item codes (I, PC, PR); absent cue = value 0.
    train = [Item("I+PC", (1, 1, 0), "C", 3, "I+PC"), Item("I+PR", (1, 0, 1), "R", 1, "I+PR")]
    test = train + [Item("I", (1, 0, 0), "", 0, "I"), Item("PC", (0, 1, 0), "", 0, "PC"),
                    Item("PR", (0, 0, 1), "", 0, "PR"), Item("PC+PR", (0, 1, 1), "", 0, "PC+PR")]
    return Design("me88", 3, 2, train, test, ("C", "R"), ME_FACTORS, 32,  # N = 32 (verify)
                  {"distort": True, "kind": "me88", "n_blocks": 15,  # 15 blocks of 3 I+PC + 1 I+PR (verify)
                   "pose_jitter": True, "critical": "PC+PR", "ratio": (3, 1)})


DESIGNS = {"ms78_exp1": medin_schaffer_exp1, "ms78_exp2": medin_schaffer_exp2, "hr77": hayes_roth,
           "sm98": smith_minda, **{f"shj_type{t}": (lambda t=t: shj(t)) for t in range(1, 7)},
           "cf82_exp1_correlated": lambda: correlated_feature_exp1("correlated"),
           "cf82_exp1_uncorrelated": lambda: correlated_feature_exp1("uncorrelated"),
           "cf82_exp3": correlated_feature_exp3, "cf82_exp4": correlated_feature_exp4, "gb88": gluck_bower,
           **{f"rule1d_{f}": (lambda f=f: rule1d(f)) for f in RULE_FACTORS},
           "hv76_uniform_low": lambda: homa_vosburgh("uniform_low"), "hv76_mixed": lambda: homa_vosburgh("mixed"),
           **{f"hc84_{'feedback' if fb else 'nofeedback'}_{dist}": (lambda fb=fb, dist=dist: homa_cultice(fb, dist))
              for fb in (True, False) for dist in ("low", "medium", "high", "mixed")},
           "me88": medin_edelson, "sm98_ls": smith_minda_ls, "sm98_shuf": smith_minda_shuffled}
