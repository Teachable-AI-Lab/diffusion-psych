"""Experimental procedures, shared by every learner (diffusion, Cobweb, GCM, prototype).

A learner implements:
  classify(photos_uint8 (B,64,64,3), phase) -> (B, L) probabilities over design.labels; phase in {"train","test"}
  study(photo_uint8 (1,64,64,3), label)     -> None (one feedback trial)
  recognize(photos_uint8) -> (B,) familiarity (only needed for hr77)

Photo conditions (held-out pool split into disjoint study and test halves):
  canonical  each item is ONE fixed study photograph per participant, as in the original experiments (the same
             stimulus every time). Old items are tested on that photograph ("same") and on fresh test photographs.
  varied     every study trial draws a fresh photograph of the item from the study pool (naturalistic regime);
             tests use the test pool only.
Procedures follow the original studies and cobweb-psych:
  ms78_exp1/2  runs of the training items until criterion (error-free runs) or max runs, then transfer test.
  hr77         132 shuffled feedback trials (Either items get a random Club 1/2 label), then classification +
               recognition test.
  sm98         40 shuffled blocks of 14; segment curves are read from the trial responses (4 blocks/segment).
  cf82_exp1_*/exp3  9 unlabeled cases drawn per participant (_cf_cases), 5 shuffled epochs, then forced-choice
               pairs scored by recognize() familiarity (Cobweb-on-photos returns NaN there: choose_a = -1).
  cf82_exp4    10 shuffled epochs of the 8 labeled patterns, then classification of all 16 patterns.
  gb88         250 feedback trials from the probabilistic generator, then single-symptom classification tests.
  hv76_*, hc84_*, me88  participant-specific plans (designs.build_plan); see _run_distort. hc84 no-feedback arms call
               learner.study(photo, None) (the learner self-labels).
  shj_typeN, rule1d_*   blocks of the items x block_reps; per-trial accuracy per block.
Choices: argmax of the posterior with random tie-breaking (at chance the posterior is exactly uniform).
"""
from __future__ import annotations

import numpy as np

from . import data, designs


def _tell(learner, ix):
    """Learners that read physical factors (oracle features, R18) are told the photo indices of the next call."""
    if hasattr(learner, "tell_index"):
        learner.tell_index(np.atleast_1d(np.asarray(ix)))


def run_subject(design: designs.Design, learner, s: int, imgs, condition: str = "varied",
                n_test_photos: int = 32, max_runs: int = 0) -> dict:
    if design.extra.get("distort"):  # hv76 / hc84 / me88: participant-specific stimulus plans
        return _run_distort(design, learner, s, imgs, condition, n_test_photos, max_runs)
    real = designs.realize(design, s)
    study_pool = data.ItemSampler(pool="study", seed=2000 + s)
    test_pool = data.ItemSampler(pool="test", seed=4000 + s)
    rng = np.random.default_rng(3000 + s)
    labels = list(design.labels)
    rec = {"subject": s, "design": design.name, "condition": condition, "dim_factor": real.dim_factor,
           "values": [[list(v) if isinstance(v, tuple) else v for v in vals] for vals in real.values],
           "trials": [], "tests": {}}
    canon = {}
    canon_draw = data.ItemSampler(pool="all", seed=6000 + s)
    if condition == "canonical":
        # Faithful lab stimuli: every factor that is not an abstract dimension is fixed once per participant, so
        # items differ ONLY in the abstract dimensions (as in the originals). Position bands are represented by
        # their middle value, so each item is exactly one photograph (drawn from the full set: the unique photo of a
        # full factor setting may fall in the development split; development never saw labels). Exception: a design's
        # distractor factors (extra["canon_free"], e.g. HR77 hobby = background) and, if extra["canon_free_within_band"],
        # the exact position within an abstract band (HR77 name) are redrawn on every presentation, as in the original.
        nrng = np.random.default_rng(5000 + s)
        free = set(design.extra.get("canon_free", []))
        within_band = design.extra.get("canon_free_within_band", False)
        fixed = {}
        for f in data.FACTORS:
            if f in real.dim_factor or f in free or (f == "horizontal" and {"hhalf", "hoff"} & set(real.dim_factor)):
                continue
            if f in ("horizontal", "vertical"):
                fixed[f] = int(nrng.integers(10, 30))
            elif f == "color":
                fixed[f] = int(nrng.choice(designs.COLORS4))
            elif f == "shape":
                fixed[f] = int(nrng.choice(designs.SHAPES4))
            elif f == "size":
                fixed[f] = int(nrng.integers(2))
            else:  # camera, background
                fixed[f] = int(nrng.integers(3))
        rec["canonical_fixed"] = fixed
        for it in design.train + design.test:
            spec = dict(real.spec(it.code), **fixed)
            if not within_band:
                spec = {k: (v[len(v) // 2] if isinstance(v, tuple) else v) for k, v in spec.items()}
            if not free and not within_band:
                assert len(data.factor_index(**spec)) == 1, spec
            canon[it.name] = spec
    elif condition != "varied":
        raise ValueError(condition)

    def choose(post):
        """Luce choice: sample the response from the posterior (no temperature; humans probability-match)."""
        p = np.clip(np.asarray(post, dtype=float), 0, None)
        p = p / p.sum() if p.sum() > 0 else np.full(len(p), 1.0 / len(p))
        return int(rng.choice(len(p), p=p))

    def study_photo(it):
        idx = canon_draw.draw(canon[it.name], 1) if condition == "canonical" else study_pool.draw(real.spec(it.code), 1)
        return np.asarray(imgs[idx]), idx

    def trial(it, label_given, block):
        x, idx = study_photo(it)
        _tell(learner, idx)
        post = np.asarray(learner.classify(x, "train"))[0]
        learner.study(x, label_given)
        c = choose(post)
        rec["trials"].append({"block": block, "item": it.name, "label": label_given, "post": post.tolist(),
                              "choice": labels[c], "correct": int(c == labels.index(label_given)),
                              "photo": int(idx[0])})
        return rec["trials"][-1]["correct"]

    def test_items(items, recog=False):
        rows = []
        for it in items:
            if condition == "canonical":  # the one lab stimulus per item (old and new items alike)
                sets = {"same": canon_draw.draw(canon[it.name], 1)}
            else:
                sets = {"fresh": np.sort(test_pool.draw(real.spec(it.code), n_test_photos))}
            row = {"item": it.name, "kind": it.kind, "label": it.label, "freq": it.freq}
            for k, ix in sets.items():
                x = np.asarray(imgs[ix])
                _tell(learner, ix)
                post = np.asarray(learner.classify(x, "test"))
                row[k] = {"photos": ix.tolist(), "post": post.tolist(),
                          "choice": [labels[choose(p_)] for p_ in post]}
                if recog:
                    row[k]["fam"] = np.asarray(learner.recognize(x)).tolist()
            rows.append(row)
        return rows

    if design.name.startswith("ms78"):
        n = max_runs or design.extra["max_runs"]
        streak = 0
        for run in range(n):
            order = rng.permutation(len(design.train))
            errs = sum(1 - trial(design.train[i], design.train[i].label, run) for i in order)
            streak = streak + 1 if errs == 0 else 0
            if streak >= design.extra["criterion_runs"]:
                break
        rec["n_runs"] = run + 1
        rec["tests"]["transfer"] = test_items(design.test)
    elif design.name == "hr77":
        seq = [it for it in design.train for _ in range(it.freq)]
        for i in rng.permutation(len(seq)):
            it = seq[i]
            lab = it.label if it.label != "Either" else ("1" if rng.random() < 0.5 else "2")
            trial(it, lab, 0)
        rec["tests"]["final"] = test_items(design.test, recog=True)
    elif design.name in ("sm98", "sm98_ls", "sm98_shuf"):
        n = max_runs or design.extra["blocks"]
        for b in range(n):
            for i in rng.permutation(len(design.train)):
                trial(design.train[i], design.train[i].label, b)
    elif design.name.startswith(("shj", "rule1d")):
        n = max_runs or design.extra["blocks"]
        for b in range(n):
            seq = [i for i in range(len(design.train)) for _ in range(design.extra["block_reps"])]
            for i in rng.permutation(seq):
                trial(design.train[i], design.train[i].label, b)
    elif design.name.startswith(("cf82_exp1", "cf82_exp3")):
        # Medin et al. (1982) Exp 1/3 as cobweb-psych runs them: 9 unlabeled cases of one category, 5 shuffled
        # epochs; test = forced choice between two cases, scored with the learner's familiarity (recognize).
        by_code = {it.code: it for it in design.train + design.test}
        cases = [by_code[c] for c in _cf_cases(design, rng)]
        rec["cases"] = [it.name for it in cases]
        for ep in range(design.extra["epochs"]):
            for i in rng.permutation(len(cases)):
                trial(cases[i], cases[i].label, ep)
        rec["tests"]["pairs"] = test_items(design.test, recog=True)
        key = "same" if condition == "canonical" else "fresh"
        fam = {r["item"]: np.asarray(r[key]["fam"], dtype=float) for r in rec["tests"]["pairs"]}
        rec["pair_choices"] = []
        for typ, a, b in design.extra["pairs"]:
            fa, fb = fam["".join(map(str, a))].mean(), fam["".join(map(str, b))].mean()
            pick_a = -1 if np.isnan(fa) or np.isnan(fb) else (1 if fa > fb else 0 if fb > fa else int(rng.random() < 0.5))
            rec["pair_choices"].append({"type": typ, "a": "".join(map(str, a)), "b": "".join(map(str, b)),
                                        "fam_a": float(fa), "fam_b": float(fb), "choose_a": pick_a})
    elif design.name == "cf82_exp4":
        for ep in range(design.extra["epochs"]):
            for i in rng.permutation(len(design.train)):
                trial(design.train[i], design.train[i].label, ep)
        rec["tests"]["final"] = test_items(design.test)
    elif design.name == "gb88":
        # Gluck & Bower (1988): 250 feedback trials from the probabilistic generator, null patients resampled.
        by_code = {it.code: it for it in design.train}
        for t in range(design.extra["n_trials"]):
            while True:
                rare = rng.random() < designs.GB_P_RARE
                probs = designs.GB_SYM_RARE if rare else designs.GB_SYM_COMMON
                code = tuple(int(rng.random() < p_) for p_ in probs)
                if any(code):
                    break
            trial(by_code[code], "Rare" if rare else "Common", t // design.extra["trials_per_block"])
        rec["tests"]["single_symptom"] = test_items(design.test)
        rec["true_p_rare"] = design.extra["true_p_rare"]
    else:
        raise ValueError(design.name)
    return rec


def _cf_cases(design, rng) -> list:
    """The 9 learning cases of Medin et al. (1982) Exp 1 (4 dims) / Exp 3 (5 dims), as in cobweb-psych lines 12-45,
    169-197: every symptom is present in 6 of 9 cases (independent shuffles); the last two symptoms are identical
    (correlated condition) or independent with the same base rates (uncorrelated: pairs 4x(1,1), 2x(1,0), 2x(0,1),
    1x(0,0) shuffled)."""
    n = design.n_dims
    base = np.array([1] * 6 + [0] * 3)
    cols = [rng.permutation(base) for _ in range(n - 2)]
    if design.extra["cond"] == "correlated":
        cols += [base.copy(), base.copy()]
    else:
        pairs = [(1, 1)] * 4 + [(1, 0)] * 2 + [(0, 1)] * 2 + [(0, 0)]
        pairs = [pairs[i] for i in rng.permutation(len(pairs))]
        cols += [np.array([p_[0] for p_ in pairs]), np.array([p_[1] for p_ in pairs])]
    return [tuple(int(c[i]) for c in cols) for i in range(9)]


def _run_distort(design, learner, s: int, imgs, condition: str, n_test_photos: int, max_runs: int) -> dict:
    """hv76 / hc84 / me88. The plan (designs.build_plan) fixes every stimulus's object-factor spec per participant
    (distortions are fixed per participant in both conditions). canonical: camera and background are fixed once per
    participant, so each stimulus is exactly one photograph (old items are tested on their study photograph).
    varied: camera/background are free per presentation (9 photographs per spec); me88 additionally jitters the
    category-irrelevant arm pose with Low-level distort() on every presentation. Pools: these specs fix every object
    factor, so the 20%-holdout study/test halves would often hold no photograph; photographs come from the full grid
    (development never saw labels, as for the canonical draws of the other designs; registry R7)."""
    if condition not in ("canonical", "varied"):
        raise ValueError(condition)
    canonical = condition == "canonical"
    train, test, info = designs.build_plan(design, s)
    kind = design.extra["kind"]
    rng = np.random.default_rng(3000 + s)
    jrng = np.random.default_rng(9000 + s)
    study_pool = data.ItemSampler(pool="all", seed=2000 + s)
    test_pool = data.ItemSampler(pool="all", seed=4000 + s)
    labels = list(design.labels)
    nuis = {}
    if canonical:
        nrng = np.random.default_rng(5000 + s)
        nuis = {"camera": int(nrng.integers(3)), "background": int(nrng.integers(3))}
    jitter = bool(design.extra.get("pose_jitter")) and not canonical
    rec = {"subject": s, "design": design.name, "condition": condition, "canonical_fixed": nuis,
           "plan": {k: v for k, v in info.items()}, "trials": [], "tests": {}}

    def spec_of(st):
        sp = designs.distort(st.spec, "Low", jrng, "hv76") if jitter else st.spec  # Low = arm offsets, 0 swaps
        return {**sp, **nuis}

    def choose(post):
        p = np.clip(np.asarray(post, dtype=float), 0, None)
        p = p / p.sum() if p.sum() > 0 else np.full(len(p), 1.0 / len(p))
        return int(rng.choice(len(p), p=p))

    def trial(st, label_given, block):
        idx = study_pool.draw(spec_of(st), 1)
        x = np.asarray(imgs[idx])
        _tell(learner, idx)
        post = np.asarray(learner.classify(x, "train"))[0]
        learner.study(x, label_given)  # label_given None = no feedback: the learner self-labels
        c = choose(post)
        correct = None if label_given is None else int(c == labels.index(label_given))
        rec["trials"].append({"block": block, "item": st.name, "label": label_given, "true": st.label,
                              "level": st.level, "post": post.tolist(), "choice": labels[c], "correct": correct,
                              "photo": int(idx[0])})
        return correct

    def test_items(stims):
        rows = []
        for st in stims:
            if canonical:
                key, ix = "same", test_pool.draw(spec_of(st), 1)
            elif jitter:
                key, ix = "fresh", np.concatenate([test_pool.draw(spec_of(st), 1) for _ in range(n_test_photos)])
            else:
                key, ix = "fresh", np.sort(test_pool.candidates(spec_of(st)))
            x = np.asarray(imgs[ix])
            _tell(learner, ix)
            post = np.asarray(learner.classify(x, "test"))
            rows.append({"item": st.name, "kind": st.kind, "label": st.label, "freq": st.freq, "level": st.level,
                         key: {"photos": ix.tolist(), "post": post.tolist(),
                               "choice": [labels[choose(p_)] for p_ in post]}})
        return rows

    if kind == "hv76":  # base-rate-effect script lines 123-150 (criterion: 2 consecutive errorless epochs)
        n, streak = max_runs or design.extra["max_epochs"], 0
        for ep in range(n):
            errs = sum(1 - trial(train[i], train[i].label, ep) for i in rng.permutation(len(train)))
            streak = streak + 1 if errs == 0 else 0
            if streak >= design.extra["criterion_runs"]:
                break
        rec["n_runs"] = ep + 1
        rec["tests"]["transfer"] = test_items(test)
    elif kind == "hc84":  # category-label-feedback script lines 156-196: 8 shuffled epochs, feedback or None
        for ep in range(max_runs or design.extra["epochs"]):
            for i in rng.permutation(len(train)):
                trial(train[i], train[i].label if design.extra["feedback"] else None, ep)
        rec["tests"]["transfer"] = test_items(test)  # transfer without feedback in both arms (lines 279-298)
    elif kind == "me88":  # per block: 3 I+PC (C) and 1 I+PR (R) shuffled; then the six test items without feedback
        seq = [i for i, st in enumerate(train) for _ in range(st.freq)]
        for b in range(max_runs or design.extra["n_blocks"]):
            for i in rng.permutation(seq):
                trial(train[i], train[i].label, b)
        rec["tests"]["final"] = test_items(test)
    else:
        raise ValueError(design.name)
    return rec
