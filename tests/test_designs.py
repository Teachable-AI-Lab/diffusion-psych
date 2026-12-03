import numpy as np
import pytest

from dpsych import data, designs


def test_factor_index_roundtrip():
    idx = data.factor_index(color=2, shape=[1, 5], size=None, camera=0, background=1, horizontal=range(3), vertical=7)
    f = data.factors_of(idx)
    assert len(idx) == 1 * 2 * 2 * 1 * 1 * 3 * 1
    assert set(f[:, 0]) == {2} and set(f[:, 1]) == {1, 5} and set(f[:, 6]) == {7}


def test_holdout_fraction():
    m = data.holdout_mask()
    assert m.shape == (data.N_IMAGES,)
    assert abs(m.mean() - data.HOLDOUT_FRAC) < 0.005


def test_hayes_roth_counts():
    d = designs.hayes_roth()
    assert sum(it.freq for it in d.train) == 132
    assert len(d.test) == 28
    assert {it.kind for it in d.test if it.name in ("111", "222")} == {"Prototype"}


def test_ms_and_sm_counts():
    assert len(designs.medin_schaffer_exp1().test) == 12
    assert len(designs.medin_schaffer_exp2().test) == 16
    sm = designs.smith_minda()
    assert len(sm.train) == 14
    for t in range(1, 7):
        d = designs.shj(t)
        assert sum(it.label == "A" for it in d.train) == 4


@pytest.mark.parametrize("name", list(designs.DESIGNS))
def test_realizations_have_photos(name):
    d = designs.DESIGNS[name]()
    if not d.factors:  # hv76 / hc84: participant-specific plans, covered by the distortion tests below
        pytest.skip("plan-based design")
    s = data.ItemSampler(pool="holdout", seed=0)
    for seed in range(6):
        r = designs.realize(d, seed)  # subject index
        assert len(set(r.dim_factor)) == d.n_dims
        for it in d.test + d.train:
            c = s.candidates(r.spec(it.code))
            assert len(c) >= 50, (name, it.name, len(c))
            f = data.factors_of(c[:20])
            for dim, fac in enumerate(r.dim_factor):
                col = data.FACTORS.index(fac)
                allowed = np.atleast_1d(r.values[dim][it.code[dim]])
                assert np.isin(f[:, col], allowed).all()


def test_distinct_items_distinct_specs():
    d = designs.medin_schaffer_exp2()
    r = designs.realize(d, 3)
    specs = {str(sorted(r.spec(it.code).items())) for it in d.test}
    assert len(specs) == len(d.test)


def test_latin_square_balanced():
    d = designs.medin_schaffer_exp2()
    counts = {}
    for s in range(d.n_subjects):
        r = designs.realize(d, s)
        for dim, fac in enumerate(r.dim_factor):
            counts[(dim, fac)] = counts.get((dim, fac), 0) + 1
    assert set(counts.values()) == {d.n_subjects // len(d.factors)}


def test_position_values_have_gaps():
    for vals in (designs.H_HALVES, designs.H_QUARTERS):
        flat = sorted(v for t in vals for v in t)
        for a, b in zip(vals[:-1], vals[1:]):
            assert min(b) - max(a) >= 2


def test_study_test_pools_disjoint():
    s, t = data.ItemSampler(pool="study"), data.ItemSampler(pool="test")
    spec = {"color": 2, "shape": 1}
    a, b = s.candidates(spec), t.candidates(spec)
    assert len(a) > 0 and len(b) > 0 and len(np.intersect1d(a, b)) == 0


def test_background_never_abstract():
    for name, mk in designs.DESIGNS.items():
        if not name.startswith("rule1d"):
            assert "background" not in mk().factors


def test_correlated_feature_and_gluck_bower_counts():
    from dpsych import procedures  # noqa: F401
    e1 = designs.correlated_feature_exp1("correlated")
    assert e1.n_dims == 4 and len(e1.test) == 8 and e1.n_subjects == 30  # 4 pairs, all 8 codes distinct
    e3 = designs.correlated_feature_exp3()
    assert e3.n_dims == 5 and len(e3.extra["pairs"]) == 9
    assert sum(p[0] == "control" for p in e3.extra["pairs"]) == 4
    e4 = designs.correlated_feature_exp4()
    assert len(e4.train) == 8 and sum(it.freq for it in e4.train) == 80 and len(e4.test) == 16
    gb = designs.gluck_bower()
    assert gb.n_subjects == 20 and gb.extra["n_trials"] == 250 and len(gb.test) == 15  # all patterns (R9)
    assert abs(gb.extra["true_p_rare"][0] - 0.5) < 1e-9 and abs(gb.extra["true_p_rare"][3] - 0.1) < 1e-9


def test_cf_cases_structure():
    from dpsych import procedures
    rng = np.random.default_rng(0)
    for cond in ("correlated", "uncorrelated"):
        d = designs.correlated_feature_exp1(cond)
        cases = procedures._cf_cases(d, rng)
        assert len(cases) == 9 and all(sum(c[k] for c in cases) == 6 for k in range(4))
        codes = {it.code for it in d.train}
        assert all(c in codes for c in cases)
        if cond == "correlated":
            assert all(c[2] == c[3] for c in cases)
        else:
            assert sorted((c[2], c[3]) for c in cases).count((1, 1)) == 4
    c3 = procedures._cf_cases(designs.correlated_feature_exp3(), rng)
    assert all(c[3] == c[4] for c in c3) and all(sum(c[k] for c in c3) == 6 for k in range(5))


class _Chance:
    def __init__(self, labels):
        self.L = len(labels)

    def classify(self, photos, phase):
        return np.full((len(photos), self.L), 1.0 / self.L)

    def study(self, photo, label):
        pass

    def recognize(self, photos):
        return np.zeros(len(photos))


def test_canonical_items_differ_only_in_abstract_dims():
    from dpsych import procedures

    class _Imgs:  # avoid loading photographs: index -> zeros
        def __getitem__(self, idx):
            return np.zeros((len(np.atleast_1d(idx)), 64, 64, 3), dtype=np.uint8)

    d = designs.medin_schaffer_exp1()
    for s in range(3):
        rec = procedures.run_subject(d, _Chance(d.labels), s, _Imgs(), condition="canonical", max_runs=1)
        photos = {r["item"]: r["same"]["photos"][0] for r in rec["tests"]["transfer"]}
        f = data.factors_of(np.array(list(photos.values())))
        abstract_cols = [data.FACTORS.index(x) for x in rec["dim_factor"]]
        other = [c for c in range(len(data.FACTORS)) if c not in abstract_cols]
        assert (f[:, other] == f[0, other]).all()
        assert len(set(photos.values())) == len(photos)


# ---------------------------------------------------------------- distortion designs (hv76, hc84, me88)
DISTORT_NAMES = [n for n in designs.DESIGNS if n.startswith(("hv76", "hc84", "me88"))]


def test_distort_monotone_in_factor_space():
    rng = np.random.default_rng(0)
    for source in ("hv76", "hc84"):
        arm, swaps, dist = [], [], []
        for lv in designs.LEVELS:
            a, w, d = [], [], []
            for _ in range(3000):
                proto = designs.make_prototypes(rng)[0][0]
                sp = designs.distort(proto, lv, rng, source)
                a.append(np.hypot(sp["horizontal"] - proto["horizontal"], sp["vertical"] - proto["vertical"]))
                w.append(sum(sp[f] != proto[f] for f in designs.SWAP_VALUES))
                d.append(designs.factor_distance(sp, proto))
                assert set(sp) == set(proto) and "background" not in sp and "camera" not in sp
                assert all(0 <= sp[f] < 40 for f in ("horizontal", "vertical"))
            arm.append(np.mean(a)); swaps.append(np.mean(w)); dist.append(np.mean(d))
        assert arm[0] == 0 and swaps[0] == 0
        assert all(x < y for x, y in zip(arm, arm[1:])) and all(x < y for x, y in zip(dist, dist[1:])), (source, arm)
        assert swaps[1] == 0 and swaps[2] == 1 and swaps[3] == 2  # Low none, Medium one, High two swaps
        assert arm[3] < 40


def test_distort_arm_matches_source_statistics():
    rng = np.random.default_rng(1)
    proto = {"color": 0, "shape": 0, "size": 0, "horizontal": 20, "vertical": 20}
    for lv, ratio in zip(("Low", "Medium", "High"), (1.0, 1.6, 2.2)):
        offs = np.array([designs.distort(proto, lv, rng, "hv76")["horizontal"] - 20 for _ in range(6000)])
        assert abs(offs.std() / (3.0 * ratio) - 1) < 0.1  # hv76 sigma ratios 1.0 : 1.6 : 2.2
    for lv, mean in zip(("Low", "Medium", "High"), (1.10, 2.90, 4.80)):
        e = []
        for _ in range(6000):
            sp = designs.distort(proto, lv, rng, "hc84")
            e.append(np.hypot(sp["horizontal"] - 20, sp["vertical"] - 20))
        assert abs(np.mean(e) / (1.5 * mean) - 1) < 0.15  # hc84 mean displacement 1.10 : 2.90 : 4.80 (rounding)


def test_every_prototype_level_has_photographs():
    rng = np.random.default_rng(2)
    for _ in range(300):
        protos, unrel = designs.make_prototypes(rng, 3, 2)
        for p in protos + unrel:
            for lv in designs.LEVELS:
                for src in ("hv76", "hc84"):
                    assert designs.check_grid(designs.distort(p, lv, rng, src)) == 9
    with pytest.raises(AssertionError):
        designs.check_grid({"color": 0, "background": 1})


def test_hv76_counts():
    for name in ("hv76_uniform_low", "hv76_mixed"):
        d = designs.DESIGNS[name]()
        assert d.n_subjects == 36 and d.labels == ("A", "B", "C")
        for s in range(6):
            train, test, info = designs.build_plan(d, s)
            assert sorted(info["sizes"]) == [3, 6, 9] and len(train) == 18
            assert sum(t.kind == "Old" for t in test) == 9 and sum(t.kind == "Prototype" for t in test) == 3
            assert {k: sum(t.kind == k for t in test) for k in ("Low", "Medium", "High")} == {"Low": 9, "Medium": 9, "High": 9}
            assert len(test) == 39
            lv = [t.level for t in train]
            if name == "hv76_uniform_low":
                assert set(lv) == {"Low"}
            else:
                assert lv.count("Low") == lv.count("Medium") == lv.count("High") == 6
            specs = {tuple(sorted(t.spec.items())) for t in train}
            assert len(specs) == len(train)  # no duplicate old items
            news = {tuple(sorted(t.spec.items())) for t in test if t.kind in ("Low", "Medium", "High")}
            assert not news & specs  # new items are not old items


def test_hc84_counts_and_grid():
    names = [n for n in DISTORT_NAMES if n.startswith("hc84")]
    assert len(names) == 8
    for name in names:
        d = designs.DESIGNS[name]()
        assert d.n_subjects == 24
        train, test, info = designs.build_plan(d, 4)
        assert len(train) == 18 and len(test) == 80
        kinds = [t.kind for t in test]
        assert kinds.count("Old") == 9 and kinds.count("Prototype") == 6 and kinds.count("Unrelated") == 20
        assert sum(k.startswith("New_") for k in kinds) == 45 and all(kinds.count(f"New_{l}") == 15 for l in ("Low", "Medium", "High"))
        assert sum(t.label == "" for t in test) == 20 and len(info["unrelated"]) == 2
        pairs = {(p["color"], p["shape"]) for p in info["protos"] + info["unrelated"]}
        assert len(pairs) == 5
    assert designs.DESIGNS["hc84_feedback_low"]().extra["feedback"] is True
    assert designs.DESIGNS["hc84_nofeedback_mixed"]().extra["feedback"] is False


def test_me88_structure():
    d = designs.medin_edelson()
    assert d.labels == ("C", "R") and sum(it.freq for it in d.train if it.label == "C") == 3 * sum(
        it.freq for it in d.train if it.label == "R")
    cue_cols = set()
    for s in range(6):
        train, test, info = designs.build_plan(d, s)
        by = {t.kind: t for t in test}
        assert set(by) == {"I+PC", "I+PR", "I", "PC", "PR", "PC+PR"}
        crit = by["PC+PR"]
        assert len(data.factor_index(**crit.spec)) == 9  # the critical conflict item exists as real photographs
        f = info["dim_factor"]
        cue_cols.add(tuple(f))
        assert crit.spec[f[1]] != by["I+PR"].spec[f[1]] and crit.spec[f[2]] == by["I+PR"].spec[f[2]]
        assert crit.spec[f[0]] != by["I+PC"].spec[f[0]]  # shared cue absent
    assert len(cue_cols) == 3  # cue-to-factor counterbalanced


@pytest.mark.parametrize("name", DISTORT_NAMES)
def test_distort_designs_no_abstract_background(name):
    d = designs.DESIGNS[name]()
    assert "background" not in d.factors and "camera" not in d.factors
    for s in range(8):
        train, test, _ = designs.build_plan(d, s)  # build_plan also runs check_grid on every stimulus
        for st in train + test:
            assert set(st.spec) >= {"color", "shape", "size", "horizontal", "vertical"}
            assert "background" not in st.spec and "camera" not in st.spec


class _Imgs:
    def __getitem__(self, idx):
        return np.zeros((len(np.atleast_1d(idx)), 64, 64, 3), dtype=np.uint8)


class _Recorder(_Chance):
    def __init__(self, labels):
        super().__init__(labels)
        self.studied = []

    def study(self, photo, label):
        self.studied.append(label)


@pytest.mark.parametrize("condition", ["canonical", "varied"])
def test_run_subject_distort_designs(condition):
    from dpsych import procedures
    for name, kw in (("hv76_mixed", {"max_runs": 2}), ("hc84_nofeedback_mixed", {"max_runs": 2}),
                     ("hc84_feedback_high", {"max_runs": 2}), ("me88", {"max_runs": 2})):
        d = designs.DESIGNS[name]()
        L = _Recorder(d.labels)
        rec = procedures.run_subject(d, L, 1, _Imgs(), condition=condition, n_test_photos=4, **kw)
        (tests,) = rec["tests"].values()
        if name.startswith("hc84_nofeedback"):
            assert set(L.studied) == {None} and all(t["correct"] is None for t in rec["trials"])
        else:
            assert None not in L.studied
        assert len(rec["trials"]) == len(L.studied)
        if condition == "canonical":
            f = data.factors_of(np.array([r["same"]["photos"][0] for r in tests]))
            cam_bg = {(int(a), int(b)) for a, b in f[:, [3, 4]]}
            assert len(cam_bg) == 1  # nuisance fixed per participant
        else:
            assert all(len(r["fresh"]["photos"]) >= 1 for r in tests)
    d = designs.DESIGNS["hc84_feedback_low"]()
    assert len(procedures.run_subject(d, _Chance(d.labels), 0, _Imgs(), "canonical", max_runs=1)["tests"]["transfer"]) == 80


def test_baselines_self_label_on_none():
    from dpsych import baselines
    rng = np.random.default_rng(0)
    for cls in (baselines.GCM, baselines.Prototype):
        m = cls(["A", "B", "C"])
        for _ in range(6):
            m.study(rng.integers(0, 255, (1, 64, 64, 3), dtype=np.uint8), None)
        assert len(m.y) == 6 and set(m.y) <= {0, 1, 2}
        assert np.allclose(m.classify(rng.integers(0, 255, (2, 64, 64, 3), dtype=np.uint8), "test").sum(1), 1)


@pytest.mark.parametrize("name", ["cf82_exp1_correlated", "cf82_exp3", "ms78_exp2", "gb88", "me88", "hv76_mixed",
                                  "hc84_nofeedback_low", "hr77", "sm98", "shj_type6"])
@pytest.mark.parametrize("condition", ["canonical", "varied"])
def test_every_procedure_runs_end_to_end(name, condition):
    """Smoke: every procedure completes for both conditions with a chance learner (no photographs loaded)."""
    from dpsych import procedures

    class _Imgs:
        def __getitem__(self, idx):
            return np.zeros((len(np.atleast_1d(idx)), 64, 64, 3), dtype=np.uint8)

    d = designs.DESIGNS[name]()
    procedures.run_subject(d, _Chance(d.labels), 0, _Imgs(), condition=condition, n_test_photos=2, max_runs=1)
