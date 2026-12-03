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
