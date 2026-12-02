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
