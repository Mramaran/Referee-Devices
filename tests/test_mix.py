import itertools

import numpy as np
import pytest

from referee.mix import min_norm_weights, solve_mix, vote_weights

Z = lambda n, k: np.zeros((n, k))

def test_proposal_that_helps_everyone_gets_all_weight():
    g = np.array([[1.0, 0.0]] * 4)
    r = solve_mix(np.zeros(4), g, Z(4, 2))
    assert np.allclose(r.w, [1, 0], atol=1e-6)

def test_all_harmful_means_no_update():
    r = solve_mix(np.zeros(4), -np.ones((4, 2)), Z(4, 2))
    assert np.allclose(r.w, 0, atol=1e-6)

def test_worst_off_device_is_protected():
    # P0 helps three devices by 2 but hurts the worst-off one by 1; P1 helps all by 0.5
    g = np.array([[2, .5], [2, .5], [2, .5], [-1, .5]])
    r = solve_mix(np.array([0, 0, 0, 1.0]), g, Z(4, 2))
    assert np.allclose(r.w, [0, 1], atol=1e-6)

def test_gain_inside_one_standard_error_is_ignored():
    r = solve_mix(np.zeros(4), np.full((4, 1), 0.5), np.full((4, 1), 0.6))
    assert np.allclose(r.w, 0, atol=1e-6)

def test_weights_are_feasible_on_random_tables():
    rng = np.random.default_rng(0)
    for _ in range(50):
        r = solve_mix(rng.normal(size=8), rng.normal(size=(8, 4)), rng.random((8, 4)))
        assert (r.w >= -1e-9).all() and r.w.sum() <= 1 + 1e-9

def test_single_proposal():
    r = solve_mix(np.zeros(4), np.ones((4, 1)), Z(4, 1))
    assert np.allclose(r.w, [1], atol=1e-6)

def test_absent_referee_gets_worst_present_score():
    g = np.array([[1.0, 1.0], [1.0, -1.0], [9.0, 9.0]])   # row 2 absent; its values must be ignored
    present = np.array([True, True, False])
    r = solve_mix(np.zeros(3), g, Z(3, 2), present=present)
    assert np.allclose(r.w, [1, 0], atol=1e-6)

def test_no_referees_present_means_no_update():
    r = solve_mix(np.zeros(3), np.ones((3, 2)), Z(3, 2), present=np.zeros(3, bool))
    assert np.allclose(r.w, 0) and "no referees" in r.note

def test_nan_row_is_dropped_and_noted():
    g = np.array([[1.0, 0.0], [np.nan, 0.0], [1.0, 0.0]])
    r = solve_mix(np.zeros(3), g, Z(3, 2))
    assert np.allclose(r.w, [1, 0], atol=1e-6) and "1" in r.note


# --- extra tests (Review Focus) ---

def test_absent_row_filled_with_worst_present_score_changes_the_answer():
    # absent device 2 is the worst off (excess 5); its filled scores are the column minima [0, 0]
    g = np.array([[2.0, 0.0], [0.0, 1.0], [np.nan, np.nan]])
    excess = np.array([0.0, 0.0, 5.0])
    present = np.array([True, True, False])
    filled = solve_mix(excess, g, Z(3, 2), present=present)
    ignored = solve_mix(excess[:2], g[:2], Z(2, 2))
    explicit = solve_mix(excess, np.array([[2.0, 0.0], [0.0, 1.0], [0.0, 0.0]]), Z(3, 2))
    assert np.allclose(ignored.w, [1 / 3, 2 / 3], atol=1e-6)
    assert np.allclose(filled.w, [1, 0], atol=1e-6)
    assert np.allclose(filled.w, explicit.w, atol=1e-9)
    assert np.isclose(filled.objective, explicit.objective, atol=1e-9)
    assert filled.note == ""


def test_fill_uses_se_cut_scores_of_present_rows():
    # present c = gains - se: row0 [1, 0.5], row1 [0.8, 0.9] -> fill [0.8, 0.5]
    g = np.array([[1.5, 1.0], [1.0, 1.0], [7.0, -7.0]])
    se = np.array([[0.5, 0.5], [0.2, 0.1], [np.nan, 0.0]])
    excess = np.array([0.0, 0.3, 2.0])
    r = solve_mix(excess, g, se, present=np.array([True, True, False]))
    c_explicit = np.array([[1.0, 0.5], [0.8, 0.9], [0.8, 0.5]])
    e = solve_mix(excess, c_explicit, Z(3, 2))
    assert np.allclose(r.w, e.w, atol=1e-9) and np.isclose(r.objective, e.objective, atol=1e-9)


def test_all_nan_table_gives_no_update_and_notes_it():
    r = solve_mix(np.zeros(3), np.full((3, 2), np.nan), np.full((3, 2), np.nan))
    assert np.array_equal(r.w, np.zeros(2))
    assert "dropped non-finite rows: [0, 1, 2]" in r.note and "no referees present" in r.note
    assert np.isnan(r.predicted).all() and r.used_rows.size == 0 and np.isnan(r.objective)


def test_non_finite_excess_on_present_row_is_dropped():
    g = np.array([[1.0, 0.0], [-9.0, 0.0], [1.0, 0.0]])
    r = solve_mix(np.array([0.0, np.inf, 0.0]), g, Z(3, 2))
    assert np.allclose(r.w, [1, 0], atol=1e-6)
    assert r.note == "dropped non-finite rows: [1]"
    assert r.used_rows.tolist() == [0, 2] and np.isnan(r.predicted[1])


def test_absent_row_with_non_finite_excess_is_dropped_and_noted():
    g = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
    present = np.array([True, False, True])
    r = solve_mix(np.array([0.0, np.nan, 0.0]), g, Z(3, 2), present=present)
    assert r.used_rows.tolist() == [0, 2] and "[1]" in r.note


def test_predicted_and_used_rows_semantics():
    g = np.array([[1.0, 0.5], [0.4, 2.0], [np.nan, np.nan], [np.nan, 1.0]])
    se = np.full((4, 2), 0.1)
    present = np.array([True, True, False, True])
    r = solve_mix(np.zeros(4), g, se, present=present)
    # row 3 is present but non-finite -> dropped; row 2 is absent -> filled and used
    assert r.used_rows.dtype.kind == "i" and r.used_rows.tolist() == [0, 1, 2]
    assert np.allclose(r.predicted[:2], g[:2] @ r.w)        # raw gains, not se-cut
    assert np.isnan(r.predicted[2]) and np.isnan(r.predicted[3])
    assert r.predicted.shape == (4,)


def test_no_proposals():
    r = solve_mix(np.zeros(3), np.zeros((3, 0)), np.zeros((3, 0)))
    assert r.w.shape == (0,) and r.note == "no proposals"


def _brute_objective(w, c, e, lam, tail_frac):
    p = e - c @ w
    n = len(p)
    cvar = min(t + np.maximum(p - t, 0).sum() / (tail_frac * n) for t in p)
    return cvar + lam * p.mean()


def test_objective_matches_brute_force_formula():
    rng = np.random.default_rng(1)
    for _ in range(20):
        n, k = 9, 4
        g, se, e = rng.normal(size=(n, k)), rng.random((n, k)), rng.normal(size=n)
        present = rng.random(n) > 0.3
        present[0] = True
        lam, tail, cut = 1.0, 0.25, 1.0
        r = solve_mix(e, g, se, lam, tail, cut, present=present)
        c = g - cut * se
        fill = c[present].min(axis=0)
        c[~present] = fill
        assert np.isclose(r.objective, _brute_objective(r.w, c, e, lam, tail), atol=1e-7)
        # and no grid point on the simplex does better
        for _ in range(200):
            v = rng.dirichlet(np.ones(k + 1))[:k]
            assert _brute_objective(v, c, e, lam, tail) >= r.objective - 1e-7


def test_owner_placeholder_left_out_of_absent_fill():
    # row 0 owns proposal 0, row 1 owns proposal 1: their own entries are placeholder 0s
    g = np.array([[0.0, 2.0], [1.0, 0.0], [np.nan, np.nan]])
    present = np.array([True, True, False])
    excess = np.array([0.0, 0.0, 3.0])
    r = solve_mix(excess, g, Z(3, 2), present=present, owners=[0, 1])
    explicit = solve_mix(excess, np.array([[0.0, 2.0], [1.0, 0.0], [1.0, 2.0]]), Z(3, 2))
    assert np.allclose(r.w, explicit.w, atol=1e-9)
    plain = solve_mix(excess, g, Z(3, 2), present=present)          # default: column minima [0, 0]
    zeros = solve_mix(excess, np.array([[0.0, 2.0], [1.0, 0.0], [0.0, 0.0]]), Z(3, 2))
    assert np.allclose(plain.w, zeros.w, atol=1e-9)


def test_owner_only_present_row_falls_back_to_owner():
    g = np.array([[0.0, 1.0], [np.nan, np.nan]])
    r = solve_mix(np.zeros(2), g, Z(2, 2), present=np.array([True, False]), owners=[0, 1])
    explicit = solve_mix(np.zeros(2), np.array([[0.0, 1.0], [0.0, 1.0]]), Z(2, 2))
    assert np.allclose(r.w, explicit.w, atol=1e-9)


def test_objective_is_evaluated_at_returned_w():
    from referee.mix import objective_at

    rng = np.random.default_rng(4)
    for _ in range(10):
        g, se, e = rng.normal(size=(6, 3)), rng.random((6, 3)) * 0.1, rng.normal(size=6)
        r = solve_mix(e, g, se)
        assert np.isclose(r.objective, objective_at(r.w, g - se, e, 1.0, 0.25), atol=1e-12)


# ---- vote_referee: vote_weights ----

def table(yes_counts, n=8, owners=(0, 1, 2, 3)):
    """gains (n x K): +1 in the first yes_counts[k] non-owner rows of column k, -1 elsewhere,
    0 at the owner's entry; se zeros."""
    k = len(yes_counts)
    g = -np.ones((n, k))
    for col, (yes, o) in enumerate(zip(yes_counts, owners)):
        g[o, col] = 0.0
        others = [i for i in range(n) if i != o]
        for i in others[:yes]:
            g[i, col] = 1.0
    return g, np.zeros((n, k))

def test_vote_examples():
    r = vote_weights(*table([5, 2, 4, 1]), owners=[0, 1, 2, 3])
    assert r.w.tolist() == [0.5, 0, 0.5, 0] and r.extra["forced"] is False
    assert r.extra["votes_yes"] == [5, 2, 4, 1] and r.extra["voters"] == [7, 7, 7, 7]
    r = vote_weights(*table([3, 2, 3, 1]), owners=[0, 1, 2, 3])
    assert r.w.tolist() == [0.5, 0, 0.5, 0] and r.extra["forced"] is True
    assert "none accepted" in r.note

def test_vote_needs_strict_majority():
    g, s = table([3, 4], n=7, owners=(0, 1))          # 6 voters each
    r = vote_weights(g, s, owners=[0, 1])
    assert r.extra["accepted"] == [False, True] and r.w.tolist() == [0, 1]

def test_vote_uses_se_cut():
    g = np.array([[0.0, 0.0], [0.5, 0.5], [0.5, 0.5]]); s = np.array([[0, 0], [0.4, 0.6], [0.4, 0.6]])
    assert vote_weights(g, s, se_cut=1.0, owners=[0, -1]).extra["votes_yes"] == [2, 0]

def test_vote_skips_owner_absent_and_non_finite_rows():
    g, s = table([7, 7]); g[5, 0] = np.nan
    present = np.ones(8, bool); present[6] = False
    r = vote_weights(g, s, present=present, owners=[0, 1])
    assert r.extra["voters"] == [5, 5]     # 8 rows - owner - absent row 6 - non-finite row 5
    assert vote_weights(*table([7, 7]), owners=None).extra["voters"] == [8, 8]

def test_vote_harm_sentinel_votes_no():
    g, s = table([7, 7]); g[3, 0] = -1e3
    assert vote_weights(g, s, owners=[0, 1]).extra["votes_yes"][0] == 6

def test_vote_no_usable_rows_gives_even_weights():
    g = np.full((4, 3), np.nan)
    r = vote_weights(g, g.copy(), owners=[0, 1, 2])
    assert np.allclose(r.w, 1 / 3) and r.extra["forced"] and r.extra["voters"] == [0, 0, 0]

def test_vote_owner_is_device_index_not_proposal_index():
    g, s = table([7, 7, 7], owners=(0, 2, 3))          # device 1's proposal was dropped
    r = vote_weights(g, s, owners=[0, 2, 3])
    assert r.extra["voters"] == [7, 7, 7] and np.allclose(r.w, 1 / 3)

def test_vote_placeholders_and_no_proposals():
    r = vote_weights(*table([5, 2, 4, 1]), owners=[0, 1, 2, 3])
    assert np.isnan(r.predicted).all() and r.predicted.shape == (8,) and np.isnan(r.objective)
    assert r.used_rows.tolist() == list(range(8)) and r.note == "vote"
    assert r.extra["accepted"] == [True, False, True, False]
    e = vote_weights(np.zeros((4, 0)), np.zeros((4, 0)))
    assert e.w.size == 0 and e.note == "no proposals"


def gram(*vs):
    v = np.array(vs, dtype=float); return v @ v.T

def test_opposite_and_orthogonal():
    assert np.allclose(min_norm_weights(gram([1, 0], [-1, 0])), [0.5, 0.5])
    assert np.allclose(min_norm_weights(gram([1, 0], [0, 1])), [0.5, 0.5])

def test_boundary_solution_has_an_exact_zero():
    w = min_norm_weights(gram([1, 0], [2, 0], [0, 1]))     # [2,0] never helps
    assert w[1] == 0.0 and np.allclose(w, [0.5, 0, 0.5])

def test_single_and_identical_proposals():
    assert min_norm_weights(gram([3, 4])).tolist() == [1.0]
    w = min_norm_weights(gram([1, 2], [1, 2], [1, 2]))     # singular Gram
    assert np.all(w >= 0) and abs(w.sum() - 1) < 1e-12

def test_zero_delta_gets_no_weight_unless_all_zero():
    assert np.allclose(min_norm_weights(gram([0, 0], [1, 0], [0, 1])), [0, 0.5, 0.5])
    assert np.allclose(min_norm_weights(gram([0, 0], [0, 0])), [0.5, 0.5])

@pytest.mark.parametrize("k,seed", [(3, 0), (3, 1), (4, 2), (4, 3), (4, 4)])
def test_matches_brute_force(k, seed):
    v = np.random.default_rng(seed).normal(size=(k, 6)); g = v @ v.T
    w = min_norm_weights(g)
    grid = [np.array(c) / 40 for c in itertools.product(range(41), repeat=k) if sum(c) == 40]
    best = min(float(x @ g @ x) for x in grid)
    assert np.all(w >= 0) and abs(w.sum() - 1) < 1e-12
    assert w @ g @ w <= best + 1e-9
    assert np.array_equal(w, min_norm_weights(g))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_min_norm_weights_scale_invariant(seed):
    v = np.random.default_rng(seed).normal(size=(4, 6)); g = v @ v.T
    ref = min_norm_weights(g)
    for scale in (1e-20, 1.0, 1e8, 1e12):
        w = min_norm_weights(g * scale)
        assert w is not None and np.all(w >= 0) and abs(w.sum() - 1) < 1e-12
        assert np.allclose(w, ref, atol=1e-9)

