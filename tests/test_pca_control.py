"""The paper's example must be reproduced, and the limits must give the right false-alarm rates on data from the model."""
import runpy
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def m(tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(tmp_path_factory.mktemp("run"))          # the script writes results/results.pkl
        return runpy.run_path(str(ROOT / "pca_control.py"))


def test_covariance_matrix_is_symmetric_and_positive_definite(m):
    assert np.array_equal(m["Sigma_raw"], m["Sigma_raw"].T)
    assert (m["eigenvalues"] > 0).all()


def test_q_and_t2_limits_have_the_expected_false_alarm_rates(m):
    x = np.random.default_rng(0).multivariate_normal(np.zeros(m["p"]), m["Sigma_raw"], 200_000)
    q = ((x - x @ m["Uk"] @ m["Uk"].T) ** 2).sum(axis=1)
    t2 = ((x @ m["Uk"]) ** 2 / m["eigenvalues"][: m["k"]]).sum(axis=1)
    # The Q limits are an approximation. For this matrix their exact tail probabilities (Imhof's method) are 4.65 % and 0.68 %.
    assert (q > m["Q_limit_95"]).mean() == pytest.approx(0.0465, abs=0.002)
    assert (q > m["Q_limit_99"]).mean() == pytest.approx(0.0068, abs=0.001)
    assert (t2 > m["T2_limit"]).mean() == pytest.approx(0.05, abs=0.004)
    # the single-observation functions agree with the vectorised ones
    assert m["compute_Q"](x[0]) == pytest.approx(q[0])
    assert m["compute_T2"](x[0]) == pytest.approx(t2[0])


def test_p_value_at_the_limit_is_the_chosen_level(m):
    assert m["Q_p_value"](m["Q_limit_95"]) == pytest.approx(0.05)
    assert m["Q_p_value"](m["Q_limit_99"]) == pytest.approx(0.01)


def test_the_papers_worked_example_is_reproduced(m):
    """Table 3 and section 4 of the paper. The last digit may differ: Table 1 gives only three digits."""
    assert m["h0"] == pytest.approx(0.152, abs=0.0005)
    assert m["eigenvalues"][5:] == pytest.approx([0.00038, 0.00007, 0.00006, 0.00004], abs=0.000005)
    assert m["T2_vals"] == pytest.approx([2.12, 0.60, 23.60], abs=0.02)
    assert m["Q_vals"] == pytest.approx([0.00056, 0.00218, 0.01696], abs=0.00001)
    assert m["Q_limit_95"] == pytest.approx(0.0017, abs=0.00005)
    assert m["T2_limit"] == pytest.approx(11.1, abs=0.05)


def test_the_papers_subgroup_examples_are_reproduced(m):
    """Table 5 of the paper: three subgroups of n = 3 (observations in units of 0.01)."""
    a, b = [-11, -28, -12, -11, -8, -2, 2, 2, 2], [-9, -29, -12, -6, -8, -3, 2, 2, 1]
    sets = [
        [[2, 2, 1, -1, 0, 1, 3, 2, 2], [-3, 1, -3, -3, -1, -3, 0, 1, -1], [-8, -1, -10, -5, -1, -6, 2, 5, 1]],
        [a, b, [-8, -31, -9, -9, -8, -1, 2, 2, 3]],
        [a, b, [22, 50, 20, 15, 15, 5, 2, 2, 1]],
    ]
    paper = [(20.22, 12.22, 8.00, 7.61, 0.840), (73.80, 71.29, 2.50, 25.54, 4.307), (113.02, 2.96, 110.06, 20.76, 3.450)]
    for data, (chi2_o, chi2_m, chi2_d, qo, ql) in zip(sets, paper):
        r = m["subgroup_stats"](np.array(data) / 100)
        assert [r["chi2_O"], r["chi2_M"], r["chi2_D"]] == pytest.approx([chi2_o, chi2_m, chi2_d], abs=0.01)
        assert [r["QO"], r["QL"]] == pytest.approx([qo, ql], rel=0.015)
        assert (r["QL"] > m["QL_lim"]) == (ql > 1.73)
    # Q_M of set 2: the residuals printed in Table 6 give 0.0078, not the 0.00684 printed in Table 5
    assert m["subgroup_stats"](np.array(sets[1]) / 100)["QM"] == pytest.approx(0.0078, abs=0.0001)
    assert m["QL_lim"] == pytest.approx(1.73, abs=0.005)
