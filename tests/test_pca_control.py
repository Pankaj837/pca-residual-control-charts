"""The control limits must give the false-alarm rates they promise on data from the model itself."""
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


def test_q_and_t2_limits_have_the_promised_false_alarm_rates(m):
    x = np.random.default_rng(0).multivariate_normal(np.zeros(m["p"]), m["Sigma_raw"], 200_000)
    q = ((x - x @ m["Uk"] @ m["Uk"].T) ** 2).sum(axis=1)
    t2 = ((x @ m["Uk"]) ** 2 / m["eigenvalues"][: m["k"]]).sum(axis=1)
    assert (q > m["Q_limit_95"]).mean() == pytest.approx(0.05, abs=0.004)
    assert (q > m["Q_limit_99"]).mean() == pytest.approx(0.01, abs=0.002)
    assert (t2 > m["T2_limit"]).mean() == pytest.approx(0.05, abs=0.004)
    # the single-observation functions agree with the vectorised ones
    assert m["compute_Q"](x[0]) == pytest.approx(q[0])
    assert m["compute_T2"](x[0]) == pytest.approx(t2[0])


def test_p_value_at_the_limit_is_the_chosen_level(m):
    assert m["Q_p_value"](m["Q_limit_95"]) == pytest.approx(0.05)
    assert m["Q_p_value"](m["Q_limit_99"]) == pytest.approx(0.01)
