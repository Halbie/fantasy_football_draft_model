"""The standard normal log-CDF, tabulated for the browser.

The war room needs survival probabilities, which are normal tail
probabilities. It used to get them from a transcription of Numerical Recipes'
Chebyshev erfc -- 90 lines of coefficients maintained in JavaScript, which is a
model living outside the model.

It gets them from here instead: `scipy.special.log_ndtr` evaluated on a uniform
grid, shipped in the payload, and read back by linear interpolation. There is
no algorithm on the other side, only a lookup.

TWO THINGS MAKE THAT SOUND, AND BOTH ARE MEASURED RATHER THAN ASSUMED
---------------------------------------------------------------------
**Resolution.** log Phi is smooth, so linear interpolation on a grid of `dz`
errs by about dz^2/8 times |f''|, and |f''| <= 1 across the whole range. At
dz = 0.01 that is 1.25e-5 in the log, which is 2.5e-5 relative on a
probability -- four orders of magnitude finer than anything the page displays.
`measure_error` computes the realized figure against scipy on the actual board
and `ff-payload` gates on it, so a future change to the grid cannot quietly
coarsen the page's arithmetic.

**Coverage, and why there is no clamp.** Survival is used in CONDITIONAL form,
Phi(z_target)/Phi(z_now), and both arguments can be far into the left tail.
The obvious economy -- a fixed floor with a clamp under it -- is wrong, and
wrong in the worst direction. Two z values both below a shared floor clamp to
the SAME number, so their ratio comes out at 1: a player the model says should
have gone forty picks ago is reported as certain to last.

That is not hypothetical. The first version of this table stopped at z = -45
on the argument that Phi(-45) ~ 1e-442 is zero for any purpose, which is true
of the LEVEL and irrelevant to the RATIO. Adjacent picks at z = -50 differ by
about e^-10, a perfectly ordinary 4e-5, and the parity fixture caught it
immediately.

So the grid is sized from the board instead (`required_z_min`), the payload
gates on `pairs_below_floor` being zero, and the view layer's below-floor
branch is unreachable rather than merely rare.
"""
from __future__ import annotations

import numpy as np
from scipy.special import log_ndtr

# Defaults only. The payload overrides Z_MIN with `required_z_min` for the
# board it is shipping -- see the coverage note above for why a fixed floor is
# not safe. Z_MAX is where Phi(z) is 1 to machine precision.
Z_MIN = -45.0
Z_MAX = 10.0
DZ = 0.01


def required_z_min(mu: np.ndarray, sd: np.ndarray, max_pick: int = 320,
                   margin: float = 5.0) -> float:
    """How deep the table has to reach for THIS board and this draft length.

    Sized from the data rather than guessed, because the alternative -- a
    fixed floor with a clamp under it -- is wrong in a way that is easy to
    miss. Two z values both below a shared floor clamp to the same number, so
    their ratio comes out at 1, and the conditional survival of a player forty
    picks past where the market expected him reads as CERTAIN rather than
    hopeless. Cover the range instead, and gate on the coverage.
    """
    ok = np.asarray(sd, float) > 0
    mu, sd = np.asarray(mu, float)[ok], np.asarray(sd, float)[ok]
    z = (mu.min() - max_pick) / sd.min()
    return float(np.floor(z - margin))


def build(z_min: float = Z_MIN, z_max: float = Z_MAX, dz: float = DZ) -> dict:
    """The table as it travels in the payload: origin, spacing, and values.

    Six decimals: the page needs the DIFFERENCE of two entries to about 1e-5
    (that is 2e-5 on a probability, four orders under anything it displays),
    and rounding to 1e-6 keeps the difference error at 2e-6 while costing a
    third of the payload bytes that nine decimals would.
    """
    grid = np.arange(z_min, z_max + dz / 2, dz)
    return {"z0": float(grid[0]), "dz": float(dz),
            "v": [round(float(x), 6) for x in log_ndtr(grid)]}


def lookup(table: dict, z: np.ndarray) -> np.ndarray:
    """The view layer's interpolation, in Python -- so the gate below measures
    what the browser will actually compute rather than a stand-in for it."""
    z = np.asarray(z, dtype=float)
    grid = table["z0"] + table["dz"] * np.arange(len(table["v"]))
    return np.interp(np.clip(z, grid[0], grid[-1]), grid, np.asarray(table["v"]))


def measure_error(table: dict, mu: np.ndarray, sd: np.ndarray,
                  max_pick: int = 320) -> float:
    """Largest |log Phi - interpolated| over every player and every pick the
    app can reach. Returned in LOG units; double it and exponentiate for the
    worst relative error on a conditional survival probability."""
    ok = np.asarray(sd, float) > 0
    mu, sd = np.asarray(mu, float)[ok], np.asarray(sd, float)[ok]
    picks = np.arange(1, max_pick + 1)
    z = (mu[:, None] - picks[None, :]) / sd[:, None]
    z = np.clip(z, table["z0"], table["z0"] + table["dz"] * (len(table["v"]) - 1))
    return float(np.abs(lookup(table, z) - log_ndtr(z)).max())


def pairs_below_floor(mu: np.ndarray, sd: np.ndarray, z_min: float,
                      max_pick: int = 320) -> tuple[int, float]:
    """(how many (player, pick) pairs fall below the grid, the lowest z reached).

    The payload requires the first number to be zero. There is deliberately no
    "but they are small enough" escape here: the quantity the page computes is
    a ratio of two tail probabilities, and a ratio of two numbers that are each
    negligible is not itself negligible. Bounding the LEVEL tells you nothing
    about it. Cover the range or fail the build.
    """
    ok = np.asarray(sd, float) > 0
    mu, sd = np.asarray(mu, float)[ok], np.asarray(sd, float)[ok]
    picks = np.arange(1, max_pick + 1)
    z = (mu[:, None] - picks[None, :]) / sd[:, None]
    return int((z < z_min).sum()), float(z.min())
