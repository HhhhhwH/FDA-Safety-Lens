"""Pharmacovigilance disproportionality signal detection.

Implements the standard PV signal-detection metrics that any FAERS / VigiBase
based product is expected to compute:

    PRR  - Proportional Reporting Ratio (EMA standard)
    ROR  - Reporting Odds Ratio (Netherlands Pharmacovigilance Centre standard)
    IC   - Information Component (BCPNN, WHO UMC standard)
    EBGM - Empirical Bayes Geometric Mean (FDA gold standard, approximated by IC)

Each metric is computed against a 2x2 contingency table:

                | reaction X | other reactions
    ------------+------------+----------------
    target drug |     a      |       b
    other drugs |     c      |       d

Common signal-of-disproportionate-reporting (SDR) thresholds in the literature:

    PRR >= 2   AND  a >= 3  AND chi2 >= 4    (EMA)
    ROR-LL95 > 1 AND a >= 3                  (Lareb / EVDAS)
    IC-LL025 > 0  AND a >= 3                 (WHO UMC)

References:
    Evans SJW, Waller PC, Davis S. Stat Med 2001;20:1683.
    van Puijenbroek EP et al. Pharmacoepidemiol Drug Saf 2002;11:3-10.
    Bate A et al. Eur J Clin Pharmacol 1998;54:315.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass


@dataclass
class SignalResult:
    """Disproportionality signal for one (drug, reaction) pair."""
    drug: str
    reaction: str
    a: int  # target drug + reaction
    b: int  # target drug + other reactions
    c: int  # other drugs + reaction
    d: int  # other drugs + other reactions
    prr: float | None
    prr_lower: float | None
    prr_upper: float | None
    ror: float | None
    ror_lower: float | None
    ror_upper: float | None
    ic: float | None
    ic_lower: float | None
    chi2: float | None
    is_signal: bool
    signal_criteria: str  # which threshold(s) triggered the signal

    def to_dict(self) -> dict:
        return asdict(self)


def _safe_log(x: float) -> float | None:
    return math.log(x) if x > 0 else None


def compute_signal(
    a: int,
    b: int,
    c: int,
    d: int,
    drug: str = "",
    reaction: str = "",
) -> SignalResult:
    """Compute PRR / ROR / IC + 95% CI for a 2x2 table.

    Continuity correction (+0.5 to all cells) is applied when any cell is zero,
    following Yates' standard PV practice. This stabilises the variance estimate
    and prevents division by zero.
    """
    a0, b0, c0, d0 = int(a), int(b), int(c), int(d)
    if min(a0, b0, c0, d0) == 0:
        ac, bc, cc_, dc = a0 + 0.5, b0 + 0.5, c0 + 0.5, d0 + 0.5
    else:
        ac, bc, cc_, dc = float(a0), float(b0), float(c0), float(d0)

    n_target = ac + bc
    n_other = cc_ + dc
    total = ac + bc + cc_ + dc

    prr = (ac / n_target) / (cc_ / n_other) if n_target > 0 and n_other > 0 and cc_ > 0 else None
    ror = (ac * dc) / (bc * cc_) if bc > 0 and cc_ > 0 else None

    # 95% CI on log scale
    prr_lo = prr_hi = None
    if prr and prr > 0:
        se_ln = math.sqrt(1.0 / ac - 1.0 / n_target + 1.0 / cc_ - 1.0 / n_other)
        prr_lo = math.exp(math.log(prr) - 1.96 * se_ln)
        prr_hi = math.exp(math.log(prr) + 1.96 * se_ln)

    ror_lo = ror_hi = None
    if ror and ror > 0:
        se_ln = math.sqrt(1.0 / ac + 1.0 / bc + 1.0 / cc_ + 1.0 / dc)
        ror_lo = math.exp(math.log(ror) - 1.96 * se_ln)
        ror_hi = math.exp(math.log(ror) + 1.96 * se_ln)

    # Information Component (simplified BCPNN, no Bayesian prior strength term)
    # IC = log2( a * total / (n_drug_total * n_reaction_total) )
    n_reaction = ac + cc_
    ic = None
    ic_lo = None
    if n_reaction > 0 and n_target > 0 and ac > 0:
        ic_value = math.log2((ac * total) / (n_target * n_reaction))
        ic = ic_value
        # 95% CI approximation per Norén et al. 2006
        var_ic = (1.0 / ac) * (1.0 / math.log(2)) ** 2
        ic_lo = ic_value - 1.96 * math.sqrt(var_ic)

    # Chi-square (Yates-corrected) for PRR threshold check
    expected_a = (n_target * n_reaction) / total if total > 0 else 0.0
    chi2 = None
    if expected_a > 0:
        diff = abs(ac - expected_a) - 0.5
        if diff < 0:
            diff = 0.0
        chi2 = (diff ** 2) / expected_a + (diff ** 2) / max(bc, 1e-9) + (diff ** 2) / max(cc_, 1e-9) + (diff ** 2) / max(dc, 1e-9)

    # Standard SDR criteria (any one triggered → signal flagged)
    criteria_hit: list[str] = []
    if a0 >= 3 and prr is not None and prr >= 2 and chi2 is not None and chi2 >= 4:
        criteria_hit.append("EMA(PRR≥2,N≥3,χ²≥4)")
    if a0 >= 3 and ror_lo is not None and ror_lo > 1:
        criteria_hit.append("Lareb(ROR-LL95>1,N≥3)")
    if a0 >= 3 and ic_lo is not None and ic_lo > 0:
        criteria_hit.append("WHO-UMC(IC-LL025>0,N≥3)")

    return SignalResult(
        drug=drug,
        reaction=reaction,
        a=a0,
        b=b0,
        c=c0,
        d=d0,
        prr=prr,
        prr_lower=prr_lo,
        prr_upper=prr_hi,
        ror=ror,
        ror_lower=ror_lo,
        ror_upper=ror_hi,
        ic=ic,
        ic_lower=ic_lo,
        chi2=chi2,
        is_signal=len(criteria_hit) > 0,
        signal_criteria=" + ".join(criteria_hit),
    )


def detect_drug_signals(
    drug: str,
    drug_reaction_counts: dict[str, int],
    drug_total_reports: int,
    background_reaction_counts: dict[str, int],
    background_total_reports: int,
    min_a: int = 3,
) -> list[SignalResult]:
    """Compute disproportionality for every reaction in `drug_reaction_counts`.

    Args:
        drug: target drug generic name (for labelling).
        drug_reaction_counts: {reaction_pt: count_in_target_drug}.
        drug_total_reports: total adverse-event reports involving target drug.
        background_reaction_counts: {reaction_pt: count_in_background_pool}.
            Should EXCLUDE counts already attributed to the target drug; if it
            includes them, computation falls back to the larger denominator
            (slightly conservative bias).
        background_total_reports: total adverse-event reports in background pool.
        min_a: minimum a-cell count required to even attempt a signal (default 3
            following EMA/Lareb/UMC practice).

    Returns sorted list (strongest signal first by PRR, ties by IC).
    """
    results: list[SignalResult] = []
    for reaction, a in drug_reaction_counts.items():
        if a < min_a:
            continue
        b = max(0, drug_total_reports - a)
        # Background C should ideally exclude the target drug's contribution.
        c_total_in_bg = background_reaction_counts.get(reaction, 0)
        c = max(0, c_total_in_bg - a) if c_total_in_bg >= a else c_total_in_bg
        d = max(0, background_total_reports - c - drug_total_reports)
        results.append(compute_signal(a=a, b=b, c=c, d=d, drug=drug, reaction=reaction))
    results.sort(key=lambda r: (r.prr or 0, r.ic or 0), reverse=True)
    return results
