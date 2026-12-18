"""Error bars, significance tests and rater agreement for LLM evals."""

from evalstats.agreement import (
    cohen_kappa,
    cohen_kappa_ci,
    judge_rates,
    judge_rates_ci,
    krippendorff_alpha,
    krippendorff_alpha_ci,
)
from evalstats.compare import bootstrap_ci, mcnemar_p, paired_bootstrap_ci, paired_permutation_p
from evalstats.corrections import holm
from evalstats.means import clustered_se, mean_se
from evalstats.power import n_for_paired_diff

__all__ = [
    "bootstrap_ci",
    "clustered_se",
    "cohen_kappa",
    "cohen_kappa_ci",
    "holm",
    "judge_rates",
    "judge_rates_ci",
    "krippendorff_alpha",
    "krippendorff_alpha_ci",
    "mcnemar_p",
    "mean_se",
    "n_for_paired_diff",
    "paired_bootstrap_ci",
    "paired_permutation_p",
]
