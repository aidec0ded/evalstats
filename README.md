# evalstats

Error bars, significance tests and rater agreement for LLM evals, in a small, tested Python package.

## Why this package exists

Evaluation scores don't tell the full story. Two averages can't show how much of the gap between two models is real and how much is luck. Comparing only averages also wastes information: when both models answer the same questions, comparing them question by question usually gives a smaller standard error (Miller, 2024).

Different evals call for different statistical tests. This package helps you choose the right one for your results and gives you the code to run it, so you can report how big a gap is and how sure you can be, not just who scored higher.

## Install

```bash
pip install git+https://github.com/aidec0ded/evalstats
```

## Which function do I need?

| Question | Function |
|---|---|
| How uncertain is one average? | `mean_se`, `bootstrap_ci` |
| What if items come in groups, like several tests on one story? | `clustered_se`, or pass `clusters` to any function that returns a range |
| How big is the gap between A and B on the same items? | `paired_bootstrap_ci` |
| Could that gap be luck? | `paired_permutation_p`, or `mcnemar_p` for pass/fail results |
| Do two raters agree beyond chance? | `cohen_kappa`, `cohen_kappa_ci` |
| Do several raters agree, even with missing labels? | `krippendorff_alpha`, `krippendorff_alpha_ci` |
| How often does a judge get good and bad items right? | `judge_rates`, `judge_rates_ci` |
| How many items do I need? | `n_for_paired_diff` |
| I ran many tests. Which results hold up? | `holm` |

## Example

Two judges each pass or fail the same 200 stories. Judge A passes 17 that B fails, B passes 9 that A fails, and they match on the other 174. (Made-up data.)

```python
import numpy as np
from evalstats import mcnemar_p, n_for_paired_diff, paired_bootstrap_ci

a = np.array([1] * 17 + [0] * 9 + [1] * 174)
b = np.array([0] * 17 + [1] * 9 + [1] * 174)

gap, (low, high) = paired_bootstrap_ci(a, b)
print(f"Gap: {gap:.2f}, 95% CI [{low:.2f}, {high:.2f}]")
print(f"p-value: {mcnemar_p(a, b):.2f}")

needed = n_for_paired_diff(delta=0.04, sd_diff=np.std(a - b, ddof=1))
print(f"Stories needed to detect a 4-point gap: {needed}")
```

```text
Gap: 0.04, 95% CI [-0.01, 0.09]
p-value: 0.17
Stories needed to detect a 4-point gap: 634
```

A scored 4 points higher, but the range includes 0, so this eval can't say which judge is better. Detecting a real gap that small would take about three times as many stories.

## How it's tested

Kappa, Krippendorff's alpha and Holm are checked against scikit-learn, `krippendorff` and statsmodels. The sample-size formula is checked by simulation: across 1,000 fake evals with a known gap, the test finds it about 80% of the time, as intended.

```bash
uv sync
uv run pytest
```

## References

- Miller (2024), [Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations](https://arxiv.org/abs/2411.00640)
- Dror et al. (2018), [The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing](https://aclanthology.org/P18-1128/)

## License

MIT