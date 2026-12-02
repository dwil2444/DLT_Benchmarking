import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.tools.sm_exceptions import PerfectSeparationError


def fit_logit(formula: str, data: pd.DataFrame, label: str):
    try:
        return smf.logit(formula, data=data).fit(disp=False)
    except PerfectSeparationError as exc:
        raise ValueError(f"{label} could not be fit because the data exhibits perfect separation.") from exc
    except Exception as exc:
        raise ValueError(f"{label} could not be fit: {exc}") from exc
