from io import StringIO

import numpy as np
import pandas as pd
import streamlit as st

from .config import ASSETS

MASTER = """Model,Stage,Cohort,z,sigma,C,QWK,Accuracy,Macro F1,Severe Recall,PDR Recall,SNR,Update Cosine,Sensitivity,Specificity,AUROC,Catastrophic
Centralized,1,APTOS,,,,0.9004,0.8008,0.6298,0.4103,0.5085,,,,,,
Centralized,1,IDRiD-516,,,,0.7479,0.5349,0.4528,0.3118,0.2742,,,0.8607,0.9067,0.9448,2
Centralized,1,IDRiD-103,,,,0.6446,0.3981,0.3731,,,,,,,0.8770,
Mean IID Local,2,APTOS,,,,0.8826,0.7863,0.5712,,,,,,,,
FedAvg-IID,3,APTOS,,,,0.8924,0.8076,0.6230,0.3590,0.4068,,,,,,
FedAvg-IID,3,IDRiD-516,,,,0.7526,0.5388,0.4269,0.2043,0.1774,,,0.8638,0.9223,0.9533,0
FedAvg-IID,3,IDRiD-103,,,,0.6245,0.4466,0.3784,,,,,,,0.8890,
DP-IID-ClipOnly,6,APTOS,0.0,,1.5,0.8903,0.8158,0.6418,0.3846,0.4068,,0.6227,,,,
DP-IID-ClipOnly,6,IDRiD-516,0.0,,1.5,0.7330,0.5349,0.4295,,,,,0.8638,0.9326,0.9501,1
DP-IID-ClipOnly,6,IDRiD-103,0.0,,1.5,0.5738,0.4369,0.3676,,,,,,,0.8842,
DP-IID-Low,6,APTOS,0.001,5.0e-4,1.5,0.8882,0.8131,0.6174,0.3077,0.3220,0.3470,0.2016,,,,
DP-IID-Low,6,IDRiD-516,0.001,5.0e-4,1.5,0.7340,0.5310,0.4096,,,,,0.8700,0.9119,0.9533,0
DP-IID-Low,6,IDRiD-103,0.001,5.0e-4,1.5,0.5834,0.4175,0.3271,,,,,,,0.9010,
DP-IID-Med,6,APTOS,0.003,1.5e-3,1.5,0.8872,0.8090,0.6223,0.3590,0.3729,0.1161,0.0761,,,,
DP-IID-Med,6,IDRiD-516,0.003,1.5e-3,1.5,0.7583,0.5543,0.4447,0.1936,0.2419,,,0.8855,0.9119,0.9528,2
DP-IID-Med,6,IDRiD-103,0.003,1.5e-3,1.5,0.5985,0.4563,0.3776,,,,,,,0.8918,
DP-IID-High,6,APTOS,0.010,5.0e-3,1.5,0.8779,0.7899,0.5791,0.2308,0.3559,0.0361,0.0245,,,,
DP-IID-High,6,IDRiD-516,0.010,5.0e-3,1.5,0.7250,0.4981,0.4064,,,,,0.8297,0.9223,0.9418,0
DP-IID-High,6,IDRiD-103,0.010,5.0e-3,1.5,0.6082,0.3981,0.3359,,,,,,,0.8950,
Mean Non-IID Local,2,APTOS,,,,0.8097,0.7412,0.4620,,,,,,,,
FedAvg-NonIID,3,APTOS,,,,0.8346,0.7790,0.4779,0.2051,0.0000,,,,,,
FedAvg-NonIID,3,IDRiD-516,,,,0.6097,0.4690,0.2980,0.0215,0.0000,,,0.9164,0.8238,0.9512,0
FedAvg-NonIID,3,IDRiD-103,,,,0.4204,0.3107,0.1740,,,,,,,0.8942,
DP-NonIID-Low,6,APTOS,0.001,6.4e-4,1.5,0.8356,0.7817,0.4874,0.2308,0.0000,0.2816,0.1375,,,,
DP-NonIID-Low,6,IDRiD-516,0.001,6.4e-4,1.5,0.5838,0.4574,0.2886,,,,,0.9226,0.7824,0.9507,0
DP-NonIID-Low,6,IDRiD-103,0.001,6.4e-4,1.5,0.3968,0.3204,0.1774,,,,,,,0.8918,
"""
ALIGN = """Model,Grade,Cosine,Pearson r,IoU20
FedAvg-IID,Mild,.923,.830,.574
FedAvg-IID,Moderate,.937,.888,.657
FedAvg-IID,Severe,.800,.709,.504
FedAvg-IID,PDR,.621,.558,.404
FedAvg-IID,All,.870,.805,.584
FedAvg-NonIID,Mild,.923,.818,.582
FedAvg-NonIID,Moderate,.934,.882,.658
FedAvg-NonIID,Severe,.567,.489,.358
FedAvg-NonIID,PDR,.233,.201,.145
FedAvg-NonIID,All,.782,.720,.530
"""
FAITH = {"Centralized": 88.3, "FedAvg-IID": 85.0, "FedAvg-NonIID": 95.0}


@st.cache_data
def load_tables(files: dict[str, bytes]) -> tuple:
    tables = [pd.read_csv(StringIO(s)) for s in (MASTER, ALIGN)]
    for g in ["No DR", "Mild", "Moderate"]:
        tables[0][g + " Recall"] = np.nan
    issues = []
    for name, raw in files.items():
        try:
            df = pd.read_csv(StringIO(raw.decode("utf-8-sig")))
            i = int("Grade" in df)
            keys = ["Model", "Grade" if i else "Cohort"]
            base = tables[i].set_index(keys)
            patch = df.set_index(keys, verify_integrity=True)
            if (
                not patch.index.isin(base.index).all()
                or not set(patch.columns) <= set(base.columns)
                or patch.empty
            ):
                raise ValueError
            patch = patch.apply(pd.to_numeric, errors="raise")
            if np.isinf(patch.values).any():
                raise ValueError
            base.update(patch)
            tables[i] = base.reset_index()
        except (KeyError, ValueError, TypeError, UnicodeError):
            issues.append(name)
    return *tables, issues


def metrics() -> tuple:
    return load_tables(
        {p.name: p.read_bytes() for p in sorted((ASSETS / "data").glob("*.csv"))}
    )


def epsilon(k, rounds: int, delta: float, sigma: float):
    a = rounds / (2 * (np.asarray(k) * sigma / 1.5) ** 2)
    return a + 2 * np.sqrt(a * np.log(1 / delta))
