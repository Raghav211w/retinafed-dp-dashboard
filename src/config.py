from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
MODELS = ROOT / "models"
GRADES = ["No DR", "Mild", "Moderate", "Severe", "PDR"]
COLORS = ["#10B981", "#F59E0B", "#FFB347", "#F97316", "#EF4444"]
GUIDANCE = (
    ["Non-referable · Routine follow-up"] * 2
    + ["Referable DR · Ophthalmologist consultation recommended"]
    + ["Vision-threatening DR · Urgent specialist referral required"] * 2
)
DISCLAIMER = "Research prototype for academic evaluation only — not cleared for standalone clinical diagnosis."
CENTRAL = "Centralized"
MED = "DP-IID-Med"
FILES = dict(
    zip(
        [
            CENTRAL,
            "FedAvg-IID",
            MED,
            "FedAvg-NonIID",
            "DP-IID-ClipOnly",
            "DP-IID-Low",
            "DP-IID-High",
            "DP-NonIID-Low",
        ],
        ["baseline_densenet121_final.pth"]
        + [
            f"{s}_best.pth"
            for s in [
                "fl_iid",
                "dp_iid_med",
                "fl_non_iid",
                "dp_iid_cliponly",
                "dp_iid_low",
                "dp_iid_high",
                "dp_non_iid_low",
            ]
        ],
    )
)
