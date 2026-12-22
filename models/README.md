# Trusted local model files

Use DenseNet-121 checkpoints with dropout 0.5 and a 1024 → 5 linear layer. Torch loads weights only with strict key matching. Raw state dictionaries, model_state_dict and state_dict wrappers, and module. prefixes are supported. Convert checkpoints containing custom Python objects to plain weights in the trusted training environment.

| File | Run |
| --- | --- |
| baseline_densenet121_final.pth | Centralized |
| fl_iid_best.pth | FedAvg-IID |
| dp_iid_med_best.pth | DP-IID-Med, preferred |
| fl_non_iid_best.pth | FedAvg-NonIID |
| dp_iid_cliponly_best.pth | ClipOnly |
| dp_iid_low_best.pth | DP-IID-Low |
| dp_iid_high_best.pth | DP-IID-High |
| dp_non_iid_low_best.pth | DP-NonIID-Low |

Refresh after adding files. Replacing a file with a new modification time invalidates its cache entry. Model labels assume you used the corresponding weights. Verify provenance and compare outputs with Kaggle before interpreting results.
