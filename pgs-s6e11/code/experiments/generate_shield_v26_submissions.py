import json, time
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from pathlib import Path

ROOT_DIR = Path("pgs-s6e11")
DATA_DIR = ROOT_DIR / "dataset"
EXP_DIR = ROOT_DIR / "code/experiments"
SUB_DIR = ROOT_DIR / "submission"

TABM_DIR = ROOT_DIR / "code/tabm_gpu/output"
TABM_V3_DIR = ROOT_DIR / "code/tabm_gpu_v3/output"
DUAL_DIR = ROOT_DIR / "code/dual_neural_multiseed/output"
BANK_DIR = ROOT_DIR / "external_models/oof_bank"
WENI_DIR = ROOT_DIR / "external_models/weni_bpe_pack"
EXP9_DIR = ROOT_DIR / "code/exp9_stealth_fraud_specialist/output"
EXP12_DIR = ROOT_DIR / "code/experiments/exp12_output"
EXP14_DIR = ROOT_DIR / "code/experiments/exp14_output"
REALMLP_DIR = ROOT_DIR / "code/realmlp_gpu_v3/output"
CATBOOST_DIR = ROOT_DIR / "code/catboost_gpu_v2/output"
YK_DIR = ROOT_DIR / "external_models/yekenot_tabm_pytabkit"
EXP7_DIR = ROOT_DIR / "code/exp7_neural_margin_embeddings/output"
BIZZI_DIR = ROOT_DIR / "external_models/bizziberri"
TABPFN_DIR = ROOT_DIR / "external_models/tabpfn"
MEGAYAK_DIG_DIR = ROOT_DIR / "external_models/megayak_digit"
AREEB_DIR = ROOT_DIR / "external_models/areebbb_095794"
AREEB99_DIR = ROOT_DIR / "external_models/areebbb_095799"
DENNIS_DIR = ROOT_DIR / "external_models/dennis_v82"
PINNED_DIR = ROOT_DIR / "external_models/pinned_inputs"
EXT_DIR = ROOT_DIR / "external_models"
ART_DIR = ROOT_DIR / "external_models/artifacts"

print("=" * 80)
print("🚀 GENERATING SOVEREIGN SHIELD V26 & APEX V26 SUBMISSIONS (ZALL_22 UNION)")
print("=" * 80)

sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
test = pd.read_csv(DATA_DIR / "test.csv")
n_test = len(sample_sub)

# Load precomputed ZALL_22 test mask
zall22_te = np.load(EXP_DIR / "zall22_union_test_mask.npy")
zall21_te = np.load(EXP_DIR / "ahmed_test_mask.npy")  # just to check
print(f"ZALL_22 Test Coverage: {zall22_te.sum():,} ({zall22_te.mean():.2%})")

# Load V25 optimal parameters
with open(EXP_DIR / "shield_v25_params.json", "r") as f:
    p25 = json.load(f)

w = np.array(p25["weights"])
alpha = p25["alpha"]
r0 = p25["r0"]
k = p25["k"]

def rl_asym_fixed(r, alpha_val):
    r_scaled = r ** alpha_val
    r_scaled = np.clip(r_scaled, 1e-7, 1.0 - 1e-7)
    return np.log(r_scaled / (1.0 - r_scaled))

def apply_rank_preserving_manifold(preds, mask):
    n_total = len(preds)
    n_zero = mask.sum()
    r = np.zeros(n_total, dtype=np.float64)
    r[mask] = (rankdata(preds[mask]) - 0.5) / n_total
    r[~mask] = (n_zero + rankdata(preds[~mask]) - 0.5) / n_total
    return r

# We can reuse the unmasked r_shield_test from V25 or generate it directly
# Let's read unmasked shield V25 or read sovereign_cv953469_shield_v25_zall21_submission.csv
# Wait, sovereign_cv953469_shield_v25_zall21 already has ZALL_21 applied!
# To apply ZALL_22 correctly, let's load the exact test basis:
import sys
sys.path.append(str(ROOT_DIR / "code/hybrid_blend"))
import generate_cv953469_shield_v25 as g25

# Call g25 test component generation
# Notice g25 has main(), but we can import or run directly
