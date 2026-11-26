"""
Global configuration for ML Assignment 3 (CIFAR-10).

Everything that a grader might want to change lives here.
"""

# ----------------------------------------------------------------------------
# Identity / seeding
# ----------------------------------------------------------------------------
# The assignment requires the split seed to be *all numeric characters of the
# complete roll number, in order*.  p25cs0201 -> 250201
ROLL_NUMBER = "p25cs0201"
SEED = int("".join(c for c in ROLL_NUMBER if c.isdigit()))   # 250201

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
DATA_ROOT = "./data"          # torchvision will download CIFAR-10 here
RESULTS_ROOT = "./results"    # every number / figure / checkpoint lands here

# ----------------------------------------------------------------------------
# Data split
# ----------------------------------------------------------------------------
N_VAL = 5_000                 # stratified -> 500 per class
N_TRAIN = 45_000

# CIFAR-10 channel statistics computed on the 45k training split only.
# (common.py recomputes them from the actual split and caches the result,
#  these are only the fallback defaults.)
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]

# ----------------------------------------------------------------------------
# Shared training budget.  "Fair comparison" in this assignment means every
# model in a comparison sees exactly the same entries of this block.
# ----------------------------------------------------------------------------
BUDGET = {
    "full": {
        "epochs_cls": 60,       # MLP / CNN classifiers
        "epochs_ae": 40,        # autoencoders
        "epochs_probe": 40,     # linear probes on frozen features
        "epochs_noise": 80,     # label-noise memorisation run (needs to be long)
        "batch_size": 128,
        "lr_search": True,
        "lr_search_epochs": 10,
        "svm_train_n": 10_000,  # subsample used for the SVM sweep (documented)
        "svm_final_n": 20_000,  # subsample used to refit the selected SVM
        "cluster_fit_n": 45_000,
    },
    "quick": {
        "epochs_cls": 20,
        "epochs_ae": 15,
        "epochs_probe": 20,
        "epochs_noise": 30,
        "batch_size": 128,
        "lr_search": False,
        "lr_search_epochs": 4,
        "svm_train_n": 6_000,
        "svm_final_n": 6_000,
        "cluster_fit_n": 20_000,
    },
    "smoke": {                  # only for checking that the code runs
        "epochs_cls": 1,
        "epochs_ae": 1,
        "epochs_probe": 1,
        "epochs_noise": 2,
        "batch_size": 256,
        "lr_search": False,
        "lr_search_epochs": 1,
        "svm_train_n": 600,
        "svm_final_n": 600,
        "cluster_fit_n": 1_000,
    },
}

# Optimiser settings shared by every classifier (part of the fairness contract)
OPTIM = {
    "name": "sgd",
    "momentum": 0.9,
    "nesterov": True,
    "weight_decay": 5e-4,
    "schedule": "cosine",
    "warmup_epochs": 2,
    "grad_clip": 5.0,
}
DEFAULT_LR_GRID = [0.2, 0.1, 0.05, 0.02]
DEFAULT_LR = 0.05          # used when the LR search is switched off
AE_LR = 2e-3               # Adam, autoencoders
PROBE_LR = 1e-3            # Adam, linear probes

# ----------------------------------------------------------------------------
# Experiment-specific constants
# ----------------------------------------------------------------------------
PERM_SEED = SEED + 1       # seed of the fixed pixel permutation (Q1a / Q2b)
BLOCK_SEED = SEED + 2      # seed of the fixed block permutations  (BlockShuffle helper)
NOISE_SEED = SEED + 3      # seed of the label-noise assignment    (Q1b)
CORRUPT_SEED = SEED + 4    # seed of the fixed val/test masks       (Q3b)

LABEL_NOISE_FRACTION = 0.5   # Q1b: half the training labels are randomised
MASK_SIZE = 16               # Q3b: one random 16x16 black square per image (25% of pixels)
OCCLUSION_RINGS = [1, 2, 3, 4, 5]                    # Q2c: border ring widths (centre squares are area-matched)

MLP_PARAM_LADDER = [0.3e6, 1.15e6, 4.0e6, 16.0e6]   # Q1a capacity ladder
MATCHED_PARAMS = 1.15e6                              # Q2a fairness target
AE_LATENTS = [16, 64, 256]                           # Q3a bottlenecks
