"""Project paths."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
FEATURE_DIR = os.path.join(ROOT, "features")

MNIST_DIR = DATA_DIR
WATERBIRDS_DIR = os.path.join(DATA_DIR, "waterbirds", "waterbird_complete95_forest2water2")
WATERBIRDS_FEATURES = os.path.join(FEATURE_DIR, "waterbirds_resnet50.npz")
