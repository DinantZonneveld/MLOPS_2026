import pytest
import torch
import os
from ml_core.data.pcam import PCAMDataset
from ml_core.data.loader import get_dataloaders

# Use relative paths for portability
DATA_DIR = "data/pcam"
TRAIN_X = os.path.join(DATA_DIR, "camelyonpatch_level_2_split_train_x.h5")
TRAIN_Y = os.path.join(DATA_DIR, "camelyonpatch_level_2_split_train_y.h5")

# Check existence before defining tests
data_missing = not os.path.exists(TRAIN_X)

@pytest.mark.skipif(data_missing, reason="Data not found (CI environment)")
def test_dataset_loading():
    ds = PCAMDataset(TRAIN_X, TRAIN_Y)
    img, label = ds[0]
    assert img.shape == (3, 96, 96)

@pytest.mark.skipif(data_missing, reason="Data not found (CI environment)")
def test_dataloader():
    train_loader, _ = get_dataloaders(DATA_DIR, batch_size=4)
    batch = next(iter(train_loader))
    imgs, lbls = batch
    assert imgs.shape == (4, 3, 96, 96)
