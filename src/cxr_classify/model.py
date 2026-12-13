# src/model.py
import torch
import torch.nn as nn
from torchvision import models

from cxr_classify.utils import Cfg


def build_model(cfg: Cfg) -> nn.Module:
    """
    Given cfg.model_name ("resnet34", "resnet50", "resnet101"),
    create the model, replace .fc with a single-logit head.
    """
    name = cfg.model_name.lower()
    if name == "resnet34":
        backbone = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
    elif name == "resnet101":
        backbone = models.resnet101(weights=models.ResNet101_Weights.DEFAULT)
    else:
        backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

    in_feats = backbone.fc.in_features
    backbone.fc = nn.Linear(in_feats, 1)  # binary logit
    return backbone
