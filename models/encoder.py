"""Frozen ImageNet ResNet-50 image encoder."""
import torch
from torchvision.models import resnet50, ResNet50_Weights


class ResNet50Encoder:
    def __init__(self, device):
        weights = ResNet50_Weights.IMAGENET1K_V2
        self.model = resnet50(weights=weights)
        self.model.fc = torch.nn.Identity()
        self.model.to(device).eval()
        self.preprocess = weights.transforms()
        self.device = device

    @torch.no_grad()
    def __call__(self, images):
        batch = torch.stack([self.preprocess(im) for im in images]).to(self.device)
        return self.model(batch).cpu().float().numpy()
