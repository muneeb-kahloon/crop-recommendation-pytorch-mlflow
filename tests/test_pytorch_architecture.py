import torch
from src.pytorch_model import CropMLP

def test_crop_mlp_has_input_hidden_and_output_layers():
    model = CropMLP(input_dim=11, num_classes=7)
    linear = [layer for layer in model.layers if isinstance(layer, torch.nn.Linear)]
    assert [(layer.in_features, layer.out_features) for layer in linear] == [(11,128),(128,64),(64,7)]
    output = model(torch.zeros(4,11))
    assert tuple(output.shape) == (4,7)
