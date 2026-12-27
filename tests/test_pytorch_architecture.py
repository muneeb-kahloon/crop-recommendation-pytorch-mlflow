import torch
from src.pytorch_model import CropMLP

def test_crop_mlp_has_input_hidden_and_output_layers():
    model = CropMLP(input_dim=11, num_classes=7)
    linear = [layer for layer in model.layers if isinstance(layer, torch.nn.Linear)]
    assert [(layer.in_features, layer.out_features) for layer in linear] == [(11,128),(128,64),(64,7)]
    output = model(torch.zeros(4,11))
    assert tuple(output.shape) == (4,7)


def test_network_diagram_builds_for_real_layer_sizes():
    from src.network_diagram import draw_network_architecture
    fig = draw_network_architecture(
        ["num__N", "num__P", "cat__soil_texture_Loam"],
        ["Rice", "Wheat", "Maize"],
        hidden_sizes=(8, 4),
    )
    assert fig is not None
    assert len(fig.axes) == 1
    import matplotlib.pyplot as plt
    plt.close(fig)
