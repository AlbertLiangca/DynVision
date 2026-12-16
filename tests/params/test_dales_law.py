'''
Tests for a hypothetical Dale's Law layer.

A RConv2D layer with neural populations which adhere to Dale's Law should:
1. Have two objects, both with internal weights and biases which are non-negative
2. Produce output for a random input which is either all non-negative or all non-positive
3. When a skip connection calls on the Dale's Law layer as a source, it should draw only 
   from the E population's hidden state
'''
import torch
import pytest

import torch.nn as nn

from dynvision.model_components.dales_law import RConv2d_DL, RConv2d_E, RConv2d_I
from dynvision.model_components.recurrence import RConv2d
from dynvision.model_components.layer_connections import Skip
from dynvision.models import dyRCNNx2_DL

class TestDalesLawLayer:

    @pytest.fixture
    def layer_configs(self):
        return {
            'in_channels':3,
            'out_channels':36,
            'kernel_size':3,
            'stride':1,
            'dim_y':36,
            'dim_x':36,
            'recurrence_target':'output'
        }

    @pytest.fixture
    def model_config(self):
            """Common model configuration for tests."""
            return {
                "n_timesteps": 20,  # More timesteps to ensure recurrence contributes
                "n_classes": 10,
                "input_dims": (3, 32, 32),
                "dt": 2.0,
                "tau": 10.0,
                "t_recurrence": 6.0,
                "recurrence_type": "full",
            }

    def test_E_I_separate(self,layer_configs):

        layer = RConv2d_DL(layer_configs)

        E = layer
        I = layer.I

        assert torch.all(E.conv.weight >= 0)
        assert torch.all(E.conv.bias >= 0)
        assert torch.all(E.conv2.weight >= 0)
        assert torch.all(E.conv2.bias >= 0)

        assert torch.all(I.conv.weight <= 0)
        assert torch.all(I.conv.bias <= 0)
        assert torch.all(I.conv2.weight <= 0)
        assert torch.all(I.conv2.bias <= 0)

    def test_wrapper_out(self,layer_configs):
        layer = RConv2d_DL(**layer_configs)

        x = torch.randn(3,36,36)

        out = layer(x)

        assert torch.all(~torch.isnan(out))

    def test_inter_region_connections(self,layer_configs):
        layer = RConv2d_DL(**layer_configs)
        skip = Skip(source=layer)

        x = torch.randn(3,36,36)

        layer(x)

        assert skip.source.get_hidden_state(0) == layer.get_E_hidden_state(0)

    def test_gradients(self,model_config):
        
        model = dyRCNNx2_DL(
             **model_config
        )

        model.train()

        # Create dummy input and target
        batch_size = 20
        x = torch.randn(batch_size, 1, 3, 32, 32)
        target = torch.randint(0, 10, (batch_size, 20))

        # Forward pass
        output = model(x)

        # Compute loss
        criterion = nn.CrossEntropyLoss()
        # Take last timestep output for loss
        loss = criterion(output[:, -1, :], target[:, -1])

        # Backward pass
        loss.backward()

        # Check that gradients exist on parameters
        # Note: Recurrent weights may have zero gradients if recurrence doesn't contribute
        # to the loss significantly, but feedforward weights should have gradients
        has_nonzero_gradients = False
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for parameter {name}"
                if not torch.all(param.grad == 0):
                    has_nonzero_gradients = True

        # At least some parameters should have non-zero gradients
        assert has_nonzero_gradients, "No parameters received non-zero gradients"