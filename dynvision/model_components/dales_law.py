'''
A module for layers which obey Dale's Law.

Inherits from recurrent layer classes and can be substituted for them in
dyRCNN architectures.
'''

'''
class AbsParametrization(nn.Module):
    def forward(self,X):
        return abs(X)

class DalesLawBase(RConv2d):
    def __init__(
        self,
        **kwargs
    ):
        super().__init__(**kwargs)
        torch.register_parametrization(self.conv,"weight",AbsParametrization())
        torch.register_parametrization(self.conv,"bias",AbsParametrization())
        torch.register_parametrization(self.conv2,"weight",AbsParametrization())
        torch.register_parametrization(self.conv2,"bias",AbsParametrization())

    def init_twin(self,twin):
        self.twin = twin
    
    def feedforward_recurrence(self,x,h1,h2):
        if h1 = None:
            h1 = self.get_hidden_state(-delay)
        if h2 = None:
            h2 = self.twin.get_hidden_state(-delay)
        
        h = torch.concat(h1,h2)
        out = integrate_signal(x,h)
        return out

class DalesLawExcitatory(DL_base):
    def __init__(
        self,
        **kwargs
    ):
        super().__init__(**kwargs)
    
    def forward(
        self,
        x: Optional[torch.Tensor] = None,
        h: Optional[torch.Tensor] = None,
        feedforward_only: bool = False,
        **kwargs,
    ) -> Optional[torch.Tensor]:

        if self.feedforward_only or self.recurrence is None:
            x = self.forward_feedforward(x)
            if self.mid_channels:
                x = self.forward_feedforward2(x)
            return x

        elif self.recurrence_target == "input":
            # Adding recurrence to layer input
            x = self.forward_recurrence(x, h)
            # Feedforward combined activity
            x = self.forward_feedforward(x)
            # Feedforward2 combined activity
            x = self.forward_feedforward2(x)
            x = nn.ReLU(x)

        elif self.recurrence_target == "output":
            # Feedforward input activity
            x = self.forward_feedforward(x)
            # Feedforward2 combined activity
            x = self.forward_feedforward2(x)
            # Adding recurrence to layer output
            x = self.forward_recurrence(x, h)
            x = nn.ReLU(x)

        elif self.recurrence_target == "middle":
            # Feedforward input activity
            x = self.forward_feedforward(x)
            # Adding recurrence to layer output
            x = self.forward_recurrence(x, h)
            # Feedforward2 combined activity
            x = self.forward_feedforward2(x)
            x = nn.ReLU(x)

        else:
            raise ValueError(f"Invalid recurrence target: {self.recurrence_target}")

        return x

class DalesLawInhibitory(DL_base):
    def __init__(
        self,
        **kwargs
    ):
        super().__init__(**kwargs)
    
    def forward(
        self,
        x: Optional[torch.Tensor] = None,
        h: Optional[torch.Tensor] = None,
        feedforward_only: bool = False,
        **kwargs,
    ) -> Optional[torch.Tensor]:

        if self.feedforward_only or self.recurrence is None:
            x = self.forward_feedforward(x)
            if self.mid_channels:
                x = self.forward_feedforward2(x)
            return x

        elif self.recurrence_target == "input":
            # Adding recurrence to layer input
            x = self.forward_recurrence(x, h)
            # Feedforward combined activity
            x = self.forward_feedforward(x)
            # Feedforward2 combined activity
            x = self.forward_feedforward2(x)
            x = -1*nn.ReLU(x)

        elif self.recurrence_target == "output":
            # Feedforward input activity
            x = self.forward_feedforward(x)
            # Feedforward2 combined activity
            x = self.forward_feedforward2(x)
            # Adding recurrence to layer output
            x = self.forward_recurrence(x, h)
            x = -1*nn.ReLU(x)

        elif self.recurrence_target == "middle":
            # Feedforward input activity
            x = self.forward_feedforward(x)
            # Adding recurrence to layer output
            x = self.forward_recurrence(x, h)
            # Feedforward2 combined activity
            x = self.forward_feedforward2(x)
            x = -1*nn.ReLU(x)

        else:
            raise ValueError(f"Invalid recurrence target: {self.recurrence_target}")

        return x

Class()
'''