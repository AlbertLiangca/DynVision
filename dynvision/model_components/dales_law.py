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

'''

'''
An alternative implementation of Dale's Law which uses the base RConv2d class and adds the
inhibitory population as a toggle, as well as adding the long range projections as a toggle.

class RConv2d_DL(Rconv2d):

    def __init__(
        self,
        dales_law: Bool = True,
        long_range_inh = False,
        **kwargs
    ):
    super().__init__()
    if dales_law:
        self.parametrization = ExcParametrization()
        self.I = RConv2d(parametrization=InhParametrization(),**kwargs)
    else:
        self.I = None

    self.long_range_inh = long_range_inh
    
    def get_hidden_state(self,delay):
        if self.I is not None and self.long_range_inh:
            I_h = self.I.get_hidden_state(self,-delay)
            E_h = self.get_E_hidden_state(self,-delay)
            return self.combine_signal(I_h,E_h)
        else:
            try:
                return self._hidden_states.get(-delay)
            except (IndexError, ValueError):
                # Index out of range - shouldn't happen with our check, but handle gracefully
                return None
            
    def get_E_hidden_state(self,delay):
        try:
            return self._hidden_states.get(-delay)
        except (IndexError, ValueError):
            # Index out of range - shouldn't happen with our check, but handle gracefully
            return None
    
    def forward_recurrence(self,x,h1,h2):
        if h1 is None:
            h1 = self.get_E_hidden_state(1)
        if h2 is None:
            h2 = self.I.get_hidden_state(1)
        
        out = self.integrate_signal(x,h1)
        out = self.integrate_signal(out,h2)
        return out
        
    def forward(
        self,
        x,
        h1,
        h2
    ):
        # using mid-recurrence as an example for this
        if self.I is not None:
            
            I_out = self.I.forward_feedforward(x)
            E_out = self.forward_feedforward(x)

            I_out = self.forward_recurrence(I_out)
            E_out = self.forward_recurrence(E_out)

            I_out = self.I.forward_feedforward2(I_out)
            E_out = self.forward_feedforward2(E_out)

            return torch.cat((E_out,I_out),dim=0)


'''