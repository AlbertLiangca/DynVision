from recurrence import RConv2d
import torch
import torch.nn as nn

'''
An alternative (and I think probably better) implementation of Dale's Law which
uses the base RConv2d class and adds the inhibitory population as a toggle, 
as well as adding the long range projections as a toggle.

The RConv2d_DL layer itself is the excitatory layer, and instantiates an 'inhibitory' layer
which is just a normal RConv2d layer with a parametrization applied to it. The DL layer
controls all logic for how recurrent signals between these two layers are combined, which
hidden states get referenced, etc.

To do:
    - Fix the bug in RConv2d...whatever it is
    - Walk through every method that is in RConv2d, and ask whether it works with DL==True
    - Unit test the Dale's Law layer and check that it behaves as expected
    - After I can make it run, I need to refactor it to use a strategy implementation

Where I left off:
    - There is a bug in RConv2d
    1. Check whether the bug exists on the upstairs machine
    2. If not, push this code and code on upstairs
    3. If yes, push still, set breakpoints and debug
'''

class ExcParametrization(nn.Module):
    def forward(self,X):
        return nn.ReLU(X)

class InhParametrization(nn.Module):
    def forward(self,X):
        return -1*nn.ReLU(X)

class RConv2d_DL(Rconv2d):

    def __init__(
        self,
        dales_law: Optional[Bool] = True,
        long_range_inh: Optional[Bool] = False,
        **kwargs
    ):
        super().__init__()
        self.dales_law = dales_law
        if dales_law:
            self.parametrization = ExcParametrization()
            self.I = RConv2d(parametrization=InhParametrization(),**kwargs)
        else:
            self.I = None

        # Toggle whether the inhibitory neurons can make long-range projections
        self.long_range_inh = long_range_inh

        # We may want to test different integration strategies for the inhibitory and excitatory hidden states
        # This leaves us flexible to setup an integration strategy similar to how it is setup for the normal hidden state
        self.integrate_E_I_signal = lambda x,y:torch.cat((x,y),dim=0)
    
    def get_hidden_state(self,delay: Optional[int] = None) -> Optional[torch.Tensor]:
        '''
        Get hidden state of the layer at a specific delay.
        If Dale's Law is enabled, it will return the combined recurrent signal between the excitatory and inhibitory layer. 

        Args:
            delay (Optional[int]): Delay in timesteps. delay=0 is the most recent state,
                                    delay=1 is one timestep back, etc. If None, defaults to 0.

        Returns:
            Optional[torch.Tensor]: Hidden state tensor at the specified delay, or None if unavailable.

        '''
        # Default to most recent state
        if delay is None or delay == 0:
            delay = 1

        # Check if buffer is empty
        if len(self._hidden_states) == 0:
            return None

        # Check if requested delay exceeds available history
        # Use > not >= to allow recurrence (accessed before set) to work:
        # At t=1: buffer=[state_t0] (1 entry), delay_recurrence=1 should return state_t0
        if delay > len(self._hidden_states):
            return None

        if self.I is not None and self.long_range_inh is True:
            #
            I_h = self.I.get_hidden_state(self,-delay)
            E_h = self.get_E_hidden_state(self,-delay)
            return self.integrate_E_I_signal(I_h,E_h)
        else:
            return self.get_E_hidden_state(delay)
            
    def get_E_hidden_state(self, delay: Optional[int] = None) -> Optional[torch.Tensor]:
            """
            Get the hidden state of the E layer at a specific delay.
            The delay is measured in timesteps from the present.
    
            Args:
                delay (Optional[int]): Delay in timesteps. delay=0 is the most recent state,
                                       delay=1 is one timestep back, etc. If None, defaults to 0.
    
            Returns:
                Optional[torch.Tensor]: Hidden state tensor at the specified delay, or None if unavailable.
            """
            # Default to most recent state
            if delay is None or delay == 0:
                delay = 1
    
            # Check if buffer is empty
            if len(self._hidden_states) == 0:
                return None
    
            # Check if requested delay exceeds available history
            # Use > not >= to allow recurrence (accessed before set) to work:
            # At t=1: buffer=[state_t0] (1 entry), delay_recurrence=1 should return state_t0
            if delay > len(self._hidden_states):
                return None
    
            # Convert delay to buffer index: delay=1 → -1, delay=2 → -2, etc.
            try:
                return self._hidden_states.get(-delay)
            except (IndexError, ValueError):
                # Index out of range - shouldn't happen with our check, but handle gracefully
                return None

    def forward_recurrence(
            self,
            x: Optional[torch.Tensor] = None,
            h1: Optional[torch.Tensor] = None,
            h2: Optional[torch.Tensor] = None
            ):
        if self.dales_law is True:
            return self.forward_recurrence_dl(x,h1,h2)

        else:
            # Get previous activation for recurrent input
            if h is None:  # passed hidden state takes precedence
                h = self.get_hidden_state(self.delay_recurrence)
    
            # Response to recurrent input
            if h is None or self.recurrence is None:
                h = None
            else:
                h = self.recurrence(h)
    
            # Mixing-in recurrent influence
            if h is None:
                return x
            elif bool(self.upsample):
                h = self.upsample(h)
    
            if x is None:
                x = h
            else:
                x = self.integrate_signal(x, h)
    
            return x
    
    def forward_recurrence_dl(
            self,
            x: Optional[torch.Tensor] = None,
            h1: Optional[torch.Tensor] = None,
            h2: Optional[torch.Tensor] = None
            ):
        if h1 is None:
            h1 = self.get_E_hidden_state(1)
        if h2 is None:
            h2 = self.I.get_hidden_state(1)
        
        out = self.integrate_signal(x,h1)
        out = self.integrate_signal(out,h2)
        return out
        
    def forward(
            self,
            x: Optional[torch.Tensor] = None,
            h: Optional[torch.Tensor] = None,
            h2: Optional[torch.Tensor] = None,
            feedforward_only: bool = False,
            **kwargs,
        ) -> Optional[torch.Tensor]:

        if self.dales_law is not True:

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
    
            elif self.recurrence_target == "output":
                # Feedforward input activity
                x = self.forward_feedforward(x)
                # Feedforward2 combined activity
                x = self.forward_feedforward2(x)
                # Adding recurrence to layer output
                x = self.forward_recurrence(x, h)
    
            elif self.recurrence_target == "middle":
                # Feedforward input activity
                x = self.forward_feedforward(x)
                # Adding recurrence to layer output
                x = self.forward_recurrence(x, h)
                # Feedforward2 combined activity
                x = self.forward_feedforward2(x)
    
            else:
                raise ValueError(f"Invalid recurrence target: {self.recurrence_target}")

            return x

        else:
            return self.forward_dales_law(x,h,h2,feedforward_only)

    def forward_dales_law(
            self,
            x: Optional[torch.Tensor] = None,
            h: Optional[torch.Tensor] = None,
            h2: Optional[torch.Tensor] = None,
            feedforward_only: bool = False,
            **kwargs,
        ) -> Optional[torch.Tensor]:
        if self.feedforward_only or self.recurrence is None:
            x_E = self.forward_feedforward(x)
            x_I = self.I.forward_feedforward(x)
            if self.mid_channels:
                x_E = self.forward_feedforward2(x_E)
                x_I = self.forward_feedforward2(x_I)
            return self.integrate_E_I_signal(x_E,x_I)

        elif self.recurrence_target == "input":
            # Adding recurrence to layer input
            x_E = self.forward_recurrence(x, h, h2)
            x_I = self.I.forward_recurrence(x, h, h2)
            # Feedforward combined activity
            x_E = self.forward_feedforward(x_E)
            x_I = self.I.forward_feedforward(x_I)
            # Feedforward2 combined activity
            x_E = self.forward_feedforward2(x_E)
            x_I = self.I.forward_feedforward(x_I)

        elif self.recurrence_target == "output":
            # Feedforward input activity
            x_E = self.forward_feedforward(x)
            x_I = self.I.forward_feedforward(x)
            # Feedforward2 combined activity
            x_E = self.forward_feedforward2(x_E)
            x_I = self.I.forward_feedforward(x_I)
            # Adding recurrence to layer output
            x_E = self.forward_recurrence(x_E, h, h2)
            x_I = self.I.forward_recurrence(x_I, h, h2)

        elif self.recurrence_target == "middle":
            # Feedforward input activity
            x_E = self.forward_feedforward(x)
            x_I = self.I.forward_feedforward(x)
            # Adding recurrence to layer output
            x_E = self.forward_recurrence(x_E, h, h2)
            x_I = self.I.forward_recurrence(x_I, h, h2)
            # Feedforward2 combined activity
            x_E = self.forward_feedforward2(x_E)
            x_I = self.I.forward_feedforward(x_I)

        else:
            raise ValueError(f"Invalid recurrence target: {self.recurrence_target}")

        return self.integrate_E_I_signal(x_E,x_I)

