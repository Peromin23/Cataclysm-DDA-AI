"""Optional differentiable episodic memory. All runtime state is explicit, never a parameter."""
import torch
from torch import nn
from torch.nn import functional as F


class MemoryBank(nn.Module):
    """State: N x B x (2D+1), keys, values and occupancy. Read before write."""
    def __init__(self, hidden_size, slots=512, dimension=256, read_heads=1):
        super().__init__()
        if type(slots) is not int or not 1 <= slots <= 2048:
            raise ValueError("memory slots must be 1..2048")
        if type(dimension) is not int or not 1 <= dimension <= 512:
            raise ValueError("memory dimension must be 1..512")
        if type(read_heads) is not int or not 1 <= read_heads <= 4:
            raise ValueError("memory read heads must be 1..4")
        self.slots, self.dimension, self.read_heads = slots, dimension, read_heads
        self.last_diagnostics = None
        self.query = nn.Linear(hidden_size, read_heads * dimension)
        self.read_gate = nn.Linear(hidden_size, read_heads)
        self.fusion = nn.Linear(read_heads * dimension, hidden_size, bias=False)
        self.write_key = nn.Linear(hidden_size, dimension)
        self.write_value = nn.Linear(hidden_size, dimension)
        self.write_gate = nn.Linear(hidden_size, 1)
        self.write_address = nn.Linear(hidden_size, slots)
        # Near-identity residual when adding the module to trained GRU weights.
        nn.init.constant_(self.read_gate.bias, -3.)
        nn.init.normal_(self.fusion.weight, std=.01)
        nn.init.constant_(self.write_gate.bias, -2.)

    def initial(self, batch_size):
        return self.query.weight.new_zeros(self.slots, batch_size, 2*self.dimension+1,
                                           dtype=torch.float32)

    def forward(self, hidden, state):
        # FP32 memory arithmetic even during CNN/GRU AMP.
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            h = hidden.float()
            bank = state.transpose(0, 1).float()
            d = self.dimension
            key, value, mass = bank.split((d,d,1), dim=-1)
            q = F.normalize(self.query(h).reshape(-1,self.read_heads,d), dim=-1, eps=1e-6)
            k = F.normalize(key, dim=-1, eps=1e-6)
            scores = 8. * torch.bmm(q, k.transpose(1,2))
            weights = torch.softmax(scores + mass.transpose(1,2).clamp_min(1e-8).log(), dim=-1)
            # Empty bank gives exactly zero; low occupancy has proportionally less influence.
            context = torch.bmm(weights, value / mass.clamp_min(1e-4))
            context = context * mass.sum(dim=1).clamp(0,1).unsqueeze(1)
            read_gate = self.read_gate(h).sigmoid()
            context = context * read_gate.unsqueeze(-1)
            residual = self.fusion(context.flatten(1))
            fused = h + residual
            # Learned address and scalar strength. Vacant cells are modestly favored.
            address = torch.softmax(4.*self.write_address(fused) + 2.*(1.-mass.squeeze(-1)),dim=-1)
            write_gate = self.write_gate(fused).sigmoid()
            strength = (address * write_gate).unsqueeze(-1)
            item = torch.cat((self.write_key(fused).tanh(),self.write_value(fused).tanh(),
                              torch.ones_like(fused[:,:1])),dim=-1).unsqueeze(1)
            updated = bank + strength * (item-bank)
            # Only live inference captures diagnostics; never retain an autograd graph
            # or synchronize/copy the full bank to the CPU in this path.
            if torch.is_inference_mode_enabled():
                effective = weights * read_gate.unsqueeze(-1) * mass.sum(dim=1).clamp(0,1).unsqueeze(1)
                self.last_diagnostics = dict(
                    occupancy=updated[:,:,-1].detach(), read=effective.mean(dim=1).detach(),
                    write=strength.squeeze(-1).detach(), read_gate=read_gate.mean(dim=1).detach(),
                    write_gate=write_gate[:,0].detach(), residual_norm=residual.norm(dim=-1).detach(),
                    hidden_norm=h.norm(dim=-1).detach())
            return fused, updated.transpose(0,1).contiguous()
