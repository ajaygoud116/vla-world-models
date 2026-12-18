"""Random-shooting latent MPC utility; not a verified simulator controller."""
from __future__ import annotations
import torch
from src.models.world_action_model import WorldActionModel

@torch.no_grad()
def choose_action(model:WorldActionModel,current_latent:torch.Tensor,goal_latent:torch.Tensor,
    latent_mean:torch.Tensor,latent_std:torch.Tensor,action_mean:torch.Tensor,action_std:torch.Tensor,
    *,horizon:int=5,candidates:int=256,action_low:float=-1.,action_high:float=1.,action_smoothness:float=.02)->torch.Tensor:
    """Return the first action of the sequence closest to a goal-image CLIP latent."""
    if horizon<1 or candidates<1: raise ValueError('horizon and candidates must be positive')
    device=next(model.parameters()).device; dtype=next(model.parameters()).dtype
    z=current_latent.to(device=device,dtype=dtype); goal=goal_latent.to(device=device,dtype=dtype)
    zm=latent_mean.to(device=device,dtype=dtype); zs=latent_std.to(device=device,dtype=dtype)
    am=action_mean.to(device=device,dtype=dtype); ass=action_std.to(device=device,dtype=dtype)
    seq=torch.empty(candidates,horizon,am.numel(),device=device).uniform_(action_low,action_high)
    state=((z-zm)/zs).expand(candidates,-1)
    for t in range(horizon): state=model(state,(seq[:,t]-am)/ass)
    predicted=state*zs+zm
    cosine=torch.nn.functional.cosine_similarity(predicted,goal.expand_as(predicted),dim=-1)
    smooth=(seq[:,1:]-seq[:,:-1]).pow(2).mean(dim=(1,2)) if horizon>1 else torch.zeros_like(cosine)
    score=1.-cosine+action_smoothness*smooth
    return seq[torch.argmin(score),0].clamp(action_low,action_high).cpu()
