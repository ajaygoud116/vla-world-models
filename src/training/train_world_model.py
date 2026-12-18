"""Train action-conditioned latent dynamics and an action-independent control."""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from src.data.clip_transitions import load_clip_transitions
from src.models.world_action_model import WorldActionModel, ActionIndependentModel

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--out',default='checkpoints/world_action_model.pt')
    p.add_argument('--epochs',type=int,default=40); p.add_argument('--batch-size',type=int,default=256)
    p.add_argument('--lr',type=float,default=3e-4); p.add_argument('--seed',type=int,default=42); p.add_argument('--hidden-dim',type=int,default=512)
    a=p.parse_args(); seed_all(a.seed); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tr=load_clip_transitions(a.data,'train'); va=load_clip_transitions(a.data,'valid')
    if tr.observations.shape[1] != va.observations.shape[1] or tr.actions.shape[1] != va.actions.shape[1]: raise ValueError('Train/valid dimensions differ')
    zm=tr.observations.mean(0); zs=np.maximum(tr.observations.std(0),1e-6)
    am=tr.actions.mean(0); ass=np.maximum(tr.actions.std(0),1e-6)
    z1=(tr.observations-zm)/zs; z2=(tr.next_observations-zm)/zs; ac=(tr.actions-am)/ass
    vz1=(va.observations-zm)/zs; vz2=(va.next_observations-zm)/zs; vac=(va.actions-am)/ass
    train=TensorDataset(*(torch.from_numpy(x.astype(np.float32)) for x in (z1,ac,z2)))
    valid=TensorDataset(*(torch.from_numpy(x.astype(np.float32)) for x in (vz1,vac,vz2)))
    loader=DataLoader(train,batch_size=a.batch_size,shuffle=True); vloader=DataLoader(valid,batch_size=a.batch_size)
    models={'action_conditioned':WorldActionModel(z1.shape[1],ac.shape[1],a.hidden_dim),
            'action_independent':ActionIndependentModel(z1.shape[1],a.hidden_dim)}
    results={}
    for name,model in models.items():
        model.to(device); opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4)
        best=float('inf'); best_state=None; best_epoch=0
        for epoch in range(1,a.epochs+1):
            model.train()
            for x,u,y in loader:
                x,u,y=x.to(device),u.to(device),y.to(device); loss=nn.functional.mse_loss(model(x,u),y)
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
            model.eval(); losses=[]
            with torch.no_grad():
                for x,u,y in vloader: losses.append(nn.functional.mse_loss(model(x.to(device),u.to(device)),y.to(device)).item())
            score=float(np.mean(losses))
            if score<best: best,best_epoch,best_state=score,epoch,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            if epoch==1 or epoch%5==0: print(f'{name} epoch {epoch:03d}: valid_mse={score:.6f}')
        model.load_state_dict(best_state); model.eval(); preds=[]
        with torch.no_grad():
            for x,u,_ in vloader: preds.append(model(x.to(device),u.to(device)).cpu().numpy())
        pred=np.concatenate(preds)*zs+zm; target=va.next_observations
        results[name]={'best_epoch':best_epoch,'normalized_valid_mse':best,
            'latent_mse':float(np.mean((pred-target)**2)),'latent_mae':float(np.mean(np.abs(pred-target)))}
        models[name]=model.cpu()
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
    payload={'format_version':1,'latent_dim':int(z1.shape[1]),'action_dim':int(ac.shape[1]),'hidden_dim':a.hidden_dim,
      'normalization':{'latent_mean':zm,'latent_std':zs,'action_mean':am,'action_std':ass},
      'models':{k:v.state_dict() for k,v in models.items()},'metrics':results,'seed':a.seed,'data_path':str(a.data)}
    torch.save(payload,out); out.with_suffix('.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(json.dumps(results,indent=2)); print(f'Saved checkpoint: {out}')
    print(f"Action-conditioning improvement (positive is better): {results['action_independent']['latent_mse']-results['action_conditioned']['latent_mse']:.6f}")
if __name__=='__main__': main()
