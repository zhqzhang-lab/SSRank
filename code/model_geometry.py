"""Two-branch atom/line graph and pair geometry model."""
from dataclasses import dataclass,asdict
import torch
from torch import nn


@dataclass
class ModelConfig:
    hidden: int=64
    layers: int=2
    angle_width: int=8
    dropout: float=.1
    use_angles: bool=True
    architecture: str='two_branch_v1'


def mlp(a,b,c):
    return nn.Sequential(nn.Linear(a,b),nn.SiLU(),nn.Linear(b,c))


def scatter_mean(values,index,size):
    # AMP linears may return FP16/BF16 while residual/normalization outputs
    # remain FP32. Accumulate explicitly in FP32 for consistent index_add_
    # dtypes and stable many-to-one sums. The cast preserves gradients.
    values=values.float()
    out=values.new_zeros((size,values.shape[-1]));out.index_add_(0,index,values)
    count=torch.bincount(index,minlength=size).to(values.dtype).clamp_min(1)
    return out/count[:,None]


def swap_pair(features):
    result=features.clone()
    result[:,:25]=features[:,:25].reshape(-1,5,5).transpose(1,2).reshape(-1,25)
    result[:,30]=features[:,31];result[:,31]=features[:,30]
    return result


def pair_normalize(f):
    f=f.float().clone();f[:,:25]=f[:,:25]/8.
    return f


class GeometryLayer(nn.Module):
    def __init__(self,cfg):
        super().__init__();h=cfg.hidden;a=cfg.angle_width;self.angles=cfg.use_angles
        self.angle_projection=nn.Linear(h,a,bias=False);self.angle_gate=nn.Linear(2,a)
        self.edge_update=mlp(3*h+a,h,h);self.atom_message=nn.Linear(h,h)
        self.atom_gate=nn.Linear(h,1);self.atom_update=mlp(2*h,h,h)
        self.edge_norm=nn.LayerNorm(h);self.atom_norm=nn.LayerNorm(h);self.drop=nn.Dropout(cfg.dropout)

    def forward(self,x,e,edge_index,line_index,line_features):
        src,dst=edge_index
        angular=torch.zeros((len(e),self.angle_projection.out_features),device=e.device,dtype=torch.float32)
        if self.angles and line_index.shape[1]:
            a,b=line_index
            projected=self.angle_projection(e)
            message=projected[a]*torch.sigmoid(self.angle_gate(line_features))
            angular.index_add_(0,b,message.float())
            angular=angular/torch.bincount(b,minlength=len(e)).to(angular.dtype).clamp_min(1)[:,None]
        e=self.edge_norm(e+self.drop(self.edge_update(torch.cat([e,x[src],x[dst],angular],dim=-1))))
        message=self.atom_message(e)*torch.sigmoid(self.atom_gate(e))
        agg=scatter_mean(message,dst,len(x))
        x=self.atom_norm(x+self.drop(self.atom_update(torch.cat([x,agg],dim=-1))))
        return x,e


class GeometryRanker(nn.Module):
    def __init__(self,cfg=None):
        super().__init__();self.cfg=cfg or ModelConfig();c=self.cfg;h=c.hidden
        if c.architecture not in ('two_branch_v1','graph_only_v1','geometry_only_v1'):
            raise ValueError(f'Unexpected architecture: {c.architecture}')
        self.use_graph=c.architecture in ('two_branch_v1','graph_only_v1')
        self.use_geometry=c.architecture in ('two_branch_v1','geometry_only_v1')
        if self.use_graph:
            self.atom_encoder=nn.Linear(6,h);self.edge_encoder=mlp(23,h,h)
            self.layers=nn.ModuleList([GeometryLayer(c) for _ in range(c.layers)])
        if self.use_geometry:self.pair_encoder=mlp(32,h,h)
        input_width=(4*h if self.use_graph else 0)+(h if self.use_geometry else 0)
        self.output=nn.Sequential(nn.Linear(input_width,2*h),nn.SiLU(),nn.Dropout(c.dropout),nn.Linear(2*h,h),nn.SiLU(),nn.Linear(h,1))

    def forward(self,b):
        parts=[];size=len(b['pair_features'])
        if self.use_graph:
            ef=b['edge_features'].float().clone();ef[:,0]/=5.
            x=self.atom_encoder(b['x']);e=self.edge_encoder(ef)
            for layer in self.layers:x,e=layer(x,e,b['edge_index'],b['line_edge_index'],b['line_edge_features'])
            batch=b['node_batch'];mi=b['endpoint_i'];mj=b['endpoint_j']
            hi=scatter_mean(x[mi],batch[mi],size);hj=scatter_mean(x[mj],batch[mj],size)
            context=scatter_mean(x,batch,size)
            parts.append(torch.cat([hi+hj,(hi-hj).abs(),hi*hj,context],dim=-1))
        if self.use_geometry:
            pair=pair_normalize(b['pair_features'])
            parts.append(.5*(self.pair_encoder(pair)+self.pair_encoder(swap_pair(pair))))
        return self.output(torch.cat(parts,dim=-1)).squeeze(-1)
